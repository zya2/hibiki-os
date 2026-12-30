//! From-scratch MPEG Audio Layer III (MP3) decoder.
//!
//! Written from the format specification (ISO/IEC 11172-3 / 13818-3):
//! frame/side-information parsing, bit reservoir, scalefactors
//! (including MPEG-2/2.5 LSF partitions), Huffman decoding,
//! requantisation, MS/intensity joint stereo, reordering, alias
//! reduction, IMDCT with overlap-add, and the polyphase synthesis
//! filterbank. No existing decoder code was used; the only borrowed
//! material is the standard's fixed tables (see mp3_tables.rs).
//!
//! Streaming: bytes are pulled from a `ByteSource` frame by frame, so
//! multi-hour ambient MP3s play without loading the file into RAM.
//! ID3v2 (incl. Japanese UTF-16/UTF-8), ID3v1, Xing/Info and LAME
//! gapless delay/padding are handled.

use crate::mp3_tables::*;
use crate::source::{set_tag, ByteSource, Tags};

// ---------------------------------------------------------------- math

/// sin/cos without libm (range reduction + Taylor). Accurate to ~1e-7
/// for the argument ranges used here (|x| < 200).
pub fn sin_cos(x: f32) -> (f32, f32) {
    const PI: f32 = core::f32::consts::PI;
    let mut x = x % (2.0 * PI);
    if x > PI {
        x -= 2.0 * PI;
    } else if x < -PI {
        x += 2.0 * PI;
    }
    // fold to [-pi/2, pi/2]
    let (x, cos_sign) = if x > PI / 2.0 {
        (PI - x, -1.0)
    } else if x < -PI / 2.0 {
        (-PI - x, -1.0)
    } else {
        (x, 1.0)
    };
    let x2 = x * x;
    let sin = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0)))));
    let cos = cos_sign * (1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0)))));
    (sin, cos)
}

pub fn sqrt_newton(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc00000);
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

fn log2_approx(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = f32::from_bits((bits & 0x7fffff) | 0x3f800000); // [1,2)
    // log2(mant) via atanh series on (mant-1)/(mant+1)
    let t = (mant - 1.0) / (mant + 1.0);
    let t2 = t * t;
    let series = t * (1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 / 9.0))));
    exp as f32 + series * 2.8853900817779268 // 2/ln2
}

fn exp2_approx(x: f32) -> f32 {
    let mut xi = x as i32 as f32;
    if xi > x {
        xi -= 1.0;
    }
    let xf = x - xi;
    // 2^xf, xf in [0,1): polynomial fit
    let p = 1.0 + xf * (0.6931472 + xf * (0.2402265 + xf * (0.0555041 + xf * (0.0096181 + xf * 0.0013334))));
    let e = (xi as i32 + 127).clamp(0, 254) as u32;
    p * f32::from_bits(e << 23)
}

// ------------------------------------------------------------- header

#[derive(Clone, Copy, PartialEq)]
pub struct Header {
    pub version: u8, // 1, 2, or 25
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub rate_index: usize, // into SFB tables
    pub padding: bool,
    pub channels: u32,
    pub joint_stereo: bool,
    pub ms_stereo: bool,
    pub intensity_stereo: bool,
    pub crc: bool,
    pub frame_len: usize,
    pub side_info_len: usize,
    pub samples_per_frame: usize,
    pub granules: usize,
}

pub fn parse_header(b: &[u8; 4]) -> Option<Header> {
    if b[0] != 0xff || (b[1] & 0xe0) != 0xe0 {
        return None;
    }
    let version_bits = (b[1] >> 3) & 3;
    let layer_bits = (b[1] >> 1) & 3;
    if layer_bits != 1 {
        return None; // Layer III only
    }
    let version = match version_bits {
        3 => 1,
        2 => 2,
        0 => 25,
        _ => return None,
    };
    let crc = (b[1] & 1) == 0;
    let bitrate_index = (b[2] >> 4) as usize;
    let rate_bits = ((b[2] >> 2) & 3) as usize;
    if bitrate_index == 0 || bitrate_index == 15 || rate_bits == 3 {
        return None;
    }
    let padding = (b[2] >> 1) & 1 == 1;
    let channel_mode = (b[3] >> 6) & 3;
    let mode_ext = (b[3] >> 4) & 3;
    let channels = if channel_mode == 3 { 1 } else { 2 };
    let joint_stereo = channel_mode == 1;
    // mode extension: bit1 = MS stereo, bit0 = intensity stereo
    let ms_stereo = joint_stereo && (mode_ext & 2) != 0;
    let intensity_stereo = joint_stereo && (mode_ext & 1) != 0;
    let (bitrate_kbps, sample_rate, rate_index) = if version == 1 {
        (BITRATE_MPEG1[bitrate_index], SAMPLE_RATES[rate_bits], rate_bits)
    } else if version == 2 {
        (BITRATE_LSF[bitrate_index], SAMPLE_RATES[3 + rate_bits], 3 + rate_bits)
    } else {
        (BITRATE_LSF[bitrate_index], SAMPLE_RATES[6 + rate_bits], 6 + rate_bits)
    };
    let coef = if version == 1 { 144 } else { 72 };
    let frame_len = coef * (bitrate_kbps as usize * 1000) / sample_rate as usize + padding as usize;
    let side_info_len = match (version, channels) {
        (1, 1) => 17,
        (1, _) => 32,
        (_, 1) => 9,
        (_, _) => 17,
    };
    if frame_len < 4 + side_info_len + if crc { 2 } else { 0 } {
        return None;
    }
    Some(Header {
        version,
        bitrate_kbps,
        sample_rate,
        rate_index,
        padding,
        channels,
        joint_stereo,
        ms_stereo,
        intensity_stereo,
        crc,
        frame_len,
        side_info_len,
        samples_per_frame: if version == 1 { 1152 } else { 576 },
        granules: if version == 1 { 2 } else { 1 },
    })
}

// ---------------------------------------------------------- bit reader

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize, // bit position
    limit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], start_bit: usize, limit_bit: usize) -> Self {
        Self { data, pos: start_bit, limit: limit_bit.min(data.len() * 8) }
    }
    fn bits(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit() as u32;
        }
        v
    }
    fn bit(&mut self) -> u32 {
        if self.pos >= self.limit {
            self.pos += 1;
            return 0;
        }
        let byte = self.data[self.pos / 8];
        let bit = (byte >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        bit as u32
    }
}

// ------------------------------------------------------------ granule

#[derive(Clone, Copy, Default)]
struct GranuleInfo {
    part2_3_length: usize,
    big_values: usize,
    global_gain: i32,
    scalefac_compress: usize,
    window_switching: bool,
    block_type: usize,
    mixed: bool,
    table_select: [usize; 3],
    subblock_gain: [i32; 3],
    region0_count: usize,
    region1_count: usize,
    preflag: bool,
    scalefac_scale: bool,
    count1_table: usize,
}

#[derive(Clone, Copy)]
struct Scalefactors {
    long: [u8; 22],
    long_slen: [u8; 22],
    short: [[u8; 3]; 13],
    short_slen: [u8; 13],
}

impl Scalefactors {
    const fn zero() -> Self {
        Self { long: [0; 22], long_slen: [0; 22], short: [[0; 3]; 13], short_slen: [0; 13] }
    }
}

// ------------------------------------------------------------- decoder

const RES_CAP: usize = 2048;
const READ_CAP: usize = 8192;

pub struct Mp3Decoder {
    // synthesis state
    overlap: [[[f32; 18]; 32]; 2],
    vbuf: [[f32; 1024]; 2],
    // precomputed tables
    imdct_long: [[f32; 18]; 36],
    imdct_short: [[f32; 6]; 12],
    windows: [[f32; 36]; 4],
    win_short: [f32; 12],
    matrix: [[f32; 32]; 64],
    window_d: [f32; 512],
    pow43: [f32; 8207],
    pow2q: [f32; 1024], // 2^(k/4), k = index-512
    alias_cs: [f32; 8],
    alias_ca: [f32; 8],
    tables_ready: bool,
    // stream state
    reservoir: [u8; RES_CAP],
    reservoir_len: usize,
    read_buf: [u8; READ_CAP],
    read_start: usize,
    read_len: usize,
    read_eof: bool,
    out: [f32; 1152 * 2],
    out_pos: usize,
    out_len: usize,
    // stream info
    pub header: Option<Header>,
    pub tags: Tags,
    pub lyrics: [u8; 2048],
    pub lyrics_len: usize,
    audio_start: u64,
    audio_end: u64,
    total_frames: u64, // 0 = unknown
    total_samples: u64, // gapless-trimmed if known, else estimate
    duration_estimated: bool,
    frames_decoded: u64,
    samples_output: u64,
    skip_samples: u64, // encoder delay to skip at start
    first_frame: bool,
    pub bitrate_kbps: u32,
    pub vbr: bool,
}

impl Mp3Decoder {
    /// Initialize in place without a large stack temporary.
    ///
    /// # Safety
    /// `slot` must point to writable memory of `size_of::<Self>()`.
    pub unsafe fn init_at(slot: *mut Self) {
        core::ptr::write_bytes(slot as *mut u8, 0, core::mem::size_of::<Self>());
        let s = &mut *slot;
        s.first_frame = true;
        s.init_tables();
    }

    pub fn new() -> Self {
        Self {
            overlap: [[[0.0; 18]; 32]; 2],
            vbuf: [[0.0; 1024]; 2],
            imdct_long: [[0.0; 18]; 36],
            imdct_short: [[0.0; 6]; 12],
            windows: [[0.0; 36]; 4],
            win_short: [0.0; 12],
            matrix: [[0.0; 32]; 64],
            window_d: [0.0; 512],
            pow43: [0.0; 8207],
            pow2q: [0.0; 1024],
            alias_cs: [0.0; 8],
            alias_ca: [0.0; 8],
            tables_ready: false,
            reservoir: [0; RES_CAP],
            reservoir_len: 0,
            read_buf: [0; READ_CAP],
            read_start: 0,
            read_len: 0,
            read_eof: false,
            out: [0.0; 1152 * 2],
            out_pos: 0,
            out_len: 0,
            header: None,
            tags: Tags::empty(),
            lyrics: [0; 2048],
            lyrics_len: 0,
            audio_start: 0,
            audio_end: 0,
            total_frames: 0,
            total_samples: 0,
            duration_estimated: true,
            frames_decoded: 0,
            samples_output: 0,
            skip_samples: 0,
            first_frame: true,
            bitrate_kbps: 0,
            vbr: false,
        }
    }

    fn init_tables(&mut self) {
        if self.tables_ready {
            return;
        }
        self.tables_ready = true;
        const PI: f32 = core::f32::consts::PI;
        for i in 0..36 {
            for k in 0..18 {
                self.imdct_long[i][k] = sin_cos(PI / 72.0 * (2 * i + 19) as f32 * (2 * k + 1) as f32).1;
            }
        }
        for i in 0..12 {
            for k in 0..6 {
                self.imdct_short[i][k] = sin_cos(PI / 24.0 * (2 * i + 7) as f32 * (2 * k + 1) as f32).1;
            }
            self.win_short[i] = sin_cos(PI / 12.0 * (i as f32 + 0.5)).0;
        }
        for i in 0..36 {
            let normal = sin_cos(PI / 36.0 * (i as f32 + 0.5)).0;
            self.windows[0][i] = normal;
            self.windows[1][i] = match i {
                0..=17 => normal,
                18..=23 => 1.0,
                24..=29 => sin_cos(PI / 12.0 * (i as f32 - 18.0 + 0.5)).0,
                _ => 0.0,
            };
            self.windows[3][i] = match i {
                0..=5 => 0.0,
                6..=11 => sin_cos(PI / 12.0 * (i as f32 - 6.0 + 0.5)).0,
                12..=17 => 1.0,
                _ => normal,
            };
            self.windows[2][i] = 0.0; // short handled separately
        }
        for i in 0..64 {
            for k in 0..32 {
                self.matrix[i][k] = sin_cos((16 + i) as f32 * (2 * k + 1) as f32 * PI / 64.0).1;
            }
        }
        for i in 0..257 {
            self.window_d[i] = WINDOW_D_HALF[i] as f32 / 65536.0;
        }
        for i in 1..256 {
            self.window_d[512 - i] = if i % 64 == 0 { self.window_d[i] } else { -self.window_d[i] };
        }
        self.pow43[0] = 0.0;
        for i in 1..8207 {
            self.pow43[i] = exp2_approx(log2_approx(i as f32) * (4.0 / 3.0));
        }
        for i in 0..1024 {
            self.pow2q[i] = exp2_approx((i as f32 - 512.0) / 4.0);
        }
        for i in 0..8 {
            let c = ALIAS_C[i];
            let d = sqrt_newton(1.0 + c * c);
            self.alias_cs[i] = 1.0 / d;
            self.alias_ca[i] = c / d;
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.header.map(|h| h.sample_rate).unwrap_or(44100)
    }
    pub fn channels(&self) -> u32 {
        self.header.map(|h| h.channels).unwrap_or(2)
    }
    pub fn duration_seconds(&self) -> f32 {
        self.total_samples as f32 / self.sample_rate() as f32
    }
    pub fn duration_is_estimate(&self) -> bool {
        self.duration_estimated
    }
    pub fn position_seconds(&self) -> f32 {
        self.samples_output as f32 / self.sample_rate() as f32
    }

    /// Open: parse ID3v2/ID3v1, find first frame, Xing/LAME. Leaves the
    /// source positioned at the first audio frame.
    pub fn open(&mut self, src: &mut dyn ByteSource) -> Result<(), &'static str> {
        self.init_tables();
        self.tags = Tags::empty();
        self.lyrics_len = 0;
        self.audio_start = 0;
        self.audio_end = src.len();
        self.total_frames = 0;
        self.skip_samples = 0;
        let mut lame_padding = 0u64;

        // ---- ID3v2
        let mut head = [0u8; 10];
        if src.seek(0) && src.read_exact(&mut head) && &head[0..3] == b"ID3" {
            let ver_major = head[3];
            let size = ((head[6] as usize & 0x7f) << 21)
                | ((head[7] as usize & 0x7f) << 14)
                | ((head[8] as usize & 0x7f) << 7)
                | (head[9] as usize & 0x7f);
            let tag_end = 10 + size + if head[5] & 0x10 != 0 { 10 } else { 0 };
            self.parse_id3v2(src, ver_major, 10, 10 + size);
            self.audio_start = tag_end as u64;
        }

        // ---- trailing tags: ID3v1 / APE
        if src.len() >= 128 {
            let mut tail = [0u8; 128];
            if src.seek(src.len() - 128) && src.read_exact(&mut tail) && &tail[0..3] == b"TAG" {
                self.audio_end = src.len() - 128;
                if self.tags.title_len == 0 {
                    set_tag(&mut self.tags.title, &mut self.tags.title_len, &latin1_trim(&tail[3..33]));
                }
                if self.tags.artist_len == 0 {
                    set_tag(&mut self.tags.artist, &mut self.tags.artist_len, &latin1_trim(&tail[33..63]));
                }
                if self.tags.album_len == 0 {
                    set_tag(&mut self.tags.album, &mut self.tags.album_len, &latin1_trim(&tail[63..93]));
                }
            }
        }
        if src.len() >= 32 {
            let mut foot = [0u8; 32];
            // APEv2 footer may sit before ID3v1
            let ape_pos = if self.audio_end == src.len() - 128 && src.len() >= 160 {
                src.len() - 160
            } else {
                src.len() - 32
            };
            if src.seek(ape_pos) && src.read_exact(&mut foot) && &foot[0..8] == b"APETAGEX" {
                let ape_size = u32::from_le_bytes([foot[12], foot[13], foot[14], foot[15]]) as u64;
                let total = ape_size + 32;
                if ape_pos + 32 >= total && ape_pos + 32 - total < self.audio_end {
                    self.audio_end = ape_pos + 32 - total;
                }
            }
        }

        // ---- first frame + Xing/LAME
        src.seek(self.audio_start);
        self.reset_stream();
        let (header, frame_pos) = self.find_first_frame(src).ok_or("no MP3 frame found")?;
        self.header = Some(header);
        self.bitrate_kbps = header.bitrate_kbps;
        self.audio_start = frame_pos;
        // Xing/Info sits after header (+CRC) + side info in first frame
        let xing_off = frame_pos + 4 + if header.crc { 2 } else { 0 } + header.side_info_len as u64;
        let mut xbuf = [0u8; 200];
        if src.seek(xing_off) {
            let n = src.read(&mut xbuf);
            if n >= 8 && (&xbuf[0..4] == b"Xing" || &xbuf[0..4] == b"Info") {
                self.vbr = &xbuf[0..4] == b"Xing";
                let flags = u32::from_be_bytes([xbuf[4], xbuf[5], xbuf[6], xbuf[7]]);
                let mut p = 8usize;
                if flags & 1 != 0 && p + 4 <= n {
                    self.total_frames = u32::from_be_bytes([xbuf[p], xbuf[p + 1], xbuf[p + 2], xbuf[p + 3]]) as u64;
                    p += 4;
                }
                if flags & 2 != 0 {
                    p += 4;
                }
                if flags & 4 != 0 {
                    p += 100;
                }
                if flags & 8 != 0 {
                    p += 4;
                }
                // LAME tag follows the Xing fields. The encoder string
                // is not always "LAME" (ffmpeg writes "Lavc..."), so
                // accept plausible delay/padding values either way.
                if p + 36 <= n {
                    let d = &xbuf[p + 21..p + 24];
                    let delay = ((d[0] as u64) << 4) | (d[1] as u64 >> 4);
                    let padding = (((d[1] & 0xf) as u64) << 8) | d[2] as u64;
                    if delay <= 2048 && padding <= 2048 && (delay > 0 || padding > 0) {
                        self.skip_samples = delay;
                        lame_padding = padding;
                    }
                }
            }
        }
        if self.total_frames > 0 {
            self.total_samples = (self.total_frames * header.samples_per_frame as u64)
                .saturating_sub(self.skip_samples + lame_padding);
            self.duration_estimated = false;
        } else {
            let bytes = self.audio_end.saturating_sub(self.audio_start);
            self.total_samples =
                bytes * 8 * header.sample_rate as u64 / (header.bitrate_kbps as u64 * 1000);
            self.duration_estimated = true;
            self.skip_samples = 0;
        }
        src.seek(self.audio_start);
        self.reset_stream();
        self.first_frame = true;
        Ok(())
    }

    fn reset_stream(&mut self) {
        self.reservoir_len = 0;
        self.read_start = 0;
        self.read_len = 0;
        self.read_eof = false;
        self.out_pos = 0;
        self.out_len = 0;
        self.overlap = [[[0.0; 18]; 32]; 2];
        self.vbuf = [[0.0; 1024]; 2];
        self.frames_decoded = 0;
        self.samples_output = 0;
    }

    /// Approximate seek by byte offset (exact enough for ±30s jumps;
    /// the reservoir refills within a frame or two).
    pub fn seek_to_seconds(&mut self, src: &mut dyn ByteSource, seconds: f32) -> bool {
        let header = match self.header {
            Some(h) => h,
            None => return false,
        };
        let dur = self.duration_seconds();
        if dur <= 0.0 {
            return false;
        }
        let frac = (seconds / dur).clamp(0.0, 0.999);
        let span = self.audio_end.saturating_sub(self.audio_start);
        let pos = self.audio_start + (span as f32 * frac) as u64;
        if !src.seek(pos) {
            return false;
        }
        let keep_samples = (seconds * header.sample_rate as f32) as u64;
        self.reset_stream();
        self.samples_output = keep_samples;
        self.frames_decoded = keep_samples / header.samples_per_frame as u64;
        self.skip_samples = 0;
        self.first_frame = false;
        true
    }

    // ------------------------------------------------------ frame input

    fn fill_read_buf(&mut self, src: &mut dyn ByteSource) {
        if self.read_start > 0 {
            let n = self.read_len;
            self.read_buf.copy_within(self.read_start..self.read_start + n, 0);
            self.read_start = 0;
        }
        while self.read_len < READ_CAP && !self.read_eof {
            let n = src.read(&mut self.read_buf[self.read_len..]);
            if n == 0 {
                self.read_eof = true;
            } else {
                self.read_len += n;
            }
        }
    }

    fn find_first_frame(&mut self, src: &mut dyn ByteSource) -> Option<(Header, u64)> {
        let base = src.pos();
        self.fill_read_buf(src);
        let mut i = 0usize;
        while i + 4 <= self.read_len {
            if self.read_buf[i] == 0xff {
                let h = [self.read_buf[i], self.read_buf[i + 1], self.read_buf[i + 2], self.read_buf[i + 3]];
                if let Some(header) = parse_header(&h) {
                    // confirm with the following frame's sync when visible
                    let next = i + header.frame_len;
                    if next + 2 > self.read_len
                        || (self.read_buf[next] == 0xff && (self.read_buf[next + 1] & 0xe0) == 0xe0)
                    {
                        return Some((header, base + i as u64));
                    }
                }
            }
            i += 1;
            if i > 65536 {
                return None;
            }
        }
        None
    }

    /// Decode more audio into `out` (stereo interleaved f32).
    /// Returns frames written; 0 = end of stream.
    pub fn decode(&mut self, src: &mut dyn ByteSource, out: &mut [f32]) -> usize {
        let mut written = 0usize;
        let want = out.len() / 2;
        while written < want {
            if self.out_pos >= self.out_len {
                if !self.decode_one_frame(src) {
                    break;
                }
            }
            let avail = self.out_len - self.out_pos;
            let n = avail.min(want - written);
            out[written * 2..(written + n) * 2]
                .copy_from_slice(&self.out[self.out_pos * 2..(self.out_pos + n) * 2]);
            self.out_pos += n;
            written += n;
            self.samples_output += n as u64;
        }
        written
    }

    fn decode_one_frame(&mut self, src: &mut dyn ByteSource) -> bool {
        // locate next frame in read buffer
        loop {
            self.fill_read_buf(src);
            if self.read_len < 4 {
                return false;
            }
            let h = [
                self.read_buf[self.read_start],
                self.read_buf[self.read_start + 1],
                self.read_buf[self.read_start + 2],
                self.read_buf[self.read_start + 3],
            ];
            match parse_header(&h) {
                Some(header) => {
                    if self.read_len < header.frame_len {
                        if self.read_eof {
                            return false;
                        }
                        // need more data; buffer is 8K, frame max ~1.5K
                        self.fill_read_buf(src);
                        if self.read_len < header.frame_len {
                            return false;
                        }
                    }
                    self.header = Some(header);
                    if header.bitrate_kbps != self.bitrate_kbps && self.frames_decoded > 0 {
                        self.vbr = true;
                    }
                    self.bitrate_kbps = header.bitrate_kbps;
                    let frame_start = self.read_start;
                    let side_off = frame_start + 4 + if header.crc { 2 } else { 0 };
                    let payload_off = side_off + header.side_info_len;
                    let payload_len = header.frame_len - (payload_off - frame_start);
                    // copy side info + payload out of the read buffer
                    let mut side = [0u8; 32];
                    side[..header.side_info_len]
                        .copy_from_slice(&self.read_buf[side_off..side_off + header.side_info_len]);
                    // trim reservoir to the last 511 bytes, then append
                    if self.reservoir_len > 511 {
                        let drop = self.reservoir_len - 511;
                        self.reservoir.copy_within(drop..self.reservoir_len, 0);
                        self.reservoir_len -= drop;
                    }
                    let res_before = self.reservoir_len;
                    let copy_n = payload_len.min(RES_CAP - self.reservoir_len);
                    self.reservoir[self.reservoir_len..self.reservoir_len + copy_n]
                        .copy_from_slice(&self.read_buf[payload_off..payload_off + copy_n]);
                    self.reservoir_len += copy_n;
                    self.read_start += header.frame_len;
                    self.read_len -= header.frame_len;
                    self.frames_decoded += 1;
                    self.decode_frame_data(&header, &side[..header.side_info_len], res_before);
                    // gapless: skip encoder delay on the first frame(s)
                    if self.skip_samples > 0 {
                        let skip = (self.skip_samples as usize).min(self.out_len);
                        self.out.copy_within(skip * 2..self.out_len * 2, 0);
                        self.out_len -= skip;
                        self.skip_samples -= skip as u64;
                    }
                    // gapless: trim padding at the end
                    if !self.duration_estimated && self.total_samples > 0 {
                        let produced = self.samples_output + self.out_len as u64;
                        if produced > self.total_samples {
                            let excess = (produced - self.total_samples) as usize;
                            self.out_len = self.out_len.saturating_sub(excess);
                        }
                    }
                    self.out_pos = 0;
                    self.first_frame = false;
                    return self.out_len > 0 || !self.read_eof;
                }
                None => {
                    // resync: drop one byte
                    self.read_start += 1;
                    self.read_len -= 1;
                }
            }
        }
    }

    fn decode_frame_data(&mut self, header: &Header, side: &[u8], res_before: usize) {
        let mut br = BitReader::new(side, 0, side.len() * 8);
        let (main_data_begin, scfsi) = if header.version == 1 {
            let mdb = br.bits(9) as usize;
            br.bits(if header.channels == 1 { 5 } else { 3 });
            let mut scfsi = [[false; 4]; 2];
            for ch in 0..header.channels as usize {
                for g in 0..4 {
                    scfsi[ch][g] = br.bits(1) == 1;
                }
            }
            (mdb, scfsi)
        } else {
            let mdb = br.bits(8) as usize;
            br.bits(if header.channels == 1 { 1 } else { 2 });
            (mdb, [[false; 4]; 2])
        };
        let mut granules = [[GranuleInfo::default(); 2]; 2];
        for gr in 0..header.granules {
            for ch in 0..header.channels as usize {
                granules[gr][ch] = read_granule_info(&mut br, header.version);
            }
        }
        self.out_len = 0;
        if main_data_begin > res_before {
            // reservoir underflow (start/seek): emit silence this frame
            let n = header.samples_per_frame;
            for s in self.out[..n * 2].iter_mut() {
                *s = 0.0;
            }
            self.out_len = n;
            return;
        }
        let data_start_bit = (res_before - main_data_begin) * 8;
        let mut prev_sf = [Scalefactors::zero(); 2];
        let mut prev_long = [false; 2];
        for gr in 0..header.granules {
            let mut xr = [[0f32; 576]; 2];
            let mut is_vals = [[0i32; 576]; 2];
            let mut sfs = [Scalefactors::zero(); 2];
            for ch in 0..header.channels as usize {
                let mut gi = granules[gr][ch];
                let start = data_start_bit + granule_bit_offset(header, &granules, gr, ch);
                let mut gbr = BitReader::new(&self.reservoir[..self.reservoir_len], start, start + gi.part2_3_length);
                let intensity_right = header.intensity_stereo && ch == 1;
                sfs[ch] = read_scalefactors(
                    &mut gbr,
                    header,
                    &mut gi,
                    intensity_right,
                    if gr == 1 && prev_long[ch] { Some(&prev_sf[ch]) } else { None },
                    &scfsi[ch],
                );
                decode_huffman(&mut gbr, header, &gi, &mut is_vals[ch]);
                requantize(self, header, &gi, &sfs[ch], &is_vals[ch], &mut xr[ch]);
                granules[gr][ch] = gi;
                if gr == 0 {
                    prev_sf[ch] = sfs[ch];
                    prev_long[ch] = !gi.window_switching;
                }
            }
            if header.channels == 2 && header.joint_stereo {
                stereo_process(header, &granules[gr], &sfs, &is_vals, &mut xr);
            }
            let base_out = gr * 576;
            for ch in 0..2usize {
                let src_ch = if header.channels == 1 { 0 } else { ch };
                let gi = &granules[gr][src_ch];
                let mut lines = xr[src_ch];
                reorder(header, gi, &mut lines);
                alias_reduction(gi, &mut lines, &self.alias_cs, &self.alias_ca);
                self.imdct_synth(ch, gi, &lines, base_out);
            }
            self.out_len = base_out + 576;
        }
    }

    fn imdct_synth(&mut self, ch: usize, gi: &GranuleInfo, lines: &[f32; 576], base_out: usize) {
        // subband samples [slot][subband]
        let mut sub = [[0f32; 32]; 18];
        for sb in 0..32 {
            let mut z = [0f32; 36];
            let short = gi.window_switching && gi.block_type == 2 && !(gi.mixed && sb < 2);
            if short {
                for w in 0..3 {
                    for i in 0..12 {
                        let mut acc = 0.0f32;
                        for k in 0..6 {
                            acc += lines[sb * 18 + 3 * k + w] * self.imdct_short[i][k];
                        }
                        z[6 + 6 * w + i] += acc * self.win_short[i];
                    }
                }
            } else {
                let win = if gi.window_switching && !gi.mixed {
                    &self.windows[gi.block_type]
                } else if gi.window_switching && gi.mixed && sb >= 2 {
                    &self.windows[gi.block_type]
                } else {
                    &self.windows[0]
                };
                for i in 0..36 {
                    let mut acc = 0.0f32;
                    for k in 0..18 {
                        acc += lines[sb * 18 + k] * self.imdct_long[i][k];
                    }
                    z[i] = acc * win[i];
                }
            }
            for i in 0..18 {
                let mut s = z[i] + self.overlap[ch][sb][i];
                self.overlap[ch][sb][i] = z[18 + i];
                if sb % 2 == 1 && i % 2 == 1 {
                    s = -s;
                }
                sub[i][sb] = s;
            }
        }
        // polyphase synthesis: 18 slots x 32 samples
        for slot in 0..18 {
            let v = &mut self.vbuf[ch];
            v.copy_within(0..1024 - 64, 64);
            for i in 0..64 {
                let mut acc = 0.0f32;
                for k in 0..32 {
                    acc += self.matrix[i][k] * sub[slot][k];
                }
                v[i] = acc;
            }
            let mut u = [0f32; 512];
            for i in 0..8 {
                for j in 0..32 {
                    u[64 * i + j] = v[128 * i + j];
                    u[64 * i + 32 + j] = v[128 * i + 96 + j];
                }
            }
            let base = base_out + slot * 32;
            for j in 0..32 {
                let mut acc = 0.0f32;
                for i in 0..16 {
                    acc += u[j + 32 * i] * self.window_d[j + 32 * i];
                }
                self.out[(base + j) * 2 + ch] = acc;
            }
        }
    }

    // ------------------------------------------------------------ ID3v2

    fn parse_id3v2(&mut self, src: &mut dyn ByteSource, ver_major: u8, start: usize, end: usize) {
        let mut pos = start;
        // skip extended header (v2.3/v2.4 flag handled loosely: frames
        // that don't parse simply stop the scan)
        while pos + 10 <= end {
            let (id, size, header_len) = if ver_major == 2 {
                if pos + 6 > end {
                    break;
                }
                let mut fh = [0u8; 6];
                if !src.seek(pos as u64) || !src.read_exact(&mut fh) {
                    break;
                }
                let size = ((fh[3] as usize) << 16) | ((fh[4] as usize) << 8) | fh[5] as usize;
                ([fh[0], fh[1], fh[2], b' '], size, 6)
            } else {
                let mut fh = [0u8; 10];
                if !src.seek(pos as u64) || !src.read_exact(&mut fh) {
                    break;
                }
                let size = if ver_major == 4 {
                    ((fh[4] as usize & 0x7f) << 21)
                        | ((fh[5] as usize & 0x7f) << 14)
                        | ((fh[6] as usize & 0x7f) << 7)
                        | (fh[7] as usize & 0x7f)
                } else {
                    u32::from_be_bytes([fh[4], fh[5], fh[6], fh[7]]) as usize
                };
                ([fh[0], fh[1], fh[2], fh[3]], size, 10)
            };
            if id[0] == 0 || size == 0 || pos + header_len + size > end + 10 {
                break;
            }
            let data_pos = pos + header_len;
            match &id {
                b"TIT2" | b"TT2 " => self.read_text_frame(src, data_pos, size, 0),
                b"TPE1" | b"TP1 " => self.read_text_frame(src, data_pos, size, 1),
                b"TALB" | b"TAL " => self.read_text_frame(src, data_pos, size, 2),
                b"USLT" | b"ULT " => self.read_lyrics_frame(src, data_pos, size),
                b"APIC" | b"PIC " => self.read_picture_frame(src, data_pos, size, ver_major == 2),
                _ => {}
            }
            pos = data_pos + size;
        }
    }

    fn read_text_frame(&mut self, src: &mut dyn ByteSource, pos: usize, size: usize, which: usize) {
        let mut buf = [0u8; 512];
        let n = size.min(buf.len());
        if !src.seek(pos as u64) || !src.read_exact(&mut buf[..n]) || n < 1 {
            return;
        }
        let mut text = [0u8; 384];
        let len = decode_id3_text(&buf[..n], &mut text);
        if len == 0 {
            return;
        }
        let s = core::str::from_utf8(&text[..len]).unwrap_or("");
        // take first value if multi-value (NUL separated already trimmed)
        match which {
            0 => set_tag(&mut self.tags.title, &mut self.tags.title_len, s),
            1 => set_tag(&mut self.tags.artist, &mut self.tags.artist_len, s),
            _ => set_tag(&mut self.tags.album, &mut self.tags.album_len, s),
        }
    }

    fn read_lyrics_frame(&mut self, src: &mut dyn ByteSource, pos: usize, size: usize) {
        // encoding(1) + language(3) + description(term) + text
        let mut buf = [0u8; 2048];
        let n = size.min(buf.len());
        if n < 5 || !src.seek(pos as u64) || !src.read_exact(&mut buf[..n]) {
            return;
        }
        let enc = buf[0];
        let mut p = 4usize;
        // skip description
        if enc == 1 || enc == 2 {
            while p + 1 < n && !(buf[p] == 0 && buf[p + 1] == 0) {
                p += 2;
            }
            p += 2;
        } else {
            while p < n && buf[p] != 0 {
                p += 1;
            }
            p += 1;
        }
        if p >= n {
            return;
        }
        let mut framed = [0u8; 2048];
        framed[0] = enc;
        let body = (n - p).min(2047);
        framed[1..1 + body].copy_from_slice(&buf[p..p + body]);
        let len = decode_id3_text(&framed[..1 + body], &mut self.lyrics);
        self.lyrics_len = len;
    }

    fn read_picture_frame(&mut self, src: &mut dyn ByteSource, pos: usize, size: usize, v22: bool) {
        let mut buf = [0u8; 512];
        let n = size.min(buf.len());
        if n < 4 || !src.seek(pos as u64) || !src.read_exact(&mut buf[..n]) {
            return;
        }
        let enc = buf[0];
        let mut p = 1usize;
        if v22 {
            p += 3; // image format "JPG"/"PNG"
        } else {
            while p < n && buf[p] != 0 {
                p += 1; // MIME type
            }
            p += 1;
        }
        p += 1; // picture type
        if enc == 1 || enc == 2 {
            while p + 1 < n && !(buf[p] == 0 && buf[p + 1] == 0) {
                p += 2;
            }
            p += 2;
        } else {
            while p < n && buf[p] != 0 {
                p += 1;
            }
            p += 1;
        }
        if p < size {
            self.tags.picture_offset = (pos + p) as u64;
            self.tags.picture_len = (size - p) as u64;
        }
    }
}

fn granule_bit_offset(header: &Header, granules: &[[GranuleInfo; 2]; 2], gr: usize, ch: usize) -> usize {
    let mut off = 0;
    for g in 0..header.granules {
        for c in 0..header.channels as usize {
            if g == gr && c == ch {
                return off;
            }
            off += granules[g][c].part2_3_length;
        }
    }
    off
}

fn read_granule_info(br: &mut BitReader, version: u8) -> GranuleInfo {
    let mut gi = GranuleInfo::default();
    gi.part2_3_length = br.bits(12) as usize;
    gi.big_values = (br.bits(9) as usize).min(288);
    gi.global_gain = br.bits(8) as i32;
    if version == 1 {
        gi.scalefac_compress = br.bits(4) as usize;
    } else {
        gi.scalefac_compress = br.bits(9) as usize;
    }
    gi.window_switching = br.bits(1) == 1;
    if gi.window_switching {
        gi.block_type = br.bits(2) as usize;
        gi.mixed = br.bits(1) == 1;
        gi.table_select[0] = br.bits(5) as usize;
        gi.table_select[1] = br.bits(5) as usize;
        gi.table_select[2] = 0;
        for w in 0..3 {
            gi.subblock_gain[w] = br.bits(3) as i32;
        }
        gi.region0_count = 7;
        gi.region1_count = 36;
    } else {
        gi.block_type = 0;
        gi.mixed = false;
        for r in 0..3 {
            gi.table_select[r] = br.bits(5) as usize;
        }
        gi.region0_count = br.bits(4) as usize;
        gi.region1_count = br.bits(3) as usize;
    }
    if version == 1 {
        gi.preflag = br.bits(1) == 1;
    }
    gi.scalefac_scale = br.bits(1) == 1;
    gi.count1_table = br.bits(1) as usize;
    gi
}

// ---------------------------------------------------------- scalefactors

fn lsf_slen(scalefac_compress: usize, intensity_right: bool) -> ([u8; 4], bool, usize) {
    if intensity_right {
        let c = scalefac_compress / 2;
        if c < 180 {
            ([(c / 36) as u8, ((c % 36) / 6) as u8, ((c % 36) % 6) as u8, 0], false, 3)
        } else if c < 244 {
            let d = c - 180;
            ([((d % 64) >> 4) as u8, ((d % 16) >> 2) as u8, (d % 4) as u8, 0], false, 4)
        } else {
            let d = c - 244;
            ([(d / 3) as u8, (d % 3) as u8, 0, 0], false, 5)
        }
    } else {
        let c = scalefac_compress;
        if c < 400 {
            (
                [((c >> 4) / 5) as u8, ((c >> 4) % 5) as u8, ((c % 16) >> 2) as u8, (c % 4) as u8],
                false,
                0,
            )
        } else if c < 500 {
            let d = c - 400;
            ([((d >> 2) / 5) as u8, ((d >> 2) % 5) as u8, (d % 4) as u8, 0], false, 1)
        } else {
            let d = c - 500;
            ([(d / 3) as u8, (d % 3) as u8, 0, 0], true, 2)
        }
    }
}

fn read_scalefactors(
    br: &mut BitReader,
    header: &Header,
    gi: &mut GranuleInfo,
    intensity_right: bool,
    prev: Option<&Scalefactors>,
    scfsi: &[bool; 4],
) -> Scalefactors {
    let mut sf = Scalefactors::zero();
    if header.version == 1 {
        let slen1 = SLEN1[gi.scalefac_compress];
        let slen2 = SLEN2[gi.scalefac_compress];
        if !gi.window_switching {
            let groups = [(0usize, 6usize), (6, 11), (11, 16), (16, 21)];
            for (g, &(a, b)) in groups.iter().enumerate() {
                for band in a..b {
                    let slen = if band < 11 { slen1 } else { slen2 };
                    sf.long_slen[band] = slen;
                    if scfsi[g] {
                        if let Some(p) = prev {
                            sf.long[band] = p.long[band];
                            continue;
                        }
                    }
                    sf.long[band] = br.bits(slen as usize) as u8;
                }
            }
            sf.long[21] = sf.long[20];
            sf.long_slen[21] = sf.long_slen[20];
        } else if gi.mixed {
            for band in 0..8 {
                sf.long_slen[band] = slen1;
                sf.long[band] = br.bits(slen1 as usize) as u8;
            }
            for band in 3..12 {
                let slen = if band < 6 { slen1 } else { slen2 };
                sf.short_slen[band] = slen;
                for w in 0..3 {
                    sf.short[band][w] = br.bits(slen as usize) as u8;
                }
            }
        } else {
            for band in 0..12 {
                let slen = if band < 6 { slen1 } else { slen2 };
                sf.short_slen[band] = slen;
                for w in 0..3 {
                    sf.short[band][w] = br.bits(slen as usize) as u8;
                }
            }
        }
    } else {
        let (slens, preflag, table) = lsf_slen(gi.scalefac_compress, intensity_right);
        gi.preflag = preflag;
        let kind = if !gi.window_switching {
            0
        } else if gi.block_type == 2 && !gi.mixed {
            1
        } else {
            2
        };
        let counts = LSF_PARTITIONS[table][kind];
        // Build the sequence of (is_long, band, window) in transmission order.
        let mut seq = [(true, 0usize, 0usize); 40];
        let mut seq_len = 0usize;
        if kind == 0 {
            for band in 0..21 {
                seq[seq_len] = (true, band, 0);
                seq_len += 1;
            }
        } else if kind == 1 {
            for band in 0..12 {
                for w in 0..3 {
                    seq[seq_len] = (false, band, w);
                    seq_len += 1;
                }
            }
        } else {
            for band in 0..6 {
                seq[seq_len] = (true, band, 0);
                seq_len += 1;
            }
            for band in 3..12 {
                for w in 0..3 {
                    seq[seq_len] = (false, band, w);
                    seq_len += 1;
                }
            }
        }
        let mut idx = 0usize;
        for (g, &count) in counts.iter().enumerate() {
            for _ in 0..count {
                if idx >= seq_len {
                    break;
                }
                let (is_long, band, w) = seq[idx];
                let slen = slens[g];
                let v = br.bits(slen as usize) as u8;
                if is_long {
                    sf.long[band] = v;
                    sf.long_slen[band] = slen;
                } else {
                    sf.short[band][w] = v;
                    sf.short_slen[band] = slen;
                }
                idx += 1;
            }
        }
        sf.long[21] = sf.long[20];
        sf.long_slen[21] = sf.long_slen[20];
    }
    sf
}

// -------------------------------------------------------------- Huffman

fn huff_decode_pair(br: &mut BitReader, tree: &[i16]) -> usize {
    let mut idx = 0usize;
    loop {
        if idx >= tree.len() {
            return 0;
        }
        let e = tree[idx];
        idx += 1;
        if e < 0 {
            if br.bit() == 1 {
                idx += (-e) as usize;
            }
        } else {
            return e as usize;
        }
    }
}

fn band_starts(widths: &[u16]) -> [usize; 23] {
    let mut starts = [0usize; 23];
    let mut acc = 0usize;
    for (i, &w) in widths.iter().enumerate() {
        starts[i] = acc;
        acc += w as usize;
    }
    starts[widths.len()] = acc;
    starts
}

fn decode_huffman(br: &mut BitReader, header: &Header, gi: &GranuleInfo, is_vals: &mut [i32; 576]) {
    for v in is_vals.iter_mut() {
        *v = 0;
    }
    let long_widths = &SFB_LONG_WIDTH[header.rate_index];
    let short_widths = &SFB_SHORT_WIDTH[header.rate_index];
    let long_starts = band_starts(long_widths);
    let big_end = (gi.big_values * 2).min(576);
    let (region1_start, region2_start) = if gi.window_switching {
        let r1 = if gi.block_type == 2 && !gi.mixed {
            3 * (short_widths[0] + short_widths[1] + short_widths[2]) as usize
        } else {
            long_starts[8]
        };
        (r1.min(big_end), big_end)
    } else {
        let r1 = long_starts[(gi.region0_count + 1).min(22)].min(big_end);
        let r2 = long_starts[(gi.region0_count + gi.region1_count + 2).min(22)].min(big_end);
        (r1, r2.max(r1))
    };
    let mut idx = 0usize;
    while idx < big_end {
        if br.pos >= br.limit {
            break;
        }
        let table = if idx < region1_start {
            gi.table_select[0]
        } else if idx < region2_start {
            gi.table_select[1]
        } else {
            gi.table_select[2]
        };
        if table == 0 {
            idx += 2;
            continue;
        }
        let tree = match huff_tree(table) {
            Some(t) => t,
            None => break, // unused tables 4/14: corrupt stream
        };
        let pair = huff_decode_pair(br, tree);
        let mut x = (pair / 16) as i32;
        let mut y = (pair % 16) as i32;
        let linbits = LINBITS[table] as usize;
        if x == 15 && linbits > 0 {
            x += br.bits(linbits) as i32;
        }
        if x != 0 && br.bit() == 1 {
            x = -x;
        }
        if y == 15 && linbits > 0 {
            y += br.bits(linbits) as i32;
        }
        if y != 0 && br.bit() == 1 {
            y = -y;
        }
        is_vals[idx] = x;
        if idx + 1 < 576 {
            is_vals[idx + 1] = y;
        }
        idx += 2;
    }
    // count1 region: quadruples of -1/0/+1
    while idx + 4 <= 576 && br.pos < br.limit {
        let pattern = if gi.count1_table == 0 {
            // table A: match variable-length codes
            let mut code = 0u32;
            let mut len = 0usize;
            let mut found = None;
            while len < 6 {
                code = (code << 1) | br.bit();
                len += 1;
                for (p, &(c, l)) in COUNT1_A.iter().enumerate() {
                    if l as usize == len && c as u32 == code {
                        found = Some(p);
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            match found {
                Some(p) => p,
                None => break,
            }
        } else {
            // table B: 4 bits, value is bitwise inverse
            (15 - br.bits(4)) as usize
        };
        for i in 0..4 {
            let bit = (pattern >> (3 - i)) & 1;
            if bit == 1 {
                is_vals[idx + i] = if br.bit() == 1 { -1 } else { 1 };
            }
        }
        idx += 4;
    }
}

// --------------------------------------------------------- requantisation

fn requantize(
    dec: &Mp3Decoder,
    header: &Header,
    gi: &GranuleInfo,
    sf: &Scalefactors,
    is_vals: &[i32; 576],
    xr: &mut [f32; 576],
) {
    for v in xr.iter_mut() {
        *v = 0.0;
    }
    let long_widths = &SFB_LONG_WIDTH[header.rate_index];
    let short_widths = &SFB_SHORT_WIDTH[header.rate_index];
    let long_starts = band_starts(long_widths);
    let short_starts = band_starts(short_widths);
    let sf_mult_q = if gi.scalefac_scale { 4 } else { 2 }; // in quarter-exponents
    let gain_q = gi.global_gain - 210;
    let mut apply = |dec: &Mp3Decoder, idx: usize, sf_val: u8, pre: i32, sub_gain: i32| {
        let is = is_vals[idx];
        if is == 0 {
            return;
        }
        let e = gain_q - 8 * sub_gain - sf_mult_q * (sf_val as i32 + pre);
        let mag = dec.pow43[(is.unsigned_abs() as usize).min(8206)]
            * dec.pow2q[(e + 512).clamp(0, 1023) as usize];
        xr[idx] = if is < 0 { -mag } else { mag };
    };
    if !gi.window_switching {
        for band in 0..22 {
            let pre = if gi.preflag { PRETAB[band] } else { 0 };
            for i in long_starts[band]..long_starts[band + 1] {
                apply(dec, i, sf.long[band.min(20)], pre, 0);
            }
        }
    } else if gi.mixed {
        let long_bands = if header.version == 1 { 8 } else { 6 };
        for band in 0..long_bands {
            let pre = if gi.preflag { PRETAB[band] } else { 0 };
            for i in long_starts[band]..long_starts[band + 1] {
                apply(dec, i, sf.long[band], pre, 0);
            }
        }
        let base = long_starts[long_bands];
        for band in 3..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                let start = base + 3 * (short_starts[band] - short_starts[3]) + w * width;
                for i in 0..width {
                    apply(dec, start + i, sf.short[band.min(11)][w], 0, gi.subblock_gain[w]);
                }
            }
        }
    } else {
        for band in 0..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                let start = 3 * short_starts[band] + w * width;
                for i in 0..width {
                    apply(dec, start + i, sf.short[band.min(11)][w], 0, gi.subblock_gain[w]);
                }
            }
        }
    }
}

// ------------------------------------------------------------- stereo

struct Segment {
    start: usize,
    len: usize,
    position: u8,
    illegal: u8,
}

fn build_segments(header: &Header, gi: &GranuleInfo, sf: &Scalefactors) -> ([Segment; 40], usize) {
    let mut segs: [Segment; 40] = core::array::from_fn(|_| Segment { start: 0, len: 0, position: 0, illegal: 0 });
    let mut n = 0usize;
    let long_widths = &SFB_LONG_WIDTH[header.rate_index];
    let short_widths = &SFB_SHORT_WIDTH[header.rate_index];
    let long_starts = band_starts(long_widths);
    let short_starts = band_starts(short_widths);
    if !gi.window_switching {
        for band in 0..22 {
            segs[n] = Segment {
                start: long_starts[band],
                len: long_widths[band] as usize,
                position: sf.long[band],
                illegal: if sf.long_slen[band] == 0 { 0 } else { (1u16 << sf.long_slen[band]) as u8 - 1 },
            };
            n += 1;
        }
    } else if gi.mixed {
        let long_bands = if header.version == 1 { 8 } else { 6 };
        for band in 0..long_bands {
            segs[n] = Segment {
                start: long_starts[band],
                len: long_widths[band] as usize,
                position: sf.long[band],
                illegal: if sf.long_slen[band] == 0 { 0 } else { (1u16 << sf.long_slen[band]) as u8 - 1 },
            };
            n += 1;
        }
        let base = long_starts[long_bands];
        for band in 3..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                segs[n] = Segment {
                    start: base + 3 * (short_starts[band] - short_starts[3]) + w * width,
                    len: width,
                    position: sf.short[band][w],
                    illegal: if sf.short_slen[band] == 0 { 0 } else { (1u16 << sf.short_slen[band]) as u8 - 1 },
                };
                n += 1;
            }
        }
    } else {
        for band in 0..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                segs[n] = Segment {
                    start: 3 * short_starts[band] + w * width,
                    len: width,
                    position: sf.short[band][w],
                    illegal: if sf.short_slen[band] == 0 { 0 } else { (1u16 << sf.short_slen[band]) as u8 - 1 },
                };
                n += 1;
            }
        }
    }
    // sort segments by start (short segments interleave windows)
    for i in 1..n {
        let mut j = i;
        while j > 0 && segs[j - 1].start > segs[j].start {
            segs.swap(j - 1, j);
            j -= 1;
        }
    }
    (segs, n)
}

fn stereo_process(
    header: &Header,
    granules: &[GranuleInfo; 2],
    sfs: &[Scalefactors; 2],
    is_vals: &[[i32; 576]; 2],
    xr: &mut [[f32; 576]; 2],
) {
    const INV_SQRT2: f32 = 0.7071067811865476;
    let ms = |xr: &mut [[f32; 576]; 2], start: usize, len: usize| {
        for i in start..(start + len).min(576) {
            let m = xr[0][i];
            let s = xr[1][i];
            xr[0][i] = (m + s) * INV_SQRT2;
            xr[1][i] = (m - s) * INV_SQRT2;
        }
    };
    if !header.intensity_stereo {
        if header.ms_stereo {
            ms(xr, 0, 576);
        }
        return;
    }
    // intensity region: segments above the highest right-nonzero segment
    let (segs, n) = build_segments(header, &granules[1], &sfs[1]);
    let mut boundary = 0usize; // first intensity segment index
    for i in 0..n {
        let seg = &segs[i];
        let nonzero = is_vals[1][seg.start..(seg.start + seg.len).min(576)]
            .iter()
            .any(|&v| v != 0);
        if nonzero {
            boundary = i + 1;
        }
    }
    // MPEG-1 intensity ratios tan(pos*pi/12)
    const TAN_RATIO: [f32; 7] = [0.0, 0.26794919, 0.57735027, 1.0, 1.7320508, 3.7320508, 1.0e9];
    let lsf_step = if granules[1].scalefac_compress & 1 == 0 {
        0.84089642 // 2^(-1/4)
    } else {
        0.70710678 // 2^(-1/2)
    };
    for i in 0..n {
        let seg = &segs[i];
        if i < boundary {
            if header.ms_stereo {
                ms(xr, seg.start, seg.len);
            }
            continue;
        }
        let pos = seg.position;
        if pos >= seg.illegal && seg.illegal > 0 {
            // illegal position: not intensity coded
            if header.ms_stereo {
                ms(xr, seg.start, seg.len);
            } else {
                for j in seg.start..(seg.start + seg.len).min(576) {
                    xr[1][j] = 0.0;
                }
            }
            continue;
        }
        for j in seg.start..(seg.start + seg.len).min(576) {
            let left = xr[0][j];
            if header.version == 1 {
                if pos >= 7 {
                    xr[1][j] = 0.0;
                    continue;
                }
                let ratio = TAN_RATIO[pos as usize];
                xr[0][j] = left * ratio / (1.0 + ratio);
                xr[1][j] = left / (1.0 + ratio);
            } else if pos == 0 {
                xr[0][j] = left;
                xr[1][j] = left;
            } else if pos % 2 == 1 {
                let mut scale = 1.0f32;
                for _ in 0..(pos as usize + 1) / 2 {
                    scale *= lsf_step;
                }
                xr[0][j] = left * scale;
                xr[1][j] = left;
            } else {
                let mut scale = 1.0f32;
                for _ in 0..pos as usize / 2 {
                    scale *= lsf_step;
                }
                xr[0][j] = left;
                xr[1][j] = left * scale;
            }
        }
    }
}

// --------------------------------------------------- reorder / alias

fn reorder(header: &Header, gi: &GranuleInfo, lines: &mut [f32; 576]) {
    if !gi.window_switching || gi.block_type != 2 {
        return;
    }
    let short_widths = &SFB_SHORT_WIDTH[header.rate_index];
    let short_starts = band_starts(short_widths);
    let long_widths = &SFB_LONG_WIDTH[header.rate_index];
    let long_starts = band_starts(long_widths);
    let input = *lines;
    if gi.mixed {
        let long_bands = if header.version == 1 { 8 } else { 6 };
        let base = long_starts[long_bands];
        for band in 3..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                for i in 0..width {
                    let in_pos = base + 3 * (short_starts[band] - short_starts[3]) + w * width + i;
                    let out_pos = 3 * (short_starts[band] + i) + w;
                    if in_pos < 576 && out_pos < 576 {
                        lines[out_pos] = input[in_pos];
                    }
                }
            }
        }
    } else {
        for band in 0..13 {
            let width = short_widths[band] as usize;
            for w in 0..3 {
                for i in 0..width {
                    let in_pos = 3 * short_starts[band] + w * width + i;
                    let out_pos = 3 * (short_starts[band] + i) + w;
                    if in_pos < 576 && out_pos < 576 {
                        lines[out_pos] = input[in_pos];
                    }
                }
            }
        }
    }
}

fn alias_reduction(gi: &GranuleInfo, lines: &mut [f32; 576], cs: &[f32; 8], ca: &[f32; 8]) {
    let boundaries: &[usize] = if !gi.window_switching {
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    } else if gi.mixed {
        &[1]
    } else {
        &[]
    };
    for &sb in boundaries {
        for i in 0..8 {
            let lo = sb * 18 - 1 - i;
            let hi = sb * 18 + i;
            let a = lines[lo];
            let b = lines[hi];
            lines[lo] = a * cs[i] - b * ca[i];
            lines[hi] = b * cs[i] + a * ca[i];
        }
    }
}

// ------------------------------------------------------------ text tags

fn latin1_trim(bytes: &[u8]) -> alloc_string::SmallString {
    let mut s = alloc_string::SmallString::new();
    for &b in bytes {
        if b == 0 {
            break;
        }
        s.push_char(b as char);
    }
    s.trimmed()
}

/// Tiny fixed string helper (no allocator in the kernel).
pub mod alloc_string {
    pub struct SmallString {
        buf: [u8; 128],
        len: usize,
    }
    impl SmallString {
        pub fn new() -> Self {
            Self { buf: [0; 128], len: 0 }
        }
        pub fn push_char(&mut self, c: char) {
            let mut tmp = [0u8; 4];
            let enc = c.encode_utf8(&mut tmp);
            if self.len + enc.len() <= self.buf.len() {
                self.buf[self.len..self.len + enc.len()].copy_from_slice(enc.as_bytes());
                self.len += enc.len();
            }
        }
        pub fn trimmed(&self) -> Self {
            let s = core::str::from_utf8(&self.buf[..self.len]).unwrap_or("");
            let t = s.trim_end_matches([' ', '\0']);
            let mut out = Self::new();
            out.buf[..t.len()].copy_from_slice(t.as_bytes());
            out.len = t.len();
            out
        }
    }
    impl core::ops::Deref for SmallString {
        type Target = str;
        fn deref(&self) -> &str {
            core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
        }
    }
}

/// Decode an ID3 text frame body (first byte = encoding) to UTF-8.
/// Returns bytes written. Handles Latin-1, UTF-16 (BOM/BE), UTF-8.
pub fn decode_id3_text(data: &[u8], out: &mut [u8]) -> usize {
    if data.is_empty() {
        return 0;
    }
    let enc = data[0];
    let body = &data[1..];
    let mut written = 0usize;
    let mut push = |written: &mut usize, c: char| {
        let mut tmp = [0u8; 4];
        let enc_bytes = c.encode_utf8(&mut tmp);
        if *written + enc_bytes.len() <= out.len() {
            out[*written..*written + enc_bytes.len()].copy_from_slice(enc_bytes.as_bytes());
            *written += enc_bytes.len();
        }
    };
    match enc {
        0 => {
            for &b in body {
                if b == 0 {
                    break;
                }
                push(&mut written, b as char);
            }
        }
        3 => {
            for &b in body {
                if b == 0 {
                    break;
                }
                if written < out.len() {
                    out[written] = b;
                    written += 1;
                }
            }
            while written > 0 && core::str::from_utf8(&out[..written]).is_err() {
                written -= 1;
            }
        }
        1 | 2 => {
            let mut i = 0usize;
            let mut little_endian = enc == 1;
            if enc == 1 && body.len() >= 2 {
                if body[0] == 0xff && body[1] == 0xfe {
                    little_endian = true;
                    i = 2;
                } else if body[0] == 0xfe && body[1] == 0xff {
                    little_endian = false;
                    i = 2;
                }
            }
            while i + 1 < body.len() {
                let unit = if little_endian {
                    u16::from_le_bytes([body[i], body[i + 1]])
                } else {
                    u16::from_be_bytes([body[i], body[i + 1]])
                };
                i += 2;
                if unit == 0 {
                    break;
                }
                if (0xd800..0xdc00).contains(&unit) && i + 1 < body.len() {
                    let lo = if little_endian {
                        u16::from_le_bytes([body[i], body[i + 1]])
                    } else {
                        u16::from_be_bytes([body[i], body[i + 1]])
                    };
                    if (0xdc00..0xe000).contains(&lo) {
                        i += 2;
                        let cp = 0x10000 + (((unit as u32 - 0xd800) << 10) | (lo as u32 - 0xdc00));
                        if let Some(c) = char::from_u32(cp) {
                            push(&mut written, c);
                        }
                        continue;
                    }
                }
                if let Some(c) = char::from_u32(unit as u32) {
                    push(&mut written, c);
                }
            }
        }
        _ => {}
    }
    written
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::source::SliceSource;
    use std::boxed::Box;
    use std::vec::Vec;

    fn decode_all(data: &[u8]) -> (Mp3Decoder, Vec<f32>) {
        let mut dec = Box::new(Mp3Decoder::new());
        let mut src = SliceSource::new(data);
        dec.open(&mut src).expect("open mp3");
        let mut out = Vec::new();
        let mut buf = [0f32; 4096];
        loop {
            let n = dec.decode(&mut src, &mut buf);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n * 2]);
        }
        (*dec, out)
    }

    fn rms(samples: &[f32], channel: usize) -> f32 {
        let mut acc = 0f64;
        let mut n = 0usize;
        let mut i = channel;
        while i < samples.len() {
            acc += (samples[i] as f64) * (samples[i] as f64);
            n += 1;
            i += 2;
        }
        if n == 0 { 0.0 } else { (acc / n as f64).sqrt() as f32 }
    }

    #[test]
    fn sine440_rms_frequency_duration() {
        let data = include_bytes!("../tests/fixtures/sine440.mp3");
        let (dec, out) = decode_all(data);
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.channels(), 2);
        let frames = out.len() / 2;
        // 2.0 s fixture; gapless delay/padding trimmed
        assert!((frames as i64 - 88200).abs() < 2304, "frames={frames}");
        assert!((dec.duration_seconds() - 2.0).abs() < 0.06, "dur={}", dec.duration_seconds());
        let r = rms(&out, 0);
        assert!(r > 0.05 && r < 0.13, "rms={r}");
        // zero crossings on left channel -> ~440 Hz
        let mut crossings = 0usize;
        let mut prev = 0f32;
        let mut i = 0;
        while i < out.len() {
            if (prev <= 0.0 && out[i] > 0.0) || (prev >= 0.0 && out[i] < 0.0) {
                crossings += 1;
            }
            prev = out[i];
            i += 2;
        }
        let freq = crossings as f32 / 2.0 / (frames as f32 / 44100.0);
        assert!((freq - 440.0).abs() < 25.0, "freq={freq}");
    }

    #[test]
    fn silence_is_silent() {
        let data = include_bytes!("../tests/fixtures/silence.mp3");
        let (_dec, out) = decode_all(data);
        assert!(rms(&out, 0) < 0.001);
        assert!(rms(&out, 1) < 0.001);
    }

    #[test]
    fn stereo_separation_and_rates() {
        let data = include_bytes!("../tests/fixtures/leftright.mp3");
        let (_dec, out) = decode_all(data);
        assert!(rms(&out, 0) > 0.03 && rms(&out, 1) > 0.03);
        let (dec25, _o) = decode_all(include_bytes!("../tests/fixtures/mpeg25.mp3"));
        assert_eq!(dec25.sample_rate(), 11025);
        let (dec2, _o) = decode_all(include_bytes!("../tests/fixtures/mpeg2.mp3"));
        assert_eq!(dec2.sample_rate(), 22050);
        let (dec48, _o) = decode_all(include_bytes!("../tests/fixtures/rate48.mp3"));
        assert_eq!(dec48.sample_rate(), 48000);
        let (decvbr, outvbr) = decode_all(include_bytes!("../tests/fixtures/vbr.mp3"));
        assert!(decvbr.vbr);
        assert!(rms(&outvbr, 0) > 0.1);
        let (decmono, outmono) = decode_all(include_bytes!("../tests/fixtures/mono.mp3"));
        assert_eq!(decmono.channels(), 1);
        assert!(rms(&outmono, 0) > 0.03);
        // mono duplicated to both channels
        assert!((rms(&outmono, 0) - rms(&outmono, 1)).abs() < 0.001);
    }
}
