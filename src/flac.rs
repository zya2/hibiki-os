//! From-scratch FLAC decoder (native FLAC, `fLaC` stream), written
//! directly from the FLAC format specification. No external crates,
//! no allocator: all state lives in fixed-size buffers inside
//! [`FlacDecoder`], and input is pulled incrementally through
//! [`ByteSource`], so arbitrarily long files stream.
//!
//! Supported:
//! - Metadata blocks: STREAMINFO, Vorbis comment (TITLE/ARTIST/ALBUM),
//!   PICTURE (byte range recorded, image itself not decoded), others
//!   skipped. An ID3v2 tag in front of the stream is skipped too.
//! - Frame headers: sync search/resync, fixed/variable blocking
//!   strategy, all block-size and sample-rate codes, channel
//!   assignments independent / left+side / right+side / mid+side,
//!   bits-per-sample codes, UTF-8 coded frame/sample number, CRC-8.
//! - Subframes: constant, verbatim, fixed predictors (order 0-4),
//!   LPC (order 1-32, precision, signed shift, coefficients),
//!   wasted-bits-per-sample.
//! - Residuals: Rice and Rice2 coding, partition orders, escape
//!   partitions with raw bits-per-sample.
//! - CRC-16 frame verification. A frame that fails CRC-16 (or whose
//!   subframes are corrupt) is output as silence of the correct
//!   length and decoding resynchronises on the next frame.
//! - 8/12/16/20/24-bit samples (any STREAMINFO bps in 4..=24),
//!   mono (duplicated to both channels), stereo, and multichannel
//!   (first two channels output, the rest decoded and discarded).
//! - Approximate seek by byte-position estimation plus frame sync
//!   search, refined to sample accuracy inside the landing frame.
//!
//! Limits (honest list):
//! - Block sizes above [`MAX_BLOCK`] samples (the FLAC subset limit
//!   for sample rates above 48 kHz) are not decoded; such a frame is
//!   output as silence and decoding resynchronises. Subset streams,
//!   which is what normal encoders produce, are unaffected.
//! - Bits per sample above 24 are rejected at open time.
//! - Ogg-encapsulated FLAC and chained streams are not supported.
//! - The struct is large (the decoded-frame buffer is
//!   `MAX_BLOCK * 2` f32, 128 KiB). Keep it in static/BSS storage,
//!   not on a small kernel stack.

use crate::source::{set_tag, ByteSource, Tags};

/// Maximum decoded block size, in samples per channel.
pub const MAX_BLOCK: usize = 16384;

const READ_BUF: usize = 4096;
/// Sanity cap on a Rice unary quotient. A valid encoder never emits
/// anything close to this (it would mean megabytes of unary zeros in
/// one frame); beyond it the frame is treated as corrupt.
const MAX_UNARY: u32 = 1 << 22;

// ---------------------------------------------------------------------
// CRCs (polynomials from the FLAC specification)
// ---------------------------------------------------------------------

/// CRC-8, polynomial x^8 + x^2 + x + 1 (0x07), initial value 0.
fn crc8_update(mut crc: u8, byte: u8) -> u8 {
    crc ^= byte;
    for _ in 0..8 {
        crc = if crc & 0x80 != 0 {
            (crc << 1) ^ 0x07
        } else {
            crc << 1
        };
    }
    crc
}

/// CRC-16, polynomial x^16 + x^15 + x^2 + 1 (0x8005), initial value 0.
fn crc16_update(mut crc: u16, byte: u8) -> u16 {
    crc ^= (byte as u16) << 8;
    for _ in 0..8 {
        crc = if crc & 0x8000 != 0 {
            (crc << 1) ^ 0x8005
        } else {
            crc << 1
        };
    }
    crc
}

// ---------------------------------------------------------------------
// Bit reader over a ByteSource
// ---------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DErr {
    Eof,
    Corrupt,
}

type DResult<T> = Result<T, DErr>;

/// Buffered byte/bit reader. Bytes are CRC-16'd at the moment they
/// are pulled out of the buffer (not when buffered), so read-ahead
/// into the next frame never pollutes the current frame's CRC.
struct Reader {
    buf: [u8; READ_BUF],
    start: usize,
    end: usize,
    /// Bit accumulator: the low `acc_bits` bits are valid, the next
    /// bit to consume is bit `acc_bits - 1`.
    acc: u64,
    acc_bits: u32,
    eof: bool,
    /// Absolute file position of `buf[start]` (next byte to pull).
    next_pos: u64,
    crc16: u16,
    crc_on: bool,
}

impl Reader {
    const fn new() -> Self {
        Self {
            buf: [0; READ_BUF],
            start: 0,
            end: 0,
            acc: 0,
            acc_bits: 0,
            eof: false,
            next_pos: 0,
            crc16: 0,
            crc_on: false,
        }
    }

    fn reset(&mut self, pos: u64) {
        self.start = 0;
        self.end = 0;
        self.acc = 0;
        self.acc_bits = 0;
        self.eof = false;
        self.next_pos = pos;
        self.crc16 = 0;
        self.crc_on = false;
    }

    /// Discard bits up to the next byte boundary.
    fn align(&mut self) {
        self.acc = 0;
        self.acc_bits = 0;
    }

    fn pull_byte(&mut self, src: &mut dyn ByteSource) -> Option<u8> {
        if self.start >= self.end {
            if self.eof {
                return None;
            }
            self.start = 0;
            self.end = src.read(&mut self.buf);
            if self.end == 0 {
                self.eof = true;
                return None;
            }
        }
        let b = self.buf[self.start];
        self.start += 1;
        self.next_pos += 1;
        if self.crc_on {
            self.crc16 = crc16_update(self.crc16, b);
        }
        Some(b)
    }

    fn bits(&mut self, src: &mut dyn ByteSource, n: u32) -> DResult<u32> {
        debug_assert!(n <= 32);
        while self.acc_bits < n {
            let b = self.pull_byte(src).ok_or(DErr::Eof)?;
            self.acc = (self.acc << 8) | b as u64;
            self.acc_bits += 8;
        }
        let shift = self.acc_bits - n;
        let mask: u64 = if n == 32 {
            0xFFFF_FFFF
        } else {
            (1u64 << n) - 1
        };
        let v = ((self.acc >> shift) & mask) as u32;
        self.acc_bits = shift;
        self.acc &= if shift == 0 { 0 } else { (1u64 << shift) - 1 };
        Ok(v)
    }

    fn bit(&mut self, src: &mut dyn ByteSource) -> DResult<u32> {
        self.bits(src, 1)
    }

    /// Signed value of `n` bits (two's complement).
    fn signed(&mut self, src: &mut dyn ByteSource, n: u32) -> DResult<i64> {
        if n == 0 {
            return Ok(0);
        }
        let u = self.bits(src, n)? as i64;
        if u >> (n - 1) & 1 != 0 {
            Ok(u - (1i64 << n))
        } else {
            Ok(u)
        }
    }

    /// Unary code: count of zero bits before the terminating one bit.
    fn unary(&mut self, src: &mut dyn ByteSource) -> DResult<u32> {
        let mut count: u32 = 0;
        loop {
            if self.acc_bits == 0 {
                let b = self.pull_byte(src).ok_or(DErr::Eof)?;
                self.acc = b as u64;
                self.acc_bits = 8;
            }
            if self.acc == 0 {
                count += self.acc_bits;
                self.acc_bits = 0;
                if count > MAX_UNARY {
                    return Err(DErr::Corrupt);
                }
            } else {
                // Leading zeros within the valid field, then the one.
                let bitlen = 64 - self.acc.leading_zeros();
                let lz = self.acc_bits - bitlen;
                count += lz;
                if count > MAX_UNARY {
                    return Err(DErr::Corrupt);
                }
                let consume = lz + 1;
                self.acc_bits -= consume;
                self.acc &= if self.acc_bits == 0 {
                    0
                } else {
                    (1u64 << self.acc_bits) - 1
                };
                return Ok(count);
            }
        }
    }
}

/// Pull one frame-header byte, recording it for the CRC checks.
fn read_hdr_byte(
    reader: &mut Reader,
    src: &mut dyn ByteSource,
    hdr: &mut [u8; 16],
    hlen: &mut usize,
) -> Option<u8> {
    let b = reader.pull_byte(src)?;
    if *hlen < hdr.len() {
        hdr[*hlen] = b;
        *hlen += 1;
    }
    Some(b)
}

// ---------------------------------------------------------------------
// Frame header
// ---------------------------------------------------------------------

struct FrameHeader {
    blocksize: u32,
    sample_rate: u32,
    channels: u32,
    assignment: u8,
    bps: u32,
    /// Sample number of the first sample in this frame (exact for
    /// variable-blocking streams; frame_number * blocksize otherwise).
    frame_sample: u64,
    sync_pos: u64,
}

enum Body {
    /// Frame decoded into the output buffer.
    Frame,
    /// Output this many silent frames (corrupt / oversized frame).
    Silence(u64),
    Eof,
}

/// Where a decoded channel's samples go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dest {
    /// First channel: stash the raw integer (bit-cast) in the even
    /// slots of the output buffer until the second channel arrives.
    StoreRaw,
    /// Second channel: combine with the stashed first channel.
    Combine,
    /// Mono: write scaled value to both channels.
    Mono,
    /// Extra channels beyond the first two.
    Discard,
}

enum Predictor {
    Fixed(usize),
    Lpc {
        order: usize,
        coeffs: [i32; 32],
        shift: i32,
    },
}

impl Predictor {
    fn order(&self) -> usize {
        match self {
            Predictor::Fixed(o) => *o,
            Predictor::Lpc { order, .. } => *order,
        }
    }
}

// ---------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------

pub struct FlacDecoder {
    sample_rate: u32,
    channels: u32,
    bps: u32,
    total_samples: u64,
    tags: Tags,
    audio_start: u64,
    file_len: u64,
    /// STREAMINFO maximum block size, and the largest block size
    /// actually seen; used to turn a fixed-blocking frame number
    /// into a sample number (the last frame may be short).
    max_blocksize: u32,
    seen_blocksize: u32,
    reader: Reader,
    /// Decoded stereo frame, interleaved. During decoding of the
    /// first channel the even slots temporarily hold bit-cast i32s.
    out_buf: [f32; MAX_BLOCK * 2],
    buf_len: usize,
    buf_pos: usize,
    silence: u64,
    current_sample: u64,
    eof: bool,
}

impl FlacDecoder {
    /// Parse the metadata blocks. On success `src` is positioned at
    /// the first audio frame.
    pub fn open(src: &mut dyn ByteSource) -> Result<Self, &'static str> {
        // Start from the beginning when the source supports it.
        let _ = src.seek(0);
        let mut magic = [0u8; 4];
        if !src.read_exact(&mut magic) {
            return Err("flac: truncated file");
        }
        if &magic == b"ID3\x02" || &magic == b"ID3\x03" || &magic == b"ID3\x04" {
            // Skip an ID3v2 tag some taggers prepend to FLAC files.
            let mut rest = [0u8; 6];
            if !src.read_exact(&mut rest) {
                return Err("flac: truncated ID3 tag");
            }
            let size = ((rest[2] as u64 & 0x7F) << 21)
                | ((rest[3] as u64 & 0x7F) << 14)
                | ((rest[4] as u64 & 0x7F) << 7)
                | (rest[5] as u64 & 0x7F);
            let mut skip = size;
            if rest[1] & 0x10 != 0 {
                skip += 10; // ID3v2.4 footer
            }
            if !skip_bytes(src, skip) || !src.read_exact(&mut magic) {
                return Err("flac: truncated ID3 tag");
            }
        }
        if &magic != b"fLaC" {
            return Err("flac: missing fLaC marker");
        }

        let mut sample_rate = 0u32;
        let mut channels = 0u32;
        let mut bps = 0u32;
        let mut total_samples = 0u64;
        let mut max_blocksize = 0u32;
        let mut tags = Tags::empty();
        let mut seen_streaminfo = false;

        loop {
            let mut hdr = [0u8; 4];
            if !src.read_exact(&mut hdr) {
                return Err("flac: truncated metadata");
            }
            let last = hdr[0] & 0x80 != 0;
            let block_type = hdr[0] & 0x7F;
            let block_len = ((hdr[1] as u64) << 16) | ((hdr[2] as u64) << 8) | hdr[3] as u64;
            if block_type == 127 {
                return Err("flac: invalid metadata block type");
            }
            let block_end = src.pos() + block_len;
            match block_type {
                0 => {
                    if block_len != 34 {
                        return Err("flac: bad STREAMINFO length");
                    }
                    let mut si = [0u8; 34];
                    if !src.read_exact(&mut si) {
                        return Err("flac: truncated STREAMINFO");
                    }
                    // Bytes 10..18: 20 bits sample rate, 3 bits
                    // channels-1, 5 bits bps-1, 36 bits total samples.
                    let mut v: u64 = 0;
                    for &b in &si[10..18] {
                        v = (v << 8) | b as u64;
                    }
                    max_blocksize = ((si[2] as u32) << 8) | si[3] as u32;
                    sample_rate = (v >> 44) as u32;
                    channels = ((v >> 41) & 0x7) as u32 + 1;
                    bps = ((v >> 36) & 0x1F) as u32 + 1;
                    total_samples = v & ((1u64 << 36) - 1);
                    seen_streaminfo = true;
                }
                4 => parse_vorbis_comment(src, block_end, &mut tags)?,
                6 => parse_picture(src, block_end, &mut tags)?,
                _ => {}
            }
            // Skip whatever part of the block we did not consume.
            let pos = src.pos();
            if pos > block_end {
                return Err("flac: metadata block overrun");
            }
            if pos < block_end && !skip_bytes(src, block_end - pos) {
                return Err("flac: truncated metadata block");
            }
            if last {
                break;
            }
        }

        if !seen_streaminfo {
            return Err("flac: missing STREAMINFO");
        }
        if sample_rate == 0 {
            return Err("flac: invalid sample rate");
        }
        if !(1..=8).contains(&channels) {
            return Err("flac: invalid channel count");
        }
        if !(4..=24).contains(&bps) {
            return Err("flac: unsupported bits per sample");
        }

        let audio_start = src.pos();
        let file_len = src.len();
        // Leave the source exactly at the first audio frame.
        let _ = src.seek(audio_start);
        let mut reader = Reader::new();
        reader.reset(audio_start);
        Ok(Self {
            sample_rate,
            channels,
            bps,
            total_samples,
            tags,
            audio_start,
            file_len,
            max_blocksize,
            seen_blocksize: 0,
            reader,
            out_buf: [0.0; MAX_BLOCK * 2],
            buf_len: 0,
            buf_pos: 0,
            silence: 0,
            current_sample: 0,
            eof: false,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    pub fn bits_per_sample(&self) -> u32 {
        self.bps
    }

    /// Total samples per channel from STREAMINFO; 0 means unknown.
    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    pub fn tags(&self) -> &Tags {
        &self.tags
    }

    /// Decode into `out` as stereo interleaved f32 in -1..1.
    /// Returns the number of frames written; 0 means end of stream.
    /// Mono is duplicated to both channels. A partially consumed
    /// frame is retained internally, so `out` may be any size.
    pub fn decode(&mut self, src: &mut dyn ByteSource, out: &mut [f32]) -> usize {
        let want = out.len() / 2;
        let mut written = 0usize;
        while written < want {
            if self.buf_pos < self.buf_len {
                let n = (self.buf_len - self.buf_pos).min(want - written);
                out[written * 2..(written + n) * 2]
                    .copy_from_slice(&self.out_buf[self.buf_pos * 2..(self.buf_pos + n) * 2]);
                self.buf_pos += n;
                written += n;
            } else if self.silence > 0 {
                let n = (self.silence.min((want - written) as u64)) as usize;
                for s in &mut out[written * 2..(written + n) * 2] {
                    *s = 0.0;
                }
                self.silence -= n as u64;
                written += n;
            } else if !self.decode_next_frame(src) {
                break;
            }
        }
        written
    }

    /// Approximate seek to a sample position: estimate the byte
    /// offset, search for a frame sync, then decode forward (or step
    /// back) to the frame containing the target and start mid-frame,
    /// so the landing point is sample-accurate when the frame's
    /// coded number is. Returns false if the target is beyond the
    /// end of the stream or no frame could be found; on a
    /// beyond-the-end target the decoder state is left unchanged.
    pub fn seek_to_sample(&mut self, src: &mut dyn ByteSource, sample: u64) -> bool {
        if self.total_samples > 0 && sample >= self.total_samples {
            return false;
        }
        if sample == 0 {
            if !src.seek(self.audio_start) {
                return false;
            }
            self.reader.reset(self.audio_start);
            self.buf_len = 0;
            self.buf_pos = 0;
            self.silence = 0;
            self.current_sample = 0;
            self.eof = false;
            return true;
        }

        let audio_bytes = self.file_len.saturating_sub(self.audio_start);
        let mut pos = if self.total_samples > 0 && audio_bytes > 0 {
            self.audio_start
                + ((audio_bytes as u128 * sample as u128) / self.total_samples as u128) as u64
        } else {
            // Unknown length: guess ~60% of raw PCM size.
            let raw = sample
                .saturating_mul(self.channels as u64)
                .saturating_mul((self.bps / 8).max(1) as u64);
            self.audio_start + raw * 3 / 5
        };
        if self.file_len > self.audio_start && pos >= self.file_len {
            pos = self.file_len - 1;
        }

        for _ in 0..64 {
            if !src.seek(pos) {
                return false;
            }
            self.reader.reset(pos);
            self.buf_len = 0;
            self.buf_pos = 0;
            self.silence = 0;
            self.eof = false;
            let hdr = match self.next_header(src) {
                Some(h) => h,
                None => {
                    // Estimated past the last frame: back off.
                    if pos <= self.audio_start {
                        return false;
                    }
                    pos = self.audio_start + (pos - self.audio_start) / 2;
                    continue;
                }
            };
            if hdr.frame_sample > sample && hdr.sync_pos > self.audio_start {
                // Landed too far ahead: step back by the estimated
                // byte distance plus a margin, then search again.
                let diff = hdr.frame_sample - sample;
                let back = if self.total_samples > 0 && audio_bytes > 0 {
                    ((diff as u128 * audio_bytes as u128) / self.total_samples as u128) as u64
                } else if hdr.frame_sample > 0 {
                    ((diff as u128 * (hdr.sync_pos - self.audio_start) as u128)
                        / hdr.frame_sample as u128) as u64
                } else {
                    8192
                } + 8192;
                let new_pos = hdr.sync_pos.saturating_sub(back).max(self.audio_start);
                if new_pos == pos {
                    return false;
                }
                pos = new_pos;
                continue;
            }
            // At or before the target: decode forward to it.
            let mut hdr = hdr;
            for _ in 0..200_000 {
                let frame_start = hdr.frame_sample;
                let blocksize = hdr.blocksize as u64;
                match self.decode_body(src, &hdr) {
                    Body::Frame => {
                        if sample < frame_start + blocksize {
                            self.buf_pos = (sample - frame_start) as usize;
                            if self.buf_pos > self.buf_len {
                                self.buf_pos = self.buf_len;
                            }
                            self.current_sample = sample;
                            return true;
                        }
                        self.buf_pos = self.buf_len;
                    }
                    Body::Silence(n) => {
                        if sample < frame_start + n {
                            self.silence = frame_start + n - sample;
                            self.current_sample = sample;
                            return true;
                        }
                        self.silence = 0;
                    }
                    Body::Eof => return false,
                }
                match self.next_header(src) {
                    Some(h) => hdr = h,
                    None => return false,
                }
            }
            return false;
        }
        false
    }

    // -----------------------------------------------------------------
    // Frame decoding
    // -----------------------------------------------------------------

    /// Decode one frame into the internal buffer (or queue silence).
    /// Returns false at end of stream.
    fn decode_next_frame(&mut self, src: &mut dyn ByteSource) -> bool {
        if self.eof {
            return false;
        }
        let hdr = match self.next_header(src) {
            Some(h) => h,
            None => {
                self.eof = true;
                return false;
            }
        };
        match self.decode_body(src, &hdr) {
            Body::Frame => true,
            Body::Silence(n) => {
                self.silence = n;
                true
            }
            Body::Eof => {
                self.eof = true;
                false
            }
        }
    }

    /// Search for the next valid frame header, resynchronising past
    /// garbage and false syncs (rejected by field checks / CRC-8).
    fn next_header(&mut self, src: &mut dyn ByteSource) -> Option<FrameHeader> {
        self.reader.align();
        self.reader.crc_on = false;
        let mut attempts = 0u32;
        'search: loop {
            attempts += 1;
            if attempts > 10_000 {
                return None;
            }
            // Sync search: 0xFF followed by 0xF8 (fixed blocking) or
            // 0xF9 (variable blocking). Handle overlapping 0xFFs.
            let (sync_pos, blocking) = {
                let mut pending_ff: Option<u64> = None;
                loop {
                    let (b, bpos) = match pending_ff.take() {
                        Some(p) => (0xFF, p),
                        None => {
                            let b = self.reader.pull_byte(src)?;
                            (b, self.reader.next_pos - 1)
                        }
                    };
                    if b != 0xFF {
                        continue;
                    }
                    let b2 = self.reader.pull_byte(src)?;
                    if b2 == 0xF8 || b2 == 0xF9 {
                        break (bpos, b2 & 1 != 0);
                    }
                    if b2 == 0xFF {
                        pending_ff = Some(self.reader.next_pos - 1);
                    }
                }
            };

            // Collect the whole header for CRC-8 / CRC-16 seeding.
            let mut hdr = [0u8; 16];
            let mut hlen = 0usize;
            hdr[hlen] = 0xFF;
            hlen += 1;
            hdr[hlen] = if blocking { 0xF9 } else { 0xF8 };
            hlen += 1;

            let parsed = (|| -> Option<FrameHeader> {
                let b2 = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)?;
                let b3 = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)?;
                let blocksize_code = b2 >> 4;
                let sample_rate_code = b2 & 0x0F;
                let assignment = b3 >> 4;
                let bps_code = (b3 >> 1) & 0x07;
                if b3 & 1 != 0 || assignment > 10 || sample_rate_code == 15 {
                    return None;
                }
                if blocksize_code == 0 {
                    return None; // reserved
                }
                let bps = match bps_code {
                    0 => self.bps,
                    1 => 8,
                    2 => 12,
                    4 => 16,
                    5 => 20,
                    6 => 24,
                    _ => return None,
                };

                // UTF-8 coded frame/sample number.
                let first = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)?;
                let (extra, mut coded): (usize, u64) = match first {
                    0x00..=0x7F => (0, first as u64),
                    0xC0..=0xDF => (1, (first & 0x1F) as u64),
                    0xE0..=0xEF => (2, (first & 0x0F) as u64),
                    0xF0..=0xF7 => (3, (first & 0x07) as u64),
                    0xF8..=0xFB => (4, (first & 0x03) as u64),
                    0xFC..=0xFD => (5, (first & 0x01) as u64),
                    0xFE => (6, 0),
                    _ => return None,
                };
                for _ in 0..extra {
                    let b = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)?;
                    if b & 0xC0 != 0x80 {
                        return None;
                    }
                    coded = (coded << 6) | (b & 0x3F) as u64;
                }

                let blocksize: u32 = match blocksize_code {
                    1 => 192,
                    2..=5 => 576 << (blocksize_code - 2),
                    6 => read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32 + 1,
                    7 => {
                        let hi = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        let lo = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        ((hi << 8) | lo) + 1
                    }
                    _ => 256 << (blocksize_code - 8),
                };
                let sample_rate: u32 = match sample_rate_code {
                    0 => self.sample_rate,
                    1 => 88200,
                    2 => 176400,
                    3 => 192000,
                    4 => 8000,
                    5 => 16000,
                    6 => 22050,
                    7 => 24000,
                    8 => 32000,
                    9 => 44100,
                    10 => 48000,
                    11 => 96000,
                    12 => read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32 * 1000,
                    13 => {
                        let hi = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        let lo = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        (hi << 8) | lo
                    }
                    _ => {
                        let hi = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        let lo = read_hdr_byte(&mut self.reader, src, &mut hdr, &mut hlen)? as u32;
                        ((hi << 8) | lo) * 10
                    }
                };
                if sample_rate == 0 {
                    return None;
                }

                // CRC-8 over all header bytes before it.
                let crc_byte = self.reader.pull_byte(src)?;
                let mut crc = 0u8;
                for &b in &hdr[..hlen] {
                    crc = crc8_update(crc, b);
                }
                if crc != crc_byte {
                    return None;
                }
                // Seed the frame CRC-16 with header + CRC-8 byte;
                // the reader CRCs every following byte as pulled.
                let mut crc16 = 0u16;
                for &b in &hdr[..hlen] {
                    crc16 = crc16_update(crc16, b);
                }
                crc16 = crc16_update(crc16, crc_byte);
                self.reader.crc16 = crc16;
                self.reader.crc_on = true;

                let channels = if assignment <= 7 {
                    assignment as u32 + 1
                } else {
                    2
                };
                let frame_sample = if blocking {
                    coded
                } else {
                    // Fixed blocking: every frame but the last has
                    // the same block size, so scale by the typical
                    // (largest seen / STREAMINFO maximum) size, not
                    // this frame's possibly-short final block.
                    let typical = if self.seen_blocksize > 0 {
                        self.seen_blocksize
                    } else if self.max_blocksize > 0 {
                        self.max_blocksize
                    } else {
                        blocksize
                    };
                    coded.saturating_mul(typical as u64)
                };
                Some(FrameHeader {
                    blocksize,
                    sample_rate,
                    channels,
                    assignment,
                    bps,
                    frame_sample,
                    sync_pos,
                })
            })();

            match parsed {
                Some(h) => return Some(h),
                None => {
                    // False sync or corrupt header: restart the
                    // search one byte past this candidate. If the
                    // source cannot seek, keep scanning from here.
                    self.reader.crc_on = false;
                    self.reader.align();
                    if self.reader.eof {
                        return None;
                    }
                    if src.seek(sync_pos + 1) {
                        self.reader.reset(sync_pos + 1);
                    }
                    continue 'search;
                }
            }
        }
    }

    /// Decode the subframes of a frame whose header was just parsed.
    fn decode_body(&mut self, src: &mut dyn ByteSource, hdr: &FrameHeader) -> Body {
        let blocksize = hdr.blocksize as usize;
        if hdr.blocksize > self.seen_blocksize {
            self.seen_blocksize = hdr.blocksize;
        }
        self.current_sample = hdr.frame_sample + hdr.blocksize as u64;
        if blocksize > MAX_BLOCK {
            // Non-subset block size: silence it and resynchronise.
            self.reader.align();
            self.reader.crc_on = false;
            return Body::Silence(hdr.blocksize as u64);
        }
        let scale = 1.0f32 / (1u32 << (hdr.bps - 1)) as f32;
        for ch in 0..hdr.channels {
            let dest = if hdr.channels == 1 {
                Dest::Mono
            } else if ch == 0 {
                Dest::StoreRaw
            } else if ch == 1 {
                Dest::Combine
            } else {
                Dest::Discard
            };
            match self.decode_subframe(src, hdr, ch, dest, scale) {
                Ok(()) => {}
                Err(DErr::Eof) => {
                    self.reader.crc_on = false;
                    return Body::Eof;
                }
                Err(DErr::Corrupt) => {
                    self.reader.align();
                    self.reader.crc_on = false;
                    return Body::Silence(hdr.blocksize as u64);
                }
            }
        }
        // Pad to byte alignment, then the CRC-16 footer. The padding
        // byte was already CRC'd when pulled into the accumulator.
        self.reader.align();
        self.reader.crc_on = false;
        let hi = match self.reader.pull_byte(src) {
            Some(b) => b,
            None => return Body::Eof,
        };
        let lo = match self.reader.pull_byte(src) {
            Some(b) => b,
            None => return Body::Eof,
        };
        let stored_crc = ((hi as u16) << 8) | lo as u16;
        if stored_crc != self.reader.crc16 {
            for s in &mut self.out_buf[..blocksize * 2] {
                *s = 0.0;
            }
        }
        self.buf_len = blocksize;
        self.buf_pos = 0;
        self.sample_rate = hdr.sample_rate;
        Body::Frame
    }

    /// Write one decoded sample (already wasted-bit shifted) to its
    /// destination slot.
    fn emit(&mut self, dest: Dest, assignment: u8, scale: f32, i: usize, value: i32) {
        match dest {
            Dest::StoreRaw => {
                self.out_buf[i * 2] = f32::from_bits(value as u32);
            }
            Dest::Mono => {
                let s = value as f32 * scale;
                self.out_buf[i * 2] = s;
                self.out_buf[i * 2 + 1] = s;
            }
            Dest::Combine => {
                let first = self.out_buf[i * 2].to_bits() as i32 as i64;
                let second = value as i64;
                let (left, right) = match assignment {
                    8 => (first, first - second),  // left / side
                    9 => (first + second, second), // side / right
                    10 => {
                        // mid / side
                        let m = (first << 1) | (second & 1);
                        ((m + second) / 2, (m - second) / 2)
                    }
                    _ => (first, second), // independent
                };
                self.out_buf[i * 2] = left as f32 * scale;
                self.out_buf[i * 2 + 1] = right as f32 * scale;
            }
            Dest::Discard => {}
        }
    }

    fn decode_subframe(
        &mut self,
        src: &mut dyn ByteSource,
        hdr: &FrameHeader,
        ch: u32,
        dest: Dest,
        scale: f32,
    ) -> DResult<()> {
        let blocksize = hdr.blocksize as usize;
        if self.reader.bit(src)? != 0 {
            return Err(DErr::Corrupt); // padding bit must be zero
        }
        let sub_type = self.reader.bits(src, 6)?;
        let wasted_flag = self.reader.bit(src)?;
        let mut wasted: u32 = 0;
        if wasted_flag != 0 {
            wasted = 1;
            while self.reader.bit(src)? == 0 {
                wasted += 1;
                if wasted > 32 {
                    return Err(DErr::Corrupt);
                }
            }
        }
        // The side channel carries one extra bit.
        let side = match hdr.assignment {
            8 | 10 => ch == 1,
            9 => ch == 0,
            _ => false,
        };
        let eff_bps = hdr.bps as i32 + side as i32 - wasted as i32;
        if !(1..=25).contains(&eff_bps) {
            return Err(DErr::Corrupt);
        }
        let eff_bps = eff_bps as u32;
        let shift = |v: i64| -> i32 {
            let s = v << wasted;
            s.clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };

        match sub_type {
            0 => {
                // Constant.
                let v = shift(self.reader.signed(src, eff_bps)?);
                for i in 0..blocksize {
                    self.emit(dest, hdr.assignment, scale, i, v);
                }
                Ok(())
            }
            1 => {
                // Verbatim.
                for i in 0..blocksize {
                    let v = shift(self.reader.signed(src, eff_bps)?);
                    self.emit(dest, hdr.assignment, scale, i, v);
                }
                Ok(())
            }
            8..=12 => {
                let order = (sub_type - 8) as usize;
                self.decode_predicted(
                    src,
                    hdr,
                    dest,
                    scale,
                    eff_bps,
                    wasted,
                    Predictor::Fixed(order),
                )
            }
            32..=63 => {
                let order = (sub_type - 31) as usize;
                // Warm-up samples come before the LPC parameters.
                let mut hist = [0i32; 32];
                let mut hist_idx = 0usize;
                for i in 0..order {
                    let v = self.reader.signed(src, eff_bps)?;
                    hist[hist_idx] = v as i32;
                    hist_idx = (hist_idx + 1) & 31;
                    self.emit(dest, hdr.assignment, scale, i, shift(v));
                }
                let precision = self.reader.bits(src, 4)?;
                if precision == 0x0F {
                    return Err(DErr::Corrupt);
                }
                let precision = precision + 1;
                let lpc_shift = self.reader.signed(src, 5)? as i32;
                let mut coeffs = [0i32; 32];
                for c in coeffs.iter_mut().take(order) {
                    *c = self.reader.signed(src, precision)? as i32;
                }
                self.decode_residual(
                    src,
                    hdr,
                    dest,
                    scale,
                    wasted,
                    Predictor::Lpc {
                        order,
                        coeffs,
                        shift: lpc_shift,
                    },
                    &mut hist,
                    &mut hist_idx,
                )
            }
            _ => Err(DErr::Corrupt),
        }
    }

    /// Fixed-predictor subframe: warm-up samples, then residual.
    #[allow(clippy::too_many_arguments)]
    fn decode_predicted(
        &mut self,
        src: &mut dyn ByteSource,
        hdr: &FrameHeader,
        dest: Dest,
        scale: f32,
        eff_bps: u32,
        wasted: u32,
        predictor: Predictor,
    ) -> DResult<()> {
        let order = predictor.order();
        let mut hist = [0i32; 32];
        let mut hist_idx = 0usize;
        for i in 0..order {
            let v = self.reader.signed(src, eff_bps)?;
            hist[hist_idx] = v as i32;
            hist_idx = (hist_idx + 1) & 31;
            let s = (v << wasted).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            self.emit(dest, hdr.assignment, scale, i, s);
        }
        self.decode_residual(
            src,
            hdr,
            dest,
            scale,
            wasted,
            predictor,
            &mut hist,
            &mut hist_idx,
        )
    }

    /// Residual coding + prediction loop, shared by fixed and LPC.
    #[allow(clippy::too_many_arguments)]
    fn decode_residual(
        &mut self,
        src: &mut dyn ByteSource,
        hdr: &FrameHeader,
        dest: Dest,
        scale: f32,
        wasted: u32,
        predictor: Predictor,
        hist: &mut [i32; 32],
        hist_idx: &mut usize,
    ) -> DResult<()> {
        let blocksize = hdr.blocksize as usize;
        let order = predictor.order();
        if order > blocksize {
            return Err(DErr::Corrupt);
        }
        let method = self.reader.bits(src, 2)?;
        let param_bits = match method {
            0 => 4, // Rice
            1 => 5, // Rice2
            _ => return Err(DErr::Corrupt),
        };
        let partition_order = self.reader.bits(src, 4)?;
        let partitions = 1usize << partition_order;
        if blocksize % partitions != 0 {
            return Err(DErr::Corrupt);
        }
        let base = blocksize / partitions;
        if base < order {
            return Err(DErr::Corrupt);
        }

        let mut index = order;
        for part in 0..partitions {
            let count = if part == 0 { base - order } else { base };
            let param = self.reader.bits(src, param_bits)?;
            if param == (1u32 << param_bits) - 1 {
                // Escape partition: raw signed residuals.
                let raw_bps = self.reader.bits(src, 5)?;
                for _ in 0..count {
                    let residual = if raw_bps == 0 {
                        0
                    } else {
                        self.reader.signed(src, raw_bps)?
                    };
                    self.produce(
                        dest,
                        hdr.assignment,
                        scale,
                        wasted,
                        &predictor,
                        hist,
                        hist_idx,
                        index,
                        residual,
                    );
                    index += 1;
                }
            } else {
                for _ in 0..count {
                    let q = self.reader.unary(src)? as u64;
                    let r = if param > 0 {
                        self.reader.bits(src, param)? as u64
                    } else {
                        0
                    };
                    let u = (q << param) | r;
                    // Zigzag: even -> u/2, odd -> -(u+1)/2.
                    let residual = if u & 1 == 0 {
                        (u / 2) as i64
                    } else {
                        -(((u + 1) / 2) as i64)
                    };
                    self.produce(
                        dest,
                        hdr.assignment,
                        scale,
                        wasted,
                        &predictor,
                        hist,
                        hist_idx,
                        index,
                        residual,
                    );
                    index += 1;
                }
            }
        }
        Ok(())
    }

    /// One predicted sample: prediction + residual, record history,
    /// emit with the wasted-bit shift applied.
    #[allow(clippy::too_many_arguments)]
    fn produce(
        &mut self,
        dest: Dest,
        assignment: u8,
        scale: f32,
        wasted: u32,
        predictor: &Predictor,
        hist: &mut [i32; 32],
        hist_idx: &mut usize,
        index: usize,
        residual: i64,
    ) {
        // x(k) = sample k+1 steps in the past.
        let x = |k: usize| -> i64 { hist[(*hist_idx + 32 - 1 - k) & 31] as i64 };
        let prediction: i64 = match predictor {
            Predictor::Fixed(order) => match order {
                0 => 0,
                1 => x(0),
                2 => 2 * x(0) - x(1),
                3 => 3 * x(0) - 3 * x(1) + x(2),
                _ => 4 * x(0) - 6 * x(1) + 4 * x(2) - x(3),
            },
            Predictor::Lpc {
                order,
                coeffs,
                shift,
            } => {
                let mut sum: i64 = 0;
                for k in 0..*order {
                    sum += coeffs[k] as i64 * x(k);
                }
                if *shift >= 0 {
                    sum >> shift
                } else {
                    sum << (-shift)
                }
            }
        };
        let sample = (prediction + residual).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        hist[*hist_idx] = sample;
        *hist_idx = (*hist_idx + 1) & 31;
        let shifted = ((sample as i64) << wasted).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        self.emit(dest, assignment, scale, index, shifted);
    }
}

// ---------------------------------------------------------------------
// Metadata helpers
// ---------------------------------------------------------------------

fn skip_bytes(src: &mut dyn ByteSource, mut n: u64) -> bool {
    if n == 0 {
        return true;
    }
    let target = src.pos() + n;
    if target <= src.len() && src.seek(target) && src.pos() == target {
        return true;
    }
    let mut buf = [0u8; 512];
    while n > 0 {
        let want = n.min(buf.len() as u64) as usize;
        let got = src.read(&mut buf[..want]);
        if got == 0 {
            return false;
        }
        n -= got as u64;
    }
    true
}

fn read_u32_le(src: &mut dyn ByteSource) -> Option<u32> {
    let mut b = [0u8; 4];
    if src.read_exact(&mut b) {
        Some(u32::from_le_bytes(b))
    } else {
        None
    }
}

fn read_u32_be(src: &mut dyn ByteSource) -> Option<u32> {
    let mut b = [0u8; 4];
    if src.read_exact(&mut b) {
        Some(u32::from_be_bytes(b))
    } else {
        None
    }
}

fn parse_vorbis_comment(
    src: &mut dyn ByteSource,
    block_end: u64,
    tags: &mut Tags,
) -> Result<(), &'static str> {
    let vendor_len = read_u32_le(src).ok_or("flac: truncated Vorbis comment")? as u64;
    if src.pos() + vendor_len > block_end || !skip_bytes(src, vendor_len) {
        return Err("flac: bad Vorbis comment");
    }
    let count = read_u32_le(src).ok_or("flac: truncated Vorbis comment")?;
    for _ in 0..count {
        if src.pos() + 4 > block_end {
            return Err("flac: bad Vorbis comment");
        }
        let entry_len = read_u32_le(src).ok_or("flac: truncated Vorbis comment")? as u64;
        if src.pos() + entry_len > block_end {
            return Err("flac: bad Vorbis comment");
        }
        // Capture the head of the entry (key + as much value as can
        // fit in a tag); skip the rest.
        let capture = entry_len.min(384) as usize;
        let mut buf = [0u8; 384];
        if !src.read_exact(&mut buf[..capture]) {
            return Err("flac: truncated Vorbis comment");
        }
        if entry_len > capture as u64 && !skip_bytes(src, entry_len - capture as u64) {
            return Err("flac: truncated Vorbis comment");
        }
        let entry = &buf[..capture];
        if let Some(eq) = entry.iter().position(|&b| b == b'=') {
            let key = &entry[..eq];
            let value_bytes = &entry[eq + 1..];
            let value = match core::str::from_utf8(value_bytes) {
                Ok(s) => s,
                Err(e) => core::str::from_utf8(&value_bytes[..e.valid_up_to()]).unwrap_or(""),
            };
            if key.eq_ignore_ascii_case(b"TITLE") {
                set_tag(&mut tags.title, &mut tags.title_len, value);
            } else if key.eq_ignore_ascii_case(b"ARTIST") {
                set_tag(&mut tags.artist, &mut tags.artist_len, value);
            } else if key.eq_ignore_ascii_case(b"ALBUM") {
                set_tag(&mut tags.album, &mut tags.album_len, value);
            }
        }
    }
    Ok(())
}

fn parse_picture(
    src: &mut dyn ByteSource,
    block_end: u64,
    tags: &mut Tags,
) -> Result<(), &'static str> {
    let pic_type = read_u32_be(src).ok_or("flac: truncated PICTURE")?;
    let mime_len = read_u32_be(src).ok_or("flac: truncated PICTURE")? as u64;
    if src.pos() + mime_len > block_end || !skip_bytes(src, mime_len) {
        return Err("flac: bad PICTURE block");
    }
    let desc_len = read_u32_be(src).ok_or("flac: truncated PICTURE")? as u64;
    if src.pos() + desc_len + 20 > block_end || !skip_bytes(src, desc_len + 16) {
        return Err("flac: bad PICTURE block");
    }
    let data_len = read_u32_be(src).ok_or("flac: truncated PICTURE")? as u64;
    if src.pos() + data_len > block_end {
        return Err("flac: bad PICTURE block");
    }
    // Prefer the front cover (type 3); otherwise keep the first.
    if tags.picture_len == 0 || pic_type == 3 {
        tags.picture_offset = src.pos();
        tags.picture_len = data_len;
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Tests. Fixtures in tests/fixtures/ were generated with ffmpeg from
// synthetic WAVs (see tests/fixtures/README-flac.md); the expected
// checksums are FNV-1a hashes of ffmpeg's own decode of each file,
// converted back to the native integer sample domain, so a match
// means bit-exact decoding.
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::source::SliceSource;
    use std::vec::Vec;

    const STEREO44: &[u8] = include_bytes!("../tests/fixtures/stereo44.flac");
    const STEREO44_L0: &[u8] = include_bytes!("../tests/fixtures/stereo44_l0.flac");
    const MONO: &[u8] = include_bytes!("../tests/fixtures/mono.flac");
    const STEREO24: &[u8] = include_bytes!("../tests/fixtures/stereo24.flac");
    const STEREO96: &[u8] = include_bytes!("../tests/fixtures/stereo96.flac");
    const WITHCOVER: &[u8] = include_bytes!("../tests/fixtures/withcover.flac");
    const SILENCE: &[u8] = include_bytes!("../tests/fixtures/silence.flac");
    const NOISE: &[u8] = include_bytes!("../tests/fixtures/noise.flac");
    const WASTED: &[u8] = include_bytes!("../tests/fixtures/wasted.flac");
    const CHIRP: &[u8] = include_bytes!("../tests/fixtures/chirp.flac");

    fn decode_all(data: &[u8]) -> (FlacDecoder, Vec<f32>) {
        let mut src = SliceSource::new(data);
        let mut dec = FlacDecoder::open(&mut src).expect("open");
        let mut out = Vec::new();
        let mut chunk = [0f32; 2048];
        loop {
            let n = dec.decode(&mut src, &mut chunk);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n * 2]);
        }
        (dec, out)
    }

    /// FNV-1a over samples converted back to native integers.
    fn checksum(samples: &[f32], bps: u32) -> u64 {
        let scale = (1u32 << (bps - 1)) as f32;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &s in samples {
            let v = (s * scale).round() as i32;
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h
    }

    fn rms(samples: &[f32], ch: usize) -> f64 {
        let mut sum = 0f64;
        let mut n = 0usize;
        let mut i = ch;
        while i < samples.len() {
            sum += (samples[i] as f64) * (samples[i] as f64);
            n += 1;
            i += 2;
        }
        (sum / n as f64).sqrt()
    }

    fn zero_crossing_freq(samples: &[f32], ch: usize, sample_rate: u32) -> f64 {
        let mut crossings = 0usize;
        let mut prev = samples[ch];
        let mut i = ch + 2;
        while i < samples.len() {
            let cur = samples[i];
            if (prev < 0.0 && cur >= 0.0) || (prev >= 0.0 && cur < 0.0) {
                crossings += 1;
            }
            prev = cur;
            i += 2;
        }
        let frames = samples.len() / 2;
        crossings as f64 * sample_rate as f64 / (2.0 * frames as f64)
    }

    fn correlation(samples: &[f32], ch: usize, freq: f64, sample_rate: u32) -> f64 {
        let frames = samples.len() / 2;
        let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
        for i in 0..frames {
            let x = samples[i * 2 + ch] as f64;
            let y = (2.0 * core::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin();
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        xy / (xx.sqrt() * yy.sqrt())
    }

    #[test]
    fn stereo44_tags_format_and_bitexact() {
        let (dec, out) = decode_all(STEREO44);
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.channels(), 2);
        assert_eq!(dec.bits_per_sample(), 16);
        assert_eq!(dec.total_samples(), 11025);
        assert_eq!(dec.tags().title_str(), "Test Title");
        assert_eq!(dec.tags().artist_str(), "Test Artist");
        assert_eq!(dec.tags().album_str(), "Test Album");
        assert_eq!(out.len(), 11025 * 2);
        // Bit-exact vs ffmpeg decode.
        assert_eq!(checksum(&out, 16), 0xfc95_5fd4_5df0_0d91);
        // Left 441 Hz amp 0.5, right 882 Hz amp 0.25.
        assert!(
            (rms(&out, 0) - 0.5 / 2f64.sqrt()).abs() < 0.002,
            "rms L {}",
            rms(&out, 0)
        );
        assert!(
            (rms(&out, 1) - 0.25 / 2f64.sqrt()).abs() < 0.002,
            "rms R {}",
            rms(&out, 1)
        );
        assert!((zero_crossing_freq(&out, 0, 44100) - 441.0).abs() < 3.0);
        assert!((zero_crossing_freq(&out, 1, 44100) - 882.0).abs() < 5.0);
        assert!(correlation(&out, 0, 441.0, 44100) > 0.999);
        assert!(correlation(&out, 1, 882.0, 44100) > 0.999);
        // Channel separation: left signal must not correlate with
        // the right channel's frequency and vice versa.
        assert!(correlation(&out, 0, 882.0, 44100).abs() < 0.05);
        assert!(correlation(&out, 1, 441.0, 44100).abs() < 0.05);
    }

    #[test]
    fn compression_level0_same_samples() {
        let (_dec, out) = decode_all(STEREO44_L0);
        assert_eq!(out.len(), 11025 * 2);
        assert_eq!(checksum(&out, 16), 0xfc95_5fd4_5df0_0d91);
    }

    #[test]
    fn mono_duplicated() {
        let (dec, out) = decode_all(MONO);
        assert_eq!(dec.channels(), 1);
        assert_eq!(dec.total_samples(), 11025);
        assert_eq!(out.len(), 11025 * 2);
        assert_eq!(checksum(&out, 16), 0x7035_c785_3f9d_bc89);
        for pair in out.chunks_exact(2) {
            assert_eq!(pair[0], pair[1]);
        }
        assert!((rms(&out, 0) - 0.6 / 2f64.sqrt()).abs() < 0.002);
        assert!((zero_crossing_freq(&out, 0, 44100) - 367.5).abs() < 3.0);
    }

    #[test]
    fn stereo_24bit_48k() {
        let (dec, out) = decode_all(STEREO24);
        assert_eq!(dec.sample_rate(), 48000);
        assert_eq!(dec.bits_per_sample(), 24);
        assert_eq!(dec.total_samples(), 6000);
        assert_eq!(out.len(), 6000 * 2);
        assert_eq!(checksum(&out, 24), 0x9f7e_fad9_379c_e6e5);
        assert!((rms(&out, 0) - 0.4 / 2f64.sqrt()).abs() < 0.002);
        assert!((rms(&out, 1) - 0.2 / 2f64.sqrt()).abs() < 0.002);
        assert!((zero_crossing_freq(&out, 0, 48000) - 480.0).abs() < 5.0);
        assert!((zero_crossing_freq(&out, 1, 48000) - 960.0).abs() < 9.0);
    }

    #[test]
    fn stereo_96k() {
        let (dec, out) = decode_all(STEREO96);
        assert_eq!(dec.sample_rate(), 96000);
        assert_eq!(dec.total_samples(), 12000);
        assert_eq!(out.len(), 12000 * 2);
        assert_eq!(checksum(&out, 16), 0x9f99_3598_0624_1095);
        assert!((zero_crossing_freq(&out, 0, 96000) - 960.0).abs() < 9.0);
        assert!((zero_crossing_freq(&out, 1, 96000) - 1920.0).abs() < 17.0);
    }

    #[test]
    fn picture_block_recorded() {
        let (dec, out) = decode_all(WITHCOVER);
        assert_eq!(dec.tags().title_str(), "Cover Song");
        let off = dec.tags().picture_offset as usize;
        let len = dec.tags().picture_len as usize;
        assert!(len > 0);
        assert_eq!(&WITHCOVER[off..off + 4], b"\x89PNG");
        assert_eq!(checksum(&out, 16), 0x6cb0_894f_442d_e649);
    }

    #[test]
    fn silence_noise_wasted_chirp_bitexact() {
        let (_d, out) = decode_all(SILENCE);
        assert_eq!(out.len(), 4410 * 2);
        assert!(out.iter().all(|&s| s == 0.0));
        assert_eq!(checksum(&out, 16), 0x55a0_fca3_f8fc_0765);

        let (_d, out) = decode_all(NOISE);
        assert_eq!(out.len(), 2205 * 2);
        assert_eq!(checksum(&out, 16), 0xba73_5998_6b1b_46ad);

        let (_d, out) = decode_all(WASTED);
        assert_eq!(out.len(), 11025 * 2);
        assert_eq!(checksum(&out, 16), 0x461e_9527_d219_03f9);

        let (_d, out) = decode_all(CHIRP);
        assert_eq!(out.len(), 4410 * 2);
        assert_eq!(checksum(&out, 16), 0xa39d_d15a_9d4c_e82f);
    }

    #[test]
    fn small_output_chunks_match() {
        let (_d, whole) = decode_all(STEREO44);
        let mut src = SliceSource::new(STEREO44);
        let mut dec = FlacDecoder::open(&mut src).unwrap();
        let mut out = Vec::new();
        let mut chunk = [0f32; 6]; // 3 frames at a time
        loop {
            let n = dec.decode(&mut src, &mut chunk);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n * 2]);
        }
        assert_eq!(out, whole);
        // Empty / sub-frame output buffers consume nothing.
        let mut src = SliceSource::new(STEREO44);
        let mut dec = FlacDecoder::open(&mut src).unwrap();
        assert_eq!(dec.decode(&mut src, &mut []), 0);
        assert_eq!(dec.decode(&mut src, &mut [0f32; 1]), 0);
        let mut one = [0f32; 2];
        assert_eq!(dec.decode(&mut src, &mut one), 1);
        assert_eq!(&one[..], &whole[..2]);
    }

    #[test]
    fn seek_lands_on_sample() {
        let (_d, whole) = decode_all(STEREO44);
        let mut src = SliceSource::new(STEREO44);
        let mut dec = FlacDecoder::open(&mut src).unwrap();
        assert!(dec.seek_to_sample(&mut src, 5000));
        let mut out = Vec::new();
        let mut chunk = [0f32; 1024];
        loop {
            let n = dec.decode(&mut src, &mut chunk);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n * 2]);
        }
        assert_eq!(out.len(), (11025 - 5000) * 2);
        assert_eq!(&out[..], &whole[5000 * 2..]);
        // Seek back to the start and near the end.
        assert!(dec.seek_to_sample(&mut src, 0));
        let mut first = [0f32; 8];
        assert_eq!(dec.decode(&mut src, &mut first), 4);
        assert_eq!(&first[..], &whole[..8]);
        assert!(dec.seek_to_sample(&mut src, 11000));
        let mut tail = Vec::new();
        loop {
            let n = dec.decode(&mut src, &mut chunk);
            if n == 0 {
                break;
            }
            tail.extend_from_slice(&chunk[..n * 2]);
        }
        assert_eq!(&tail[..], &whole[11000 * 2..]);
        // Beyond the end fails and leaves the state usable.
        assert!(!dec.seek_to_sample(&mut src, 11025));
        assert!(!dec.seek_to_sample(&mut src, 1_000_000));
    }

    #[test]
    fn invalid_and_truncated_inputs() {
        let mut src = SliceSource::new(b"NOPE not flac at all......");
        assert!(FlacDecoder::open(&mut src).is_err());
        let mut src = SliceSource::new(&STEREO44[..60]);
        assert!(FlacDecoder::open(&mut src).is_err());
        // Truncated mid-audio: decode terminates, does not hang.
        let cut = &STEREO44[..STEREO44.len() / 2];
        let (_d, out) = decode_all(cut);
        assert!(out.len() < 11025 * 2);
    }

    // -------------------------------------------------------------
    // Hand-built streams for paths ffmpeg may not emit: verbatim,
    // constant, Rice escape, Rice2 with partitions, CRC failure,
    // garbage before the first frame.
    // -------------------------------------------------------------

    struct BitWriter {
        bytes: Vec<u8>,
        acc: u32,
        nbits: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                acc: 0,
                nbits: 0,
            }
        }
        fn push(&mut self, value: u32, bits: u32) {
            for i in (0..bits).rev() {
                self.acc = (self.acc << 1) | ((value >> i) & 1);
                self.nbits += 1;
                if self.nbits == 8 {
                    self.bytes.push(self.acc as u8);
                    self.acc = 0;
                    self.nbits = 0;
                }
            }
        }
        fn push_signed(&mut self, value: i64, bits: u32) {
            let mask = if bits == 32 {
                0xFFFF_FFFF
            } else {
                (1u32 << bits) - 1
            };
            self.push((value as u32) & mask, bits);
        }
        fn align(&mut self) {
            if self.nbits > 0 {
                self.bytes.push((self.acc << (8 - self.nbits)) as u8);
                self.acc = 0;
                self.nbits = 0;
            }
        }
    }

    fn test_crc8(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &b in data {
            crc = crc8_update(crc, b);
        }
        crc
    }

    fn test_crc16(data: &[u8]) -> u16 {
        let mut crc = 0u16;
        for &b in data {
            crc = crc16_update(crc, b);
        }
        crc
    }

    /// One frame: blocksize via the 8-bit code, 44100 Hz, 16 bps,
    /// coded number 0, subframes supplied as a bit writer.
    fn make_frame(blocksize: u32, assignment: u8, subframes: BitWriter) -> Vec<u8> {
        let mut frame = std::vec![0xFF, 0xF8, 0x69, (assignment << 4) | (4 << 1), 0x00];
        frame.push((blocksize - 1) as u8);
        let crc = test_crc8(&frame);
        frame.push(crc);
        let mut sub = subframes;
        sub.align();
        frame.extend_from_slice(&sub.bytes);
        let crc16 = test_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        frame
    }

    fn make_stream(channels: u32, total: u64, frames: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"fLaC");
        out.push(0x80); // last block, STREAMINFO
        out.extend_from_slice(&[0, 0, 34]);
        let mut si = [0u8; 34];
        si[0..2].copy_from_slice(&16u16.to_be_bytes());
        si[2..4].copy_from_slice(&16u16.to_be_bytes());
        let v: u64 = (44100u64 << 44) | (((channels - 1) as u64) << 41) | (15u64 << 36) | total;
        si[10..18].copy_from_slice(&v.to_be_bytes());
        out.extend_from_slice(&si);
        for f in frames {
            out.extend_from_slice(f);
        }
        out
    }

    #[test]
    fn handbuilt_verbatim_and_constant() {
        let mut sub = BitWriter::new();
        // Channel 0: verbatim (pad 0, type 000001, wasted 0).
        sub.push(0, 1);
        sub.push(1, 6);
        sub.push(0, 1);
        let left: Vec<i64> = (0..16).map(|i| i * 1000 - 8000).collect();
        for &v in &left {
            sub.push_signed(v, 16);
        }
        // Channel 1: constant -12345.
        sub.push(0, 1);
        sub.push(0, 6);
        sub.push(0, 1);
        sub.push_signed(-12345, 16);
        let stream = make_stream(2, 16, &[make_frame(16, 1, sub)]);
        let (dec, out) = decode_all(&stream);
        assert_eq!(dec.total_samples(), 16);
        assert_eq!(out.len(), 32);
        for i in 0..16 {
            assert_eq!(out[i * 2], left[i] as f32 / 32768.0);
            assert_eq!(out[i * 2 + 1], -12345f32 / 32768.0);
        }
    }

    #[test]
    fn handbuilt_rice_escape_fixed0() {
        let mut sub = BitWriter::new();
        // Mono, fixed order 0 (type 001000).
        sub.push(0, 1);
        sub.push(8, 6);
        sub.push(0, 1);
        // Residual: Rice method 0, partition order 0, escape param,
        // raw bps 8, then 8 raw residuals (= samples, order 0).
        sub.push(0, 2);
        sub.push(0, 4);
        sub.push(0xF, 4);
        sub.push(8, 5);
        let values: [i64; 8] = [0, 10, -10, 100, -100, 127, -128, 42];
        for &v in &values {
            sub.push_signed(v, 8);
        }
        let stream = make_stream(1, 8, &[make_frame(8, 0, sub)]);
        let (_dec, out) = decode_all(&stream);
        assert_eq!(out.len(), 16);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(out[i * 2], v as f32 / 32768.0);
            assert_eq!(out[i * 2 + 1], v as f32 / 32768.0);
        }
    }

    #[test]
    fn handbuilt_rice2_partitions_fixed1() {
        // Mono, fixed order 1: x[n] = x[n-1] + residual.
        // Blocksize 8, partition order 1: partitions of 3 and 4
        // residuals (first partition loses the warm-up sample).
        let residuals: [i64; 7] = [5, -3, 0, 12, -20, 1, -1];
        let mut sub = BitWriter::new();
        sub.push(0, 1);
        sub.push(9, 6); // fixed order 1
        sub.push(0, 1);
        sub.push_signed(1000, 16); // warm-up
        sub.push(1, 2); // Rice2
        sub.push(1, 4); // partition order 1
        let param = 2u32;
        let mut idx = 0;
        for count in [3usize, 4] {
            sub.push(param, 5);
            for _ in 0..count {
                let r = residuals[idx];
                idx += 1;
                let u: u32 = if r >= 0 {
                    (r as u32) * 2
                } else {
                    (-r as u32) * 2 - 1
                };
                let q = u >> param;
                for _ in 0..q {
                    sub.push(0, 1);
                }
                sub.push(1, 1);
                sub.push(u & ((1 << param) - 1), param);
            }
        }
        let stream = make_stream(1, 8, &[make_frame(8, 0, sub)]);
        let (_dec, out) = decode_all(&stream);
        let mut expect = std::vec![1000i64];
        for &r in &residuals {
            expect.push(expect.last().unwrap() + r);
        }
        assert_eq!(out.len(), 16);
        for (i, &v) in expect.iter().enumerate() {
            assert_eq!(out[i * 2], v as f32 / 32768.0, "sample {i}");
        }
    }

    #[test]
    fn handbuilt_crc16_mismatch_silences_frame() {
        let mut sub = BitWriter::new();
        sub.push(0, 1);
        sub.push(1, 6); // verbatim mono
        sub.push(0, 1);
        for i in 0..16 {
            sub.push_signed(1000 + i, 16);
        }
        let mut stream = make_stream(1, 16, &[make_frame(16, 0, sub)]);
        // Flip a sample byte inside the frame (after the 42-byte
        // metadata and 7-byte frame header): CRC-16 must catch it.
        stream[42 + 7 + 3] ^= 0xFF;
        let (_dec, out) = decode_all(&stream);
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn handbuilt_garbage_before_frame_resyncs() {
        let mut sub = BitWriter::new();
        sub.push(0, 1);
        sub.push(0, 6); // constant mono
        sub.push(0, 1);
        sub.push_signed(8192, 16);
        let frame = make_frame(16, 0, sub);
        let mut stream = make_stream(1, 16, &[]);
        stream.extend_from_slice(&[0x00, 0xFF, 0x12, 0xFF, 0xFF, 0x00]);
        stream.extend_from_slice(&frame);
        let (_dec, out) = decode_all(&stream);
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|&s| s == 0.25));
    }
}
