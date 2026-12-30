//! From-scratch WAV (RIFF) decoder: PCM 8/16/24/32-bit int, IEEE
//! float 32/64, WAVE_FORMAT_EXTENSIBLE, LIST INFO tags. Streaming
//! over a `ByteSource`; multi-hour files never load fully into RAM.

use crate::source::{set_tag, ByteSource, Tags};

pub struct WavDecoder {
    sample_rate: u32,
    channels: u32,
    bits: u32,
    float: bool,
    data_start: u64,
    data_len: u64,
    total_frames: u64,
    frames_output: u64,
    pub tags: Tags,
    buf: [u8; 8192],
    buf_pos: usize,
    buf_len: usize,
    read_pos: u64, // next file offset to read into buf
}

impl WavDecoder {
    pub fn new() -> Self {
        Self {
            sample_rate: 44100,
            channels: 2,
            bits: 16,
            float: false,
            data_start: 0,
            data_len: 0,
            total_frames: 0,
            frames_output: 0,
            tags: Tags::empty(),
            buf: [0; 8192],
            buf_pos: 0,
            buf_len: 0,
            read_pos: 0,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    pub fn channels(&self) -> u32 {
        self.channels
    }
    pub fn bits_per_sample(&self) -> u32 {
        self.bits
    }
    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }
    pub fn duration_seconds(&self) -> f32 {
        self.total_frames as f32 / self.sample_rate as f32
    }
    pub fn position_seconds(&self) -> f32 {
        self.frames_output as f32 / self.sample_rate as f32
    }

    pub fn open(&mut self, src: &mut dyn ByteSource) -> Result<(), &'static str> {
        self.tags = Tags::empty();
        let mut head = [0u8; 12];
        if !src.seek(0) || !src.read_exact(&mut head) {
            return Err("short file");
        }
        if &head[0..4] != b"RIFF" && &head[0..4] != b"RIFX" && &head[0..4] != b"RF64" {
            return Err("not RIFF");
        }
        if &head[8..12] != b"WAVE" {
            return Err("not WAVE");
        }
        let mut pos = 12u64;
        let mut have_fmt = false;
        let mut have_data = false;
        let mut ds64_data_len: Option<u64> = None;
        while pos + 8 <= src.len() {
            let mut ch = [0u8; 8];
            if !src.seek(pos) || !src.read_exact(&mut ch) {
                break;
            }
            let size = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
            let body = pos + 8;
            match &ch[0..4] {
                b"fmt " => {
                    let mut fmt = [0u8; 40];
                    let n = (size as usize).min(40);
                    if src.seek(body) && src.read_exact(&mut fmt[..n]) && n >= 16 {
                        let mut format = u16::from_le_bytes([fmt[0], fmt[1]]);
                        self.channels = u16::from_le_bytes([fmt[2], fmt[3]]) as u32;
                        self.sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                        self.bits = u16::from_le_bytes([fmt[14], fmt[15]]) as u32;
                        if format == 0xfffe && n >= 40 {
                            // SubFormat GUID first two bytes hold the real format
                            format = u16::from_le_bytes([fmt[24], fmt[25]]);
                            let valid_bits = u16::from_le_bytes([fmt[18], fmt[19]]) as u32;
                            if valid_bits > 0 {
                                self.bits = valid_bits;
                            }
                        }
                        self.float = format == 3;
                        if format != 1 && format != 3 {
                            return Err("unsupported WAV format");
                        }
                        have_fmt = true;
                    }
                }
                b"ds64" => {
                    let mut b = [0u8; 24];
                    if src.seek(body) && src.read_exact(&mut b) {
                        ds64_data_len = Some(u64::from_le_bytes([
                            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
                        ]));
                    }
                }
                b"data" => {
                    self.data_start = body;
                    self.data_len = if size == 0xffff_ffff {
                        ds64_data_len.unwrap_or(src.len().saturating_sub(body))
                    } else {
                        size.min(src.len().saturating_sub(body))
                    };
                    have_data = true;
                }
                b"LIST" => {
                    self.parse_list_info(src, body, size);
                }
                b"id3 " | b"ID3 " => {
                    // embedded ID3v2 in WAV: reuse the MP3 tag parser shape
                    self.parse_embedded_id3(src, body, size);
                }
                _ => {}
            }
            pos = body + size + (size & 1);
            if have_fmt && have_data && pos > self.data_start {
                // tags may follow data; keep scanning only if cheap
                if pos >= src.len() {
                    break;
                }
            }
        }
        if !have_fmt || !have_data || self.channels == 0 || self.sample_rate == 0 {
            return Err("missing fmt/data");
        }
        let frame_bytes = self.frame_bytes() as u64;
        self.total_frames = if frame_bytes > 0 { self.data_len / frame_bytes } else { 0 };
        self.seek_to_frame(src, 0);
        Ok(())
    }

    fn parse_list_info(&mut self, src: &mut dyn ByteSource, body: u64, size: u64) {
        let mut kind = [0u8; 4];
        if size < 4 || !src.seek(body) || !src.read_exact(&mut kind) || &kind != b"INFO" {
            return;
        }
        let mut pos = body + 4;
        let end = body + size;
        while pos + 8 <= end {
            let mut ch = [0u8; 8];
            if !src.seek(pos) || !src.read_exact(&mut ch) {
                break;
            }
            let sz = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as usize;
            let mut text = [0u8; 256];
            let n = sz.min(255);
            if src.seek(pos + 8) && src.read_exact(&mut text[..n]) {
                let s = core::str::from_utf8(&text[..n])
                    .unwrap_or("")
                    .trim_end_matches(['\0', ' ']);
                match &ch[0..4] {
                    b"INAM" => set_tag(&mut self.tags.title, &mut self.tags.title_len, s),
                    b"IART" => set_tag(&mut self.tags.artist, &mut self.tags.artist_len, s),
                    b"IPRD" => set_tag(&mut self.tags.album, &mut self.tags.album_len, s),
                    _ => {}
                }
            }
            pos += 8 + sz as u64 + (sz as u64 & 1);
        }
    }

    fn parse_embedded_id3(&mut self, src: &mut dyn ByteSource, body: u64, size: u64) {
        // Minimal: look for TIT2/TPE1/TALB frames inside the chunk.
        let mut buf = [0u8; 4096];
        let n = (size as usize).min(buf.len());
        if !src.seek(body) || !src.read_exact(&mut buf[..n]) || n < 10 || &buf[0..3] != b"ID3" {
            return;
        }
        let ver = buf[3];
        let tag_size = ((buf[6] as usize & 0x7f) << 21)
            | ((buf[7] as usize & 0x7f) << 14)
            | ((buf[8] as usize & 0x7f) << 7)
            | (buf[9] as usize & 0x7f);
        let end = (10 + tag_size).min(n);
        let mut pos = 10usize;
        while pos + 10 <= end {
            let id = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
            if id[0] == 0 {
                break;
            }
            let fsize = if ver == 4 {
                ((buf[pos + 4] as usize & 0x7f) << 21)
                    | ((buf[pos + 5] as usize & 0x7f) << 14)
                    | ((buf[pos + 6] as usize & 0x7f) << 7)
                    | (buf[pos + 7] as usize & 0x7f)
            } else {
                u32::from_be_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize
            };
            let data = pos + 10;
            if data + fsize > end {
                break;
            }
            let mut text = [0u8; 384];
            let len = crate::mp3::decode_id3_text(&buf[data..data + fsize], &mut text);
            if len > 0 {
                let s = core::str::from_utf8(&text[..len]).unwrap_or("");
                match &id {
                    b"TIT2" => set_tag(&mut self.tags.title, &mut self.tags.title_len, s),
                    b"TPE1" => set_tag(&mut self.tags.artist, &mut self.tags.artist_len, s),
                    b"TALB" => set_tag(&mut self.tags.album, &mut self.tags.album_len, s),
                    _ => {}
                }
            }
            pos = data + fsize;
        }
    }

    fn bytes_per_sample(&self) -> usize {
        ((self.bits + 7) / 8) as usize
    }
    fn frame_bytes(&self) -> usize {
        self.bytes_per_sample() * self.channels as usize
    }

    pub fn seek_to_frame(&mut self, src: &mut dyn ByteSource, frame: u64) -> bool {
        let frame = frame.min(self.total_frames);
        let pos = self.data_start + frame * self.frame_bytes() as u64;
        if !src.seek(pos) {
            return false;
        }
        self.read_pos = pos;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.frames_output = frame;
        true
    }

    pub fn seek_to_seconds(&mut self, src: &mut dyn ByteSource, seconds: f32) -> bool {
        let frame = (seconds * self.sample_rate as f32) as u64;
        self.seek_to_frame(src, frame)
    }

    fn fill(&mut self, src: &mut dyn ByteSource) {
        if self.buf_pos > 0 {
            let n = self.buf_len - self.buf_pos;
            self.buf.copy_within(self.buf_pos..self.buf_len, 0);
            self.buf_len = n;
            self.buf_pos = 0;
        }
        let data_end = self.data_start + self.data_len;
        while self.buf_len < self.buf.len() && self.read_pos < data_end {
            let want = (self.buf.len() - self.buf_len).min((data_end - self.read_pos) as usize);
            let n = src.read(&mut self.buf[self.buf_len..self.buf_len + want]);
            if n == 0 {
                break;
            }
            self.buf_len += n;
            self.read_pos += n as u64;
        }
    }

    fn sample_at(&self, bytes: &[u8]) -> f32 {
        if self.float {
            match self.bits {
                32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                64 => f64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]) as f32,
                _ => 0.0,
            }
        } else {
            match self.bits {
                8 => (bytes[0] as f32 - 128.0) / 128.0,
                16 => i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0,
                24 => {
                    let v = (bytes[0] as i32) | ((bytes[1] as i32) << 8) | ((bytes[2] as i32) << 16);
                    let v = if v & 0x800000 != 0 { v - 0x1000000 } else { v };
                    v as f32 / 8388608.0
                }
                32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / 2147483648.0,
                _ => 0.0,
            }
        }
    }

    /// Decode into stereo interleaved f32. Returns frames written.
    pub fn decode(&mut self, src: &mut dyn ByteSource, out: &mut [f32]) -> usize {
        let want = out.len() / 2;
        let fb = self.frame_bytes();
        let bps = self.bytes_per_sample();
        if fb == 0 || bps == 0 {
            return 0;
        }
        let mut written = 0usize;
        while written < want && self.frames_output < self.total_frames {
            if self.buf_len - self.buf_pos < fb {
                self.fill(src);
                if self.buf_len - self.buf_pos < fb {
                    break;
                }
            }
            let base = self.buf_pos;
            let l = self.sample_at(&self.buf[base..base + bps]);
            let r = if self.channels >= 2 {
                self.sample_at(&self.buf[base + bps..base + 2 * bps])
            } else {
                l
            };
            out[written * 2] = l.clamp(-1.0, 1.0);
            out[written * 2 + 1] = r.clamp(-1.0, 1.0);
            self.buf_pos += fb;
            written += 1;
            self.frames_output += 1;
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::SliceSource;
    extern crate std;
    use std::vec::Vec;

    fn make_wav(bits: u16, float: bool, channels: u16, rate: u32, frames: &[(f32, f32)]) -> Vec<u8> {
        let bps = (bits / 8) as usize;
        let data_len = frames.len() * channels as usize * bps;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len as u32).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&(if float { 3u16 } else { 1 }).to_le_bytes());
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * channels as u32 * bps as u32).to_le_bytes());
        v.extend_from_slice(&(channels * bps as u16).to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(data_len as u32).to_le_bytes());
        for &(l, r) in frames {
            for (i, s) in [l, r].iter().enumerate() {
                if i >= channels as usize {
                    break;
                }
                match (bits, float) {
                    (16, false) => v.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes()),
                    (24, false) => {
                        let x = (s * 8388607.0) as i32;
                        v.extend_from_slice(&x.to_le_bytes()[..3]);
                    }
                    (32, true) => v.extend_from_slice(&s.to_le_bytes()),
                    (8, false) => v.push((s * 127.0 + 128.0) as u8),
                    _ => unreachable!(),
                }
            }
        }
        v
    }

    #[test]
    fn wav_16bit_stereo() {
        let frames: Vec<(f32, f32)> = (0..4410)
            .map(|i| {
                let t = i as f32 / 44100.0;
                ((t * 440.0 * 6.2831855).sin() * 0.5, (t * 880.0 * 6.2831855).sin() * 0.25)
            })
            .collect();
        let data = make_wav(16, false, 2, 44100, &frames);
        let mut dec = WavDecoder::new();
        let mut src = SliceSource::new(&data);
        dec.open(&mut src).unwrap();
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.total_frames(), 4410);
        let mut out = [0f32; 4410 * 2];
        let n = dec.decode(&mut src, &mut out);
        assert_eq!(n, 4410);
        let rms_l = (out.iter().step_by(2).map(|x| x * x).sum::<f32>() / 4410.0).sqrt();
        assert!((rms_l - 0.3536).abs() < 0.01, "rms_l={rms_l}");
    }

    #[test]
    fn wav_24bit_and_float_and_mono() {
        let frames = [(0.5f32, -0.5f32); 100];
        for (bits, float) in [(24u16, false), (32, true)] {
            let data = make_wav(bits, float, 2, 48000, &frames);
            let mut dec = WavDecoder::new();
            let mut src = SliceSource::new(&data);
            dec.open(&mut src).unwrap();
            let mut out = [0f32; 200];
            assert_eq!(dec.decode(&mut src, &mut out), 100);
            assert!((out[0] - 0.5).abs() < 0.001);
            assert!((out[1] + 0.5).abs() < 0.001);
        }
        let data = make_wav(16, false, 1, 22050, &frames);
        let mut dec = WavDecoder::new();
        let mut src = SliceSource::new(&data);
        dec.open(&mut src).unwrap();
        let mut out = [0f32; 200];
        assert_eq!(dec.decode(&mut src, &mut out), 100);
        assert!((out[0] - out[1]).abs() < 1e-6);
    }
}
