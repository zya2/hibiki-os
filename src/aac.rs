//! From-scratch MPEG-4 AAC-LC decoder (ISO/IEC 14496-3, GA audio
//! object type 2), written from the format specification: raw data
//! block elements (SCE/CPE/LFE, with FIL/DSE/PCE skipped),
//! section/scalefactor/spectral Huffman decoding (all eleven spectral
//! codebooks including escapes), pulse data, temporal noise shaping,
//! M/S and intensity stereo, perceptual noise substitution, and the
//! IMDCT filterbank with sine and Kaiser-Bessel-derived windows and
//! long/start/eight-short/stop block switching. No existing decoder
//! code was used; the only borrowed material is the standard's fixed
//! tables (see aac_tables.rs, included below so this file is
//! self-contained: the parent crate only needs `pub mod aac;`).
//!
//! No external crates, no allocator: all state lives in fixed-size
//! buffers inside [`AacDecoder`] (about 53 KiB; allocate it boxed or
//! statically, not on a small stack). Input is one raw AAC frame per
//! call, as stored in an MP4/M4A sample; output is stereo interleaved
//! `f32`, 1024 samples per channel per frame. Mono is duplicated to
//! both channels; for 3+ channel streams the first two channels in
//! stream order are output and the rest are decoded and discarded.
//!
//! Supported: AAC-LC at every standard sampling rate (7350-96000 Hz,
//! including an explicit rate in the AudioSpecificConfig, mapped to
//! the nearest band table), mono/stereo/multichannel (channel
//! configurations 1-7 and PCE-defined layouts), 1024-sample frames.
//!
//! Not supported (reported as an error from `configure`/`decode_frame`,
//! never a hang or panic):
//! - HE-AAC: explicit SBR/PS (audio object types 5 and 29) is rejected
//!   in `configure`. Implicit SBR/PS data in fill elements is ignored,
//!   so such a stream plays as its AAC-LC core at the core rate.
//! - Other object types (Main, SSR, LTP, scalable, TwinVQ, the
//!   error-resilient and low-delay types), 960-sample frames, gain
//!   control (SSR), coupling channel elements, and channel
//!   configurations above 7 without a PCE.
//!
//! Corrupt input is bounds-checked throughout and returns `Err`
//! instead of panicking or looping.

#[path = "aac_tables.rs"]
mod tables;

use tables::*;

// ---------------------------------------------------------------- math
// libm-free helpers (core only). Accuracy is around 1e-6 relative,
// far below 16-bit audio resolution.

const PI: f32 = core::f32::consts::PI;

/// sin/cos by range reduction and Taylor series.
fn sin_cos(x: f32) -> (f32, f32) {
    // Reduce to [-pi, pi]. Arguments here are window/twiddle angles,
    // always within a few turns.
    let turns = (x / (2.0 * PI)) as i32 as f32;
    let mut x = x - turns * 2.0 * PI;
    if x > PI {
        x -= 2.0 * PI;
    } else if x < -PI {
        x += 2.0 * PI;
    }
    // Fold to [-pi/2, pi/2], tracking the cosine sign.
    let (x, cos_sign) = if x > PI / 2.0 {
        (PI - x, -1.0)
    } else if x < -PI / 2.0 {
        (-PI - x, -1.0)
    } else {
        (x, 1.0)
    };
    let x2 = x * x;
    let sin = x
        * (1.0
            + x2 * (-1.0 / 6.0
                + x2 * (1.0 / 120.0
                    + x2 * (-1.0 / 5040.0
                        + x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
    let cos = cos_sign
        * (1.0
            + x2 * (-0.5
                + x2 * (1.0 / 24.0
                    + x2 * (-1.0 / 720.0
                        + x2 * (1.0 / 40320.0 - x2 / 3628800.0)))));
    (sin, cos)
}

fn sqrt_f32(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    // Bit-hack seed, then Newton iterations.
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// 2^x for the modest exponents used here (clamped to +-60).
fn exp2_f32(x: f32) -> f32 {
    let x = x.clamp(-60.0, 60.0);
    let mut xi = x as i32;
    if (xi as f32) > x {
        xi -= 1;
    }
    let xf = x - xi as f32; // [0, 1)
    // exp(xf * ln 2) by Taylor series; xf*ln2 < 0.7.
    let y = xf * core::f32::consts::LN_2;
    let p = 1.0
        + y * (1.0
            + y * (0.5
                + y * (1.0 / 6.0
                    + y * (1.0 / 24.0
                        + y * (1.0 / 120.0
                            + y * (1.0 / 720.0 + y / 5040.0))))));
    p * f32::from_bits(((xi + 127) as u32) << 23)
}

fn log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = f32::from_bits((bits & 0x7f_ffff) | 0x3f80_0000); // [1, 2)
    let t = (mant - 1.0) / (mant + 1.0);
    let t2 = t * t;
    let series = t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 / 9.0))));
    exp as f32 + series * 2.885_390_1 // 2/ln2
}

/// |q|^(4/3) for a quantised magnitude q in 1..=8191 (dequantisation).
fn pow43(q: f32) -> f32 {
    if q <= 1.0 {
        return q;
    }
    // Cube root by exp2/log2 seed plus Newton refinement, times q.
    let mut y = exp2_f32(log2_f32(q) / 3.0);
    for _ in 0..2 {
        y = (2.0 * y + q / (y * y)) / 3.0;
    }
    q * y
}

/// Modified Bessel function I0 (for the KBD window), power series.
fn bessel_i0(x: f32) -> f32 {
    let q = x * x / 4.0;
    let mut sum = 1.0f32;
    let mut term = 1.0f32;
    let mut k = 1.0f32;
    while k < 40.0 {
        term *= q / (k * k);
        sum += term;
        if term < sum * 1e-9 {
            break;
        }
        k += 1.0;
    }
    sum
}

/// Rising half of an AAC window: `out` has N entries (1024 long,
/// 128 short), shape 0 = sine, 1 = Kaiser-Bessel derived
/// (alpha 4 long, 6 short). The falling half is the mirror image.
fn window_half(shape: u8, out: &mut [f32]) {
    let n = out.len();
    if shape == 0 {
        for (i, w) in out.iter_mut().enumerate() {
            *w = sin_cos(PI * (i as f32 + 0.5) / (2.0 * n as f32)).0;
        }
    } else {
        let alpha = if n > 128 { 4.0 } else { 6.0 };
        // Kaiser kernel f(i), i = 0..=n, v = 2i/n - 1; the window is
        // sqrt(cumulative sum of f up to i, over the total sum).
        let kernel = |i: usize| -> f32 {
            let v = 2.0 * i as f32 / n as f32 - 1.0;
            bessel_i0(PI * alpha * sqrt_f32((1.0 - v * v).max(0.0)))
        };
        let mut total = 0.0f32;
        for i in 0..=n {
            total += kernel(i);
        }
        let mut run = 0.0f32;
        for i in 0..n {
            run += kernel(i);
            out[i] = sqrt_f32(run / total);
        }
    }
}

// ------------------------------------------------------------- bit reader

struct Bits<'a> {
    data: &'a [u8],
    pos: usize, // bit position
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() * 8 - self.pos.min(self.data.len() * 8)
    }

    fn get(&mut self, n: u32) -> Result<u32, &'static str> {
        if n == 0 {
            return Ok(0);
        }
        if self.remaining() < n as usize {
            return Err("aac: truncated frame");
        }
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.data[self.pos / 8];
            let bit = (byte >> (7 - (self.pos % 8))) & 1;
            v = (v << 1) | bit as u32;
            self.pos += 1;
        }
        Ok(v)
    }

    fn get1(&mut self) -> Result<bool, &'static str> {
        Ok(self.get(1)? != 0)
    }

    /// Next `n` bits (n <= 24), zero-padded past the end, not consumed.
    fn peek(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n as usize {
            let p = self.pos + i;
            let bit = if p < self.data.len() * 8 {
                (self.data[p / 8] >> (7 - (p % 8))) & 1
            } else {
                0
            };
            v = (v << 1) | bit as u32;
        }
        v
    }

    fn skip(&mut self, n: usize) -> Result<(), &'static str> {
        if self.remaining() < n {
            return Err("aac: truncated frame");
        }
        self.pos += n;
        Ok(())
    }

    fn align_byte(&mut self) {
        self.pos = (self.pos + 7) & !7;
        if self.pos > self.data.len() * 8 {
            self.pos = self.data.len() * 8;
        }
    }

    /// Decode one Huffman codeword from a standard codebook
    /// (codewords and lengths by index); returns the code index.
    fn huffman(&mut self, codes: &[u32], lens: &[u8]) -> Result<usize, &'static str> {
        if self.remaining() == 0 {
            return Err("aac: truncated frame");
        }
        // Longest codeword in any AAC book is 19 bits (scale factors).
        let peeked = self.peek(19);
        for i in 0..codes.len() {
            let len = lens[i] as u32;
            if peeked >> (19 - len) == codes[i] {
                if self.remaining() < len as usize {
                    return Err("aac: truncated frame");
                }
                self.pos += len as usize;
                return Ok(i);
            }
        }
        Err("aac: invalid Huffman code")
    }
}

// ------------------------------------------------------------------ FFT

/// In-place iterative radix-2 FFT with positive exponent (unscaled
/// inverse DFT), size = re.len() = im.len(), a power of two.
fn fft_positive(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = 2.0 * PI / len as f32;
        let (sin, cos) = sin_cos(ang);
        let half = len / 2;
        let mut base = 0usize;
        while base < n {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..half {
                let a = base + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nwr = wr * cos - wi * sin;
                wi = wr * sin + wi * cos;
                wr = nwr;
            }
            base += len;
        }
        len <<= 1;
    }
}

// --------------------------------------------------------- channel state

const MAX_SFB: usize = 51; // long-window bands at 32 kHz
const MAX_GROUPS: usize = 8;
const MAX_TNS_ORDER: usize = 20;

#[derive(Clone, Copy)]
struct Tns {
    present: bool,
    n_filt: [u8; 8],
    coef_res: [u8; 8],
    length: [[u8; 3]; 8],
    order: [[u8; 3]; 8],
    direction: [[bool; 3]; 8],
    coef: [[[i8; MAX_TNS_ORDER]; 3]; 8],
}

impl Tns {
    const fn new() -> Self {
        Tns {
            present: false,
            n_filt: [0; 8],
            coef_res: [0; 8],
            length: [[0; 3]; 8],
            order: [[0; 3]; 8],
            direction: [[false; 3]; 8],
            coef: [[[0; MAX_TNS_ORDER]; 3]; 8],
        }
    }
}

/// Per-channel syntax/side information for the frame being decoded
/// (scratch, reused every frame).
#[derive(Clone, Copy)]
struct Chan {
    window_sequence: u8, // 0 long, 1 long-start, 2 eight-short, 3 long-stop
    window_shape: u8,    // 0 sine, 1 KBD
    max_sfb: usize,
    num_groups: usize,
    group_len: [u8; MAX_GROUPS], // windows per group (short only)
    sect_cb: [[u8; MAX_SFB]; MAX_GROUPS],
    /// Scale factor, intensity position, or noise energy, per band,
    /// according to sect_cb.
    sf: [[i16; MAX_SFB]; MAX_GROUPS],
    pulse_count: usize,
    pulse_start_sfb: usize,
    pulse_offset: [u8; 4],
    pulse_amp: [u8; 4],
    tns: Tns,
}

impl Chan {
    const fn new() -> Self {
        Chan {
            window_sequence: 0,
            window_shape: 0,
            max_sfb: 0,
            num_groups: 1,
            group_len: [1; MAX_GROUPS],
            sect_cb: [[0; MAX_SFB]; MAX_GROUPS],
            sf: [[0; MAX_SFB]; MAX_GROUPS],
            pulse_count: 0,
            pulse_start_sfb: 0,
            pulse_offset: [0; 4],
            pulse_amp: [0; 4],
            tns: Tns::new(),
        }
    }

    fn is_short(&self) -> bool {
        self.window_sequence == 2
    }

    fn num_windows(&self) -> usize {
        if self.is_short() {
            8
        } else {
            1
        }
    }
}

const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000,
    11025, 8000, 7350,
];

/// Band-table index for an explicit sampling rate: the standard's
/// boundary table (a rate uses the table of the nearest standard
/// rate at or above the boundary it reaches).
fn rate_index(rate: u32) -> usize {
    const BOUNDS: [u32; 11] = [
        92017, 75132, 55426, 46009, 37566, 27713, 23004, 18783, 13856, 11502,
        9391,
    ];
    for (i, &bound) in BOUNDS.iter().enumerate() {
        if rate >= bound {
            return i;
        }
    }
    11
}

// -------------------------------------------------------------- decoder

pub struct AacDecoder {
    configured: bool,
    sample_rate: u32,
    sf_index: usize,
    channels: u32,
    /// Overlap-add tail of the two output channels.
    overlap: [[f32; 1024]; 2],
    prev_shape: [u8; 2],
    /// PNS noise generator state (own LCG; the standard leaves the
    /// generator to the decoder, only the band energy is coded).
    rng: u32,
    // Scratch for the element being decoded.
    chan: [Chan; 2],
    spec: [[f32; 1024]; 2],
    ms_used: [[bool; MAX_SFB]; MAX_GROUPS],
    fft_re: [f32; 2048],
    fft_im: [f32; 2048],
    tmp: [f32; 2048],
    /// Cached rising window halves by shape (0 sine, 1 KBD);
    /// computing the KBD window involves a Bessel series, far too
    /// expensive to redo every frame.
    win_long: [[f32; 1024]; 2],
    win_short: [[f32; 128]; 2],
    win_ready: bool,
}

impl AacDecoder {
    pub const fn new() -> Self {
        AacDecoder {
            configured: false,
            sample_rate: 0,
            sf_index: 4,
            channels: 0,
            overlap: [[0.0; 1024]; 2],
            prev_shape: [0; 2],
            rng: 0x2545_f491,
            chan: [Chan::new(), Chan::new()],
            spec: [[0.0; 1024]; 2],
            ms_used: [[false; MAX_SFB]; MAX_GROUPS],
            fft_re: [0.0; 2048],
            fft_im: [0.0; 2048],
            tmp: [0.0; 2048],
            win_long: [[0.0; 1024]; 2],
            win_short: [[0.0; 128]; 2],
            win_ready: false,
        }
    }

    fn ensure_windows(&mut self) {
        if self.win_ready {
            return;
        }
        for shape in 0..2u8 {
            window_half(shape, &mut self.win_long[shape as usize]);
            window_half(shape, &mut self.win_short[shape as usize]);
        }
        self.win_ready = true;
    }

    /// Configure from an AudioSpecificConfig (as in an MP4 `esds`
    /// box). Only AAC-LC (object type 2) is accepted; HE-AAC SBR/PS
    /// and every other object type are rejected with an error.
    pub fn configure(&mut self, asc: &[u8]) -> Result<(), &'static str> {
        let mut bits = Bits::new(asc);
        let mut aot = bits.get(5)?;
        if aot == 31 {
            aot = 32 + bits.get(6)?;
        }
        if aot == 5 || aot == 29 {
            return Err("aac: HE-AAC (SBR/PS) is not supported");
        }
        if aot != 2 {
            return Err("aac: only AAC-LC (object type 2) is supported");
        }
        let sf_field = bits.get(4)?;
        let (sample_rate, sf_index) = if sf_field == 15 {
            let rate = bits.get(24)?;
            if rate == 0 {
                return Err("aac: invalid sampling rate");
            }
            (rate, rate_index(rate))
        } else if (sf_field as usize) < SAMPLE_RATES.len() {
            (SAMPLE_RATES[sf_field as usize], sf_field as usize)
        } else {
            return Err("aac: invalid sampling frequency index");
        };
        let channel_config = bits.get(4)?;
        // GASpecificConfig.
        if bits.get1()? {
            return Err("aac: 960-sample frames are not supported");
        }
        if bits.get1()? {
            bits.skip(14)?; // coreCoderDelay
        }
        let _extension_flag = bits.get1()?;
        let channels = if channel_config == 0 {
            // Program config element defines the layout.
            parse_pce(&mut bits)?
        } else {
            match channel_config {
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 5,
                6 => 6,
                7 => 8,
                _ => return Err("aac: unsupported channel configuration"),
            }
        };
        if channels == 0 {
            return Err("aac: no channels");
        }
        self.ensure_windows();
        self.configured = true;
        self.sample_rate = sample_rate;
        self.sf_index = sf_index;
        self.channels = channels;
        self.reset();
        Ok(())
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Input channel count from the configuration (output is always
    /// stereo; see the module docs).
    pub fn channels(&self) -> u32 {
        self.channels
    }

    pub fn frame_samples(&self) -> usize {
        1024
    }

    /// Clear overlap/window/noise state for a seek; the
    /// configuration is kept.
    pub fn reset(&mut self) {
        self.overlap = [[0.0; 1024]; 2];
        self.prev_shape = [0; 2];
        self.rng = 0x2545_f491;
    }
}

/// Parse a program_config_element (starting with its instance tag)
/// and return the channel count it defines.
fn parse_pce(bits: &mut Bits) -> Result<u32, &'static str> {
    bits.skip(4)?; // element_instance_tag
    bits.skip(2)?; // object_type
    bits.skip(4)?; // sampling_frequency_index
    let num_front = bits.get(4)? as usize;
    let num_side = bits.get(4)? as usize;
    let num_back = bits.get(4)? as usize;
    let num_lfe = bits.get(2)? as usize;
    let num_assoc = bits.get(3)? as usize;
    let num_cc = bits.get(4)? as usize;
    if bits.get1()? {
        bits.skip(4)?; // mono_mixdown_element_number
    }
    if bits.get1()? {
        bits.skip(4)?; // stereo_mixdown_element_number
    }
    if bits.get1()? {
        bits.skip(3)?; // matrix_mixdown_idx + pseudo_surround_enable
    }
    let mut channels = 0u32;
    for _ in 0..(num_front + num_side + num_back) {
        let is_cpe = bits.get1()?;
        bits.skip(4)?; // element tag
        channels += if is_cpe { 2 } else { 1 };
    }
    for _ in 0..num_lfe {
        bits.skip(4)?;
        channels += 1;
    }
    for _ in 0..num_assoc {
        bits.skip(4)?;
    }
    for _ in 0..num_cc {
        bits.skip(5)?; // is_ind_sw + tag
    }
    bits.align_byte();
    let comment_bytes = bits.get(8)? as usize;
    bits.skip(comment_bytes * 8)?;
    Ok(channels)
}

impl AacDecoder {
    fn swb(&self, short: bool) -> &'static [u16] {
        if short {
            SWB_SHORT[self.sf_index]
        } else {
            SWB_LONG[self.sf_index]
        }
    }

    fn parse_ics(&mut self, c: usize, bits: &mut Bits) -> Result<(), &'static str> {
        bits.skip(1)?; // ics_reserved_bit
        let sequence = bits.get(2)? as u8;
        let shape = bits.get(1)? as u8;
        let chan = &mut self.chan[c];
        chan.window_sequence = sequence;
        chan.window_shape = shape;
        if sequence == 2 {
            chan.max_sfb = bits.get(4)? as usize;
            let grouping = bits.get(7)?;
            chan.num_groups = 1;
            chan.group_len = [0; MAX_GROUPS];
            chan.group_len[0] = 1;
            for w in 1..8usize {
                // First grouping bit sent belongs to the second window.
                if grouping & (1 << (7 - w)) != 0 {
                    chan.group_len[chan.num_groups - 1] += 1;
                } else {
                    chan.num_groups += 1;
                    chan.group_len[chan.num_groups - 1] = 1;
                }
            }
        } else {
            chan.max_sfb = bits.get(6)? as usize;
            chan.num_groups = 1;
            chan.group_len = [1; MAX_GROUPS];
            if bits.get1()? {
                // Predictor/LTP data: not part of AAC-LC.
                return Err("aac: prediction data is not supported");
            }
        }
        let (short, max_sfb) = (chan.is_short(), chan.max_sfb);
        let num_bands = self.swb(short).len() - 1;
        if max_sfb > num_bands {
            return Err("aac: max_sfb out of range");
        }
        Ok(())
    }

    /// Parse one individual_channel_stream into chan[c]/spec[c],
    /// leaving dequantised spectral coefficients in spec[c] (noise
    /// and intensity bands still zero; they are filled when the
    /// element is complete, see process_single/process_pair).
    fn parse_channel(
        &mut self,
        c: usize,
        bits: &mut Bits,
        common_window: bool,
    ) -> Result<(), &'static str> {
        let global_gain = bits.get(8)? as i32;
        if !common_window {
            self.parse_ics(c, bits)?;
        }
        self.chan[c].pulse_count = 0;
        self.chan[c].tns.present = false;
        self.chan[c].sect_cb = [[0; MAX_SFB]; MAX_GROUPS];
        self.chan[c].sf = [[0; MAX_SFB]; MAX_GROUPS];
        let short = self.chan[c].is_short();
        let max_sfb = self.chan[c].max_sfb;
        let num_groups = self.chan[c].num_groups;

        // section_data: runs of bands sharing a codebook. The
        // codebook field is always 4 bits; only the section-length
        // field narrows (3 bits) for eight-short windows.
        let cb_bits = 4;
        let len_bits = if short { 3 } else { 5 };
        let len_esc = if short { 7 } else { 31 };
        for g in 0..num_groups {
            let mut k = 0usize;
            while k < max_sfb {
                let cb = bits.get(cb_bits)? as u8;
                if cb == 12 {
                    return Err("aac: reserved section codebook");
                }
                let mut sect_len = 0usize;
                loop {
                    let incr = bits.get(len_bits)? as usize;
                    sect_len += incr;
                    if incr != len_esc {
                        break;
                    }
                    if sect_len > max_sfb {
                        return Err("aac: section length out of range");
                    }
                }
                if sect_len == 0 || k + sect_len > max_sfb {
                    return Err("aac: section length out of range");
                }
                for sfb in k..k + sect_len {
                    self.chan[c].sect_cb[g][sfb] = cb;
                }
                k += sect_len;
            }
        }

        // scale_factor_data.
        let mut sf_val = global_gain;
        let mut is_position = 0i32;
        let mut noise_nrg = global_gain - 90;
        let mut noise_pcm = true;
        for g in 0..num_groups {
            for sfb in 0..max_sfb {
                let cb = self.chan[c].sect_cb[g][sfb];
                let value = match cb {
                    0 => 0,
                    14 | 15 => {
                        is_position += bits.huffman(&SF_CODES, &SF_LENS)? as i32 - 60;
                        is_position
                    }
                    13 => {
                        if noise_pcm {
                            noise_pcm = false;
                            noise_nrg += bits.get(9)? as i32 - 256;
                        } else {
                            noise_nrg += bits.huffman(&SF_CODES, &SF_LENS)? as i32 - 60;
                        }
                        noise_nrg
                    }
                    _ => {
                        sf_val += bits.huffman(&SF_CODES, &SF_LENS)? as i32 - 60;
                        // The standard keeps this in 0..=255; clamp a
                        // corrupt stream instead of failing the frame.
                        sf_val = sf_val.clamp(0, 255);
                        sf_val
                    }
                };
                self.chan[c].sf[g][sfb] = value.clamp(-3000, 3000) as i16;
            }
        }

        // pulse_data.
        if bits.get1()? {
            if short {
                return Err("aac: pulse data in short windows");
            }
            let count = bits.get(2)? as usize + 1;
            self.chan[c].pulse_count = count;
            self.chan[c].pulse_start_sfb = bits.get(6)? as usize;
            for i in 0..count {
                self.chan[c].pulse_offset[i] = bits.get(5)? as u8;
                self.chan[c].pulse_amp[i] = bits.get(4)? as u8;
            }
        }

        // tns_data.
        if bits.get1()? {
            self.chan[c].tns.present = true;
            let num_windows = self.chan[c].num_windows();
            for w in 0..num_windows {
                let n_filt = bits.get(if short { 1 } else { 2 })? as usize;
                self.chan[c].tns.n_filt[w] = n_filt as u8;
                if n_filt == 0 {
                    continue;
                }
                let coef_res = bits.get(1)? as u8;
                self.chan[c].tns.coef_res[w] = coef_res;
                for f in 0..n_filt {
                    self.chan[c].tns.length[w][f] =
                        bits.get(if short { 4 } else { 6 })? as u8;
                    let order = bits.get(if short { 3 } else { 5 })? as usize;
                    if order > MAX_TNS_ORDER {
                        return Err("aac: TNS order out of range");
                    }
                    self.chan[c].tns.order[w][f] = order as u8;
                    if order > 0 {
                        self.chan[c].tns.direction[w][f] = bits.get1()?;
                        let compress = bits.get(1)?;
                        let coef_bits = coef_res as u32 + 3 - compress;
                        for i in 0..order {
                            let raw = bits.get(coef_bits)? as i32;
                            let signed = if raw >= 1 << (coef_bits - 1) {
                                raw - (1 << coef_bits)
                            } else {
                                raw
                            };
                            self.chan[c].tns.coef[w][f][i] = signed as i8;
                        }
                    }
                }
            }
        }

        // gain_control_data: SSR only, not in AAC-LC.
        if bits.get1()? {
            return Err("aac: gain control is not supported");
        }

        // spectral_data: quantised values into spec[c] for now.
        self.spec[c] = [0.0; 1024];
        let swb = self.swb(short);
        let mut window = 0usize;
        for g in 0..num_groups {
            let group_windows = self.chan[c].group_len[g] as usize;
            for sfb in 0..max_sfb {
                let cb = self.chan[c].sect_cb[g][sfb];
                if !(1..=11).contains(&cb) {
                    continue;
                }
                let start = swb[sfb] as usize;
                let end = swb[sfb + 1] as usize;
                let step = if cb <= 4 { 4 } else { 2 };
                for w in window..window + group_windows {
                    let base = if short { w * 128 } else { 0 };
                    let mut k = start;
                    while k + step <= end {
                        let mut vals = [0i32; 4];
                        decode_tuple(bits, cb, &mut vals)?;
                        for i in 0..step {
                            self.spec[c][base + k + i] = vals[i] as f32;
                        }
                        k += step;
                    }
                    if k != end {
                        return Err("aac: band width not a multiple of tuple size");
                    }
                }
            }
            window += group_windows;
        }

        // Pulse data adds amplitude away from zero in the quantised
        // domain (a zero coefficient becomes the negative amplitude).
        if self.chan[c].pulse_count > 0 {
            let start_sfb = self.chan[c].pulse_start_sfb;
            if start_sfb >= swb.len() - 1 {
                return Err("aac: pulse start band out of range");
            }
            let mut pos = swb[start_sfb] as usize;
            for i in 0..self.chan[c].pulse_count {
                pos += self.chan[c].pulse_offset[i] as usize;
                if pos >= 1024 {
                    return Err("aac: pulse position out of range");
                }
                let amp = self.chan[c].pulse_amp[i] as f32;
                if self.spec[c][pos] > 0.0 {
                    self.spec[c][pos] += amp;
                } else {
                    self.spec[c][pos] -= amp;
                }
            }
        }

        // Dequantisation: sign(q) * |q|^(4/3) * 2^((sf-100)/4).
        let mut window = 0usize;
        for g in 0..num_groups {
            let group_windows = self.chan[c].group_len[g] as usize;
            for sfb in 0..max_sfb {
                let cb = self.chan[c].sect_cb[g][sfb];
                if !(1..=11).contains(&cb) {
                    continue;
                }
                let gain = exp2_f32((self.chan[c].sf[g][sfb] as f32 - 100.0) / 4.0);
                let start = swb[sfb] as usize;
                let end = swb[sfb + 1] as usize;
                for w in window..window + group_windows {
                    let base = if short { w * 128 } else { 0 };
                    for k in start..end {
                        let q = self.spec[c][base + k];
                        if q != 0.0 {
                            let mag = pow43(q.abs()) * gain;
                            self.spec[c][base + k] = if q < 0.0 { -mag } else { mag };
                        }
                    }
                }
            }
            window += group_windows;
        }
        Ok(())
    }
}

/// Decode one spectral Huffman tuple (quad for books 1-4, pair for
/// 5-11) into `vals`, applying sign bits and escape sequences.
fn decode_tuple(bits: &mut Bits, cb: u8, vals: &mut [i32; 4]) -> Result<(), &'static str> {
    let book = (cb - 1) as usize;
    let idx = bits.huffman(SPEC_CODES[book], SPEC_LENS[book])? as i32;
    match cb {
        1 | 2 => {
            // Signed quadruples, values -1..=1, index in base 3.
            vals[0] = idx / 27 - 1;
            vals[1] = (idx / 9) % 3 - 1;
            vals[2] = (idx / 3) % 3 - 1;
            vals[3] = idx % 3 - 1;
        }
        3 | 4 => {
            vals[0] = idx / 27;
            vals[1] = (idx / 9) % 3;
            vals[2] = (idx / 3) % 3;
            vals[3] = idx % 3;
            apply_signs(bits, &mut vals[..4])?;
        }
        5 | 6 => {
            // Signed pairs, values -4..=4, index in base 9.
            vals[0] = idx / 9 - 4;
            vals[1] = idx % 9 - 4;
        }
        7 | 8 => {
            vals[0] = idx / 8;
            vals[1] = idx % 8;
            apply_signs(bits, &mut vals[..2])?;
        }
        9 | 10 => {
            vals[0] = idx / 13;
            vals[1] = idx % 13;
            apply_signs(bits, &mut vals[..2])?;
        }
        _ => {
            // Book 11: magnitudes 0..=16 in base 17; 16 is an escape.
            vals[0] = idx / 17;
            vals[1] = idx % 17;
            apply_signs(bits, &mut vals[..2])?;
            for v in vals[..2].iter_mut() {
                if v.abs() == 16 {
                    let mag = decode_escape(bits)?;
                    *v = if *v < 0 { -mag } else { mag };
                }
            }
        }
    }
    Ok(())
}

fn apply_signs(bits: &mut Bits, vals: &mut [i32]) -> Result<(), &'static str> {
    for v in vals.iter_mut() {
        if *v != 0 && bits.get1()? {
            *v = -*v;
        }
    }
    Ok(())
}

/// Escape sequence: N one bits, a zero bit, then an N+4 bit word;
/// the value is 2^(N+4) + word (N <= 8, so at most 8191).
fn decode_escape(bits: &mut Bits) -> Result<i32, &'static str> {
    let mut n = 0u32;
    while bits.get1()? {
        n += 1;
        if n > 8 {
            return Err("aac: escape sequence out of range");
        }
    }
    let word = bits.get(n + 4)? as i32;
    Ok((1 << (n + 4)) + word)
}

impl AacDecoder {
    fn next_noise(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.rng >> 8) as f32 / 8388608.0 - 1.0
    }

    /// Fill one PNS band of channel `c` with noise scaled so the
    /// band energy is 2^(noise_nrg/2).
    fn fill_noise(&mut self, c: usize, g: usize, sfb: usize) {
        let short = self.chan[c].is_short();
        let swb = self.swb(short);
        let start = swb[sfb] as usize;
        let end = swb[sfb + 1] as usize;
        let nrg = self.chan[c].sf[g][sfb] as f32;
        let window0: usize = self.chan[c].group_len[..g]
            .iter()
            .map(|&l| l as usize)
            .sum();
        let group_windows = self.chan[c].group_len[g] as usize;
        for w in window0..window0 + group_windows {
            let base = if short { w * 128 } else { 0 };
            let mut energy = 0.0f32;
            for k in start..end {
                let v = self.next_noise();
                self.spec[c][base + k] = v;
                energy += v * v;
            }
            if energy > 0.0 {
                let scale = exp2_f32(nrg / 4.0) / sqrt_f32(energy);
                for k in start..end {
                    self.spec[c][base + k] *= scale;
                }
            }
        }
    }

    fn process_single(&mut self, c: usize) {
        for g in 0..self.chan[c].num_groups {
            for sfb in 0..self.chan[c].max_sfb {
                if self.chan[c].sect_cb[g][sfb] == 13 {
                    self.fill_noise(c, g, sfb);
                }
            }
        }
        self.apply_tns(c);
    }

    fn process_pair(&mut self, common_window: bool) {
        if common_window {
            // PNS. Where both channels code noise in a band and M/S
            // is used there, both channels share one noise sequence
            // (scaled by each channel's own energy) so the M/S step
            // below can reconstruct the coded correlation.
            for g in 0..self.chan[0].num_groups {
                for sfb in 0..self.chan[0].max_sfb {
                    let noise0 = self.chan[0].sect_cb[g][sfb] == 13;
                    let noise1 = self.chan[1].sect_cb[g][sfb] == 13;
                    if noise0 && noise1 && self.ms_used[g][sfb] {
                        let saved = self.rng;
                        self.fill_noise(0, g, sfb);
                        let after = self.rng;
                        self.rng = saved;
                        self.fill_noise(1, g, sfb);
                        self.rng = after;
                    } else {
                        if noise0 {
                            self.fill_noise(0, g, sfb);
                        }
                        if noise1 {
                            self.fill_noise(1, g, sfb);
                        }
                    }
                }
            }
            // Intensity stereo: the right channel copies the left,
            // scaled by 0.5^(position/4), negated for codebook 14
            // and again where M/S is used in the band.
            let swb = self.swb(self.chan[0].is_short());
            for g in 0..self.chan[0].num_groups {
                for sfb in 0..self.chan[0].max_sfb {
                    let cb = self.chan[1].sect_cb[g][sfb];
                    if cb != 14 && cb != 15 {
                        continue;
                    }
                    let pos = self.chan[1].sf[g][sfb] as f32;
                    let mut scale = exp2_f32(-pos / 4.0);
                    if cb == 14 {
                        scale = -scale;
                    }
                    if self.ms_used[g][sfb] {
                        scale = -scale;
                    }
                    let start = swb[sfb] as usize;
                    let end = swb[sfb + 1] as usize;
                    let window0: usize = self.chan[0].group_len[..g]
                        .iter()
                        .map(|&l| l as usize)
                        .sum();
                    let group_windows = self.chan[0].group_len[g] as usize;
                    let short = self.chan[0].is_short();
                    for w in window0..window0 + group_windows {
                        let base = if short { w * 128 } else { 0 };
                        for k in start..end {
                            self.spec[1][base + k] = self.spec[0][base + k] * scale;
                        }
                    }
                }
            }
            // M/S stereo, except in intensity bands (handled above).
            for g in 0..self.chan[0].num_groups {
                let window0: usize = self.chan[0].group_len[..g]
                    .iter()
                    .map(|&l| l as usize)
                    .sum();
                let group_windows = self.chan[0].group_len[g] as usize;
                let short = self.chan[0].is_short();
                for sfb in 0..self.chan[0].max_sfb {
                    if !self.ms_used[g][sfb] {
                        continue;
                    }
                    let cb0 = self.chan[0].sect_cb[g][sfb];
                    let cb1 = self.chan[1].sect_cb[g][sfb];
                    if cb0 == 14 || cb0 == 15 || cb1 == 14 || cb1 == 15 {
                        continue;
                    }
                    let start = swb[sfb] as usize;
                    let end = swb[sfb + 1] as usize;
                    for w in window0..window0 + group_windows {
                        let base = if short { w * 128 } else { 0 };
                        for k in start..end {
                            let mid = self.spec[0][base + k];
                            let side = self.spec[1][base + k];
                            self.spec[0][base + k] = mid + side;
                            self.spec[1][base + k] = mid - side;
                        }
                    }
                }
            }
        } else {
            self.process_single(0);
            self.process_single(1);
            return;
        }
        self.apply_tns(0);
        self.apply_tns(1);
    }

    fn apply_tns(&mut self, c: usize) {
        if !self.chan[c].tns.present {
            return;
        }
        let short = self.chan[c].is_short();
        let max_sfb = self.chan[c].max_sfb;
        let num_windows = self.chan[c].num_windows();
        let swb = self.swb(short);
        let tns_max = if short {
            TNS_MAX_BANDS_SHORT[self.sf_index]
        } else {
            TNS_MAX_BANDS_LONG[self.sf_index]
        } as usize;
        for w in 0..num_windows {
            let n_filt = self.chan[c].tns.n_filt[w] as usize;
            let coef_res = self.chan[c].tns.coef_res[w];
            // Filter lengths count down from the topmost scalefactor
            // band of the window (not from max_sfb): encoders spend
            // the first filter's length skipping the bands above
            // where TNS is allowed to act. The filter itself only
            // touches coefficients below both max_sfb and the TNS
            // band limit for the sampling rate.
            let mut top_band = swb.len() - 1;
            for f in 0..n_filt {
                let length = self.chan[c].tns.length[w][f] as usize;
                let order = self.chan[c].tns.order[w][f] as usize;
                let direction = self.chan[c].tns.direction[w][f];
                let bottom_band = top_band.saturating_sub(length);
                if order > 0
                    && bottom_band < max_sfb
                    && bottom_band < tns_max
                    && top_band > bottom_band
                {
                    // Quantised reflection coefficients.
                    let r = coef_res as f32 + 3.0; // resolution in bits
                    let mut refl = [0.0f32; MAX_TNS_ORDER];
                    for i in 0..order {
                        let coef = self.chan[c].tns.coef[w][f][i] as f32;
                        let denom = if coef >= 0.0 {
                            exp2_f32(r - 1.0) - 0.5
                        } else {
                            exp2_f32(r - 1.0) + 0.5
                        };
                        refl[i] = sin_cos(coef * (PI / 2.0) / denom).0;
                    }
                    // Step-up to LPC coefficients a[1..=order].
                    let mut a = [0.0f32; MAX_TNS_ORDER + 1];
                    a[0] = 1.0;
                    for m in 1..=order {
                        let k = refl[m - 1];
                        let prev = a;
                        a[m] = k;
                        for i in 1..m {
                            a[i] = prev[i] + k * prev[m - i];
                        }
                    }
                    // All-pole filter over the band range.
                    let start = swb[bottom_band] as usize;
                    let end = swb[top_band.min(max_sfb).min(tns_max)] as usize;
                    let base = if short { w * 128 } else { 0 };
                    let mut hist = [0.0f32; MAX_TNS_ORDER];
                    let count = end - start;
                    for step in 0..count {
                        let k = if direction {
                            end - 1 - step
                        } else {
                            start + step
                        };
                        let mut y = self.spec[c][base + k];
                        for i in 0..order {
                            y -= a[i + 1] * hist[i];
                        }
                        self.spec[c][base + k] = y;
                        let mut i = order;
                        while i > 1 {
                            hist[i - 1] = hist[i - 2];
                            i -= 1;
                        }
                        if order > 0 {
                            hist[0] = y;
                        }
                    }
                }
                top_band = bottom_band;
            }
        }
    }

    /// IMDCT of spec[c][offset..offset+n] (n = 1024 or 128), in
    /// place: on return that range holds the DCT-IV values D from
    /// which the 2n time samples follow by symmetry (see y_value).
    /// D[m] = sum_k X[k] cos(pi/n (m+1/2)(k+1/2)), computed with
    /// one 2n-point FFT. The scale is 1/(n*32768): the standard's
    /// IMDCT scale (2/(2n)) yields samples in 16-bit PCM units
    /// ("the integer part of the output of the IMDCT can be used
    /// directly as a 16-bit PCM audio output"), and this decoder
    /// outputs float samples in [-1, 1].
    fn imdct_inplace(&mut self, c: usize, offset: usize, n: usize) {
        for k in 0..n {
            let x = self.spec[c][offset + k];
            let (sin, cos) = sin_cos(PI * k as f32 / (2.0 * n as f32));
            self.fft_re[k] = x * cos;
            self.fft_im[k] = x * sin;
        }
        for k in n..2 * n {
            self.fft_re[k] = 0.0;
            self.fft_im[k] = 0.0;
        }
        fft_positive(&mut self.fft_re[..2 * n], &mut self.fft_im[..2 * n]);
        let scale = 1.0 / (n as f32 * 32768.0);
        for m in 0..n {
            let (sin, cos) = sin_cos(PI * (m as f32 + 0.5) / (2.0 * n as f32));
            self.spec[c][offset + m] =
                scale * (cos * self.fft_re[m] - sin * self.fft_im[m]);
        }
    }

    /// Window + overlap-add channel `c` into output slot `slot`
    /// (0/1, interleaved in `out`), or discard it when `slot` is
    /// None (channels beyond the first two).
    fn render(&mut self, c: usize, slot: Option<usize>, out: &mut [f32]) {
        let sequence = self.chan[c].window_sequence;
        let shape = self.chan[c].window_shape;
        let prev_shape = match slot {
            Some(s) => self.prev_shape[s],
            None => shape,
        };
        if sequence == 2 {
            // Eight short windows, first starting at sample 448.
            self.tmp = [0.0; 2048];
            for w in 0..8usize {
                self.imdct_inplace(c, w * 128, 128);
                let left_shape = if w == 0 { prev_shape } else { shape };
                for i in 0..256usize {
                    let y = y_value(&self.spec[c][w * 128..w * 128 + 128], i);
                    let weight = if i < 128 {
                        self.win_short[left_shape as usize][i]
                    } else {
                        self.win_short[shape as usize][255 - i]
                    };
                    self.tmp[448 + w * 128 + i] += y * weight;
                }
            }
            if let Some(s) = slot {
                for i in 0..1024 {
                    out[i * 2 + s] = clean(self.tmp[i] + self.overlap[s][i]);
                    self.overlap[s][i] = clean(self.tmp[1024 + i]);
                }
                self.prev_shape[s] = shape;
            }
            return;
        }
        // Long-family windows.
        self.imdct_inplace(c, 0, 1024);
        // Rising half uses the previous frame's shape, falling half
        // this frame's; start/stop transitions slope with the short
        // window of the shape that borders the short windows.
        let slope_shape = if sequence == 1 { shape } else { prev_shape };
        if let Some(s) = slot {
            for i in 0..1024 {
                let y = y_value(&self.spec[c][..1024], i);
                let weight = long_window_value(
                    sequence,
                    i,
                    &self.win_long[prev_shape as usize],
                    &self.win_long[shape as usize],
                    &self.win_short[slope_shape as usize],
                );
                out[i * 2 + s] = clean(y * weight + self.overlap[s][i]);
            }
            for i in 0..1024 {
                let y = y_value(&self.spec[c][..1024], 1024 + i);
                let weight = long_window_value(
                    sequence,
                    1024 + i,
                    &self.win_long[prev_shape as usize],
                    &self.win_long[shape as usize],
                    &self.win_short[slope_shape as usize],
                );
                self.overlap[s][i] = clean(y * weight);
            }
            self.prev_shape[s] = shape;
        }
    }

    /// Decode one raw AAC frame (as stored in an MP4 sample) into
    /// stereo interleaved `f32` in `out` (needs room for 2048
    /// values). Returns samples per channel (1024). Mono is
    /// duplicated to both channels; channels beyond the first two
    /// are decoded and discarded.
    pub fn decode_frame(
        &mut self,
        data: &[u8],
        out: &mut [f32],
    ) -> Result<usize, &'static str> {
        if !self.configured {
            return Err("aac: not configured");
        }
        if out.len() < 2048 {
            return Err("aac: output buffer too small");
        }
        for v in out[..2048].iter_mut() {
            *v = 0.0;
        }
        let mut bits = Bits::new(data);
        let mut decoded = 0usize; // channels seen so far, stream order
        let mut elements = 0usize;
        while bits.remaining() >= 3 {
            elements += 1;
            if elements > 64 {
                return Err("aac: too many elements");
            }
            let id = bits.get(3)?;
            match id {
                7 => break, // ID_END
                6 => {
                    // ID_FIL: count bytes of extension payload
                    // (SBR/PS/fill data; ignored, see module docs).
                    let mut count = bits.get(4)? as usize;
                    if count == 15 {
                        count = 15 + bits.get(8)? as usize - 1;
                    }
                    bits.skip(count * 8)?;
                }
                4 => {
                    // ID_DSE: ancillary data.
                    bits.skip(4)?; // tag
                    let align = bits.get1()?;
                    let mut count = bits.get(8)? as usize;
                    if count == 255 {
                        count += bits.get(8)? as usize;
                    }
                    if align {
                        bits.align_byte();
                    }
                    bits.skip(count * 8)?;
                }
                5 => {
                    // ID_PCE: layout description, already known.
                    parse_pce(&mut bits)?;
                }
                2 => {
                    return Err("aac: coupling channel element is not supported");
                }
                0 | 3 => {
                    // ID_SCE / ID_LFE.
                    bits.skip(4)?; // tag
                    self.parse_channel(0, &mut bits, false)?;
                    self.process_single(0);
                    let slot = if decoded < 2 { Some(decoded) } else { None };
                    self.render(0, slot, out);
                    decoded += 1;
                }
                1 => {
                    // ID_CPE.
                    bits.skip(4)?; // tag
                    let common = bits.get1()?;
                    self.ms_used = [[false; MAX_SFB]; MAX_GROUPS];
                    if common {
                        self.parse_ics(0, &mut bits)?;
                        self.chan[1].window_sequence = self.chan[0].window_sequence;
                        self.chan[1].window_shape = self.chan[0].window_shape;
                        self.chan[1].max_sfb = self.chan[0].max_sfb;
                        self.chan[1].num_groups = self.chan[0].num_groups;
                        self.chan[1].group_len = self.chan[0].group_len;
                        match bits.get(2)? {
                            0 => {}
                            1 => {
                                for g in 0..self.chan[0].num_groups {
                                    for sfb in 0..self.chan[0].max_sfb {
                                        self.ms_used[g][sfb] = bits.get1()?;
                                    }
                                }
                            }
                            2 => {
                                for g in 0..self.chan[0].num_groups {
                                    for sfb in 0..self.chan[0].max_sfb {
                                        self.ms_used[g][sfb] = true;
                                    }
                                }
                            }
                            _ => return Err("aac: reserved ms_mask_present"),
                        }
                    }
                    self.parse_channel(0, &mut bits, common)?;
                    self.parse_channel(1, &mut bits, common)?;
                    self.process_pair(common);
                    for c in 0..2 {
                        let slot = if decoded + c < 2 {
                            Some(decoded + c)
                        } else {
                            None
                        };
                        self.render(c, slot, out);
                    }
                    decoded += 2;
                }
                _ => return Err("aac: invalid element id"),
            }
        }
        if decoded == 0 {
            return Err("aac: no audio channels in frame");
        }
        if decoded == 1 {
            for i in 0..1024 {
                out[i * 2 + 1] = out[i * 2];
            }
        }
        Ok(1024)
    }
}

fn clean(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Time sample `n` (0..2N) of the IMDCT whose DCT-IV values are `d`
/// (length N), by the symmetry of the transform kernel.
fn y_value(d: &[f32], n: usize) -> f32 {
    let big_n = d.len();
    if n < big_n / 2 {
        d[n + big_n / 2]
    } else if n < 3 * big_n / 2 {
        -d[3 * big_n / 2 - 1 - n]
    } else {
        -d[n - 3 * big_n / 2]
    }
}

/// Window weight at position `n` (0..2048) of a long-family window.
/// `rising_prev`/`rising` are the rising halves (1024 values) of the
/// previous/this frame's window shape; `slope` is the rising half
/// (128 values) of the short window used in start/stop transitions.
fn long_window_value(
    sequence: u8,
    n: usize,
    rising_prev: &[f32],
    rising: &[f32],
    slope: &[f32],
) -> f32 {
    match sequence {
        1 => {
            // LONG_START: long rise, flat, short fall, silence.
            if n < 1024 {
                rising_prev[n]
            } else if n < 1472 {
                1.0
            } else if n < 1600 {
                slope[1599 - n]
            } else {
                0.0
            }
        }
        3 => {
            // LONG_STOP: silence, short rise, flat, long fall.
            if n < 448 {
                0.0
            } else if n < 576 {
                slope[n - 448]
            } else if n < 1024 {
                1.0
            } else {
                rising[2047 - n]
            }
        }
        _ => {
            // ONLY_LONG.
            if n < 1024 {
                rising_prev[n]
            } else {
                rising[2047 - n]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::boxed::Box;
    use std::vec::Vec;

    fn decoder(asc: &[u8]) -> Box<AacDecoder> {
        let mut dec = Box::new(AacDecoder::new());
        dec.configure(asc).expect("configure");
        dec
    }

    #[test]
    fn configure_lc_rates_and_channels() {
        // AAC-LC, 44.1 kHz, stereo: 00010 0100 0010 000
        let dec = decoder(&[0x12, 0x10]);
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.channels(), 2);
        assert_eq!(dec.frame_samples(), 1024);
        // AAC-LC, 48 kHz, mono: 00010 0011 0001 000
        let dec = decoder(&[0x11, 0x88]);
        assert_eq!(dec.sample_rate(), 48000);
        assert_eq!(dec.channels(), 1);
        // AAC-LC, 44.1 kHz, 5.1 (config 6): 00010 0100 0110 000
        let dec = decoder(&[0x12, 0x30]);
        assert_eq!(dec.channels(), 6);
    }

    #[test]
    fn configure_rejects_unsupported() {
        let mut dec = Box::new(AacDecoder::new());
        // SBR (object type 5): 00101 0100 0010 ...
        assert!(dec.configure(&[0x2b, 0x92, 0x08, 0x00]).is_err());
        // Main profile (object type 1).
        assert!(dec.configure(&[0x0a, 0x10]).is_err());
        // 960-sample frame flag set.
        assert!(dec.configure(&[0x12, 0x14]).is_err());
        // Truncated / empty.
        assert!(dec.configure(&[]).is_err());
        assert!(dec.configure(&[0x12]).is_err());
        // Reserved sampling index 13.
        assert!(dec.configure(&[0x16, 0x90]).is_err());
    }

    #[test]
    fn huffman_books_are_complete_prefix_codes() {
        fn check(codes: &[u32], lens: &[u8]) {
            assert_eq!(codes.len(), lens.len());
            let mut kraft = 0.0f64;
            for i in 0..codes.len() {
                assert!(lens[i] >= 1 && lens[i] <= 19);
                assert_eq!(codes[i] >> lens[i], 0, "codeword wider than length");
                kraft += 2.0f64.powi(-(lens[i] as i32));
                for j in 0..codes.len() {
                    if i != j && lens[i] <= lens[j] {
                        assert_ne!(
                            codes[j] >> (lens[j] - lens[i]),
                            codes[i],
                            "prefix conflict {i} {j}"
                        );
                    }
                }
            }
            assert!((kraft - 1.0).abs() < 1e-12, "kraft sum {kraft}");
        }
        check(&SF_CODES, &SF_LENS);
        for book in 0..11 {
            check(SPEC_CODES[book], SPEC_LENS[book]);
        }
    }

    #[test]
    fn windows_are_power_complementary() {
        for shape in [0u8, 1] {
            for n in [128usize, 1024] {
                let mut w = std::vec![0.0f32; n];
                window_half(shape, &mut w);
                for i in 0..n {
                    // Rising half squared + falling half squared = 1.
                    let p = w[i] * w[i] + w[n - 1 - i] * w[n - 1 - i];
                    assert!((p - 1.0).abs() < 1e-5, "shape {shape} n {n} i {i} p {p}");
                }
            }
        }
    }

    #[test]
    fn imdct_matches_definition() {
        // Deterministic pseudo-random spectrum, long and short.
        let mut dec = Box::new(AacDecoder::new());
        for &n in &[128usize, 1024] {
            let mut state = 0x1234_5678u32;
            let mut spec = std::vec![0.0f32; n];
            for v in spec.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (state >> 8) as f32 / 8388608.0 - 1.0;
            }
            dec.spec[0][..n].copy_from_slice(&spec);
            dec.imdct_inplace(0, 0, n);
            for m in 0..2 * n {
                // Direct IMDCT definition, scale 1/(n*32768) (see
                // imdct_inplace for the 16-bit-units convention).
                let mut acc = 0.0f64;
                for k in 0..n {
                    acc += spec[k] as f64
                        * (core::f64::consts::PI / n as f64
                            * (m as f64 + 0.5 + n as f64 / 2.0)
                            * (k as f64 + 0.5))
                            .cos();
                }
                let expected = (acc / (n as f64 * 32768.0)) as f32;
                let got = y_value(&dec.spec[0][..n], m);
                assert!(
                    (got - expected).abs() < 1e-7,
                    "n {n} m {m} got {got} expected {expected}"
                );
            }
        }
    }

    /// Hand-built raw frame: one SCE, long sine window, max_sfb = 0
    /// (silence), then ID_END.
    fn silence_frame() -> Vec<u8> {
        // Bits: id_SCE=000, tag=0000, global_gain=0 (8),
        // ics: reserved 0, sequence 00, shape 0, max_sfb 000000,
        // predictor 0, pulse 0, tns 0, gain 0, id_END=111, padding.
        let mut bits: Vec<bool> = Vec::new();
        let push = |value: u32, count: u32, bits: &mut Vec<bool>| {
            for i in (0..count).rev() {
                bits.push(value & (1 << i) != 0);
            }
        };
        push(0, 3, &mut bits); // SCE
        push(0, 4, &mut bits); // tag
        push(0, 8, &mut bits); // global gain
        push(0, 1 + 2 + 1 + 6 + 1, &mut bits); // ics_info, max_sfb 0
        push(0, 3, &mut bits); // pulse/tns/gain absent
        push(7, 3, &mut bits); // END
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .fold(0u8, |acc, &b| (acc << 1) | b as u8)
            })
            .collect()
    }

    #[test]
    fn silence_sce_decodes_to_silence() {
        let mut dec = decoder(&[0x11, 0x88]); // 48 kHz mono
        let frame = silence_frame();
        let mut out = [1.0f32; 2048];
        let n = dec.decode_frame(&frame, &mut out).expect("decode");
        assert_eq!(n, 1024);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fill_and_dse_elements_are_skipped() {
        // Silence SCE frame with a fill element and a DSE inserted
        // before ID_END, built at the bit level.
        let mut bits: Vec<bool> = Vec::new();
        let push = |value: u32, count: u32, bits: &mut Vec<bool>| {
            for i in (0..count).rev() {
                bits.push(value & (1 << i) != 0);
            }
        };
        push(0, 3, &mut bits);
        push(0, 4, &mut bits);
        push(0, 8, &mut bits);
        push(0, 11, &mut bits);
        push(0, 3, &mut bits);
        // FIL: id 110, count 3, three payload bytes.
        push(6, 3, &mut bits);
        push(3, 4, &mut bits);
        push(0xa5, 8, &mut bits);
        push(0x5a, 8, &mut bits);
        push(0xff, 8, &mut bits);
        // DSE: id 100, tag 0000, align 0, count 2, two bytes.
        push(4, 3, &mut bits);
        push(0, 4, &mut bits);
        push(0, 1, &mut bits);
        push(2, 8, &mut bits);
        push(0x12, 8, &mut bits);
        push(0x34, 8, &mut bits);
        push(7, 3, &mut bits);
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        let frame: Vec<u8> = bits
            .chunks(8)
            .map(|chunk| chunk.iter().fold(0u8, |acc, &b| (acc << 1) | b as u8))
            .collect();
        let mut dec = decoder(&[0x11, 0x88]);
        let mut out = [1.0f32; 2048];
        assert_eq!(dec.decode_frame(&frame, &mut out).expect("decode"), 1024);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// Hand-built SCE frame, one coded band (book 5, scalefactor
    /// 100) whose first pair is `first_idx`, optionally with one
    /// pulse of amplitude `pulse_amp` on coefficient 0.
    fn pulse_frame(first_idx: usize, pulse_amp: Option<u32>) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        let push = |value: u32, count: u32, bits: &mut Vec<bool>| {
            for i in (0..count).rev() {
                bits.push(value & (1 << i) != 0);
            }
        };
        push(0, 3, &mut bits); // SCE
        push(0, 4, &mut bits); // tag
        push(100, 8, &mut bits); // global gain
        push(0, 1 + 2 + 1, &mut bits); // ics reserved/sequence/shape
        push(1, 6, &mut bits); // max_sfb = 1
        push(0, 1, &mut bits); // predictor absent
        push(5, 4, &mut bits); // section codebook 5
        push(1, 5, &mut bits); // section length 1
        push(SF_CODES[60], SF_LENS[60] as u32, &mut bits); // sf diff 0
        match pulse_amp {
            Some(amp) => {
                push(1, 1, &mut bits); // pulse present
                push(0, 2, &mut bits); // one pulse
                push(0, 6, &mut bits); // start band 0
                push(0, 5, &mut bits); // offset 0
                push(amp, 4, &mut bits);
            }
            None => push(0, 1, &mut bits),
        }
        push(0, 2, &mut bits); // tns/gain absent
        // Band 0 is 4 coefficients: two book-5 pairs.
        push(
            SPEC_CODES[4][first_idx],
            SPEC_LENS[4][first_idx] as u32,
            &mut bits,
        );
        push(SPEC_CODES[4][40], SPEC_LENS[4][40] as u32, &mut bits); // (0,0)
        push(7, 3, &mut bits); // END
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        bits.chunks(8)
            .map(|chunk| chunk.iter().fold(0u8, |acc, &b| (acc << 1) | b as u8))
            .collect()
    }

    #[test]
    fn pulse_data_adds_away_from_zero() {
        // Book-5 pair index 49 is (1, 0); index 40 is (0, 0).
        let decode = |frame: &[u8]| {
            let mut dec = decoder(&[0x11, 0x88]); // 48 kHz mono
            let mut out = [0.0f32; 2048];
            dec.decode_frame(frame, &mut out).expect("decode");
            out
        };
        let plain = decode(&pulse_frame(49, None));
        assert!(plain.iter().any(|&v| v != 0.0));
        // Pulse amplitude 3 on q=1 gives q=4: PCM scales by 4^(4/3).
        let pulsed = decode(&pulse_frame(49, Some(3)));
        let ratio = 4.0f32.powf(4.0 / 3.0);
        for i in 0..2048 {
            assert!(
                (pulsed[i] - plain[i] * ratio).abs() < 1e-6,
                "i {i} pulsed {} plain {}",
                pulsed[i],
                plain[i]
            );
        }
        // Pulse amplitude 2 on q=0 gives q=-2: PCM is the plain
        // output scaled by -2^(4/3).
        let zero_pulsed = decode(&pulse_frame(40, Some(2)));
        let ratio = -2.0f32.powf(4.0 / 3.0);
        for i in 0..2048 {
            assert!((zero_pulsed[i] - plain[i] * ratio).abs() < 1e-6, "i {i}");
        }
    }

    #[test]
    fn corrupt_input_never_panics() {
        let mut dec = decoder(&[0x12, 0x10]); // 44.1 kHz stereo
        let mut out = [0.0f32; 2048];
        // Empty and tiny inputs.
        assert!(dec.decode_frame(&[], &mut out).is_err());
        assert!(dec.decode_frame(&[0xff], &mut out).is_err());
        // Deterministic pseudo-random garbage of many lengths: must
        // return (Ok or Err), never panic or hang.
        let mut state = 0xdead_beefu32;
        for len in [2usize, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377] {
            for _ in 0..40 {
                let mut frame = std::vec![0u8; len];
                for b in frame.iter_mut() {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (state >> 24) as u8;
                }
                let _ = dec.decode_frame(&frame, &mut out);
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
        // All-ones and all-zero frames.
        let _ = dec.decode_frame(&[0xff; 512], &mut out);
        let _ = dec.decode_frame(&[0x00; 512], &mut out);
        // Too-small output buffer.
        let mut small = [0.0f32; 100];
        assert!(dec.decode_frame(&silence_frame(), &mut small).is_err());
    }

    #[test]
    fn reset_keeps_configuration() {
        let mut dec = decoder(&[0x12, 0x10]);
        dec.reset();
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.channels(), 2);
        let mut out = [0.0f32; 2048];
        assert_eq!(
            dec.decode_frame(&silence_frame(), &mut out).expect("decode"),
            1024
        );
    }
}
