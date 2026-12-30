//! From-scratch sample-rate converter to the HDA output rate
//! (48 kHz): Catmull-Rom cubic interpolation with a gentle one-pole
//! low-pass when downsampling. Streaming, fixed state.

pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    /// Position within the input stream, in input frames (fractional).
    phase: f64,
    /// Last 4 input frames (stereo), oldest first.
    hist: [[f32; 2]; 4],
    hist_len: usize,
    lp: [f32; 2],
    lp_alpha: f32,
    flush_pads: usize,
}

impl Resampler {
    pub fn new() -> Self {
        Self {
            in_rate: 48000,
            out_rate: 48000,
            phase: 0.0,
            hist: [[0.0; 2]; 4],
            hist_len: 0,
            lp: [0.0; 2],
            lp_alpha: 1.0,
            flush_pads: 0,
        }
    }

    pub fn reset(&mut self, in_rate: u32, out_rate: u32) {
        self.in_rate = in_rate.max(1);
        self.out_rate = out_rate.max(1);
        self.phase = 0.0;
        self.hist = [[0.0; 2]; 4];
        self.hist_len = 0;
        self.flush_pads = 0;
        self.lp = [0.0; 2];
        // one-pole cutoff near out Nyquist when downsampling
        self.lp_alpha = if in_rate > out_rate {
            let ratio = out_rate as f32 / in_rate as f32;
            (ratio * 1.6).min(1.0)
        } else {
            1.0
        };
    }

    pub fn is_identity(&self) -> bool {
        self.in_rate == self.out_rate
    }

    fn push_hist(&mut self, frame: [f32; 2]) {
        let mut f = frame;
        if self.lp_alpha < 1.0 {
            for ch in 0..2 {
                self.lp[ch] += self.lp_alpha * (f[ch] - self.lp[ch]);
                f[ch] = self.lp[ch];
            }
        }
        if self.hist_len < 4 {
            self.hist[self.hist_len] = f;
            self.hist_len += 1;
        } else {
            self.hist.copy_within(1..4, 0);
            self.hist[3] = f;
        }
    }

    /// Feed input frames and write resampled stereo frames to `out`.
    /// Returns (input frames consumed, output frames written). Call
    /// repeatedly; when input is exhausted pass `flush=true` once with
    /// empty input to drain the tail.
    pub fn process(
        &mut self,
        input: &[f32],
        out: &mut [f32],
        flush: bool,
    ) -> (usize, usize) {
        if self.is_identity() {
            let n = (input.len() / 2).min(out.len() / 2);
            out[..n * 2].copy_from_slice(&input[..n * 2]);
            return (n, n);
        }
        let step = self.in_rate as f64 / self.out_rate as f64;
        let in_frames = input.len() / 2;
        let out_cap = out.len() / 2;
        let mut consumed = 0usize;
        let mut written = 0usize;
        // Prime history: [zero, f0, f1, f2], phase 0 == f0.
        if self.hist_len == 0 && in_frames > 0 {
            self.push_hist([0.0, 0.0]);
        }
        while self.hist_len < 4 && consumed < in_frames {
            self.push_hist([input[consumed * 2], input[consumed * 2 + 1]]);
            consumed += 1;
        }
        if consumed > 0 {
            self.flush_pads = 0;
        }
        loop {
            if written >= out_cap {
                break;
            }
            // phase is relative to hist[1] (the frame we interpolate from)
            if self.phase >= 1.0 {
                if consumed < in_frames {
                    self.push_hist([input[consumed * 2], input[consumed * 2 + 1]]);
                    consumed += 1;
                    self.phase -= 1.0;
                    continue;
                } else if flush && self.hist_len > 0 && self.flush_pads < 4 {
                    // pad with last frame to drain the tail
                    let last = self.hist[self.hist_len - 1];
                    self.push_hist(last);
                    self.flush_pads += 1;
                    self.phase -= 1.0;
                    continue;
                } else {
                    break;
                }
            }
            if self.hist_len < 4 {
                break;
            }
            let t = self.phase as f32;
            for ch in 0..2 {
                let p0 = self.hist[0][ch];
                let p1 = self.hist[1][ch];
                let p2 = self.hist[2][ch];
                let p3 = self.hist[3][ch];
                // Catmull-Rom
                let v = 0.5
                    * ((2.0 * p1)
                        + (-p0 + p2) * t
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t);
                out[written * 2 + ch] = v;
            }
            written += 1;
            self.phase += step;
        }
        (consumed, written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    #[test]
    fn resample_44100_to_48000_keeps_pitch_and_length() {
        let mut rs = Resampler::new();
        rs.reset(44100, 48000);
        let input: Vec<f32> = (0..44100)
            .flat_map(|i| {
                let s = (i as f32 / 44100.0 * 440.0 * 6.2831855).sin() * 0.5;
                [s, s]
            })
            .collect();
        let mut out = std::vec![0f32; 48000 * 2 + 8192];
        let mut consumed = 0usize;
        let mut written = 0usize;
        loop {
            let (c, w) = rs.process(&input[consumed * 2..], &mut out[written * 2..], false);
            consumed += c;
            written += w;
            if c == 0 && w == 0 {
                break;
            }
        }
        let (_, w) = rs.process(&[], &mut out[written * 2..], true);
        written += w;
        // about one second out
        assert!((written as i32 - 48000).abs() < 200, "written={written}");
        // zero crossings ~ 880 per second
        let mut zc = 0;
        for i in 1..written {
            if out[(i - 1) * 2] <= 0.0 && out[i * 2] > 0.0 {
                zc += 1;
            }
        }
        assert!((zc as i32 - 440).abs() <= 3, "zc={zc}");
        let rms = (out[..written * 2].iter().map(|x| x * x).sum::<f32>() / (written * 2) as f32).sqrt();
        assert!((rms - 0.3536).abs() < 0.02, "rms={rms}");
    }

    #[test]
    fn resample_downsample_96000() {
        let mut rs = Resampler::new();
        rs.reset(96000, 48000);
        let input: Vec<f32> = (0..96000)
            .flat_map(|i| {
                let s = (i as f32 / 96000.0 * 1000.0 * 6.2831855).sin() * 0.5;
                [s, s]
            })
            .collect();
        let mut out = std::vec![0f32; 48000 * 2 + 8192];
        let mut consumed = 0usize;
        let mut written = 0usize;
        loop {
            let (c, w) = rs.process(&input[consumed * 2..], &mut out[written * 2..], false);
            consumed += c;
            written += w;
            if c == 0 && w == 0 {
                break;
            }
        }
        assert!((written as i32 - 48000).abs() < 200, "written={written}");
    }
}
