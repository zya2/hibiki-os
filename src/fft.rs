//! From-scratch radix-2 FFT for the spectrum display, plus log-band
//! reduction. Fed with the actual PCM being played.

use crate::mp3::sin_cos;

pub const FFT_SIZE: usize = 1024;
pub const BANDS: usize = 32;

/// Compute magnitudes (0..~1) for BANDS log-spaced bands from mono
/// samples at `sample_rate`. `samples` should hold FFT_SIZE values;
/// shorter input is zero-padded.
pub fn spectrum_bands(samples: &[f32], sample_rate: u32, out: &mut [f32; BANDS]) {
    let mut re = [0f32; FFT_SIZE];
    let mut im = [0f32; FFT_SIZE];
    let n = samples.len().min(FFT_SIZE);
    // Hann window, computed once (sin_cos per sample per frame was a
    // measurable frame cost in emulation).
    static mut HANN: [f32; FFT_SIZE] = [0.0; FFT_SIZE];
    static mut HANN_READY: bool = false;
    unsafe {
        if !HANN_READY {
            for i in 0..FFT_SIZE {
                HANN[i] = 0.5
                    - 0.5 * sin_cos(2.0 * core::f32::consts::PI * i as f32 / (FFT_SIZE - 1) as f32).1;
            }
            HANN_READY = true;
        }
        for i in 0..n {
            re[i] = samples[i] * HANN[i];
        }
    }
    fft(&mut re, &mut im);
    // log bands from 40 Hz to Nyquist
    let nyquist = sample_rate as f32 / 2.0;
    let f_min = 40.0f32;
    let ratio = nyquist / f_min;
    for b in 0..BANDS {
        let f0 = f_min * powf_approx(ratio, b as f32 / BANDS as f32);
        let f1 = f_min * powf_approx(ratio, (b + 1) as f32 / BANDS as f32);
        let bin0 = ((f0 / sample_rate as f32) * FFT_SIZE as f32) as usize;
        let bin1 = (((f1 / sample_rate as f32) * FFT_SIZE as f32) as usize).max(bin0 + 1);
        let mut peak = 0f32;
        for bin in bin0..bin1.min(FFT_SIZE / 2) {
            let mag = crate::mp3::sqrt_newton(re[bin] * re[bin] + im[bin] * im[bin]) / (FFT_SIZE as f32 / 4.0);
            if mag > peak {
                peak = mag;
            }
        }
        out[b] = peak;
    }
}

fn powf_approx(base: f32, exp: f32) -> f32 {
    // exp2(exp * log2(base)) via repeated squaring on fractional bits
    let mut result = 1.0f32;
    let mut b = base;
    let mut e = exp;
    // integer part
    while e >= 1.0 {
        result *= b;
        e -= 1.0;
    }
    // fractional part by successive square roots
    let mut root = sqrt_chain(b);
    let mut frac = e;
    for _ in 0..12 {
        frac *= 2.0;
        if frac >= 1.0 {
            result *= root;
            frac -= 1.0;
        }
        root = crate::mp3::sqrt_newton(root);
    }
    result
}

fn sqrt_chain(x: f32) -> f32 {
    crate::mp3::sqrt_newton(x)
}

fn fft(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE]) {
    // bit reversal
    let mut j = 0usize;
    for i in 1..FFT_SIZE {
        let mut bit = FFT_SIZE >> 1;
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
    while len <= FFT_SIZE {
        let ang = -2.0 * core::f32::consts::PI / len as f32;
        let (wlen_sin, wlen_cos) = sin_cos(ang);
        for i in (0..FFT_SIZE).step_by(len) {
            let (mut w_re, mut w_im) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                let v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + len / 2] = u_re - v_re;
                im[i + k + len / 2] = u_im - v_im;
                let next_re = w_re * wlen_cos - w_im * wlen_sin;
                w_im = w_re * wlen_sin + w_im * wlen_cos;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectrum_finds_tone_band() {
        let mut samples = [0f32; FFT_SIZE];
        for i in 0..FFT_SIZE {
            samples[i] = (i as f32 / 48000.0 * 1000.0 * 6.2831855).sin() * 0.8;
        }
        let mut bands = [0f32; BANDS];
        spectrum_bands(&samples, 48000, &mut bands);
        let (peak_band, _) = bands
            .iter()
            .enumerate()
            .fold((0usize, 0f32), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        // 1000 Hz in log bands 40..24000 over 32 bands:
        // ln(1000/40)/ln(600) * 32 = 16.1
        assert!((14..=18).contains(&peak_band), "peak_band={peak_band}");
        assert!(bands[peak_band] > 0.3);
    }
}
