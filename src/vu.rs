//! Analog needle VU meter model (host-testable, no_std, from scratch).
//!
//! The needle is a damped torsional oscillator driven by the actual
//! output level (post master volume, post limiter), following classic
//! VU ballistics: with a steady 0 VU tone applied from rest the needle
//! reaches ~99% of its final deflection in about 300 ms with only a
//! slight overshoot, and falls back with the same natural decay. The
//! physics is integrated in fixed sub-steps, so the motion stays
//! correct and smooth even when the frame rate drops (emulation).
//!
//! Scale: deflection is linear in voltage, like a real VU meter.
//! 0 VU is a sine whose peak amplitude is [`REF_PEAK`] at the output;
//! the marks -20/-10/-7/-5/-3/-1/0/+3 VU sit at 10^(-dB/20) of that.
//! The red zone starts at 0 VU. The peak lamp lights when the true
//! sample peak approaches the limiter ceiling.

/// Output sine peak amplitude that reads exactly 0 VU.
pub const REF_PEAK: f32 = 0.25;
/// Sample peak at/above which the peak lamp lights.
pub const PEAK_LAMP_THRESHOLD: f32 = 0.70;
/// Deflection (in units of 0 VU voltage) at the right-hand stop.
pub const FULL_DEFLECTION: f32 = 1.5;
/// Needle angle at rest (degrees from vertical, negative = left).
pub const REST_ANGLE_DEG: f32 = -50.0;
/// Needle angle at the right-hand stop.
pub const MAX_ANGLE_DEG: f32 = 50.0;

/// Scale marks: (label, deflection in 0 VU voltage units).
/// 10^(-20/20)=0.1, 10^(-10/20)=0.316, ... 10^(3/20)=1.413.
pub const MARKS: [(&str, f32); 8] = [
    ("-20", 0.100_000),
    ("-10", 0.316_228),
    ("-7", 0.446_684),
    ("-5", 0.562_341),
    ("-3", 0.707_946),
    ("-1", 0.891_251),
    ("0", 1.000_000),
    ("+3", 1.412_538),
];

/// Minor ticks between the labelled marks (deflection units):
/// -15, -6, -4, -2, +1, +2 VU.
pub const MINOR_MARKS: [f32; 6] = [0.177_828, 0.501_187, 0.630_957, 0.794_328, 1.122_018, 1.258_925];

/// Deflection -> needle angle in degrees from vertical.
pub fn deflection_angle_deg(deflection: f32) -> f32 {
    let t = (deflection / FULL_DEFLECTION).clamp(-0.02, 1.02);
    REST_ANGLE_DEG + (MAX_ANGLE_DEG - REST_ANGLE_DEG) * t
}

/// RMS level -> steady-state deflection target.
/// A sine with RMS `r` has peak `r*sqrt(2)`; 0 VU is peak = REF_PEAK.
pub fn rms_to_deflection(rms: f32) -> f32 {
    (rms.max(0.0) * core::f32::consts::SQRT_2 / REF_PEAK).clamp(0.0, 1.55)
}

/// Sine/cosine of an angle in degrees (own Taylor series, no libm).
/// Quadrant reduction keeps the argument within +/-45 degrees, where
/// the series is accurate to well under 1e-5.
pub fn sin_cos_deg(deg: f32) -> (f32, f32) {
    let mut d = deg % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    // Fold into [-90, 90], remembering the cosine sign flip.
    let mut cos_sign = 1.0f32;
    if d > 90.0 {
        d = 180.0 - d;
        cos_sign = -1.0;
    } else if d < -90.0 {
        d = -180.0 - d;
        cos_sign = -1.0;
    }
    let sin_small = |rad: f32| {
        let r2 = rad * rad;
        rad * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 / 362_880.0))))
    };
    let cos_small = |rad: f32| {
        let r2 = rad * rad;
        1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 / 40_320.0)))
    };
    let rad = d * (core::f32::consts::PI / 180.0);
    if d.abs() <= 45.0 {
        (sin_small(rad), cos_sign * cos_small(rad))
    } else {
        // Use the complementary angle for accuracy near +/-90.
        let comp = (90.0 - d.abs()) * (core::f32::consts::PI / 180.0);
        let s = cos_small(comp);
        (if d < 0.0 { -s } else { s }, cos_sign * sin_small(comp))
    }
}

/// One channel of needle VU meter.
#[derive(Clone, Copy)]
pub struct VuMeter {
    /// Needle deflection in 0 VU voltage units (0 = rest, 1 = 0 VU).
    pub pos: f32,
    /// Needle angular velocity (deflection units per second).
    pub vel: f32,
    /// Peak lamp brightness 0..1.
    pub lamp: f32,
    lamp_hold: f32,
}

impl VuMeter {
    pub const fn new() -> Self {
        Self { pos: 0.0, vel: 0.0, lamp: 0.0, lamp_hold: 0.0 }
    }

    /// Advance the needle by `dt` seconds toward the level implied by
    /// `rms` (actual output RMS over the interval), and update the
    /// peak lamp from the true sample `peak` over the interval.
    pub fn update(&mut self, dt: f32, rms: f32, peak: f32) {
        let dt = dt.clamp(0.0, 0.5);
        if dt <= 0.0 {
            return;
        }
        let target = rms_to_deflection(rms);
        // Damped oscillator tuned to VU ballistics: omega = 16.5 rad/s,
        // zeta = 0.82 -> ~99% of final deflection in ~300 ms, overshoot
        // under 1%, natural fall. Sub-stepped at 240 Hz so a slow frame
        // (250 ms under emulation) integrates the same as many fast ones.
        let omega = 16.5f32;
        let zeta = 0.82f32;
        let steps = ((dt * 240.0) as u32 + 1).min(240);
        let h = dt / steps as f32;
        for _ in 0..steps {
            let acc = omega * omega * (target - self.pos) - 2.0 * zeta * omega * self.vel;
            self.vel += acc * h;
            self.pos += self.vel * h;
            // Mechanical end stops with a soft bounce.
            if self.pos < -0.015 {
                self.pos = -0.015;
                if self.vel < 0.0 {
                    self.vel = -self.vel * 0.25;
                }
            } else if self.pos > 1.52 {
                self.pos = 1.52;
                if self.vel > 0.0 {
                    self.vel = -self.vel * 0.25;
                }
            }
        }
        // Peak lamp: instant on, hold, then fade like a real lamp/LED.
        if peak >= PEAK_LAMP_THRESHOLD {
            self.lamp = 1.0;
            self.lamp_hold = 0.45;
        } else if self.lamp_hold > 0.0 {
            self.lamp_hold -= dt;
        } else {
            self.lamp = (self.lamp - dt * 2.5).max(0.0);
        }
    }

    /// Current needle angle in degrees from vertical.
    pub fn angle_deg(&self) -> f32 {
        deflection_angle_deg(self.pos)
    }
}

impl Default for VuMeter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_for_deflection(d: f32) -> f32 {
        d * REF_PEAK / core::f32::consts::SQRT_2
    }

    #[test]
    fn scale_marks_are_voltage_linear() {
        // -20 VU is 1/10 the voltage of 0 VU, +3 VU is ~1.413x.
        assert!((MARKS[0].1 - 0.1).abs() < 1e-6);
        assert!((MARKS[6].1 - 1.0).abs() < 1e-6);
        assert!((MARKS[7].1 - 1.412_538).abs() < 1e-5);
        // Angles strictly increase along the scale; 0 VU sits in the
        // right portion of the sweep, rest is at the left stop.
        let mut prev = deflection_angle_deg(0.0);
        assert!((prev - REST_ANGLE_DEG).abs() < 0.01);
        for (_, d) in MARKS {
            let a = deflection_angle_deg(d);
            assert!(a > prev, "angle not increasing at {d}");
            prev = a;
        }
        let zero_vu = deflection_angle_deg(1.0);
        assert!(zero_vu > 10.0 && zero_vu < 20.0, "0VU angle {zero_vu}");
        assert!(deflection_angle_deg(1.412_538) < MAX_ANGLE_DEG);
    }

    #[test]
    fn rms_calibration() {
        // Sine peaking at REF_PEAK (RMS = REF_PEAK/sqrt2) reads 0 VU.
        let d = rms_to_deflection(REF_PEAK / core::f32::consts::SQRT_2);
        assert!((d - 1.0).abs() < 1e-5, "{d}");
        // 20 dB below that reads -20 VU (deflection 0.1).
        let d = rms_to_deflection(REF_PEAK / core::f32::consts::SQRT_2 / 10.0);
        assert!((d - 0.1).abs() < 1e-5, "{d}");
        assert_eq!(rms_to_deflection(0.0), 0.0);
        assert_eq!(rms_to_deflection(-1.0), 0.0);
    }

    #[test]
    fn ballistics_rise_300ms_slight_overshoot() {
        // Classic VU spec: steady 0 VU from rest -> 99% in ~300 ms,
        // overshoot only a percent or so.
        let mut vu = VuMeter::new();
        let rms = rms_for_deflection(1.0);
        let dt = 1.0 / 60.0;
        let mut max_pos = 0.0f32;
        for _ in 0..18 {
            // 18 frames at 60 fps = 300 ms
            vu.update(dt, rms, 0.25);
            max_pos = max_pos.max(vu.pos);
        }
        assert!(vu.pos > 0.96 && vu.pos < 1.03, "at 300ms pos={}", vu.pos);
        for _ in 0..60 {
            vu.update(dt, rms, 0.25);
            max_pos = max_pos.max(vu.pos);
        }
        assert!(max_pos < 1.03, "overshoot too big: {max_pos}");
        assert!((vu.pos - 1.0).abs() < 0.01, "settled pos={}", vu.pos);
    }

    #[test]
    fn ballistics_fall_and_rest_return() {
        let mut vu = VuMeter::new();
        let rms = rms_for_deflection(1.0);
        for _ in 0..120 {
            vu.update(1.0 / 60.0, rms, 0.25);
        }
        assert!((vu.pos - 1.0).abs() < 0.02);
        // Signal stops: needle falls naturally, near rest by ~600 ms,
        // fully back (quietly, no big undershoot) within a second.
        let mut min_pos = 1.0f32;
        for _ in 0..36 {
            vu.update(1.0 / 60.0, 0.0, 0.0);
            min_pos = min_pos.min(vu.pos);
        }
        assert!(vu.pos < 0.05, "600ms after stop pos={}", vu.pos);
        for _ in 0..60 {
            vu.update(1.0 / 60.0, 0.0, 0.0);
            min_pos = min_pos.min(vu.pos);
        }
        assert!(vu.pos.abs() < 0.005, "rest pos={}", vu.pos);
        assert!(min_pos > -0.02, "undershoot {min_pos}");
    }

    #[test]
    fn low_frame_rate_matches_high_frame_rate() {
        // One 250 ms frame (slow emulation) must land where fifteen
        // 60 fps frames land: time-based physics, no judder/slow-mo.
        let rms = rms_for_deflection(0.8);
        let mut slow = VuMeter::new();
        slow.update(0.25, rms, 0.2);
        let mut fast = VuMeter::new();
        for _ in 0..15 {
            fast.update(1.0 / 60.0, rms, 0.2);
        }
        assert!((slow.pos - fast.pos).abs() < 0.02, "{} vs {}", slow.pos, fast.pos);
        assert!((slow.vel - fast.vel).abs() < 0.1, "{} vs {}", slow.vel, fast.vel);
    }

    #[test]
    fn peak_lamp_threshold_hold_and_fade() {
        let mut vu = VuMeter::new();
        vu.update(1.0 / 60.0, 0.1, PEAK_LAMP_THRESHOLD - 0.01);
        assert_eq!(vu.lamp, 0.0, "lamp must stay off below threshold");
        vu.update(1.0 / 60.0, 0.1, PEAK_LAMP_THRESHOLD);
        assert_eq!(vu.lamp, 1.0, "lamp lights at threshold");
        // Holds for a while after the peak passes...
        for _ in 0..12 {
            vu.update(1.0 / 60.0, 0.1, 0.1);
        }
        assert_eq!(vu.lamp, 1.0, "lamp holds");
        // ...then fades out completely.
        for _ in 0..120 {
            vu.update(1.0 / 60.0, 0.1, 0.1);
        }
        assert_eq!(vu.lamp, 0.0, "lamp fades out");
    }

    #[test]
    fn sin_cos_deg_accuracy() {
        for (deg, s, c) in [
            (0.0f32, 0.0f32, 1.0f32),
            (30.0, 0.5, 0.866_025),
            (-43.0, -0.682_0, 0.731_4),
            (43.0, 0.682_0, 0.731_4),
            (90.0, 1.0, 0.0),
        ] {
            let (sin, cos) = sin_cos_deg(deg);
            assert!((sin - s).abs() < 0.002, "sin({deg})={sin}");
            assert!((cos - c).abs() < 0.002, "cos({deg})={cos}");
        }
    }
}
