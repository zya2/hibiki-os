//! Easing and spring animation helpers (host-testable, no_std).
//!
//! One consistent motion language for the whole OS: ease-out cubic for
//! transitions, critically-damped-ish springs for sliders / Dock items so
//! values glide and can be interrupted and reversed at any moment without
//! jumping.

pub fn clamp01(x: f32) -> f32 {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

pub fn ease_out_cubic(x: f32) -> f32 {
    let t = 1.0 - clamp01(x);
    1.0 - t * t * t
}

pub fn smoothstep(x: f32) -> f32 {
    let t = clamp01(x);
    t * t * (3.0 - 2.0 * t)
}

pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// A spring-driven scalar. `step` is stable for the frame times we use
/// (sub-stepped internally), and retargeting mid-flight is seamless.
#[derive(Clone, Copy)]
pub struct Spring {
    pub pos: f32,
    pub vel: f32,
}

impl Spring {
    pub const fn new(pos: f32) -> Self {
        Self { pos, vel: 0.0 }
    }

    pub fn snap(&mut self, pos: f32) {
        self.pos = pos;
        self.vel = 0.0;
    }

    /// stiffness ~ 90 gives a snappy-but-soft UI feel at 60 fps;
    /// damping ratio is kept just under critical so there is a hint of
    /// overshoot (the "Mac-like" settle) without wobbling.
    pub fn step(&mut self, target: f32, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if dt == 0.0 {
            return;
        }
        let stiffness = 110.0f32;
        // damping = 2 * zeta * sqrt(k), zeta = 0.86
        let damping = 18.0f32;
        let steps = 4;
        let h = dt / steps as f32;
        for _ in 0..steps {
            let accel = stiffness * (target - self.pos) - damping * self.vel;
            self.vel += accel * h;
            self.pos += self.vel * h;
        }
        if (target - self.pos).abs() < 0.0005 && self.vel.abs() < 0.005 {
            self.pos = target;
            self.vel = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easing_endpoints_and_monotonic() {
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        let mut prev = 0.0;
        for i in 0..=20 {
            let v = ease_out_cubic(i as f32 / 20.0);
            assert!(v >= prev);
            prev = v;
        }
    }

    #[test]
    fn spring_converges_and_can_reverse() {
        let mut s = Spring::new(0.0);
        for _ in 0..120 {
            s.step(1.0, 1.0 / 60.0);
        }
        assert!((s.pos - 1.0).abs() < 0.01, "pos={}", s.pos);
        // Interrupt and reverse: no jump, comes back.
        let before = s.pos;
        s.step(0.0, 1.0 / 60.0);
        assert!((s.pos - before).abs() < 0.05);
        for _ in 0..180 {
            s.step(0.0, 1.0 / 60.0);
        }
        assert!(s.pos.abs() < 0.01);
    }
}
