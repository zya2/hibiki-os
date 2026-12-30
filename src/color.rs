//! Warm / cool colour-temperature adjustment (host-testable, no_std).
//!
//! The whole screen is graded through per-channel 256-entry LUTs built from
//! a temperature value in -100 (coolest) ..= +100 (warmest). Building the
//! LUT is O(256); applying it during `present` is three table lookups per
//! pixel, so dragging the slider never triggers a heavy full-screen
//! recomputation of the scene itself.

pub struct TempLut {
    pub r: [u8; 256],
    pub g: [u8; 256],
    pub b: [u8; 256],
}

fn clamp_u8(x: f32) -> u8 {
    if x <= 0.0 {
        0
    } else if x >= 255.0 {
        255
    } else {
        x as u8
    }
}

/// Channel gains for a temperature in -1.0..=1.0.
/// Warm pushes red up and blue down; cool does the opposite. Green moves
/// only slightly so skin / paper tones do not turn strange.
pub fn gains(temp: f32) -> (f32, f32, f32) {
    let t = temp.clamp(-1.0, 1.0);
    if t >= 0.0 {
        (1.0 + 0.38 * t, 1.0 + 0.10 * t, 1.0 - 0.48 * t)
    } else {
        (1.0 + 0.48 * t, 1.0 + 0.06 * t, 1.0 - 0.38 * t)
    }
}

impl TempLut {
    pub fn build(temp: f32) -> Self {
        let (gr, gg, gb) = gains(temp);
        let mut lut = Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
        };
        for i in 0..256 {
            let v = i as f32;
            lut.r[i] = clamp_u8(v * gr);
            lut.g[i] = clamp_u8(v * gg);
            lut.b[i] = clamp_u8(v * gb);
        }
        lut
    }

    /// Apply to a packed 0x00RRGGBB pixel.
    #[inline]
    pub fn apply(&self, pixel: u32) -> u32 {
        let r = self.r[((pixel >> 16) & 0xff) as usize] as u32;
        let g = self.g[((pixel >> 8) & 0xff) as usize] as u32;
        let b = self.b[(pixel & 0xff) as usize] as u32;
        (r << 16) | (g << 8) | b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean(lut: &[u8; 256]) -> f32 {
        lut.iter().map(|&v| v as f32).sum::<f32>() / 256.0
    }

    #[test]
    fn neutral_is_identity() {
        let lut = TempLut::build(0.0);
        for i in 0..256 {
            assert_eq!(lut.r[i] as usize, i);
            assert_eq!(lut.g[i] as usize, i);
            assert_eq!(lut.b[i] as usize, i);
        }
    }

    #[test]
    fn warm_raises_red_lowers_blue_cool_opposite() {
        let warm = TempLut::build(1.0);
        let cool = TempLut::build(-1.0);
        assert!(mean(&warm.r) > 140.0, "warm R mean {}", mean(&warm.r));
        assert!(mean(&warm.b) < 90.0, "warm B mean {}", mean(&warm.b));
        assert!(mean(&cool.r) < 90.0, "cool R mean {}", mean(&cool.r));
        assert!(mean(&cool.b) > 140.0, "cool B mean {}", mean(&cool.b));
        // A mid grey must visibly change hue in both directions.
        let grey = 0x0080_8080;
        let w = warm.apply(grey);
        let c = cool.apply(grey);
        assert!((w >> 16) > (w & 0xff), "warm grey not warm: {w:06x}");
        assert!((c & 0xff) > (c >> 16), "cool grey not cool: {c:06x}");
    }
}
