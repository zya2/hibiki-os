//! Procedural "places": background painting (cached) + animated overlay.
//!
//! Every place is drawn from code — no images, no copied artwork. The
//! static background is painted once into a cache buffer when the place
//! is entered; per frame only rain/snow/fog particles move on top, which
//! keeps the frame budget for smooth 60 fps pacing.

pub const W: usize = 1280;
pub const H: usize = 720;

pub fn rgb(r: u8, g: u8, b: u8) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | b as u32
}

pub fn blend(a: u32, b: u32, alpha: u32) -> u32 {
    // alpha 0..=255 of b over a. Shift instead of divide: this runs per
    // pixel for translucent panels, and division was the frame killer.
    if alpha >= 255 {
        return b;
    }
    if alpha == 0 {
        return a;
    }
    let inv = 255 - alpha;
    let r = (((a >> 16) & 0xff) * inv + ((b >> 16) & 0xff) * alpha) >> 8;
    let g = (((a >> 8) & 0xff) * inv + ((b >> 8) & 0xff) * alpha) >> 8;
    let bl = ((a & 0xff) * inv + (b & 0xff) * alpha) >> 8;
    (r << 16) | (g << 8) | bl
}

pub struct Canvas<'a> {
    pub buf: &'a mut [u32],
}

impl<'a> Canvas<'a> {
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self { buf }
    }

    #[inline]
    pub fn px(&mut self, x: i32, y: i32, color: u32) {
        if x >= 0 && y >= 0 && (x as usize) < W && (y as usize) < H {
            self.buf[y as usize * W + x as usize] = color;
        }
    }

    #[inline]
    pub fn px_alpha(&mut self, x: i32, y: i32, color: u32, alpha: u32) {
        if x >= 0 && y >= 0 && (x as usize) < W && (y as usize) < H {
            let i = y as usize * W + x as usize;
            self.buf[i] = blend(self.buf[i], color, alpha.min(255));
        }
    }

    pub fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        let x1 = x.max(0);
        let y1 = y.max(0);
        let x2 = (x + w).min(W as i32);
        let y2 = (y + h).min(H as i32);
        if x1 >= x2 || y1 >= y2 {
            return;
        }
        for row in y1..y2 {
            let start = row as usize * W + x1 as usize;
            self.buf[start..start + (x2 - x1) as usize].fill(color);
        }
    }

    pub fn rect_alpha(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32, alpha: u32) {
        if alpha >= 255 {
            self.rect(x, y, w, h, color);
            return;
        }
        if alpha == 0 {
            return;
        }
        let x1 = x.max(0);
        let y1 = y.max(0);
        let x2 = (x + w).min(W as i32);
        let y2 = (y + h).min(H as i32);
        if x1 >= x2 || y1 >= y2 {
            return;
        }
        if (x2 - x1) * (y2 - y1) < 8192 {
            for row in y1..y2 {
                for col in x1..x2 {
                    self.px_alpha(col, row, color, alpha);
                }
            }
            return;
        }
        // Per-channel tables for this colour/alpha: dst' = table[dst].
        let inv = 255 - alpha;
        let cr = ((color >> 16) & 0xff) * alpha;
        let cg = ((color >> 8) & 0xff) * alpha;
        let cb = (color & 0xff) * alpha;
        let mut tr = [0u32; 256];
        let mut tg = [0u32; 256];
        let mut tb = [0u32; 256];
        for i in 0..256u32 {
            tr[i as usize] = (i * inv + cr) >> 8;
            tg[i as usize] = (i * inv + cg) >> 8;
            tb[i as usize] = (i * inv + cb) >> 8;
        }
        for row in y1..y2 {
            let start = row as usize * W + x1 as usize;
            let end = row as usize * W + x2 as usize;
            for pixel in &mut self.buf[start..end] {
                let p = *pixel;
                *pixel = (tr[((p >> 16) & 0xff) as usize] << 16)
                    | (tg[((p >> 8) & 0xff) as usize] << 8)
                    | tb[(p & 0xff) as usize];
            }
        }
    }

    pub fn rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: i32, color: u32) {
        self.rounded_rect_alpha(x, y, w, h, radius, color, 255);
    }

    pub fn rounded_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: i32,
        color: u32,
        alpha: u32,
    ) {
        let r = radius.min(w / 2).min(h / 2).max(0);
        for row in 0..h {
            let dy = if row < r {
                r - row
            } else if row >= h - r {
                row - (h - r - 1)
            } else {
                0
            };
            let inset = if dy > 0 {
                // x^2 + dy^2 <= r^2  ->  inset = r - sqrt(r^2-dy^2)
                let mut s = 0i32;
                while (s + 1) * (s + 1) <= r * r - dy * dy {
                    s += 1;
                }
                r - s
            } else {
                0
            };
            if alpha >= 255 {
                self.rect(x + inset, y + row, w - inset * 2, 1, color);
            } else {
                self.rect_alpha(x + inset, y + row, w - inset * 2, 1, color, alpha);
            }
        }
    }

    pub fn circle(&mut self, cx: i32, cy: i32, radius: i32, color: u32) {
        self.circle_alpha(cx, cy, radius, color, 255);
    }

    pub fn circle_alpha(&mut self, cx: i32, cy: i32, radius: i32, color: u32, alpha: u32) {
        for dy in -radius..=radius {
            let mut dx = 0i32;
            while (dx + 1) * (dx + 1) + dy * dy <= radius * radius {
                dx += 1;
            }
            if alpha >= 255 {
                self.rect(cx - dx, cy + dy, dx * 2 + 1, 1, color);
            } else {
                self.rect_alpha(cx - dx, cy + dy, dx * 2 + 1, 1, color, alpha);
            }
        }
    }

    /// Soft radial glow (concentric alpha circles, cheap and cached).
    pub fn glow(&mut self, cx: i32, cy: i32, radius: i32, color: u32, strength: u32) {
        let steps = 6;
        for i in (1..=steps).rev() {
            let r = radius * i / steps;
            let a = strength / (steps as u32) / 2 + strength / (i as u32) / 3;
            self.circle_alpha(cx, cy, r, color, a.min(120));
        }
    }

    pub fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: u32) {
        self.line_alpha(x1, y1, x2, y2, color, 255);
    }

    pub fn line_alpha(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: u32, alpha: u32) {
        let dx = (x2 - x1).abs();
        let dy = -(y2 - y1).abs();
        let sx = if x1 < x2 { 1 } else { -1 };
        let sy = if y1 < y2 { 1 } else { -1 };
        let mut err = dx + dy;
        let (mut x, mut y) = (x1, y1);
        loop {
            self.px_alpha(x, y, color, alpha);
            if x == x2 && y == y2 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    pub fn gradient(&mut self, top: u32, bottom: u32) {
        for y in 0..H {
            let t = (y * 255 / H) as u32;
            let color = blend(top, bottom, t);
            self.buf[y * W..(y + 1) * W].fill(color);
        }
    }

    pub fn vignette(&mut self, strength: u32) {
        // Darken edges in coarse bands (cached background only).
        for band in 0..24 {
            let a = strength * (24 - band) / 24 / 3;
            let inset = band as i32 * 4;
            self.rect_alpha(inset, inset, W as i32 - inset * 2, 4, 0x000000, a);
            self.rect_alpha(
                inset,
                H as i32 - inset - 4,
                W as i32 - inset * 2,
                4,
                0x000000,
                a,
            );
            self.rect_alpha(inset, inset, 4, H as i32 - inset * 2, 0x000000, a);
            self.rect_alpha(
                W as i32 - inset - 4,
                inset,
                4,
                H as i32 - inset * 2,
                0x000000,
                a,
            );
        }
    }
}

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

fn windows(
    c: &mut Canvas,
    rng: &mut Rng,
    x: i32,
    y: i32,
    cols: i32,
    rows: i32,
    cw: i32,
    ch: i32,
    lit_percent: u32,
    warm: u32,
    cool: u32,
) {
    for row in 0..rows {
        for col in 0..cols {
            let wx = x + col * cw;
            let wy = y + row * ch;
            if rng.below(100) < lit_percent {
                let color = if rng.below(100) < 72 { warm } else { cool };
                let dim = 90 + rng.below(120);
                c.rect(wx, wy, cw - 10, ch - 12, blend(0x0a0e14, color, dim));
                c.glow(wx + (cw - 10) / 2, wy + (ch - 12) / 2, cw / 2, color, 26);
            } else {
                c.rect(wx, wy, cw - 10, ch - 12, rgb(16, 22, 32));
            }
        }
    }
}

/// Paint the static background for a place into the cache buffer.
pub fn paint_background(place: usize, buf: &mut [u32]) {
    let mut c = Canvas::new(buf);
    let mut rng = Rng(0x51ab_0000 + place as u32 * 7919);
    match place {
        0 => {
            // 2013, a house in the rain: big window, warm lamp inside.
            c.gradient(rgb(24, 34, 52), rgb(10, 14, 22));
            // Distant hills / rooftops.
            c.rect(0, 470, W as i32, 250, rgb(13, 20, 30));
            for i in 0..9 {
                let x = i * 160 - 40;
                let h = 60 + rng.below(70) as i32;
                c.rect(x, 500 - h, 170, h, rgb(17, 26, 38));
                // Roof triangle-ish.
                for r in 0..26 {
                    c.rect(x + r * 3, 500 - h - 26 + r, 170 - r * 6, 1, rgb(20, 30, 44));
                }
            }
            windows(&mut c, &mut rng, 30, 430, 22, 2, 56, 34, 26, rgb(255, 190, 110), rgb(170, 210, 255));
            // The house window, centre-left.
            c.rounded_rect(300, 120, 520, 430, 10, rgb(38, 30, 24));
            c.rect(318, 138, 484, 394, rgb(52, 62, 78));
            c.gradient_window();
            // Curtain sides.
            c.rect(318, 138, 74, 394, rgb(74, 52, 44));
            c.rect(728, 138, 74, 394, rgb(74, 52, 44));
            for i in 0..7 {
                c.rect(330 + i * 10, 138, 4, 394, rgb(58, 40, 34));
                c.rect(740 + i * 10, 138, 4, 394, rgb(58, 40, 34));
            }
            // Window cross frame.
            c.rect(552, 138, 14, 394, rgb(38, 30, 24));
            c.rect(318, 326, 484, 12, rgb(38, 30, 24));
            // Lamp glow inside, lower right of the window.
            c.glow(660, 440, 150, rgb(255, 176, 92), 90);
            c.circle(660, 440, 26, rgb(255, 214, 150));
            c.rect(654, 466, 12, 66, rgb(30, 24, 20));
            // Silhouette of a small desk + monitor-ish rectangle.
            c.rect(420, 452, 210, 14, rgb(24, 20, 18));
            c.rect(452, 386, 118, 66, rgb(20, 26, 34));
            c.rect(458, 392, 106, 54, rgb(96, 140, 170));
            // Puddle reflections.
            for _ in 0..70 {
                let x = rng.below(1240) as i32 + 20;
                let y = 580 + rng.below(120) as i32;
                let w = 14 + rng.below(60) as i32;
                let color = if rng.below(100) < 60 { rgb(255, 190, 110) } else { rgb(150, 190, 230) };
                c.rect_alpha(x, y, w, 2, color, 40 + rng.below(70));
            }
        }
        1 => {
            // Snowy housing complex: huge blocks, fog, lit windows.
            c.gradient(rgb(52, 66, 92), rgb(28, 36, 54));
            c.circle_alpha(1080, 110, 44, rgb(220, 232, 248), 160);
            c.glow(1080, 110, 130, rgb(180, 205, 240), 50);
            // Far block.
            c.rect(430, 170, 560, 400, rgb(44, 54, 74));
            windows(&mut c, &mut rng, 452, 192, 12, 9, 44, 42, 34, rgb(255, 196, 116), rgb(175, 215, 255));
            // Near left block.
            c.rect(-30, 90, 430, 520, rgb(34, 42, 60));
            windows(&mut c, &mut rng, 8, 116, 7, 11, 54, 44, 40, rgb(255, 196, 116), rgb(175, 215, 255));
            // Near right block.
            c.rect(930, 130, 400, 480, rgb(38, 48, 68));
            windows(&mut c, &mut rng, 958, 156, 6, 10, 56, 44, 36, rgb(255, 196, 116), rgb(175, 215, 255));
            // Snow ground + drifts.
            c.rect(0, 590, W as i32, 130, rgb(196, 210, 228));
            for _ in 0..26 {
                let x = rng.below(1280) as i32;
                let y = 600 + rng.below(100) as i32;
                c.circle_alpha(x, y, 30 + rng.below(70) as i32, rgb(226, 236, 248), 90);
            }
            // Lamp posts in the snow.
            for x in [250, 640, 1030] {
                c.rect(x, 500, 6, 110, rgb(30, 36, 48));
                c.glow(x + 3, 492, 90, rgb(255, 205, 130), 80);
                c.circle(x + 3, 492, 10, rgb(255, 226, 170));
            }
            // Fog bands.
            for i in 0..5 {
                c.rect_alpha(0, 300 + i * 62, W as i32, 34, rgb(190, 205, 228), 26);
            }
        }
        2 => {
            // Empty mall: columns, dark shopfronts, reflective floor.
            c.gradient(rgb(38, 40, 52), rgb(18, 18, 26));
            // Skylight.
            c.rect(340, 40, 600, 90, rgb(96, 116, 140));
            for i in 0..8 {
                c.rect(340 + i * 76, 40, 8, 90, rgb(52, 58, 74));
            }
            c.glow(640, 110, 320, rgb(170, 200, 230), 40);
            // Shopfronts left/right with perspective shrink.
            for i in 0..4 {
                let inset = i * 56;
                let top = 190 + i * 26;
                let height = 240 - i * 30;
                let shade = 30 + i as u8 * 7;
                c.rect(inset, top, 250 - i * 34, height, rgb(shade, shade + 2, shade + 12));
                c.rect(W as i32 - inset - (250 - i * 34), top, 250 - i * 34, height, rgb(shade, shade + 2, shade + 12));
                // Faint interior glow in some.
                if i % 2 == 0 {
                    c.rect_alpha(inset + 18, top + 30, 190 - i * 30, height - 70, rgb(255, 205, 140), 34);
                    c.rect_alpha(W as i32 - inset - 208 + i * 30, top + 30, 190 - i * 30, height - 70, rgb(180, 215, 255), 26);
                }
            }
            // Columns.
            for x in [270, 470, 790, 990] {
                c.rect(x, 150, 34, 330, rgb(72, 74, 88));
                c.rect(x, 150, 8, 330, rgb(96, 98, 112));
            }
            // Far end glow (a distant entrance).
            c.rect(540, 240, 200, 220, rgb(70, 84, 104));
            c.glow(640, 350, 190, rgb(200, 220, 245), 60);
            // Reflective floor tiles.
            c.rect(0, 480, W as i32, 240, rgb(30, 32, 42));
            for i in 0..12 {
                let y = 486 + i * i * 2;
                if y < H as i32 {
                    c.rect_alpha(0, y, W as i32, 2, rgb(150, 170, 200), 36);
                }
            }
            for i in -6..=6 {
                c.line_alpha(640 + i * 36, 480, 640 + i * 190, 720, rgb(150, 170, 200), 30);
            }
            // Reflections of lights on the floor.
            for _ in 0..46 {
                let x = rng.below(1200) as i32 + 40;
                let y = 500 + rng.below(200) as i32;
                c.rect_alpha(x, y, 8 + rng.below(40) as i32, 3, rgb(255, 214, 150), 34 + rng.below(60));
            }
            // A small decorated tree silhouette, centre.
            c.rect(634, 452, 12, 40, rgb(40, 30, 24));
            for i in 0..6 {
                let w = 26 + i * 22;
                let y = 300 + i * 27;
                for r in 0..27 {
                    let half = w * r / 27;
                    c.rect(640 - half, y + r, half * 2, 1, rgb(24, 52, 38));
                }
            }
            for _ in 0..60 {
                let y = 310 + rng.below(170) as i32;
                let spread = (y - 290) / 2;
                let x = 640 + rng.below((spread * 2).max(1) as u32) as i32 - spread;
                let color = [rgb(255, 210, 120), rgb(255, 140, 120), rgb(170, 220, 255)][rng.below(3) as usize];
                c.circle_alpha(x, y, 3, color, 200);
                c.glow(x, y, 14, color, 40);
            }
        }
        3 => {
            // Dorm room late at night: window, desk lamp, shelves.
            c.gradient(rgb(46, 38, 34), rgb(26, 21, 19));
            // Wall panels.
            for i in 0..6 {
                c.rect_alpha(i * 220, 0, 3, 560, rgb(0, 0, 0), 40);
            }
            // Window with night sky.
            c.rounded_rect(120, 80, 430, 380, 8, rgb(52, 44, 38));
            c.rect(136, 96, 398, 348, rgb(18, 28, 48));
            for _ in 0..90 {
                let x = 140 + rng.below(390) as i32;
                let y = 100 + rng.below(300) as i32;
                c.px_alpha(x, y, rgb(220, 232, 255), 90 + rng.below(150));
            }
            c.circle_alpha(450, 160, 26, rgb(232, 238, 248), 220);
            c.glow(450, 160, 80, rgb(190, 210, 240), 44);
            // Distant dorm windows across the way.
            windows(&mut c, &mut rng, 150, 330, 8, 2, 48, 40, 44, rgb(255, 196, 116), rgb(175, 215, 255));
            c.rect(326, 96, 10, 348, rgb(52, 44, 38));
            // Shelf with books / boxes.
            c.rect(640, 150, 430, 12, rgb(66, 50, 38));
            c.rect(640, 290, 430, 12, rgb(66, 50, 38));
            for shelf_y in [150, 290] {
                let mut x = 652;
                while x < 1040 {
                    let w = 18 + rng.below(30) as i32;
                    let h = 62 + rng.below(56) as i32;
                    let palette = [
                        rgb(122, 74, 62),
                        rgb(70, 92, 116),
                        rgb(96, 116, 84),
                        rgb(150, 122, 78),
                        rgb(88, 78, 110),
                    ];
                    c.rect(x, shelf_y - h, w, h, palette[rng.below(5) as usize]);
                    x += w + 5;
                }
            }
            // Desk, lamp, mug.
            c.rect(90, 540, 1100, 18, rgb(74, 56, 42));
            c.rect(130, 558, 18, 162, rgb(54, 42, 32));
            c.rect(1130, 558, 18, 162, rgb(54, 42, 32));
            c.glow(880, 430, 210, rgb(255, 184, 100), 96);
            c.line(880, 540, 880, 452, rgb(36, 30, 26));
            c.line(880, 452, 838, 408, rgb(36, 30, 26));
            for r in 0..34 {
                c.rect(800 + r, 392 + r, 84 - r * 2, 1, rgb(52, 44, 40));
            }
            c.circle(842, 432, 17, rgb(255, 222, 168));
            // Notebook + mug silhouettes.
            c.rect(430, 512, 230, 28, rgb(196, 188, 172));
            c.rect(442, 520, 200, 3, rgb(140, 134, 120));
            c.rect(442, 529, 170, 3, rgb(140, 134, 120));
            c.rounded_rect(700, 498, 52, 42, 6, rgb(112, 70, 60));
            // Floor.
            c.rect(0, 640, W as i32, 80, rgb(34, 27, 23));
        }
        _ => {
            // Night station platform.
            c.gradient(rgb(20, 28, 46), rgb(9, 12, 20));
            for _ in 0..120 {
                let x = rng.below(1280) as i32;
                let y = rng.below(260) as i32;
                c.px_alpha(x, y, rgb(220, 232, 255), 70 + rng.below(150));
            }
            c.circle_alpha(170, 100, 30, rgb(230, 238, 248), 200);
            c.glow(170, 100, 100, rgb(190, 210, 240), 40);
            // Far platform + building.
            c.rect(0, 330, W as i32, 90, rgb(26, 34, 48));
            windows(&mut c, &mut rng, 60, 344, 18, 1, 64, 52, 52, rgb(255, 200, 124), rgb(180, 218, 255));
            // Overhead wires.
            for i in 0..3 {
                c.line_alpha(0, 150 + i * 34, W as i32, 118 + i * 34, rgb(120, 140, 170), 90);
            }
            for x in [180, 640, 1100] {
                c.rect(x, 120, 8, 330, rgb(40, 48, 62));
                c.rect(x - 90, 128, 188, 7, rgb(40, 48, 62));
            }
            // Tracks.
            c.rect(0, 420, W as i32, 130, rgb(16, 19, 26));
            for i in 0..26 {
                let x = i * 52;
                c.rect_alpha(x, 452, 34, 8, rgb(52, 44, 38), 200);
                c.rect_alpha(x, 508, 34, 8, rgb(52, 44, 38), 200);
            }
            c.rect(0, 446, W as i32, 5, rgb(150, 165, 185));
            c.rect(0, 502, W as i32, 5, rgb(150, 165, 185));
            // Near platform with edge line.
            c.rect(0, 550, W as i32, 170, rgb(38, 42, 52));
            c.rect(0, 550, W as i32, 10, rgb(196, 168, 74));
            for i in 0..32 {
                c.circle_alpha(24 + i * 40, 584, 7, rgb(120, 124, 132), 160);
            }
            // Station sign (blank board with a line, original).
            c.rect(470, 196, 340, 74, rgb(226, 230, 234));
            c.rect(470, 196, 340, 16, rgb(52, 110, 84));
            c.rect(496, 232, 190, 12, rgb(40, 48, 58));
            c.rect(496, 252, 120, 8, rgb(120, 130, 142));
            c.rect(626, 120, 8, 76, rgb(40, 48, 62));
            c.rect(646, 120, 8, 76, rgb(40, 48, 62));
            // Lamp posts + distant train lights.
            for x in [300, 980] {
                c.rect(x, 330, 7, 230, rgb(34, 40, 52));
                c.glow(x + 3, 322, 110, rgb(255, 208, 138), 84);
                c.circle(x + 3, 322, 11, rgb(255, 230, 180));
            }
            c.glow(1210, 452, 90, rgb(255, 240, 210), 70);
            c.circle(1196, 452, 8, rgb(255, 246, 224));
            c.circle(1226, 452, 8, rgb(255, 246, 224));
        }
    }
    c.vignette(120);
}

impl<'a> Canvas<'a> {
    fn gradient_window(&mut self) {
        // Slight vertical gradient inside the rain-house window.
        for y in 138..532 {
            let t = ((y - 138) * 255 / 394) as u32;
            let color = blend(rgb(64, 78, 98), rgb(38, 48, 64), t);
            self.rect(318, y, 484, 1, color);
        }
    }
}

/// Animated overlay particles (rain / snow / dust / steam).
pub struct Particles {
    pub x: [f32; 240],
    pub y: [f32; 240],
    pub speed: [f32; 240],
    pub drift: [f32; 240],
    seed: u32,
}

impl Particles {
    pub fn new() -> Self {
        let mut rng = Rng(0x77aa_1234);
        let mut p = Self {
            x: [0.0; 240],
            y: [0.0; 240],
            speed: [0.0; 240],
            drift: [0.0; 240],
            seed: 0x77aa_1234,
        };
        for i in 0..240 {
            p.x[i] = rng.below(1280) as f32;
            p.y[i] = rng.below(720) as f32;
            p.speed[i] = 0.4 + rng.below(100) as f32 / 100.0;
            p.drift[i] = rng.below(628) as f32 / 100.0;
        }
        p
    }

    fn rand(&mut self) -> u32 {
        let mut x = self.seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.seed = x;
        x
    }

    /// kind: 0 rain, 1 snow, 2 dust motes, 3 steam/slow rise, 4 light rain
    pub fn update_draw(&mut self, c: &mut Canvas, kind: usize, dt: f32, time: f32) {
        let count = match kind {
            0 => 200,
            1 => 220,
            2 => 90,
            3 => 60,
            _ => 110,
        };
        for i in 0..count {
            match kind {
                0 | 4 => {
                    let v = if kind == 0 { 620.0 } else { 460.0 } * self.speed[i];
                    self.y[i] += v * dt;
                    self.x[i] += 60.0 * dt;
                    if self.y[i] > 720.0 {
                        self.y[i] = -20.0;
                        self.x[i] = (self.rand() % 1280) as f32;
                    }
                    let len = if kind == 0 { 16 } else { 11 };
                    c.line_alpha(
                        self.x[i] as i32,
                        self.y[i] as i32,
                        self.x[i] as i32 - 2,
                        self.y[i] as i32 + len,
                        rgb(180, 205, 235),
                        90,
                    );
                }
                1 => {
                    self.y[i] += 46.0 * self.speed[i] * dt;
                    self.x[i] += (time * 0.7 + self.drift[i]).sin_approx() * 22.0 * dt;
                    if self.y[i] > 720.0 {
                        self.y[i] = -6.0;
                        self.x[i] = (self.rand() % 1280) as f32;
                    }
                    let r = if self.speed[i] > 1.1 { 3 } else { 2 };
                    c.circle_alpha(self.x[i] as i32, self.y[i] as i32, r, rgb(238, 244, 252), 190);
                }
                2 => {
                    self.y[i] += 7.0 * self.speed[i] * dt;
                    self.x[i] += (time * 0.3 + self.drift[i]).sin_approx() * 9.0 * dt;
                    if self.y[i] > 720.0 {
                        self.y[i] = -4.0;
                        self.x[i] = (self.rand() % 1280) as f32;
                    }
                    c.circle_alpha(self.x[i] as i32, self.y[i] as i32, 2, rgb(230, 226, 210), 70);
                }
                _ => {
                    // Steam rising near the mug position, recycled.
                    self.y[i] -= 26.0 * self.speed[i] * dt;
                    self.x[i] += (time * 1.4 + self.drift[i]).sin_approx() * 14.0 * dt;
                    if self.y[i] < 380.0 {
                        self.y[i] = 496.0;
                        self.x[i] = 716.0 + (self.rand() % 24) as f32;
                    }
                    if self.x[i] < 660.0 || self.x[i] > 790.0 {
                        self.x[i] = 716.0 + (self.rand() % 24) as f32;
                        self.y[i] = 496.0;
                    }
                    c.circle_alpha(self.x[i] as i32, self.y[i] as i32, 5, rgb(235, 230, 222), 36);
                }
            }
        }
    }
}

trait SinApprox {
    fn sin_approx(self) -> f32;
}
impl SinApprox for f32 {
    fn sin_approx(self) -> f32 {
        // Reduce to cycles then use the same polynomial family as synth.
        let cycles = self / 6.283_185_5;
        let mut x = cycles - (cycles as i32) as f32;
        if x > 0.5 {
            x -= 1.0;
        }
        let x2 = x * x;
        x * (6.283_185_5 + x2 * (-41.341_702 + x2 * (81.605_25 + x2 * -59.0)))
    }
}
