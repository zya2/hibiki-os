//! Mouse pointer logic shared by the PS/2 and USB HID drivers:
//! PS/2 packet parsing, pointer state (hover / press / drag /
//! double-click / auto-hide), hit-test geometry and slider maths.
//!
//! Everything here is pure logic with no hardware access, so it is
//! unit-tested on the host. The kernel (`src/main.rs`) owns the actual
//! i8042 / xHCI register poking and the drawing.

/// Axis-aligned rectangle in screen pixels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
    pub fn contains(&self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
    pub fn center(&self) -> (i32, i32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }
}

pub fn point_in_circle(px: i32, py: i32, cx: i32, cy: i32, radius: i32) -> bool {
    let dx = px - cx;
    let dy = py - cy;
    dx * dx + dy * dy <= radius * radius
}

/// Value for a horizontal slider whose track spans `track_x..track_x+track_w`,
/// mapped onto `min..=max` and clamped. The knob centre travels the full
/// track width, matching how the sliders are drawn.
pub fn slider_value(px: i32, track_x: i32, track_w: i32, min: f32, max: f32) -> f32 {
    if track_w <= 0 {
        return min;
    }
    let t = ((px - track_x) as f32 / track_w as f32).clamp(0.0, 1.0);
    min + (max - min) * t
}

/// Gentle pointer acceleration: slow moves stay precise, fast flicks
/// travel further. Applied to relative (PS/2 / USB mouse) deltas only;
/// absolute tablet positions are never accelerated.
pub fn accelerate(delta: i32) -> i32 {
    let magnitude = delta.abs();
    let scaled = if magnitude <= 2 {
        delta as f32
    } else if magnitude <= 6 {
        delta as f32 * 1.6
    } else if magnitude <= 16 {
        delta as f32 * 2.4
    } else {
        delta as f32 * 3.2
    };
    // Never round a real movement away to nothing.
    let rounded = scaled as i32;
    if rounded == 0 && delta != 0 {
        delta.signum()
    } else {
        rounded
    }
}

// ---------------------------------------------------------------- PS/2

/// One decoded PS/2 mouse packet. `dy` is already flipped to screen
/// coordinates (positive = down). Buttons: bit0 left, bit1 right,
/// bit2 middle. `wheel` is positive when scrolling down.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ps2Packet {
    pub dx: i32,
    pub dy: i32,
    pub buttons: u8,
    pub wheel: i32,
}

/// Streaming PS/2 mouse packet parser. Handles the classic 3-byte
/// packet and the IntelliMouse 4-byte wheel packet (`wheel_mode`),
/// resynchronising on the always-1 bit 3 of the first byte so a lost
/// or stray byte (e.g. an ACK during init) cannot wedge it.
pub struct Ps2MouseParser {
    pub wheel_mode: bool,
    buf: [u8; 4],
    len: usize,
}

impl Ps2MouseParser {
    pub const fn new() -> Self {
        Self { wheel_mode: false, buf: [0; 4], len: 0 }
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    pub fn feed(&mut self, byte: u8) -> Option<Ps2Packet> {
        if self.len == 0 {
            // First byte: bit 3 is always 1; anything else is not a
            // packet start (ACK 0xfa, BAT 0xaa, keyboard spill...).
            if byte & 0x08 == 0 {
                return None;
            }
            self.buf[0] = byte;
            self.len = 1;
            return None;
        }
        self.buf[self.len] = byte;
        self.len += 1;
        let needed = if self.wheel_mode { 4 } else { 3 };
        if self.len < needed {
            return None;
        }
        self.len = 0;
        let flags = self.buf[0];
        // Overflow bits: movement is garbage, but buttons still count.
        let overflow = flags & 0xc0 != 0;
        let mut dx = self.buf[1] as i32;
        if flags & 0x10 != 0 {
            dx -= 256;
        }
        let mut dy = self.buf[2] as i32;
        if flags & 0x20 != 0 {
            dy -= 256;
        }
        if overflow {
            dx = 0;
            dy = 0;
        }
        let wheel = if self.wheel_mode {
            // IntelliMouse: low nibble is a signed wheel delta
            // (positive = wheel up); screen convention flips it.
            let raw = (self.buf[3] & 0x0f) as i32;
            let signed = if raw >= 8 { raw - 16 } else { raw };
            -signed
        } else {
            0
        };
        Some(Ps2Packet {
            dx,
            dy: -dy,
            buttons: flags & 0x07,
            wheel,
        })
    }
}

// ---------------------------------------------------------------- state

/// What a press turned into, reported to the UI layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PressKind {
    /// Button went down on a target.
    Down,
    /// Button released over the same target it went down on: a click.
    Click,
    /// Second click on the same target within the double-click window.
    DoubleClick,
    /// Button released away from its target: cancelled.
    Cancelled,
}

/// Generic pointer state machine. `T` is the UI's hit-target type.
/// The UI feeds positions/buttons and asks what happened; drawing and
/// actions stay in the UI layer.
pub struct Pointer<T: Copy + PartialEq> {
    pub x: i32,
    pub y: i32,
    /// Smoothed display position (springs after x/y for a Mac-like
    /// glide without feeling laggy).
    pub disp_x: f32,
    pub disp_y: f32,
    pub buttons: u8,
    pub hover: Option<T>,
    pub pressed: Option<T>,
    pub dragging: Option<T>,
    pub last_move_ms: u64,
    pub seen: bool,
    last_click_target: Option<T>,
    last_click_ms: u64,
    press_x: i32,
    press_y: i32,
}

impl<T: Copy + PartialEq> Pointer<T> {
    pub const fn new(x: i32, y: i32) -> Self {
        Self {
            x,
            y,
            disp_x: x as f32,
            disp_y: y as f32,
            buttons: 0,
            hover: None,
            pressed: None,
            dragging: None,
            last_move_ms: 0,
            seen: false,
            last_click_target: None,
            last_click_ms: 0,
            press_x: x,
            press_y: y,
        }
    }

    /// Move to an absolute position (tablet / accumulated relative).
    pub fn move_to(&mut self, x: i32, y: i32, max_x: i32, max_y: i32, now_ms: u64) {
        let nx = x.clamp(0, max_x);
        let ny = y.clamp(0, max_y);
        if nx != self.x || ny != self.y {
            self.last_move_ms = now_ms;
            self.seen = true;
        }
        self.x = nx;
        self.y = ny;
    }

    pub fn move_relative(&mut self, dx: i32, dy: i32, max_x: i32, max_y: i32, now_ms: u64) {
        let (x, y) = (self.x + accelerate(dx), self.y + accelerate(dy));
        self.move_to(x, y, max_x, max_y, now_ms);
    }

    /// Advance the display-position smoothing. `dt` in seconds.
    pub fn step_display(&mut self, dt: f32) {
        // Fast exponential approach: settles in ~80 ms, no overshoot,
        // and at very low frame rates it still lands on the target.
        let k = 1.0 - (-dt * 28.0).exp_approx();
        self.disp_x += (self.x as f32 - self.disp_x) * k;
        self.disp_y += (self.y as f32 - self.disp_y) * k;
        if (self.x as f32 - self.disp_x).abs() < 0.6 {
            self.disp_x = self.x as f32;
        }
        if (self.y as f32 - self.disp_y).abs() < 0.6 {
            self.disp_y = self.y as f32;
        }
    }

    /// Cursor visibility: shown once the mouse has moved, hidden after
    /// `hide_after_ms` without movement (dim mode uses a shorter
    /// timeout), always shown while a button is held / dragging.
    pub fn visible(&self, now_ms: u64, hide_after_ms: u64) -> bool {
        if !self.seen {
            return false;
        }
        if self.buttons != 0 || self.dragging.is_some() {
            return true;
        }
        now_ms.saturating_sub(self.last_move_ms) < hide_after_ms
    }

    /// Feed a button-state change. `target` is the hit target under
    /// the pointer right now. Returns what the transition means for
    /// the left button; right/middle are reported by the caller via
    /// `buttons` edges if it cares.
    pub fn set_buttons(&mut self, buttons: u8, target: Option<T>, now_ms: u64) -> Option<(PressKind, T)> {
        let was_left = self.buttons & 1 != 0;
        let is_left = buttons & 1 != 0;
        self.buttons = buttons;
        if buttons != 0 {
            self.seen = true;
            self.last_move_ms = now_ms;
        }
        if is_left && !was_left {
            self.pressed = target;
            self.press_x = self.x;
            self.press_y = self.y;
            return target.map(|t| (PressKind::Down, t));
        }
        if !is_left && was_left {
            let pressed = self.pressed.take();
            let was_dragging = self.dragging.take();
            if let Some(t) = pressed {
                if was_dragging == Some(t) {
                    // Drags end as a click on the drag target so the UI
                    // can commit (e.g. seek on release).
                    self.last_click_target = None;
                    return Some((PressKind::Click, t));
                }
                if target == Some(t) {
                    let double = self.last_click_target == Some(t)
                        && now_ms.saturating_sub(self.last_click_ms) <= 900;
                    self.last_click_target = if double { None } else { Some(t) };
                    self.last_click_ms = now_ms;
                    return Some((if double { PressKind::DoubleClick } else { PressKind::Click }, t));
                }
                self.last_click_target = None;
                return Some((PressKind::Cancelled, t));
            }
        }
        None
    }

    /// While the left button is held, report drag movement once the
    /// pointer has moved a few pixels from the press point (so plain
    /// clicks never turn into accidental drags). Returns the drag
    /// target while dragging.
    pub fn update_drag(&mut self) -> Option<T> {
        if self.buttons & 1 == 0 {
            self.dragging = None;
            return None;
        }
        if self.dragging.is_none() {
            if let Some(t) = self.pressed {
                let dx = self.x - self.press_x;
                let dy = self.y - self.press_y;
                if dx * dx + dy * dy >= 16 {
                    self.dragging = Some(t);
                }
            }
        }
        self.dragging
    }
}

/// Small `exp` approximation (no libm in no_std core for f32::exp
/// without std; a few Taylor terms are plenty for a smoothing factor).
trait ExpApprox {
    fn exp_approx(self) -> f32;
}
impl ExpApprox for f32 {
    fn exp_approx(self) -> f32 {
        // exp(x) for x in [-2, 0] via repeated squaring of exp(x/16).
        let t = self / 16.0;
        let e = 1.0 + t + t * t / 2.0 + t * t * t / 6.0;
        let e2 = e * e;
        let e4 = e2 * e2;
        let e8 = e4 * e4;
        e8 * e8
    }
}

// ---------------------------------------------------------------- cursor

/// Mac-style arrow cursor bitmap, 20x28, hotspot at (2, 1).
/// 'X' = white fill, '#' = dark outline, '.' = transparent.
/// Drawn with a soft shadow offset in the UI layer; the white fill +
/// near-black outline stays readable under any warm/cool grading.
pub const CURSOR_W: i32 = 20;
pub const CURSOR_H: i32 = 28;
pub const CURSOR_HOT_X: i32 = 2;
pub const CURSOR_HOT_Y: i32 = 1;
pub const CURSOR_BITMAP: [&str; CURSOR_H as usize] = [
    "..##................",
    ".#XX#...............",
    ".#XXX#..............",
    ".#XXXX#.............",
    ".#XXXXX#............",
    ".#XXXXXX#...........",
    ".#XXXXXXX#..........",
    ".#XXXXXXXX#.........",
    ".#XXXXXXXXX#........",
    ".#XXXXXXXXXX#.......",
    ".#XXXXXXXXXXX#......",
    ".#XXXXXXXXXXXX#.....",
    ".#XXXXXXXXXXXXX#....",
    ".#XXXXXXXXXXXXXX#...",
    ".#XXXXXXXXXXXXXXX#..",
    ".#XXXXXXXXXXXXXX###.",
    ".#XXXXXXX#######....",
    ".#XXXX#XX#..........",
    ".#XXX#.#XX#.........",
    ".#XX#...#XX#........",
    ".#X#.....#XX#.......",
    ".##.......#XX#......",
    "...........#XX#.....",
    "............#XX#....",
    "............#XX#....",
    ".............###....",
    "....................",
    "....................",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_contains_edges() {
        let r = Rect::new(10, 20, 100, 50);
        assert!(r.contains(10, 20));
        assert!(r.contains(109, 69));
        assert!(!r.contains(110, 69));
        assert!(!r.contains(9, 20));
        assert!(!r.contains(10, 70));
    }

    #[test]
    fn circle_hit() {
        assert!(point_in_circle(100, 100, 100, 100, 26));
        assert!(point_in_circle(126, 100, 100, 100, 26));
        assert!(!point_in_circle(127, 100, 100, 100, 26));
        assert!(!point_in_circle(120, 120, 100, 100, 26));
    }

    #[test]
    fn slider_mapping_clamps() {
        assert_eq!(slider_value(100, 100, 200, 0.0, 1.0), 0.0);
        assert_eq!(slider_value(200, 100, 200, 0.0, 1.0), 0.5);
        assert_eq!(slider_value(300, 100, 200, 0.0, 1.0), 1.0);
        assert_eq!(slider_value(-50, 100, 200, -100.0, 100.0), -100.0);
        assert_eq!(slider_value(999, 100, 200, -100.0, 100.0), 100.0);
        assert_eq!(slider_value(150, 100, 200, -100.0, 100.0), -50.0);
    }

    #[test]
    fn acceleration_curve() {
        assert_eq!(accelerate(0), 0);
        assert_eq!(accelerate(1), 1);
        assert_eq!(accelerate(-2), -2);
        assert!(accelerate(10) > 10);
        assert!(accelerate(-20) < -20);
        // Monotonic.
        let mut prev = accelerate(-40);
        for d in -39..=40 {
            let v = accelerate(d);
            assert!(v >= prev, "not monotonic at {d}");
            prev = v;
        }
    }

    #[test]
    fn ps2_three_byte_packet() {
        let mut p = Ps2MouseParser::new();
        // flags: bit3 set + left button, dx=+5, dy=+3 (up in PS/2)
        assert_eq!(p.feed(0x09), None);
        assert_eq!(p.feed(5), None);
        let pkt = p.feed(3).unwrap();
        assert_eq!(pkt.dx, 5);
        assert_eq!(pkt.dy, -3); // flipped to screen coords
        assert_eq!(pkt.buttons, 1);
        assert_eq!(pkt.wheel, 0);
    }

    #[test]
    fn ps2_negative_movement_and_resync() {
        let mut p = Ps2MouseParser::new();
        // Stray bytes without bit3 are skipped (ACK 0xfa has bit3 set
        // and is drained during driver init instead).
        assert_eq!(p.feed(0x02), None);
        assert_eq!(p.feed(0x00), None);
        // flags: bit3 + x-sign + y-sign, dx byte 246 => -10, dy 250 => -6
        assert_eq!(p.feed(0x38), None);
        assert_eq!(p.feed(246), None);
        let pkt = p.feed(250).unwrap();
        assert_eq!(pkt.dx, -10);
        assert_eq!(pkt.dy, 6);
        assert_eq!(pkt.buttons, 0);
    }

    #[test]
    fn ps2_wheel_packet() {
        let mut p = Ps2MouseParser::new();
        p.wheel_mode = true;
        assert_eq!(p.feed(0x08), None);
        assert_eq!(p.feed(0), None);
        assert_eq!(p.feed(0), None);
        // wheel nibble 0x0f = -1 (wheel up) => screen wheel -1... wait:
        // PS/2 positive = up; parser flips so down is positive.
        let pkt = p.feed(0x0f).unwrap();
        assert_eq!(pkt.wheel, 1);
        assert_eq!(p.feed(0x08), None);
        assert_eq!(p.feed(0), None);
        assert_eq!(p.feed(0), None);
        let pkt = p.feed(0x01).unwrap(); // +1 up
        assert_eq!(pkt.wheel, -1);
    }

    #[test]
    fn ps2_overflow_keeps_buttons() {
        let mut p = Ps2MouseParser::new();
        assert_eq!(p.feed(0xc9), None); // overflow + left
        assert_eq!(p.feed(200), None);
        let pkt = p.feed(200).unwrap();
        assert_eq!(pkt.dx, 0);
        assert_eq!(pkt.dy, 0);
        assert_eq!(pkt.buttons, 1);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum T {
        A,
        B,
        Slider,
    }

    #[test]
    fn click_and_double_click() {
        let mut ptr = Pointer::<T>::new(100, 100);
        ptr.move_to(100, 100, 1279, 719, 1000);
        assert_eq!(ptr.set_buttons(1, Some(T::A), 1000), Some((PressKind::Down, T::A)));
        assert_eq!(ptr.set_buttons(0, Some(T::A), 1100), Some((PressKind::Click, T::A)));
        assert_eq!(ptr.set_buttons(1, Some(T::A), 1200), Some((PressKind::Down, T::A)));
        assert_eq!(
            ptr.set_buttons(0, Some(T::A), 1300),
            Some((PressKind::DoubleClick, T::A))
        );
        // Third click after a double starts fresh (not a triple).
        assert_eq!(ptr.set_buttons(1, Some(T::A), 1400), Some((PressKind::Down, T::A)));
        assert_eq!(ptr.set_buttons(0, Some(T::A), 1500), Some((PressKind::Click, T::A)));
        // Different target is not a double.
        assert_eq!(ptr.set_buttons(1, Some(T::B), 1600), Some((PressKind::Down, T::B)));
        assert_eq!(ptr.set_buttons(0, Some(T::B), 1650), Some((PressKind::Click, T::B)));
        // Slow second click is not a double.
        assert_eq!(ptr.set_buttons(1, Some(T::B), 3000), Some((PressKind::Down, T::B)));
        assert_eq!(ptr.set_buttons(0, Some(T::B), 3100), Some((PressKind::Click, T::B)));
    }

    #[test]
    fn click_cancelled_off_target() {
        let mut ptr = Pointer::<T>::new(0, 0);
        assert_eq!(ptr.set_buttons(1, Some(T::A), 0), Some((PressKind::Down, T::A)));
        ptr.move_to(500, 500, 1279, 719, 50);
        assert_eq!(ptr.set_buttons(0, Some(T::B), 100), Some((PressKind::Cancelled, T::A)));
        assert_eq!(ptr.pressed, None);
    }

    #[test]
    fn drag_threshold_and_commit() {
        let mut ptr = Pointer::<T>::new(100, 100);
        ptr.move_to(100, 100, 1279, 719, 0);
        ptr.set_buttons(1, Some(T::Slider), 0);
        ptr.move_to(102, 101, 1279, 719, 16);
        assert_eq!(ptr.update_drag(), None); // below threshold
        ptr.move_to(160, 100, 1279, 719, 32);
        assert_eq!(ptr.update_drag(), Some(T::Slider));
        // Release far from the slider still commits the drag.
        assert_eq!(
            ptr.set_buttons(0, None, 48),
            Some((PressKind::Click, T::Slider))
        );
        assert_eq!(ptr.dragging, None);
    }

    #[test]
    fn visibility_auto_hide() {
        let mut ptr = Pointer::<T>::new(640, 360);
        assert!(!ptr.visible(0, 4000)); // never moved: hidden
        ptr.move_to(641, 360, 1279, 719, 1000);
        assert!(ptr.visible(1000, 4000));
        assert!(ptr.visible(4999, 4000));
        assert!(!ptr.visible(5000, 4000));
        // Held button keeps it visible.
        ptr.set_buttons(1, None, 6000);
        assert!(ptr.visible(60_000, 4000));
    }

    #[test]
    fn display_smoothing_settles() {
        let mut ptr = Pointer::<T>::new(0, 0);
        ptr.move_to(640, 360, 1279, 719, 0);
        for _ in 0..120 {
            ptr.step_display(1.0 / 60.0);
        }
        assert_eq!(ptr.disp_x, 640.0);
        assert_eq!(ptr.disp_y, 360.0);
    }

    #[test]
    fn relative_move_clamps() {
        let mut ptr = Pointer::<T>::new(1270, 710);
        ptr.move_relative(100, 100, 1279, 719, 0);
        assert_eq!((ptr.x, ptr.y), (1279, 719));
        ptr.move_relative(-2000, -2000, 1279, 719, 0);
        assert_eq!((ptr.x, ptr.y), (0, 0));
    }

    #[test]
    fn cursor_bitmap_shape() {
        assert_eq!(CURSOR_BITMAP.len(), CURSOR_H as usize);
        for row in CURSOR_BITMAP {
            assert_eq!(row.len(), CURSOR_W as usize, "row width: {row}");
        }
        // Hotspot pixel is part of the arrow.
        let hot = CURSOR_BITMAP[CURSOR_HOT_Y as usize].as_bytes()[CURSOR_HOT_X as usize];
        assert!(hot == b'X' || hot == b'#');
    }
}
