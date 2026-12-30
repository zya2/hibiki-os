//! USB HID boot-protocol report parsing.
//!
//! Boot protocol is the simple fixed-format mode every HID keyboard and
//! mouse must support. Parsing lives in the library crate so it can be
//! unit-tested on the host; the xHCI driver only moves bytes.

use crate::input::{InputEvent, Key};

/// Stateful boot-keyboard parser. Tracks the previous report so a held key
/// produces one event, not a stream.
pub struct BootKeyboard {
    previous: [u8; 6],
    caps_lock: bool,
}

impl BootKeyboard {
    pub const fn new() -> Self {
        Self {
            previous: [0; 6],
            caps_lock: false,
        }
    }

    /// Parse one 8-byte report, writing events into `out`.
    /// Returns the number of events written.
    pub fn parse(&mut self, report: &[u8], out: &mut [InputEvent]) -> usize {
        if report.len() < 8 {
            return 0;
        }
        let modifiers = report[0];
        let shift = modifiers & 0x22 != 0; // Left or right Shift.
        let mut count = 0;

        for &usage in &report[2..8] {
            if usage == 0 || self.previous.contains(&usage) {
                continue;
            }
            if usage == 0x39 {
                // Caps Lock.
                self.caps_lock = !self.caps_lock;
                continue;
            }
            if let Some(key) = usage_to_key(usage, shift, self.caps_lock) {
                if count < out.len() {
                    out[count] = InputEvent::Key(key);
                    count += 1;
                }
            }
        }
        self.previous.copy_from_slice(&report[2..8]);
        count
    }
}

fn usage_to_key(usage: u8, shift: bool, caps_lock: bool) -> Option<Key> {
    let key = match usage {
        0x04..=0x1d => {
            // a..z
            let mut ch = b'a' + (usage - 0x04);
            if shift ^ caps_lock {
                ch = ch.to_ascii_uppercase();
            }
            Key::Char(ch)
        }
        0x1e..=0x27 => {
            // 1..9, 0
            let normal = b"1234567890"[(usage - 0x1e) as usize];
            let shifted = b"!@#$%^&*()"[(usage - 0x1e) as usize];
            Key::Char(if shift { shifted } else { normal })
        }
        0x28 => Key::Enter,
        0x29 => Key::Escape,
        0x2a => Key::Backspace,
        0x2b => Key::Tab,
        0x2c => Key::Char(b' '),
        0x2d => Key::Char(if shift { b'_' } else { b'-' }),
        0x2e => Key::Char(if shift { b'+' } else { b'=' }),
        0x2f => Key::Char(if shift { b'{' } else { b'[' }),
        0x30 => Key::Char(if shift { b'}' } else { b']' }),
        0x31 => Key::Char(if shift { b'|' } else { b'\\' }),
        0x33 => Key::Char(if shift { b':' } else { b';' }),
        0x34 => Key::Char(if shift { b'"' } else { b'\'' }),
        0x35 => Key::Char(if shift { b'~' } else { b'`' }),
        0x36 => Key::Char(if shift { b'<' } else { b',' }),
        0x37 => Key::Char(if shift { b'>' } else { b'.' }),
        0x38 => Key::Char(if shift { b'?' } else { b'/' }),
        0x4f => Key::ArrowRight,
        0x50 => Key::ArrowLeft,
        0x51 => Key::ArrowDown,
        0x52 => Key::ArrowUp,
        0x4b => Key::PageUp,
        0x4e => Key::PageDown,
        0x4a => Key::Home,
        0x4d => Key::End,
        _ => return None,
    };
    Some(key)
}

/// Parse a boot-mouse report: buttons, dx, dy, optional wheel.
pub fn parse_boot_mouse(report: &[u8]) -> Option<InputEvent> {
    if report.len() < 3 {
        return None;
    }
    Some(InputEvent::MouseRelative {
        dx: report[1] as i8 as i32,
        dy: report[2] as i8 as i32,
        buttons: report[0] & 0x07,
        wheel: if report.len() >= 4 {
            report[3] as i8 as i32
        } else {
            0
        },
    })
}

/// Parse an absolute-pointer (tablet) report: buttons, x (u16 LE),
/// y (u16 LE), each axis scaled to 0..=32767.
pub fn parse_tablet(report: &[u8]) -> Option<InputEvent> {
    if report.len() < 5 {
        return None;
    }
    Some(InputEvent::MouseAbsolute {
        x: u16::from_le_bytes([report[1], report[2]]),
        y: u16::from_le_bytes([report[3], report[4]]),
        buttons: report[0] & 0x07,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Key;

    fn events(keyboard: &mut BootKeyboard, report: &[u8]) -> ([InputEvent; 6], usize) {
        let mut out = [InputEvent::Key(Key::Escape); 6];
        let count = keyboard.parse(report, &mut out);
        (out, count)
    }

    #[test]
    fn keyboard_press_and_hold() {
        let mut kb = BootKeyboard::new();
        // 'a' pressed (usage 0x04).
        let (out, count) = events(&mut kb, &[0, 0, 0x04, 0, 0, 0, 0, 0]);
        assert_eq!(count, 1);
        assert_eq!(out[0], InputEvent::Key(Key::Char(b'a')));
        // Same report again: key is held, no repeat event.
        let (_, count) = events(&mut kb, &[0, 0, 0x04, 0, 0, 0, 0, 0]);
        assert_eq!(count, 0);
        // Shift+'a' after release.
        let _ = events(&mut kb, &[0; 8]);
        let (out, count) = events(&mut kb, &[0x02, 0, 0x04, 0, 0, 0, 0, 0]);
        assert_eq!(count, 1);
        assert_eq!(out[0], InputEvent::Key(Key::Char(b'A')));
    }

    #[test]
    fn keyboard_special_keys() {
        let mut kb = BootKeyboard::new();
        let (out, count) = events(&mut kb, &[0, 0, 0x28, 0x2a, 0x2c, 0, 0, 0]);
        assert_eq!(count, 3);
        assert_eq!(out[0], InputEvent::Key(Key::Enter));
        assert_eq!(out[1], InputEvent::Key(Key::Backspace));
        assert_eq!(out[2], InputEvent::Key(Key::Char(b' ')));
    }

    #[test]
    fn mouse_and_tablet_reports() {
        assert_eq!(
            parse_boot_mouse(&[0x01, 0x05, 0xfb, 0]),
            Some(InputEvent::MouseRelative {
                dx: 5,
                dy: -5,
                buttons: 1,
                wheel: 0
            })
        );
        assert_eq!(
            parse_tablet(&[0x00, 0xff, 0x3f, 0x00, 0x20]),
            Some(InputEvent::MouseAbsolute {
                x: 0x3fff,
                y: 0x2000,
                buttons: 0
            })
        );
    }
}
