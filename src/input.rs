//! Input events shared by the PS/2, USB HID, and serial drivers.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Char(u8),
    Enter,
    Backspace,
    Escape,
    Tab,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    PageUp,
    PageDown,
    Home,
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputEvent {
    Key(Key),
    /// Relative mouse movement. `buttons` is a bitmask: bit 0 left,
    /// bit 1 right, bit 2 middle.
    MouseRelative {
        dx: i32,
        dy: i32,
        buttons: u8,
        wheel: i32,
    },
    /// Absolute pointer position, scaled to 0..=32767 on both axes
    /// (USB tablet style).
    MouseAbsolute {
        x: u16,
        y: u16,
        buttons: u8,
    },
}
