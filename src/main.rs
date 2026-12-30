#![no_std]
#![no_main]

//! 響OS (HibikiOS) v0.4.1 — a music-playback-dedicated OS.
//!
//! Power on and you are on the playback screen: pick a track from
//! your own MP3/FLAC/WAV library (FAT disk), play, volume, next,
//! shuffle, repeat. No desktop, no notifications, no updates.
//! The ambience places from v0.1.0 remain as an optional layer/mode.
//!
//! Kernel and software are all written from scratch in this repository
//! (no Linux, no external crates). UEFI is used only as a bootloader:
//! framebuffer + DMA memory + settings variable, then ExitBootServices.
//! After that the kernel drives the framebuffer, PS/2 keyboard and
//! mouse, USB HID mouse/tablet (xHCI), RTC and Intel HD Audio directly.
//!
//! Motion language: one consistent ease-out / spring system — place
//! changes crossfade with a slight zoom (audio crossfades too), the Dock
//! magnifies, panels grow out of the Dock, slider knobs spring after the
//! target value. Everything is interruptible; input is never queued
//! behind an animation. Frame pacing targets 60 fps.

mod ahci;
mod hda;
mod pci;
mod player;
mod scene;
mod serial;
mod uefi;
mod xhci;

use oto_os::anim::{ease_out_cubic, lerp, Spring};
use oto_os::color::TempLut;
use oto_os::input::InputEvent;
use oto_os::mouse::{
    point_in_circle, slider_value, Pointer, PressKind, Ps2MouseParser, Ps2Packet, Rect,
    CURSOR_BITMAP, CURSOR_H, CURSOR_HOT_X, CURSOR_HOT_Y, CURSOR_W,
};
use oto_os::synth::{Params, Synth};
use player::{Grouping, Player, Repeat};
use core::arch::asm;
use core::fmt::Write as _;
use core::panic::PanicInfo;
use scene::{blend, rgb, Canvas, Particles, H, W};

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    serial::write_str("\n[hibiki-os] PANIC");
    if let Some(location) = info.location() {
        serial::write_str(" at ");
        serial::write_str(location.file());
        serial::write_str(":");
        serial::write_u64(location.line() as u64);
    }
    serial::write_str("\n");
    loop {
        unsafe { asm!("cli", "hlt", options(nomem, nostack)) };
    }
}

// ---------------------------------------------------------------- places

pub struct Place {
    pub name: &'static str,
    pub short: &'static str,
    pub subtitle: &'static str,
    pub layers: [f32; 4], // rain, wind, pad, room
    pub wall: f32,
    pub temp: f32, // -100 cool .. +100 warm
    pub chord: [f32; 4],
    pub particles: usize,
}

pub const PLACES: [Place; 5] = [
    Place {
        name: "2013年、雨の家",
        short: "雨の家",
        subtitle: "窓の外は雨。部屋の明かりと、遠い和音。",
        layers: [0.85, 0.15, 0.55, 0.35],
        wall: 0.45,
        temp: 35.0,
        chord: [110.0, 164.81, 220.0, 246.94],
        particles: 0,
    },
    Place {
        name: "雪の巨大団地",
        short: "雪の団地",
        subtitle: "雪と風。窓明かりの向こうの低い響き。",
        layers: [0.0, 0.80, 0.60, 0.20],
        wall: 0.65,
        temp: -55.0,
        chord: [73.42, 110.0, 146.83, 174.61],
        particles: 1,
    },
    Place {
        name: "誰もいないモール",
        short: "モール",
        subtitle: "空っぽの吹き抜けに、音楽だけが反響する。",
        layers: [0.0, 0.05, 0.85, 0.50],
        wall: 0.90,
        temp: 10.0,
        chord: [87.31, 130.81, 164.81, 220.0],
        particles: 2,
    },
    Place {
        name: "深夜の寮",
        short: "深夜の寮",
        subtitle: "机の明かり、湯気、静かな部屋の音。",
        layers: [0.35, 0.10, 0.40, 0.65],
        wall: 0.55,
        temp: 55.0,
        chord: [130.81, 196.0, 261.63, 329.63],
        particles: 3,
    },
    Place {
        name: "夜の駅ホーム",
        short: "駅ホーム",
        subtitle: "終電のあとのホーム。風と、遠い信号。",
        layers: [0.15, 0.45, 0.50, 0.30],
        wall: 0.35,
        temp: -25.0,
        chord: [82.41, 123.47, 164.81, 196.0],
        particles: 4,
    },
];

const LAYER_NAMES: [&str; 4] = ["雨", "風", "遠い音", "部屋の音"];

// ---------------------------------------------------------------- buffers

#[repr(C, align(64))]
struct AlignedBuffer([u32; W * H]);
static mut BACK: AlignedBuffer = AlignedBuffer([0; W * H]);
/// All five place backgrounds, painted once at boot so switching places
/// never hitches on painting.
static mut BG: [AlignedBuffer; 5] = [const { AlignedBuffer([0; W * H]) }; 5];
/// Baked frame used when a transition is interrupted mid-flight.
static mut SNAP: AlignedBuffer = AlignedBuffer([0; W * H]);
static mut MEMORY_MAP: [u8; 32 * 1024] = [0; 32 * 1024];
static mut SYNTH: core::mem::MaybeUninit<Synth> = core::mem::MaybeUninit::uninit();
static mut PLAYER: core::mem::MaybeUninit<Player> = core::mem::MaybeUninit::uninit();

fn back_buffer() -> &'static mut [u32] {
    unsafe { &mut (*core::ptr::addr_of_mut!(BACK)).0 }
}
fn bg_buffer(index: usize) -> &'static mut [u32] {
    unsafe { &mut (*core::ptr::addr_of_mut!(BG))[index].0 }
}
fn bg_slice(index: usize) -> &'static [u32] {
    unsafe { &(*core::ptr::addr_of!(BG))[index].0 }
}
fn snap_buffer() -> &'static mut [u32] {
    unsafe { &mut (*core::ptr::addr_of_mut!(SNAP)).0 }
}
fn snap_slice() -> &'static [u32] {
    unsafe { &(*core::ptr::addr_of!(SNAP)).0 }
}

// ---------------------------------------------------------------- time

static mut TSC_HZ: u64 = 2_000_000_000;

fn read_tsc() -> u64 {
    let low: u32;
    let high: u32;
    unsafe { asm!("rdtsc", out("eax") low, out("edx") high, options(nomem, nostack)) };
    ((high as u64) << 32) | low as u64
}

unsafe fn outb(port: u16, value: u8) {
    asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack));
}
unsafe fn inb(port: u16) -> u8 {
    let value: u8;
    asm!("in al, dx", out("al") value, in("dx") port, options(nomem, nostack));
    value
}

/// Calibrate the TSC against PIT channel 0 over ~10 ms (fast boot: no
/// waiting for an RTC second boundary, so sound starts immediately).
fn calibrate_tsc() {
    fn pit_count() -> u16 {
        unsafe {
            outb(0x43, 0x00); // latch channel 0
            let lo = inb(0x40) as u16;
            let hi = inb(0x40) as u16;
            (hi << 8) | lo
        }
    }
    unsafe {
        // Channel 0, lo/hi, mode 2, divisor 65536 (18.2 Hz wrap).
        outb(0x43, 0x34);
        outb(0x40, 0x00);
        outb(0x40, 0x00);
    }
    // Let the counter start, then measure TSC over 11932 PIT ticks (10 ms).
    let start_count = pit_count();
    let start_tsc = read_tsc();
    let mut spins = 0u64;
    loop {
        let elapsed_counts = start_count.wrapping_sub(pit_count()) as u32;
        if elapsed_counts >= 11932 {
            let elapsed_tsc = read_tsc().saturating_sub(start_tsc);
            if elapsed_tsc > 100_000 {
                unsafe { TSC_HZ = elapsed_tsc * 100 };
            }
            break;
        }
        spins += 1;
        if spins > 50_000_000 {
            break; // keep the 2 GHz default rather than hang
        }
        core::hint::spin_loop();
    }
    serial::write_str("[hibiki-os] TSC ");
    serial::write_u64(unsafe { TSC_HZ } / 1_000_000);
    serial::write_str(" MHz\n");
}

fn now_ms(boot_tsc: u64) -> u64 {
    read_tsc().saturating_sub(boot_tsc) * 1000 / unsafe { TSC_HZ }
}
fn now_us(boot_tsc: u64) -> u64 {
    read_tsc().saturating_sub(boot_tsc) * 1_000_000 / unsafe { TSC_HZ }
}

/// CMOS RTC time as (hour, minute, second) in JST (RTC assumed UTC).
fn rtc_jst() -> (u32, u32, u32) {
    fn cmos(register: u8) -> u8 {
        unsafe {
            outb(0x70, register);
            inb(0x71)
        }
    }
    let mut spins = 0;
    while cmos(0x0a) & 0x80 != 0 && spins < 100_000 {
        spins += 1;
    }
    let status_b = cmos(0x0b);
    let binary = status_b & 0x04 != 0;
    let decode = |v: u8| -> u32 {
        if binary {
            v as u32
        } else {
            ((v >> 4) as u32) * 10 + (v & 0x0f) as u32
        }
    };
    let second = decode(cmos(0x00)) % 60;
    let minute = decode(cmos(0x02)) % 60;
    let hour_raw = cmos(0x04);
    let hour = if status_b & 0x02 != 0 {
        decode(hour_raw) % 24
    } else {
        let pm = hour_raw & 0x80 != 0;
        let h12 = decode(hour_raw & 0x7f) % 12;
        if pm { h12 + 12 } else { h12 }
    };
    ((hour + 9) % 24, minute, second)
}

// ---------------------------------------------------------------- settings

#[derive(Clone, Copy)]
struct Settings {
    place: usize,
    temp: f32,
    master: f32,
    wall: f32,
    layers: [f32; 4],
    file_gain: f32,
    ambience_on: bool,
    repeat: u8, // 0 off, 1 all, 2 one
    shuffle: bool,
    chime_on: bool,
    last_track_hash: u32,
    last_position_sec: u32,
}

impl Settings {
    fn defaults() -> Self {
        Self {
            place: 0,
            temp: PLACES[0].temp,
            master: 0.35,
            wall: PLACES[0].wall,
            layers: PLACES[0].layers,
            file_gain: 0.8,
            ambience_on: false,
            repeat: 1,
            shuffle: false,
            chime_on: false,
            last_track_hash: 0,
            last_position_sec: 0,
        }
    }
    fn serialize(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(b"AMBI");
        out[4] = 2;
        out[5] = self.place as u8;
        out[6] = (self.temp + 100.0) as u8; // 0..200
        out[7] = (self.master * 100.0) as u8;
        out[8] = (self.wall * 100.0) as u8;
        for i in 0..4 {
            out[9 + i] = (self.layers[i] * 100.0) as u8;
        }
        out[13] = (self.file_gain * 100.0) as u8;
        out[14] = self.ambience_on as u8;
        out[15] = self.repeat;
        out[16] = self.shuffle as u8;
        out[17] = self.chime_on as u8;
        out[18..22].copy_from_slice(&self.last_track_hash.to_le_bytes());
        out[22..26].copy_from_slice(&self.last_position_sec.to_le_bytes());
        let checksum: u32 = out[..60].iter().map(|&b| b as u32).sum();
        out[60..64].copy_from_slice(&checksum.to_le_bytes());
        out
    }
    fn deserialize(data: &[u8]) -> Option<Self> {
        if data.len() < 32 || &data[0..4] != b"AMBI" {
            return None;
        }
        let mut s = Self::defaults();
        if data[4] == 1 {
            // v0.1.0 settings
            let stored = u32::from_le_bytes(data[28..32].try_into().ok()?);
            let checksum: u32 = data[..28].iter().map(|&b| b as u32).sum();
            if stored != checksum {
                return None;
            }
        } else if data[4] == 2 && data.len() >= 64 {
            let stored = u32::from_le_bytes(data[60..64].try_into().ok()?);
            let checksum: u32 = data[..60].iter().map(|&b| b as u32).sum();
            if stored != checksum {
                return None;
            }
            s.file_gain = (data[13] as f32 / 100.0).clamp(0.0, 1.0);
            s.ambience_on = data[14] != 0;
            s.repeat = data[15].min(2);
            s.shuffle = data[16] != 0;
            s.chime_on = data[17] != 0;
            s.last_track_hash = u32::from_le_bytes(data[18..22].try_into().ok()?);
            s.last_position_sec = u32::from_le_bytes(data[22..26].try_into().ok()?);
        } else {
            return None;
        }
        s.place = (data[5] as usize).min(PLACES.len() - 1);
        s.temp = (data[6] as f32 - 100.0).clamp(-100.0, 100.0);
        s.master = (data[7] as f32 / 100.0).clamp(0.0, 0.7);
        s.wall = (data[8] as f32 / 100.0).clamp(0.0, 1.0);
        for i in 0..4 {
            s.layers[i] = (data[9 + i] as f32 / 100.0).clamp(0.0, 1.0);
        }
        Some(s)
    }
}

#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}
const VENDOR_GUID: Guid = Guid {
    data1: 0x61_6d_62_69,
    data2: 0x2026,
    data3: 0x1227,
    data4: [0xa1, 0x6c, 0x61, 0x6d, 0x62, 0x69, 0x6f, 0x73],
};
const VARIABLE_NAME: [u16; 17] = [
    b'A' as u16, b'm' as u16, b'b' as u16, b'i' as u16, b'e' as u16, b'n' as u16,
    b'c' as u16, b'e' as u16, b'S' as u16, b'e' as u16, b't' as u16, b't' as u16,
    b'i' as u16, b'n' as u16, b'g' as u16, b's' as u16, 0,
];
type GetVariableFn =
    unsafe extern "efiapi" fn(*const u16, *const Guid, *mut u32, *mut usize, *mut u8) -> usize;
type SetVariableFn =
    unsafe extern "efiapi" fn(*const u16, *const Guid, u32, usize, *const u8) -> usize;

fn settings_load(runtime_services: usize) -> Option<Settings> {
    if runtime_services == 0 {
        return None;
    }
    unsafe {
        let get_variable: GetVariableFn =
            core::mem::transmute(*(runtime_services as *const usize).add(72 / 8));
        let mut buffer = [0u8; 64];
        let mut size = buffer.len();
        let mut attrs = 0u32;
        let status = get_variable(
            VARIABLE_NAME.as_ptr(),
            &VENDOR_GUID,
            &mut attrs,
            &mut size,
            buffer.as_mut_ptr(),
        );
        if status != 0 {
            return None;
        }
        Settings::deserialize(&buffer[..size.min(buffer.len())])
    }
}

fn settings_save(runtime_services: usize, settings: &Settings) -> bool {
    if runtime_services == 0 {
        return false;
    }
    unsafe {
        let set_variable: SetVariableFn =
            core::mem::transmute(*(runtime_services as *const usize).add(88 / 8));
        let data = settings.serialize();
        set_variable(
            VARIABLE_NAME.as_ptr(),
            &VENDOR_GUID,
            0x1 | 0x2 | 0x4,
            data.len(),
            data.as_ptr(),
        ) == 0
    }
}

// ---------------------------------------------------------------- input

#[derive(Clone, Copy, PartialEq, Eq)]
enum Key {
    Place(usize),
    NextPlace,
    PrevPlace,
    PlayStop,
    TempDown,
    TempUp,
    TempPreset(i32), // -70, 0, +70
    RowUp,
    RowDown,
    AdjustUp,
    AdjustDown,
    Panel,
    Timer,
    Dim,
    Enter,
    NextTrack,
    PrevTrack,
    RepeatCycle,
    ShuffleToggle,
    ModeToggle,
    GroupingCycle,
    AmbienceToggle,
    ChimeToggle,
    SeekBack,
    SeekForward,
    // Serial-only test hooks (documented in scripts/test-qemu.py).
    TestRainSolo,
    TestPadSolo,
    TestRestore,
    TestStop,
    TestGo,
    TestWarmMax,
    TestCoolMax,
    TestNeutral,
    TestTimerShort,
    TestPerf,
    TestMousePos,
}

/// One input event from the PS/2 controller (keyboard or mouse).
enum Ps2Input {
    Key(Key),
    Mouse(Ps2Packet),
}

fn ps2_wait_write() -> bool {
    for _ in 0..100_000 {
        if unsafe { inb(0x64) } & 0x02 == 0 {
            return true;
        }
    }
    false
}

fn ps2_wait_read() -> Option<u8> {
    for _ in 0..200_000 {
        if unsafe { inb(0x64) } & 0x01 != 0 {
            return Some(unsafe { inb(0x60) });
        }
    }
    None
}

/// Send a command byte to the PS/2 mouse (auxiliary port) and wait
/// for its ACK. Returns false on timeout / no mouse.
fn ps2_aux_cmd(cmd: u8) -> bool {
    if !ps2_wait_write() {
        return false;
    }
    unsafe { outb(0x64, 0xd4) }; // next data byte goes to the mouse
    if !ps2_wait_write() {
        return false;
    }
    unsafe { outb(0x60, cmd) };
    // ACK is 0xfa; tolerate a stray byte or two before it.
    for _ in 0..4 {
        match ps2_wait_read() {
            Some(0xfa) => return true,
            Some(_) => continue,
            None => return false,
        }
    }
    false
}

fn ps2_aux_cmd_data(cmd: u8, data: u8) -> bool {
    ps2_aux_cmd(cmd) && ps2_aux_cmd(data)
}

/// Initialise the PS/2 mouse from scratch: enable the auxiliary port,
/// set defaults, probe for the IntelliMouse wheel extension (sample
/// rates 200/100/80 then read device ID), set resolution/sample rate
/// and enable packet reporting. Returns (present, wheel_mode).
fn ps2_mouse_init() -> (bool, bool) {
    unsafe {
        // Enable auxiliary (mouse) port.
        if !ps2_wait_write() {
            return (false, false);
        }
        outb(0x64, 0xa8);
        // Controller config: enable aux clock (clear bit 5), keep the
        // keyboard clock enabled (clear bit 4). IRQs stay masked (cli);
        // everything is polled.
        if !ps2_wait_write() {
            return (false, false);
        }
        outb(0x64, 0x20); // read config byte
        let config = match ps2_wait_read() {
            Some(v) => v,
            None => return (false, false),
        };
        if !ps2_wait_write() {
            return (false, false);
        }
        outb(0x64, 0x60); // write config byte
        if !ps2_wait_write() {
            return (false, false);
        }
        outb(0x60, config & !0x30);
    }
    if !ps2_aux_cmd(0xf6) {
        // No ACK: probably no PS/2 mouse. USB may still provide one.
        return (false, false);
    }
    // IntelliMouse wheel probe.
    let mut wheel = false;
    if ps2_aux_cmd_data(0xf3, 200) && ps2_aux_cmd_data(0xf3, 100) && ps2_aux_cmd_data(0xf3, 80) {
        if ps2_aux_cmd(0xf2) {
            if let Some(id) = ps2_wait_read() {
                wheel = id == 3 || id == 4;
            }
        }
    }
    let _ = ps2_aux_cmd_data(0xe8, 0x02); // resolution: 4 counts/mm
    let _ = ps2_aux_cmd_data(0xf3, 100); // sample rate 100/s
    if !ps2_aux_cmd(0xf4) {
        return (false, false); // enable reporting failed
    }
    // Drain anything stale (BAT result, extra ACKs).
    for _ in 0..200_000 {
        if unsafe { inb(0x64) } & 0x01 != 0 {
            let _ = unsafe { inb(0x60) };
        } else {
            break;
        }
    }
    (true, wheel)
}

/// Poll the PS/2 controller once. Status bit 5 tells mouse bytes from
/// keyboard bytes, so both devices share the data port safely.
fn ps2_poll(extended: &mut bool, parser: &mut Ps2MouseParser) -> Option<Ps2Input> {
    for _ in 0..128 {
        let status = unsafe { inb(0x64) };
        if status & 0x01 == 0 {
            return None;
        }
        let code = unsafe { inb(0x60) };
        if status & 0x20 != 0 {
            if let Some(packet) = parser.feed(code) {
                return Some(Ps2Input::Mouse(packet));
            }
            continue;
        }
        if code == 0xe0 {
            *extended = true;
            continue;
        }
        let was_extended = *extended;
        *extended = false;
        if code & 0x80 != 0 {
            continue; // key release
        }
        let key = if was_extended {
            match code {
                0x4b => Some(Key::PrevPlace),
                0x4d => Some(Key::NextPlace),
                0x48 => Some(Key::RowUp),
                0x50 => Some(Key::RowDown),
                _ => None,
            }
        } else {
            match code {
                0x02..=0x06 => Some(Key::Place((code - 0x02) as usize)),
                0x07 => Some(Key::TempPreset(-70)),
                0x08 => Some(Key::TempPreset(0)),
                0x09 => Some(Key::TempPreset(70)),
                0x39 => Some(Key::PlayStop),
                0x1a => Some(Key::TempDown), // [
                0x1b => Some(Key::TempUp),   // ]
                0x0d => Some(Key::AdjustUp), // =
                0x0c => Some(Key::AdjustDown), // -
                0x4e => Some(Key::AdjustUp), // numpad +
                0x4a => Some(Key::AdjustDown), // numpad -
                0x19 | 0x0f => Some(Key::Panel), // P / Tab
                0x14 => Some(Key::Timer),    // T
                0x20 => Some(Key::Dim),      // D
                0x01 => Some(Key::Dim),      // Esc also toggles dim off/on
                0x1c => Some(Key::Enter),
                0x31 => Some(Key::NextTrack), // N
                0x30 => Some(Key::PrevTrack), // B
                0x13 => Some(Key::RepeatCycle), // R
                0x1f => Some(Key::ShuffleToggle), // S
                0x32 => Some(Key::ModeToggle), // M
                0x22 => Some(Key::GroupingCycle), // G
                0x2f => Some(Key::AmbienceToggle), // V
                0x2e => Some(Key::ChimeToggle), // C
                0x24 => Some(Key::SeekBack),  // J
                0x25 => Some(Key::SeekForward), // K
                _ => None,
            }
        };
        if let Some(key) = key {
            return Some(Ps2Input::Key(key));
        }
    }
    None
}

/// Character -> action, shared by the serial test keys and USB HID
/// keyboard reports.
fn char_to_key(byte: u8) -> Option<Key> {
    match byte {
        b'1'..=b'5' => Some(Key::Place((byte - b'1') as usize)),
        b'6' => Some(Key::TempPreset(-70)),
        b'7' => Some(Key::TempPreset(0)),
        b'8' => Some(Key::TempPreset(70)),
        b' ' => Some(Key::PlayStop),
        b'[' => Some(Key::TempDown),
        b']' => Some(Key::TempUp),
        b'+' | b'=' => Some(Key::AdjustUp),
        b'-' => Some(Key::AdjustDown),
        b'p' | b'P' => Some(Key::Panel),
        b't' | b'T' => Some(Key::Timer),
        b'd' | b'D' => Some(Key::Dim),
        b'\n' | b'\r' | b'e' => Some(Key::Enter),
        b'n' | b'N' => Some(Key::NextTrack),
        b'b' | b'B' => Some(Key::PrevTrack),
        b'r' | b'R' => Some(Key::RepeatCycle),
        b's' | b'S' => Some(Key::ShuffleToggle),
        b'm' | b'M' => Some(Key::ModeToggle),
        b'g' | b'G' => Some(Key::GroupingCycle),
        b'v' | b'V' => Some(Key::AmbienceToggle),
        b'c' | b'C' => Some(Key::ChimeToggle),
        b'j' | b'J' => Some(Key::SeekBack),
        b'k' | b'K' => Some(Key::SeekForward),
        b'u' => Some(Key::RowUp),
        b'i' => Some(Key::RowDown),
        b'>' => Some(Key::NextPlace),
        b'<' => Some(Key::PrevPlace),
        _ => None,
    }
}

fn serial_poll() -> Option<Key> {
    let byte = serial::read_byte()?;
    // Serial-only test hooks first (documented in scripts/test-qemu.py);
    // note some letters differ from the USB-keyboard mapping above.
    match byte {
        b'R' => Some(Key::TestRainSolo),
        b'P' => Some(Key::TestPadSolo),
        b'A' => Some(Key::TestRestore),
        b'S' => Some(Key::TestStop),
        b'G' => Some(Key::TestGo),
        b'W' => Some(Key::TestWarmMax),
        b'C' => Some(Key::TestCoolMax),
        b'N' => Some(Key::TestNeutral),
        b't' => Some(Key::TestTimerShort),
        b'F' => Some(Key::TestPerf),
        b'?' => Some(Key::TestMousePos),
        _ => char_to_key(byte),
    }
}

// ---------------------------------------------------------------- state

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Player,
    Ambience,
}

struct State {
    mode: Mode,
    ambience_on: bool,
    file_gain: f32,
    file_gain_disp: Spring,
    chime_on: bool,
    sel_y: Spring, // library selection highlight position (row units)
    jacket_scale: Spring,
    place: usize,
    prev_place: usize,
    prev_is_snapshot: bool,
    transition: f32, // 0..1, 1 = settled
    lite: bool, // adaptive quality: opaque panels, fewer particles
    playing: bool,
    temp_target: f32,
    temp: Spring,
    layers: [f32; 4],
    layer_disp: [Spring; 4],
    wall: f32,
    wall_disp: Spring,
    master: f32,
    master_disp: Spring,
    row: usize, // 0 temp, 1..4 layers, 5 wall, 6 master
    panel_open: bool,
    panel: Spring,
    dim: bool,
    dim_anim: Spring,
    dock_scale: [Spring; 5],
    timer_deadline_ms: Option<u64>,
    timer_total_ms: u64,
    timer_choice: usize,
    settings_dirty_at_ms: Option<u64>,
    audio_ok: bool,
    pointer: Pointer<Target>,
    seek_preview: Option<f32>,
    play_scale: Spring,
    mouse_ok: bool,
    vu: [oto_os::vu::VuMeter; 2], // L/R needle VU meters
}

impl State {
    fn new(settings: &Settings) -> Self {
        let place = settings.place;
        Self {
            mode: Mode::Player,
            ambience_on: settings.ambience_on,
            file_gain: settings.file_gain,
            file_gain_disp: Spring::new(settings.file_gain),
            chime_on: settings.chime_on,
            sel_y: Spring::new(0.0),
            jacket_scale: Spring::new(1.0),
            place,
            prev_place: place,
            prev_is_snapshot: false,
            transition: 1.0,
            lite: true, // start lite; adaptive logic upgrades when there is headroom
            playing: true,
            temp_target: settings.temp,
            temp: Spring::new(settings.temp),
            layers: settings.layers,
            layer_disp: [
                Spring::new(settings.layers[0]),
                Spring::new(settings.layers[1]),
                Spring::new(settings.layers[2]),
                Spring::new(settings.layers[3]),
            ],
            wall: settings.wall,
            wall_disp: Spring::new(settings.wall),
            master: settings.master,
            master_disp: Spring::new(settings.master),
            row: 0,
            panel_open: false,
            panel: Spring::new(0.0),
            dim: false,
            dim_anim: Spring::new(0.0),
            dock_scale: [Spring::new(1.0); 5],
            timer_deadline_ms: None,
            timer_total_ms: 0,
            timer_choice: 0,
            settings_dirty_at_ms: None,
            audio_ok: false,
            pointer: Pointer::new(640, 360),
            seek_preview: None,
            play_scale: Spring::new(1.0),
            mouse_ok: false,
            vu: [oto_os::vu::VuMeter::new(); 2],
        }
    }

    fn synth_params(&self, fade: f32, file_playing: bool) -> Params {
        Params {
            rain: self.layers[0],
            wind: self.layers[1],
            pad: self.layers[2],
            room: self.layers[3],
            wall: self.wall,
            master: self.master,
            play: if self.playing && self.ambience_on { fade } else { 0.0 },
            chord: PLACES[self.place].chord,
            file: self.file_gain,
            file_play: if file_playing { fade } else { 0.0 },
        }
    }

    fn mark_dirty(&mut self, now: u64) {
        self.settings_dirty_at_ms = Some(now);
    }

    fn settings(&self, player: &Player, synth: &Synth) -> Settings {
        let (hash, pos) = match player.display_current {
            Some(track) => (
                path_hash(player.tracks[track].path_str()),
                player.position_seconds(synth) as u32,
            ),
            None => (0, 0),
        };
        Settings {
            place: self.place,
            temp: self.temp_target,
            master: self.master,
            wall: self.wall,
            layers: self.layers,
            file_gain: self.file_gain,
            ambience_on: self.ambience_on,
            repeat: match player.repeat {
                Repeat::Off => 0,
                Repeat::All => 1,
                Repeat::One => 2,
            },
            shuffle: player.shuffle,
            chime_on: self.chime_on,
            last_track_hash: hash,
            last_position_sec: pos,
        }
    }
}

fn path_hash(path: &str) -> u32 {
    let mut h = 2166136261u32;
    for b in path.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

// ---------------------------------------------------------------- mouse UI

/// Everything the pointer can hover / press / drag. Geometry for each
/// target lives in the layout constants below and is shared by the
/// drawing code and `hit_test`, so what you see is what you click.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Track(usize), // position in display order
    Grouping,
    Jacket,
    Play,
    Prev,
    Next,
    Seek,
    RepeatChip,
    ShuffleChip,
    AmbienceChip,
    ChimeChip,
    PanelBtn,
    TimerBtn,
    DimBtn,
    ModeBtn,
    TempSlider,
    TempPreset(i32),
    PanelSlider(usize), // settings row 1..=7
    PanelClose,
    Dock(usize),
    Library, // wheel scroll area
    DimExit,
}

// Library panel geometry.
const LIB_X: i32 = 24;
const LIB_Y: i32 = 76;
const LIB_W: i32 = 436;
const LIB_H: i32 = 524;
const LIST_TOP: i32 = LIB_Y + 56;
const ROW_H: i32 = 30;
// Jacket / transport geometry.
const JACKET_X: i32 = 492;
const JACKET_Y: i32 = 64;
const JACKET_SIZE: i32 = 320;
const PROGRESS_X: i32 = 492;
const PROGRESS_W: i32 = 764;
const PROGRESS_Y: i32 = 442;
const SEEK_TRACK_X: i32 = PROGRESS_X + 64;
const SEEK_TRACK_W: i32 = PROGRESS_W - 128;
const TRANSPORT_CX: i32 = PROGRESS_X + PROGRESS_W / 2;
const TRANSPORT_CY: i32 = PROGRESS_Y + 52;
// Settings panel geometry (settled position).
const PANEL_X: i32 = 928;
const PANEL_Y: i32 = 60;
const PANEL_W: i32 = 328;
const PANEL_H: i32 = 566;
const PANEL_IX: i32 = PANEL_X + 24;
const PANEL_IW: i32 = PANEL_W - 48;
const TEMP_SLIDER_Y: i32 = PANEL_Y + 58 + 30;
const PANEL_ROWS_Y: i32 = PANEL_Y + 136;
const PANEL_ROW_H: i32 = 44;
// Dock geometry (ambience mode).
const DOCK_Y: i32 = 626;
const DOCK_ICON_BOTTOM: i32 = DOCK_Y + 66;

fn dock_center(place: usize) -> i32 {
    640 + (place as i32 - 2) * 88
}

/// Panel rectangle at the current open/close animation position
/// (grows out of the Dock, genie-style).
fn panel_rect(state: &State) -> Rect {
    let t = ease_out_cubic(state.panel.pos.clamp(0.0, 1.0));
    let from = (dock_center(state.place) - 30, 640, 60, 60);
    Rect::new(
        lerp(from.0 as f32, PANEL_X as f32, t) as i32,
        lerp(from.1 as f32, PANEL_Y as f32, t) as i32,
        lerp(from.2 as f32, PANEL_W as f32, t) as i32,
        lerp(from.3 as f32, PANEL_H as f32, t) as i32,
    )
}

/// Library display rows: group headers interleaved with tracks.
/// Returns (row of each order position, total rows, scroll, visible).
fn library_layout(player: &Player) -> ([usize; player::MAX_TRACKS], usize, usize, usize) {
    let mut row_of_track = [0usize; player::MAX_TRACKS];
    let mut total_rows = 0usize;
    let mut last_group = "";
    for pos in 0..player.track_count {
        let track = player.order[pos];
        let group = player.group_label(track);
        if group != last_group {
            total_rows += 1;
            last_group = group;
        }
        row_of_track[pos] = total_rows;
        total_rows += 1;
    }
    let visible = ((LIB_H - 72 - 30) / ROW_H) as usize;
    let scroll = if player.track_count > 0 {
        let sel_row = row_of_track[player.selected.min(player.track_count - 1)];
        sel_row
            .saturating_sub(visible / 2)
            .min(total_rows.saturating_sub(visible))
    } else {
        0
    };
    (row_of_track, total_rows, scroll, visible)
}

/// Top action chips （調整/タイマー/暗転/モード）. Player mode: top-left.
/// Ambience mode: top-right under the status pill.
fn top_chips(state: &State) -> [(Target, &'static str, Rect); 4] {
    let labels: [(Target, &str); 4] = [
        (Target::PanelBtn, "調整"),
        (Target::TimerBtn, "タイマー"),
        (Target::DimBtn, "暗転"),
        (
            Target::ModeBtn,
            if state.mode == Mode::Player { "環境音" } else { "再生画面" },
        ),
    ];
    let mut rects = [(Target::PanelBtn, "", Rect::new(0, 0, 0, 0)); 4];
    if state.mode == Mode::Player {
        let mut x = 24;
        for (i, (target, label)) in labels.iter().enumerate() {
            let w = text_width(label, 1) + 28;
            rects[i] = (*target, label, Rect::new(x, 24, w, 36));
            x += w + 8;
        }
    } else {
        let total: i32 = labels.iter().map(|(_, l)| text_width(l, 1) + 28).sum::<i32>() + 24;
        let mut x = W as i32 - 24 - total;
        for (i, (target, label)) in labels.iter().enumerate() {
            let w = text_width(label, 1) + 28;
            rects[i] = (*target, label, Rect::new(x, 64, w, 36));
            x += w + 8;
        }
    }
    rects
}

/// Repeat/shuffle/ambience/chime chips under the track title.
fn state_chips(state: &State, player: &Player) -> [(Target, [u8; 40], usize, Rect); 4] {
    let mut chips = [(Target::RepeatChip, [0u8; 40], 0usize, Rect::new(0, 0, 0, 0)); 4];
    let mut labels: [FmtBuf; 4] = [FmtBuf::new(), FmtBuf::new(), FmtBuf::new(), FmtBuf::new()];
    let _ = write!(
        labels[0],
        "リピート:{}",
        match player.repeat {
            Repeat::Off => "なし",
            Repeat::All => "全曲",
            Repeat::One => "1曲",
        }
    );
    let _ = write!(labels[1], "シャッフル:{}", if player.shuffle { "入" } else { "切" });
    let _ = write!(labels[2], "環境音:{}", if state.ambience_on { "入" } else { "切" });
    let _ = write!(labels[3], "時報:{}", if state.chime_on { "入" } else { "切" });
    let targets = [
        Target::RepeatChip,
        Target::ShuffleChip,
        Target::AmbienceChip,
        Target::ChimeChip,
    ];
    // Video stage takes the right side; chips move under transport.
    let (mut x, chip_y) = if player.display_is_video() {
        (640, 590)
    } else {
        (824, 206)
    };
    if player.display_is_video() {
        let total: i32 = labels.iter().map(|l| text_width(l.as_str(), 1) + 18).sum::<i32>() + 18;
        x = 874 - total / 2;
    }
    for i in 0..4 {
        let text = labels[i].as_str();
        let w = text_width(text, 1) + 18;
        let mut bytes = [0u8; 40];
        let n = text.len().min(40);
        bytes[..n].copy_from_slice(&text.as_bytes()[..n]);
        chips[i] = (targets[i], bytes, n, Rect::new(x, chip_y, w, 28));
        x += w + 6;
    }
    chips
}

fn hit_test(state: &State, player: &Player, x: i32, y: i32) -> Option<Target> {
    if state.dim {
        return Some(Target::DimExit);
    }
    // Settings panel floats above everything else.
    if state.panel_open && state.panel.pos > 0.85 {
        let rect = panel_rect(state);
        if rect.contains(x, y) {
            if Rect::new(PANEL_X + PANEL_W - 110, PANEL_Y + 8, 100, 36).contains(x, y) {
                return Some(Target::PanelClose);
            }
            if Rect::new(PANEL_IX - 8, TEMP_SLIDER_Y - 14, PANEL_IW + 16, 36).contains(x, y) {
                return Some(Target::TempSlider);
            }
            // Preset labels under the temperature slider (thirds).
            let preset_y = PANEL_Y + 58 + 50;
            if Rect::new(PANEL_IX, preset_y - 4, PANEL_IW, 26).contains(x, y) {
                let third = ((x - PANEL_IX) * 3 / PANEL_IW).clamp(0, 2);
                return Some(Target::TempPreset([-70, 0, 70][third as usize]));
            }
            for row in 1..=7usize {
                let row_y = PANEL_ROWS_Y + (row as i32 - 1) * PANEL_ROW_H;
                if Rect::new(PANEL_IX - 10, row_y - 6, PANEL_IW + 20, PANEL_ROW_H).contains(x, y) {
                    return Some(Target::PanelSlider(row));
                }
            }
            return Some(Target::PanelClose); // panel background: no-op target
        }
    }
    for (target, _, rect) in top_chips(state) {
        if rect.contains(x, y) {
            return Some(target);
        }
    }
    if state.mode == Mode::Player {
        // Transport buttons.
        if point_in_circle(x, y, TRANSPORT_CX, TRANSPORT_CY, 40) {
            return Some(Target::Play);
        }
        if point_in_circle(x, y, TRANSPORT_CX - 110, TRANSPORT_CY, 30) {
            return Some(Target::Prev);
        }
        if point_in_circle(x, y, TRANSPORT_CX + 110, TRANSPORT_CY, 30) {
            return Some(Target::Next);
        }
        if Rect::new(SEEK_TRACK_X - 10, PROGRESS_Y - 14, SEEK_TRACK_W + 20, 38).contains(x, y) {
            return Some(Target::Seek);
        }
        for (target, _, _, rect) in state_chips(state, player) {
            if rect.contains(x, y) {
                return Some(target);
            }
        }
        let stage = if player.display_is_video() {
            Rect::new(492, 64, player::VIDEO_W as i32, player::VIDEO_H as i32)
        } else {
            Rect::new(JACKET_X, JACKET_Y, JACKET_SIZE, JACKET_SIZE)
        };
        if stage.contains(x, y) {
            return Some(Target::Jacket);
        }
        if Rect::new(LIB_X, LIB_Y, LIB_W, LIB_H).contains(x, y) {
            if y < LIST_TOP {
                return Some(Target::Grouping);
            }
            if player.track_count > 0 {
                let (row_of_track, _, scroll, visible) = library_layout(player);
                let row = scroll + ((y - LIST_TOP) / ROW_H).max(0) as usize;
                if row < scroll + visible {
                    for pos in 0..player.track_count {
                        if row_of_track[pos] == row {
                            return Some(Target::Track(pos));
                        }
                    }
                }
            }
            return Some(Target::Library);
        }
    } else {
        // Ambience mode: Dock places.
        for place in 0..5 {
            let cx = dock_center(place);
            if Rect::new(cx - 44, DOCK_Y - 6, 88, 92).contains(x, y) {
                return Some(Target::Dock(place));
            }
        }
    }
    None
}

/// Apply a settings-row value (0 = temperature, 1..=7 = panel rows)
/// from a 0..=1 slider fraction.
fn set_row_fraction(state: &mut State, row: usize, fraction: f32, now: u64) {
    match row {
        0 => state.temp_target = -100.0 + 200.0 * fraction.clamp(0.0, 1.0),
        1..=4 => {
            state.layers[row - 1] = fraction.clamp(0.0, 1.0);
            state.ambience_on = true;
            state.playing = true;
        }
        5 => state.file_gain = fraction.clamp(0.0, 1.0),
        6 => state.wall = fraction.clamp(0.0, 1.0),
        _ => state.master = fraction.clamp(0.0, 1.0),
    }
    state.mark_dirty(now);
}

fn slider_fraction_at(state: &State, target: Target) -> Option<f32> {
    let x = state.pointer.x;
    match target {
        Target::TempSlider => Some(slider_value(x, PANEL_IX, PANEL_IW, 0.0, 1.0)),
        Target::PanelSlider(_) => Some(slider_value(x, PANEL_IX, PANEL_IW, 0.0, 1.0)),
        Target::Seek => Some(slider_value(x, SEEK_TRACK_X, SEEK_TRACK_W, 0.0, 1.0)),
        _ => None,
    }
}

fn apply_slider_drag(state: &mut State, target: Target, now: u64) {
    if let Some(fraction) = slider_fraction_at(state, target) {
        match target {
            Target::TempSlider => set_row_fraction(state, 0, fraction, now),
            Target::PanelSlider(row) => {
                state.row = row;
                set_row_fraction(state, row, fraction, now);
            }
            Target::Seek => state.seek_preview = Some(fraction),
            _ => {}
        }
    }
}

/// Handle a left-button press transition from the pointer state machine.
fn apply_press(
    state: &mut State,
    player: &mut Player,
    synth: &mut Synth,
    kind: PressKind,
    target: Target,
    now: u64,
) {
    match kind {
        PressKind::Down => {
            // Sliders and track rows react on press (Mac-like immediacy);
            // buttons act on release so a press can be cancelled by
            // sliding off.
            match target {
                Target::Track(pos) => {
                    if pos < player.track_count {
                        player.selected = pos;
                        serial::log_fmt(format_args!("[mouse] select pos={}\n", pos));
                    }
                }
                Target::TempSlider | Target::PanelSlider(_) | Target::Seek => {
                    apply_slider_drag(state, target, now);
                }
                _ => {}
            }
        }
        PressKind::Click | PressKind::DoubleClick => {
            let double = kind == PressKind::DoubleClick;
            match target {
                Target::Track(pos) => {
                    if double && pos < player.track_count {
                        let track = player.order[pos];
                        player.play_track(track, synth);
                        state.jacket_scale.snap(0.86);
                        serial::log_fmt(format_args!("[mouse] double-click play pos={}\n", pos));
                    }
                }
                Target::Play | Target::Jacket => {
                    apply_key(state, player, synth, Key::PlayStop, now);
                    serial::log_fmt(format_args!(
                        "[mouse] play toggle -> {}\n",
                        if player.playing { "playing" } else { "paused" }
                    ));
                }
                Target::Prev => apply_key(state, player, synth, Key::PrevTrack, now),
                Target::Next => apply_key(state, player, synth, Key::NextTrack, now),
                Target::Seek => {
                    if let Some(fraction) = state.seek_preview.take() {
                        if player.duration_sec > 0.0 {
                            player.seek_to(synth, fraction * player.duration_sec);
                            serial::log_fmt(format_args!(
                                "[mouse] seek commit frac={:.3}\n",
                                fraction
                            ));
                        }
                    }
                }
                Target::Grouping => apply_key(state, player, synth, Key::GroupingCycle, now),
                Target::RepeatChip => apply_key(state, player, synth, Key::RepeatCycle, now),
                Target::ShuffleChip => apply_key(state, player, synth, Key::ShuffleToggle, now),
                Target::AmbienceChip => apply_key(state, player, synth, Key::AmbienceToggle, now),
                Target::ChimeChip => apply_key(state, player, synth, Key::ChimeToggle, now),
                Target::PanelBtn => apply_key(state, player, synth, Key::Panel, now),
                Target::TimerBtn => apply_key(state, player, synth, Key::Timer, now),
                Target::DimBtn => apply_key(state, player, synth, Key::Dim, now),
                Target::ModeBtn => apply_key(state, player, synth, Key::ModeToggle, now),
                Target::TempPreset(value) => {
                    apply_key(state, player, synth, Key::TempPreset(value), now)
                }
                Target::PanelClose => state.panel_open = false,
                Target::Dock(place) => {
                    switch_place(state, place, now);
                    state.ambience_on = true;
                    state.playing = true;
                    serial::log_fmt(format_args!("[mouse] dock place={}\n", place));
                }
                Target::TempSlider => {
                    serial::log_fmt(format_args!(
                        "[mouse] temp set {}\n",
                        state.temp_target as i32
                    ));
                }
                Target::PanelSlider(row) => {
                    serial::log_fmt(format_args!("[mouse] panel slider row={}\n", row));
                }
                Target::Library => {}
                Target::DimExit => state.dim = false,
            }
        }
        PressKind::Cancelled => {
            state.seek_preview = None;
        }
    }
}

/// Feed one pointer update (position already moved, or buttons/wheel).
/// `wheel_down` is positive when scrolling down.
fn handle_pointer(
    state: &mut State,
    player: &mut Player,
    synth: &mut Synth,
    buttons: Option<u8>,
    wheel_down: i32,
    now: u64,
) {
    // Clicking outside an open settings panel closes it (popover
    // behaviour) and swallows that press.
    let target = hit_test(state, player, state.pointer.x, state.pointer.y);
    state.pointer.hover = target;
    if let Some(new_buttons) = buttons {
        let old = state.pointer.buttons;
        // Right button: settings panel. Middle: dim.
        if new_buttons & 2 != 0 && old & 2 == 0 && !state.dim {
            state.panel_open = !state.panel_open;
            serial::log("[mouse] right-click panel toggle\n");
        }
        if new_buttons & 4 != 0 && old & 4 == 0 {
            state.dim = !state.dim;
        }
        let left_down_edge = new_buttons & 1 != 0 && old & 1 == 0;
        if left_down_edge
            && state.panel_open
            && state.panel.pos > 0.85
            && !panel_rect(state).contains(state.pointer.x, state.pointer.y)
            && target != Some(Target::PanelBtn)
        {
            state.panel_open = false;
            // Register the press with no target so the release is inert.
            let _ = state.pointer.set_buttons(new_buttons, None, now);
            serial::log("[mouse] click outside closes panel\n");
            return;
        }
        if let Some((kind, pressed_target)) = state.pointer.set_buttons(new_buttons, target, now) {
            apply_press(state, player, synth, kind, pressed_target, now);
        }
    }
    if let Some(drag_target) = state.pointer.update_drag() {
        apply_slider_drag(state, drag_target, now);
    }
    if wheel_down != 0 && !state.dim {
        match target {
            Some(Target::Track(_)) | Some(Target::Library) | Some(Target::Grouping) => {
                if player.track_count > 0 {
                    let next = (player.selected as i32 + wheel_down)
                        .clamp(0, player.track_count as i32 - 1);
                    player.selected = next as usize;
                    serial::log_fmt(format_args!("[mouse] wheel select pos={}\n", next));
                }
            }
            Some(Target::TempSlider) => {
                state.temp_target =
                    (state.temp_target - wheel_down as f32 * 5.0).clamp(-100.0, 100.0);
                state.mark_dirty(now);
            }
            Some(Target::PanelSlider(row)) => {
                state.row = row;
                let current = match row {
                    1..=4 => state.layers[row - 1],
                    5 => state.file_gain,
                    6 => state.wall,
                    _ => state.master,
                };
                set_row_fraction(state, row, current - wheel_down as f32 * 0.05, now);
            }
            Some(Target::Seek) => {
                player.seek_relative(synth, -wheel_down as f32 * 5.0);
            }
            _ => {
                state.master =
                    (state.master - wheel_down as f32 * 0.03).clamp(0.0, 1.0);
                state.mark_dirty(now);
            }
        }
    }
    state.pointer.hover = hit_test(state, player, state.pointer.x, state.pointer.y);
}

fn draw_chip(c: &mut Canvas, state: &State, target: Target, label: &str, rect: Rect) {
    let hovered = state.pointer.hover == Some(target);
    let pressed = state.pointer.pressed == Some(target) && state.pointer.buttons & 1 != 0;
    let (bg, alpha) = if pressed {
        (rgb(70, 130, 230), 230)
    } else if hovered {
        (rgb(255, 255, 255), 72)
    } else {
        (rgb(8, 12, 20), 140)
    };
    c.rounded_rect_alpha(rect.x, rect.y + 2, rect.w, rect.h, rect.h / 2, rgb(0, 0, 0), 80);
    c.rounded_rect_alpha(rect.x, rect.y, rect.w, rect.h, rect.h / 2, bg, alpha);
    let tw = text_width(label, 1);
    draw_text(
        c,
        rect.x + (rect.w - tw) / 2,
        rect.y + (rect.h - 20) / 2,
        label,
        rgb(242, 244, 248),
        1,
    );
}

/// Mac-style arrow cursor with a soft shadow, drawn last so it floats
/// above everything (including the dim overlay, until it auto-hides).
fn draw_cursor(c: &mut Canvas, state: &State, now: u64) {
    let hide_after = if state.dim { 2_500 } else { 5_000 };
    if !state.pointer.visible(now, hide_after) {
        return;
    }
    let ox = state.pointer.disp_x as i32 - CURSOR_HOT_X;
    let oy = state.pointer.disp_y as i32 - CURSOR_HOT_Y;
    let pressed = state.pointer.buttons & 1 != 0;
    // Shadow pass.
    for (row, line) in CURSOR_BITMAP.iter().enumerate() {
        for (col, ch) in line.bytes().enumerate() {
            if ch != b'.' {
                c.px_alpha(ox + col as i32 + 2, oy + row as i32 + 3, rgb(0, 0, 0), 90);
            }
        }
    }
    let fill = if pressed { rgb(214, 230, 255) } else { rgb(250, 251, 253) };
    let outline = rgb(18, 22, 30);
    for (row, line) in CURSOR_BITMAP.iter().enumerate() {
        for (col, ch) in line.bytes().enumerate() {
            match ch {
                b'X' => c.px(ox + col as i32, oy + row as i32, fill),
                b'#' => c.px(ox + col as i32, oy + row as i32, outline),
                _ => {}
            }
        }
    }
    let _ = (CURSOR_W, CURSOR_H);
}


// ---------------------------------------------------------------- text

fn text_width(text: &str, scale: i32) -> i32 {
    let mut width = 0i32;
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let (cp, consumed) = oto_os::jpfont::decode_utf8(&bytes[index..]);
        width += if cp < 0x80 { 10 } else { 16 } * scale;
        index += consumed.max(1);
    }
    width
}

fn draw_text(c: &mut Canvas, x: i32, y: i32, text: &str, color: u32, scale: i32) -> i32 {
    let mut cursor = x;
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let (cp, consumed) = oto_os::jpfont::decode_utf8(&bytes[index..]);
        index += consumed.max(1);
        if cp < 0x80 {
            if cp != b' ' as u32 && (0x20..=0x7e).contains(&cp) {
                let glyph = &oto_os::font::FONT[(cp as u8 - 0x20) as usize];
                for (dy, bits) in glyph.iter().enumerate() {
                    for dx in 0..10 {
                        if bits & (1 << (9 - dx)) != 0 {
                            if scale == 1 {
                                c.px(cursor + dx as i32, y + dy as i32, color);
                            } else {
                                c.rect(
                                    cursor + dx as i32 * scale,
                                    y + dy as i32 * scale,
                                    scale,
                                    scale,
                                    color,
                                );
                            }
                        }
                    }
                }
            }
            cursor += 10 * scale;
        } else {
            if let Some(glyph) = oto_os::jpfont::glyph(cp) {
                for row in 0..16 {
                    let bits = ((glyph[row * 2] as u16) << 8) | glyph[row * 2 + 1] as u16;
                    for dx in 0..16 {
                        if bits & (1 << (15 - dx)) != 0 {
                            if scale == 1 {
                                c.px(cursor + dx as i32, y + 2 + row as i32, color);
                            } else {
                                c.rect(
                                    cursor + dx as i32 * scale,
                                    y + (2 + row as i32) * scale,
                                    scale,
                                    scale,
                                    color,
                                );
                            }
                        }
                    }
                }
            }
            cursor += 16 * scale;
        }
    }
    cursor - x
}

struct FmtBuf {
    buf: [u8; 96],
    len: usize,
}
impl FmtBuf {
    fn new() -> Self {
        Self { buf: [0; 96], len: 0 }
    }
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}
impl core::fmt::Write for FmtBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &b in s.as_bytes() {
            if self.len < self.buf.len() {
                self.buf[self.len] = b;
                self.len += 1;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- scene render

fn blend_zoom(dst: &mut [u32], prev: &[u32], cur: &[u32], alpha: f32, zoom_prev: f32, zoom_cur: f32) {
    let a = (alpha.clamp(0.0, 1.0) * 255.0) as u32;
    let inv = 255 - a;
    let mut prev_table = [0u32; 256];
    let mut cur_table = [0u32; 256];
    for i in 0..256u32 {
        prev_table[i as usize] = (i * inv) >> 8;
        cur_table[i as usize] = (i * a) >> 8;
    }
    let cx = W as f32 / 2.0;
    let cy = H as f32 / 2.0;
    let mut xmap_prev = [0u16; W];
    let mut xmap_cur = [0u16; W];
    for x in 0..W {
        let px = cx + (x as f32 - cx) / zoom_prev;
        let qx = cx + (x as f32 - cx) / zoom_cur;
        xmap_prev[x] = px.clamp(0.0, (W - 1) as f32) as u16;
        xmap_cur[x] = qx.clamp(0.0, (W - 1) as f32) as u16;
    }
    for y in 0..H {
        let py = (cy + (y as f32 - cy) / zoom_prev).clamp(0.0, (H - 1) as f32) as usize;
        let qy = (cy + (y as f32 - cy) / zoom_cur).clamp(0.0, (H - 1) as f32) as usize;
        let prev_row = py * W;
        let cur_row = qy * W;
        let dst_row = y * W;
        for x in 0..W {
            let p = prev[prev_row + xmap_prev[x] as usize];
            let q = cur[cur_row + xmap_cur[x] as usize];
            dst[dst_row + x] = ((prev_table[((p >> 16) & 0xff) as usize]
                + cur_table[((q >> 16) & 0xff) as usize])
                << 16)
                | ((prev_table[((p >> 8) & 0xff) as usize]
                    + cur_table[((q >> 8) & 0xff) as usize])
                    << 8)
                | (prev_table[(p & 0xff) as usize] + cur_table[(q & 0xff) as usize]);
        }
    }
}

fn switch_place(state: &mut State, new_place: usize, now: u64) {
    if new_place == state.place && state.transition >= 1.0 {
        return;
    }
    if state.transition < 1.0 {
        // Interruptible: bake the current blended frame as the new
        // transition source, then start a fresh transition from it.
        let alpha = ease_out_cubic(state.transition);
        let prev_slice: &[u32] = if state.prev_is_snapshot {
            snap_slice()
        } else {
            bg_slice(state.prev_place)
        };
        blend_zoom(
            back_buffer(),
            prev_slice,
            bg_slice(state.place),
            alpha,
            1.0 + 0.02 * alpha,
            1.035 - 0.035 * alpha,
        );
        snap_buffer().copy_from_slice(back_buffer());
        state.prev_is_snapshot = true;
    } else {
        state.prev_place = state.place;
        state.prev_is_snapshot = false;
    }
    state.place = new_place;
    state.transition = 0.0;
    // Place defaults become the new targets; springs + synth smoothing
    // crossfade everything (colour, layers, chord) with no jumps.
    let place = &PLACES[new_place];
    state.layers = place.layers;
    state.wall = place.wall;
    state.temp_target = place.temp;
    state.mark_dirty(now);
    serial::write_str("[hibiki-os] place -> ");
    serial::write_u64(new_place as u64);
    serial::write_str("\n");
}

// ---------------------------------------------------------------- UI

fn draw_slider(
    c: &mut Canvas,
    x: i32,
    y: i32,
    width: i32,
    value01: f32,
    selected: bool,
    alpha: u32,
    hot: bool,
) {
    let track_h = 8;
    c.rounded_rect_alpha(x, y, width, track_h, 4, rgb(255, 255, 255), alpha * 46 / 255);
    let fill_w = (width as f32 * value01.clamp(0.0, 1.0)) as i32;
    if fill_w > 8 {
        c.rounded_rect_alpha(x, y, fill_w, track_h, 4, rgb(140, 200, 255), alpha * 220 / 255);
    }
    let knob_x = x + fill_w;
    let knob_r = if hot { 13 } else { 10 };
    if hot {
        c.circle_alpha(knob_x, y + track_h / 2, 17, rgb(140, 200, 255), alpha * 70 / 255);
    }
    c.circle_alpha(knob_x, y + track_h / 2 + 2, knob_r, rgb(0, 0, 0), alpha * 90 / 255);
    c.circle_alpha(knob_x, y + track_h / 2, knob_r, rgb(245, 247, 250), alpha);
    if selected {
        c.circle_alpha(knob_x, y + track_h / 2, 4, rgb(70, 140, 230), alpha);
    }
}

fn draw_temp_slider(c: &mut Canvas, x: i32, y: i32, width: i32, temp_disp: f32, selected: bool, alpha: u32, hot: bool) {
    // Gradient track: cool blue -> neutral -> warm amber. This slider is
    // always visible in the panel and is the headline control.
    let segments = 40;
    for i in 0..segments {
        let t = i as f32 / (segments - 1) as f32; // 0 cool .. 1 warm
        let color = if t < 0.5 {
            blend(rgb(84, 140, 255), rgb(232, 234, 238), (t * 2.0 * 255.0) as u32)
        } else {
            blend(rgb(232, 234, 238), rgb(255, 158, 74), ((t - 0.5) * 2.0 * 255.0) as u32)
        };
        let sx = x + width * i / segments;
        let sw = width / segments + 1;
        c.rect_alpha(sx, y, sw, 10, color, alpha * 235 / 255);
    }
    // Centre tick (neutral).
    c.rect_alpha(x + width / 2 - 1, y - 4, 2, 18, rgb(255, 255, 255), alpha * 180 / 255);
    let pos = (temp_disp.clamp(-100.0, 100.0) + 100.0) / 200.0;
    let knob_x = x + (width as f32 * pos) as i32;
    let knob_r = if hot { 15 } else { 12 };
    if hot {
        c.circle_alpha(knob_x, y + 5, 20, rgb(255, 255, 255), alpha * 60 / 255);
    }
    c.circle_alpha(knob_x, y + 7, knob_r, rgb(0, 0, 0), alpha * 100 / 255);
    c.circle_alpha(knob_x, y + 5, knob_r, rgb(250, 250, 252), alpha);
    let knob_color = if temp_disp < -4.0 {
        rgb(84, 140, 255)
    } else if temp_disp > 4.0 {
        rgb(255, 150, 70)
    } else {
        rgb(160, 165, 175)
    };
    c.circle_alpha(knob_x, y + 5, 6, knob_color, alpha);
    if selected {
        c.circle_alpha(knob_x, y + 5, 15, rgb(255, 255, 255), alpha * 60 / 255);
    }
}

fn dock_icon(c: &mut Canvas, place: usize, cx: i32, bottom: i32, size: i32, selected: bool) {
    let x = cx - size / 2;
    let y = bottom - size;
    let palettes: [(u32, u32); 5] = [
        (rgb(52, 72, 104), rgb(255, 190, 110)),
        (rgb(70, 88, 122), rgb(235, 242, 252)),
        (rgb(66, 68, 86), rgb(255, 214, 150)),
        (rgb(92, 70, 54), rgb(255, 196, 120)),
        (rgb(36, 50, 78), rgb(150, 220, 190)),
    ];
    let (bg, fg) = palettes[place];
    c.rounded_rect_alpha(x, y + 4, size, size, size / 4, rgb(0, 0, 0), 90);
    c.rounded_rect(x, y, size, size, size / 4, bg);
    // Glossy top half (subtle, original).
    c.rounded_rect_alpha(x + 3, y + 3, size - 6, size / 2, size / 5, rgb(255, 255, 255), 36);
    let u = size as f32 / 56.0;
    let px = |v: f32| (v * u) as i32;
    match place {
        0 => {
            for i in 0..4 {
                c.line_alpha(x + px(14.0 + i as f32 * 9.0), y + px(12.0), x + px(11.0 + i as f32 * 9.0), y + px(30.0), fg, 220);
            }
            c.circle_alpha(x + px(38.0), y + px(40.0), px(7.0).max(2), fg, 255);
        }
        1 => {
            for (dx, dy) in [(16, 16), (30, 12), (42, 20), (22, 30), (38, 36), (16, 42)] {
                c.circle_alpha(x + px(dx as f32), y + px(dy as f32), px(3.0).max(1), fg, 240);
            }
            c.rect_alpha(x + px(8.0), y + px(46.0), px(40.0), px(5.0), fg, 220);
        }
        2 => {
            for i in 0..3 {
                c.rect_alpha(x + px(12.0 + i as f32 * 14.0), y + px(12.0), px(6.0), px(34.0), fg, 200);
            }
            c.rect_alpha(x + px(8.0), y + px(46.0), px(40.0), px(4.0), fg, 160);
        }
        3 => {
            c.circle_alpha(x + px(36.0), y + px(24.0), px(9.0).max(2), fg, 255);
            c.line_alpha(x + px(36.0), y + px(33.0), x + px(36.0), y + px(48.0), fg, 220);
            c.rect_alpha(x + px(10.0), y + px(14.0), px(14.0), px(20.0), fg, 120);
        }
        _ => {
            c.rect_alpha(x + px(10.0), y + px(14.0), px(36.0), px(14.0), rgb(232, 236, 240), 255);
            c.rect_alpha(x + px(10.0), y + px(14.0), px(36.0), px(5.0), fg, 255);
            c.rect_alpha(x + px(8.0), y + px(44.0), px(40.0), px(4.0), rgb(220, 190, 90), 255);
        }
    }
    if selected {
        c.circle_alpha(cx, bottom + 12, 3, rgb(255, 255, 255), 230);
    }
}

struct Perf {
    fps_tenths: u32,
    work_ms_tenths: u32,
    work_max_ms_tenths: u32,
}

// ---------------------------------------------------------------- player UI

// ---- needle VU meters (L/R twin, cached dial face) ----
//
// The dial face (cream card, scale, red zone, glass sheen, screws) is
// painted once into a cache; per frame we blit it and draw only the
// needle, its shadow, the pivot cap and the peak lamp. All artwork is
// original and drawn from code. Warm/cool grading is applied to the
// whole frame afterwards, so the cream dial tints naturally and stays
// readable at both extremes. In dim mode the dim overlay darkens it
// together with everything else.

const VU_W: i32 = 210;
const VU_H: i32 = 112;
const VU_PIVOT_X: i32 = VU_W / 2;
const VU_PIVOT_Y: i32 = 98;
const VU_TRANSPARENT: u32 = 0xff00_0001;

/// Tiny painter for the dial-face cache (own stride, unlike Canvas).
struct FacePainter<'a> {
    buf: &'a mut [u32],
}

impl FacePainter<'_> {
    fn px(&mut self, x: i32, y: i32, color: u32) {
        if x >= 0 && y >= 0 && x < VU_W && y < VU_H {
            self.buf[y as usize * VU_W as usize + x as usize] = color;
        }
    }
    fn px_alpha(&mut self, x: i32, y: i32, color: u32, alpha: u32) {
        if x >= 0 && y >= 0 && x < VU_W && y < VU_H {
            let i = y as usize * VU_W as usize + x as usize;
            if self.buf[i] != VU_TRANSPARENT {
                self.buf[i] = blend(self.buf[i], color, alpha.min(255));
            }
        }
    }
    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        for row in y..y + h {
            for col in x..x + w {
                self.px(col, row, color);
            }
        }
    }
    fn rounded(&mut self, x: i32, y: i32, w: i32, h: i32, radius: i32, color: u32) {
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
                let mut s = 0i32;
                while (s + 1) * (s + 1) <= r * r - dy * dy {
                    s += 1;
                }
                r - s
            } else {
                0
            };
            self.rect(x + inset, y + row, w - inset * 2, 1, color);
        }
    }
    fn circle(&mut self, cx: i32, cy: i32, radius: i32, color: u32) {
        for dy in -radius..=radius {
            let mut dx = 0i32;
            while (dx + 1) * (dx + 1) + dy * dy <= radius * radius {
                dx += 1;
            }
            self.rect(cx - dx, cy + dy, dx * 2 + 1, 1, color);
        }
    }
    fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: u32) {
        let steps = (x2 - x1).abs().max((y2 - y1).abs()).max(1);
        for i in 0..=steps {
            let x = x1 + (x2 - x1) * i / steps;
            let y = y1 + (y2 - y1) * i / steps;
            self.px(x, y, color);
        }
    }
    /// ASCII text at 6x12 (the 10x20 font sampled down) for scale labels.
    fn text_small(&mut self, x: i32, y: i32, text: &str, color: u32) {
        let mut cursor = x;
        for byte in text.bytes() {
            if (0x20..=0x7e).contains(&byte) && byte != b' ' {
                let glyph = &oto_os::font::FONT[(byte - 0x20) as usize];
                for dy in 0..12 {
                    let bits = glyph[dy * 20 / 12];
                    for dx in 0..6 {
                        if bits & (1 << (9 - dx * 10 / 6)) != 0 {
                            self.px(cursor + dx as i32, y + dy as i32, color);
                        }
                    }
                }
            }
            cursor += 6;
        }
    }
}

fn vu_point(angle_deg: f32, radius: f32) -> (i32, i32) {
    let (sin, cos) = oto_os::vu::sin_cos_deg(angle_deg);
    (
        VU_PIVOT_X + (radius * sin) as i32,
        VU_PIVOT_Y - (radius * cos) as i32,
    )
}

/// Paint the shared dial face once. L/R letter, lamp and needle are
/// drawn per frame on top of this cache.
fn paint_vu_face(buf: &mut [u32]) {
    for p in buf.iter_mut() {
        *p = VU_TRANSPARENT;
    }
    let mut f = FacePainter { buf };
    let ink = rgb(38, 34, 30);
    let red = rgb(196, 48, 40);
    // Housing: dark charcoal-brown bezel with a lighter top edge.
    f.rounded(0, 0, VU_W, VU_H, 12, rgb(34, 30, 28));
    f.rounded(1, 1, VU_W - 2, VU_H - 2, 11, rgb(58, 50, 44));
    f.rounded(3, 3, VU_W - 6, VU_H - 6, 10, rgb(24, 21, 19));
    // Cream dial card with a soft vertical gradient + edge shading.
    let (fx, fy, fw, fh) = (6, 6, VU_W - 12, VU_H - 12);
    for row in 0..fh {
        let t = (row * 255 / fh) as u32;
        let color = blend(rgb(248, 240, 218), rgb(230, 211, 172), t);
        // Rounded corners: inset the first/last rows.
        let inset = if row < 4 {
            4 - row
        } else if row >= fh - 4 {
            row - (fh - 5)
        } else {
            0
        };
        f.rect(fx + inset, fy + row, fw - inset * 2, 1, color);
    }
    // Warm backlight glow behind the scale (like a lit compo meter).
    for r in (18..58).rev() {
        let a = (58 - r) as u32 / 3;
        let (cx, cy) = (VU_PIVOT_X, VU_PIVOT_Y - 40);
        for dy in -r..=r {
            let mut dx = 0i32;
            while (dx + 1) * (dx + 1) + dy * dy <= r * r {
                dx += 1;
            }
            for col in cx - dx..=cx + dx {
                f.px_alpha(col, cy + dy, rgb(255, 214, 140), a.min(16));
            }
        }
    }
    // Scale arc: black up to 0 VU, red from 0 VU past +3.
    let arc_r = 80.0f32;
    let mut a = oto_os::vu::REST_ANGLE_DEG;
    while a <= oto_os::vu::MAX_ANGLE_DEG {
        let deflection = (a - oto_os::vu::REST_ANGLE_DEG)
            / (oto_os::vu::MAX_ANGLE_DEG - oto_os::vu::REST_ANGLE_DEG)
            * oto_os::vu::FULL_DEFLECTION;
        let color = if deflection >= 1.0 { red } else { ink };
        for rr in [arc_r - 1.0, arc_r, arc_r + 1.0] {
            let (x, y) = vu_point(a, rr);
            f.px(x, y, color);
        }
        a += 0.7;
    }
    // Minor ticks.
    for d in oto_os::vu::MINOR_MARKS {
        let ang = oto_os::vu::deflection_angle_deg(d);
        let (x1, y1) = vu_point(ang, 74.0);
        let (x2, y2) = vu_point(ang, 82.0);
        f.line(x1, y1, x2, y2, if d >= 1.0 { red } else { ink });
    }
    // Major ticks + labels.
    for (label, d) in oto_os::vu::MARKS {
        let ang = oto_os::vu::deflection_angle_deg(d);
        let color = if d >= 1.0 { red } else { ink };
        let (x1, y1) = vu_point(ang, 71.0);
        let (x2, y2) = vu_point(ang, 83.0);
        f.line(x1, y1, x2, y2, color);
        let (x1, y1) = vu_point(ang, 71.0);
        f.line(x1 + 1, y1, x2 + 1, y2, color);
        let (lx, ly) = vu_point(ang, 90.0);
        let w = label.len() as i32 * 6;
        f.text_small(lx - w / 2, ly - 6, label, color);
    }
    // "VU" marking under the arc, above the pivot.
    f.text_small(VU_PIVOT_X - 6, VU_PIVOT_Y - 36, "VU", ink);
    f.rect(VU_PIVOT_X - 16, VU_PIVOT_Y - 20, 32, 1, rgb(150, 128, 92));
    // Corner screws.
    for (sx, sy) in [(13, 13), (VU_W - 14, 13), (13, VU_H - 14), (VU_W - 14, VU_H - 14)] {
        f.circle(sx, sy, 3, rgb(120, 108, 92));
        f.circle(sx, sy, 2, rgb(168, 152, 126));
        f.line(sx - 2, sy + 1, sx + 2, sy - 1, rgb(70, 60, 48));
    }
    // Glass sheen: a soft diagonal highlight band across the top.
    for row in 0..VU_H {
        for col in 0..VU_W {
            let band = col + row * 2;
            if (70..150).contains(&band) && row < 58 {
                let a = 26 - (band - 110).abs() as u32 / 3;
                f.px_alpha(col, row, rgb(255, 255, 255), a.min(26));
            }
        }
    }
}

static mut VU_FACE: [u32; (VU_W * VU_H) as usize] = [0; (VU_W * VU_H) as usize];
static mut VU_FACE_READY: bool = false;

/// Draw one needle VU meter at (x, y): cached face + needle + lamp.
fn draw_vu_meter(c: &mut Canvas, x: i32, y: i32, meter: &oto_os::vu::VuMeter, label: &str) {
    // Soft shadow under the housing.
    c.rounded_rect_alpha(x + 2, y + 5, VU_W, VU_H, 12, rgb(0, 0, 0), 100);
    unsafe {
        if !*core::ptr::addr_of!(VU_FACE_READY) {
            paint_vu_face(&mut *core::ptr::addr_of_mut!(VU_FACE));
            *core::ptr::addr_of_mut!(VU_FACE_READY) = true;
        }
        let face = &*core::ptr::addr_of!(VU_FACE);
        for row in 0..VU_H {
            let dy = y + row;
            if dy < 0 || dy as usize >= H {
                continue;
            }
            let src = &face[row as usize * VU_W as usize..(row as usize + 1) * VU_W as usize];
            let dst_start = dy as usize * W + x as usize;
            let dst = &mut c.buf[dst_start..dst_start + VU_W as usize];
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                if *s != VU_TRANSPARENT {
                    *d = *s;
                }
            }
        }
    }
    let ink = rgb(38, 34, 30);
    // Channel letter, top-left inside the dial.
    draw_text(c, x + 16, y + 12, label, ink, 1);
    // Peak lamp, top-right: dark red glass, bright + glow when lit.
    let (lamp_x, lamp_y) = (x + VU_W - 24, y + 20);
    if meter.lamp > 0.02 {
        let glow = (meter.lamp * 90.0) as u32;
        c.circle_alpha(lamp_x, lamp_y, 11, rgb(255, 70, 50), glow);
    }
    let lamp_color = blend(rgb(96, 34, 30), rgb(255, 64, 44), (meter.lamp * 255.0) as u32);
    c.circle_alpha(lamp_x, lamp_y, 5, rgb(60, 48, 40), 255);
    c.circle_alpha(lamp_x, lamp_y, 4, lamp_color, 255);
    c.circle_alpha(lamp_x - 1, lamp_y - 1, 1, rgb(255, 220, 200), 200);
    // Needle: shadow first, then the tapered needle with a red tip,
    // a short counterweight tail and the pivot cap.
    let angle = meter.angle_deg();
    let (sin, cos) = oto_os::vu::sin_cos_deg(angle);
    let pivot_x = x + VU_PIVOT_X;
    let pivot_y = y + VU_PIVOT_Y;
    let tip_x = pivot_x + (77.0 * sin) as i32;
    let tip_y = pivot_y - (77.0 * cos) as i32;
    let tail_x = pivot_x - (10.0 * sin) as i32;
    let tail_y = pivot_y + (10.0 * cos) as i32;
    let mid_x = pivot_x + (58.0 * sin) as i32;
    let mid_y = pivot_y - (58.0 * cos) as i32;
    // Shadow (offset down-right, translucent).
    c.line_alpha(tail_x + 2, tail_y + 3, tip_x + 2, tip_y + 3, rgb(60, 44, 28), 110);
    c.line_alpha(tail_x + 3, tail_y + 3, tip_x + 3, tip_y + 3, rgb(60, 44, 28), 70);
    // Needle body: two parallel strokes tapering to the tip.
    c.line_alpha(tail_x, tail_y, mid_x, mid_y, ink, 255);
    c.line_alpha(tail_x + 1, tail_y, mid_x, mid_y, ink, 255);
    c.line_alpha(mid_x, mid_y, tip_x, tip_y, rgb(196, 48, 40), 255);
    // Counterweight + pivot cap (brass ring, dark centre).
    c.circle_alpha(tail_x, tail_y, 3, ink, 255);
    c.circle_alpha(pivot_x, pivot_y, 7, rgb(52, 44, 36), 255);
    c.circle_alpha(pivot_x, pivot_y, 5, rgb(190, 158, 96), 255);
    c.circle_alpha(pivot_x, pivot_y, 2, rgb(40, 34, 28), 255);
}

fn fmt_time(buf: &mut FmtBuf, seconds: f32) {
    let s = seconds.max(0.0) as u32;
    if s >= 3600 {
        let _ = write!(buf, "{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60);
    } else {
        let _ = write!(buf, "{}:{:02}", s / 60, s % 60);
    }
}

fn draw_player(c: &mut Canvas, state: &State, player: &Player, synth: &Synth, now: u64) {
    let white = rgb(242, 244, 248);
    let soft = rgb(205, 212, 224);
    let dim_text = rgb(150, 160, 178);
    let panel_alpha = if state.lite { 255 } else { 205 };
    let panel_bg = rgb(14, 18, 28);

    // ---- library panel (left) ----
    let (lx, ly, lw, lh) = (LIB_X, LIB_Y, LIB_W, LIB_H);
    c.rounded_rect_alpha(lx + 3, ly + 8, lw, lh, 20, rgb(0, 0, 0), 90);
    c.rounded_rect_alpha(lx, ly, lw, lh, 20, panel_bg, panel_alpha);
    c.rounded_rect_alpha(lx + 2, ly + 2, lw - 4, 40, 18, rgb(255, 255, 255), 24);
    draw_text(c, lx + 20, ly + 14, "響OS（HibikiOS）", white, 1);
    let grouping_label = match player.grouping {
        Grouping::Folder => "フォルダ",
        Grouping::Album => "アルバム",
        Grouping::Artist => "アーティスト",
        Grouping::All => "全曲",
    };
    let mut hbuf = FmtBuf::new();
    let _ = write!(hbuf, "{}  {}曲  G:切替", grouping_label, player.track_count);
    draw_text(c, lx + lw - 20 - text_width(hbuf.as_str(), 1), ly + 14, hbuf.as_str(), soft, 1);

    if player.track_count == 0 {
        draw_text(c, lx + 20, ly + 70, "曲がありません", white, 1);
        draw_text(c, lx + 20, ly + 100, "USBメモリを挿すか、", soft, 1);
        draw_text(c, lx + 20, ly + 126, "musicフォルダに曲を入れて", soft, 1);
        draw_text(c, lx + 20, ly + 152, "ください（MP3 / FLAC / WAV / MP4）", soft, 1);
        if player.status_len > 0 {
            draw_text(c, lx + 20, ly + 190, player.status_str(), rgb(255, 205, 180), 1);
        }
    } else {
        // rows with group headers; selection highlight springs
        let row_h = ROW_H;
        let list_top = LIST_TOP;
        let (row_of_track, _total_rows, scroll, visible) = library_layout(player);
        let mut last_group = "";
        // hover highlight (mouse) under the selection highlight
        if let Some(Target::Track(hover_pos)) = state.pointer.hover {
            if hover_pos < player.track_count {
                let hover_row = row_of_track[hover_pos];
                if hover_row >= scroll && hover_row < scroll + visible {
                    let hy = list_top + (hover_row - scroll) as i32 * row_h;
                    c.rounded_rect_alpha(lx + 10, hy - 3, lw - 20, row_h, 10, rgb(255, 255, 255), 42);
                }
            }
        }
        // selection highlight (spring position in row units)
        let hl_y = list_top + ((state.sel_y.pos - scroll as f32) * row_h as f32) as i32;
        if hl_y >= list_top - row_h && hl_y < list_top + lh {
            c.rounded_rect_alpha(lx + 10, hl_y - 3, lw - 20, row_h, 10, rgb(70, 130, 230), 190);
        }
        let mut row = 0usize;
        for pos in 0..player.track_count {
            let track = player.order[pos];
            let group = player.group_label(track);
            if group != last_group {
                if row >= scroll && row < scroll + visible {
                    let y = list_top + (row - scroll) as i32 * row_h;
                    draw_text(c, lx + 20, y + 4, group, rgb(140, 190, 255), 1);
                }
                row += 1;
                last_group = group;
            }
            if row >= scroll && row < scroll + visible {
                let y = list_top + (row - scroll) as i32 * row_h;
                let is_current = player.display_current == Some(track);
                let is_selected = pos == player.selected;
                let color = if is_selected { white } else if is_current { rgb(255, 214, 150) } else { soft };
                let mut x = lx + 20;
                if is_current {
                    // playing marker: small triangle / pause bars
                    if player.playing {
                        for i in 0..5 {
                            c.rect(x + i, y + 6 + i, 1, 10 - i * 2, rgb(255, 214, 150));
                        }
                    } else {
                        c.rect(x, y + 6, 3, 10, rgb(255, 214, 150));
                        c.rect(x + 6, y + 6, 3, 10, rgb(255, 214, 150));
                    }
                    x += 18;
                }
                let title = player.meta[track].title_str();
                draw_text(c, x, y + 4, title, color, 1);
                // duration right-aligned, with a small USB tag for
                // tracks that live on the memory stick
                let mut right = lx + lw - 20;
                if player.meta[track].duration_sec > 0.0 {
                    let mut dbuf = FmtBuf::new();
                    fmt_time(&mut dbuf, player.meta[track].duration_sec);
                    right -= text_width(dbuf.as_str(), 1);
                    draw_text(c, right, y + 4, dbuf.as_str(), dim_text, 1);
                }
                if player.track_source[track] == player::SOURCE_USB {
                    draw_text(c, right - 44, y + 4, "USB", rgb(140, 220, 190), 1);
                }
            }
            row += 1;
        }
    }

    // Library footer: where the songs come from, kept minimal.
    // A short notice (USB inserted/removed) replaces it briefly.
    {
        let fy = ly + lh - 30;
        c.rounded_rect_alpha(lx + 10, fy - 4, lw - 20, 28, 10, rgb(255, 255, 255), 18);
        if player.status_len > 0 && player.track_count > 0 {
            draw_text(c, lx + 20, fy + 2, player.status_str(), rgb(255, 214, 150), 1);
        } else {
            let mut fbuf = FmtBuf::new();
            if player.usb_present() {
                let _ = write!(
                    fbuf,
                    "music {}曲 ・ USBメモリ {}曲",
                    player.disk_track_count(),
                    player.usb_track_count()
                );
            } else {
                let _ = write!(fbuf, "music {}曲 ・ USBメモリを挿すと曲が増えます", player.disk_track_count());
            }
            draw_text(c, lx + 20, fy + 2, fbuf.as_str(), dim_text, 1);
        }
    }

    // ---- video stage (MP4) or jacket + now playing ----
    if player.display_is_video() {
        let (vx, vy) = (492i32, 64i32);
        let (vw, vh) = (player::VIDEO_W as i32, player::VIDEO_H as i32);
        c.rounded_rect_alpha(vx + 4, vy + 10, vw, vh, 18, rgb(0, 0, 0), 110);
        c.rounded_rect(vx, vy, vw, vh, 18, rgb(5, 6, 10));
        if let Some(slot) = player.video_display_slot {
            // Row-wise slice copy into the back buffer (the stage is
            // fully on screen and fw/fh fit inside it, so no
            // per-pixel clipping is needed). This runs every frame
            // the picture is up, not only when it changes.
            let (fw, fh) = player.video_slot_dims_pub(slot);
            let fw = fw.clamp(0, vw) as usize;
            let fh = fh.clamp(0, vh) as usize;
            let ox = (vx + (vw - fw as i32) / 2) as usize;
            let oy = (vy + (vh - fh as i32) / 2) as usize;
            for row in 0..fh {
                let src = row * player::VIDEO_W;
                let dst = (oy + row) * W + ox;
                c.buf[dst..dst + fw]
                    .copy_from_slice(&player.video_frames[slot][src..src + fw]);
            }
        } else {
            let msg = "映像を読み込んでいます";
            draw_text(c, vx + (vw - text_width(msg, 1)) / 2, vy + vh / 2 - 10, msg, soft, 1);
        }
        // title / artist under the picture, one quiet line
        if let Some(track) = player.display_current {
            let meta = &player.meta[track];
            draw_text(c, vx + 4, vy + vh + 8, meta.title_str(), white, 1);
            let artist = meta.artist_str();
            if !artist.is_empty() {
                let ax = vx + 4 + text_width(meta.title_str(), 1) + 18;
                draw_text(c, ax, vy + vh + 8, artist, soft, 1);
            }
        }
        // chips under transport, VU meters flanking it
        for (target, label_bytes, label_len, rect) in state_chips(state, player) {
            let label = core::str::from_utf8(&label_bytes[..label_len]).unwrap_or("");
            draw_chip(c, state, target, label, rect);
        }
        draw_vu_meter(c, 492, 470, &state.vu[0], "L");
        draw_vu_meter(c, 1046, 470, &state.vu[1], "R");
    } else {
        let jx = JACKET_X;
        let jy = JACKET_Y;
        let jsize = JACKET_SIZE;
        let scale = state.jacket_scale.pos.clamp(0.7, 1.1);
        let drawn = (jsize as f32 * scale) as i32;
        let jdx = jx + (jsize - drawn) / 2;
        let jdy = jy + (jsize - drawn) / 2;
        c.rounded_rect_alpha(jdx + 4, jdy + 10, drawn, drawn, 18, rgb(0, 0, 0), 110);
        if player.jacket_w > 0 && player.jacket_h > 0 {
            // draw jacket scaled to fit drawn x drawn (nearest, aspect kept)
            let (jw, jh) = (player.jacket_w as i32, player.jacket_h as i32);
            let fit = drawn.min(drawn * jw / jh.max(1)).max(1);
            let fit_h = drawn.min(drawn * jh / jw.max(1)).max(1);
            let ox = jdx + (drawn - fit) / 2;
            let oy = jdy + (drawn - fit_h) / 2;
            c.rounded_rect(jdx, jdy, drawn, drawn, 18, rgb(24, 28, 40));
            // drawn can reach 352 (spring overshoot), so the map
            // must cover that, not just the resting 320.
            let mut xmap = [0usize; 360];
            let fit = fit.min(xmap.len() as i32);
            for x in 0..fit {
                xmap[x as usize] = (x * jw / fit) as usize;
            }
            // The jacket square is fully on screen; write rows
            // directly instead of clipping per pixel.
            for y in 0..fit_h {
                let sy = (y * jh / fit_h) as usize;
                let src_row = &player.jacket[sy * player.jacket_w..(sy + 1) * player.jacket_w];
                let dst = (oy + y) as usize * W + ox as usize;
                for (px, &sx) in c.buf[dst..dst + fit as usize]
                    .iter_mut()
                    .zip(xmap[..fit as usize].iter())
                {
                    *px = src_row[sx];
                }
            }
        } else {
            // procedural placeholder: deep gradient + disc
            c.rounded_rect(jdx, jdy, drawn, drawn, 18, rgb(30, 38, 58));
            c.rounded_rect_alpha(jdx + 2, jdy + 2, drawn - 4, drawn / 2, 16, rgb(255, 255, 255), 26);
            let cx = jdx + drawn / 2;
            let cy = jdy + drawn / 2;
            c.circle_alpha(cx, cy, drawn / 3, rgb(16, 20, 30), 255);
            c.circle_alpha(cx, cy, drawn / 3 - 14, rgb(52, 64, 92), 255);
            c.circle_alpha(cx, cy, 26, rgb(255, 190, 110), 255);
            c.circle_alpha(cx, cy, 7, rgb(16, 20, 30), 255);
        }

        // title / artist / album
        let tx = 824i32;
        if let Some(track) = player.display_current {
            let meta = &player.meta[track];
            draw_text(c, tx, 92, meta.title_str(), white, 2);
            let mut abuf = FmtBuf::new();
            let _ = write!(abuf, "{}", meta.artist_str());
            draw_text(c, tx, 140, abuf.as_str(), soft, 1);
            draw_text(c, tx, 166, meta.album_str(), dim_text, 1);
        } else {
            draw_text(c, tx, 92, "曲を選んで Enter", white, 2);
            draw_text(c, tx, 140, "上下キーで選択、Enterで再生", soft, 1);
        }

        // repeat / shuffle / ambience / chime: clickable chips
        for (target, label_bytes, label_len, rect) in state_chips(state, player) {
            let label = core::str::from_utf8(&label_bytes[..label_len]).unwrap_or("");
            draw_chip(c, state, target, label, rect);
        }

        // ---- needle VU meters (L/R twin) + spectrum strip ----
        let vx = tx;
        let vy = 244i32;
        let vw = 432i32;
        draw_vu_meter(c, vx, vy, &state.vu[0], "L");
        draw_vu_meter(c, vx + VU_W + 12, vy, &state.vu[1], "R");
        // spectrum bars from actual output PCM
        static mut BAND_CACHE: [f32; oto_os::fft::BANDS] = [0.0; oto_os::fft::BANDS];
        static mut BAND_FRAME: u32 = 0;
        let bands = unsafe {
            BAND_FRAME = BAND_FRAME.wrapping_add(1);
            if BAND_FRAME % 3 == 0 || !state.lite {
                let mut tap = [0f32; 1024];
                synth.copy_tap(&mut tap);
                oto_os::fft::spectrum_bands(&tap, 48_000, &mut *core::ptr::addr_of_mut!(BAND_CACHE));
            }
            *core::ptr::addr_of!(BAND_CACHE)
        };
        let sx = vx;
        let sy = vy + VU_H + 6;
        let sw = vw;
        let sh = 62i32;
        c.rounded_rect_alpha(sx, sy, sw, sh, 10, panel_bg, panel_alpha);
        let bar_w = sw / oto_os::fft::BANDS as i32;
        for (i, &mag) in bands.iter().enumerate() {
            let h = ((mag * 6.0).clamp(0.0, 1.0) * (sh - 8) as f32) as i32;
            if h > 2 {
                let t = i as f32 / oto_os::fft::BANDS as f32;
                let color = blend(rgb(90, 170, 255), rgb(255, 160, 90), (t * 255.0) as u32);
                c.rounded_rect_alpha(
                    sx + 6 + i as i32 * bar_w,
                    sy + sh - 4 - h,
                    bar_w - 3,
                    h,
                    3,
                    color,
                    230,
                );
            }
        }

    }
    // ---- progress + transport ----
    let px = 492i32;
    let pw = 764i32;
    let py = 442i32;
    let position = player.position_seconds(synth);
    let duration = player.duration_sec;
    let mut tbuf = FmtBuf::new();
    fmt_time(&mut tbuf, position);
    draw_text(c, px, py - 6, tbuf.as_str(), white, 1);
    let mut rbuf2 = FmtBuf::new();
    let _ = write!(rbuf2, "-");
    fmt_time(&mut rbuf2, (duration - position).max(0.0));
    draw_text(c, px + pw - text_width(rbuf2.as_str(), 1), py - 6, rbuf2.as_str(), soft, 1);
    let frac = state.seek_preview.unwrap_or(if duration > 0.0 {
        (position / duration).clamp(0.0, 1.0)
    } else {
        0.0
    });
    draw_slider(c, px + 64, py, pw - 128, frac, true, 255, state.pointer.hover == Some(Target::Seek) || state.pointer.dragging == Some(Target::Seek));

    // transport buttons (drawn shapes)
    let cy = py + 52;
    let cx = px + pw / 2;
    // prev
    let prev_hot = state.pointer.hover == Some(Target::Prev);
    let prev_pressed = state.pointer.pressed == Some(Target::Prev) && state.pointer.buttons & 1 != 0;
    c.circle_alpha(cx - 110, cy, if prev_pressed { 24 } else if prev_hot { 29 } else { 26 }, if prev_hot { rgb(40, 52, 76) } else { panel_bg }, 220);
    c.rect(cx - 124, cy - 10, 4, 20, white);
    for i in 0..10 {
        c.rect(cx - 118 + i, cy - 10 + i, 1, 20 - i * 2, white);
    }
    // play/pause (springs larger on hover, smaller while pressed)
    let play_r = (36.0 * state.play_scale.pos.clamp(0.85, 1.15)) as i32;
    c.circle_alpha(cx, cy + 3, play_r, rgb(0, 0, 0), 100);
    c.circle_alpha(cx, cy, play_r, rgb(245, 247, 250), 255);
    if player.playing {
        c.rounded_rect(cx - 13, cy - 16, 9, 32, 3, rgb(30, 36, 50));
        c.rounded_rect(cx + 4, cy - 16, 9, 32, 3, rgb(30, 36, 50));
    } else {
        for i in 0..16 {
            c.rect(cx - 10 + i, cy - 16 + i, 1, 32 - i * 2, rgb(30, 36, 50));
        }
    }
    // next
    let next_hot = state.pointer.hover == Some(Target::Next);
    let next_pressed = state.pointer.pressed == Some(Target::Next) && state.pointer.buttons & 1 != 0;
    c.circle_alpha(cx + 110, cy, if next_pressed { 24 } else if next_hot { 29 } else { 26 }, if next_hot { rgb(40, 52, 76) } else { panel_bg }, 220);
    for i in 0..10 {
        c.rect(cx + 100 + i, cy - 10 + i, 1, 20 - i * 2, white);
    }
    c.rect(cx + 112, cy - 10, 4, 20, white);
    draw_text(c, cx - 150, cy + 40, "B:前へ", dim_text, 1);
    draw_text(c, cx - 52, cy + 40, "Space:再生/停止", dim_text, 1);
    draw_text(c, cx + 92, cy + 40, "N:次へ", dim_text, 1);

    // ---- help (bottom) ----
    c.rounded_rect_alpha(24, 624, 1232, 72, 16, rgb(8, 12, 20), if state.lite { 255 } else { 150 });
    draw_text(c, 40, 634, "上下:曲選択 Enter:再生 Space:再生/停止 B/N:前/次 J/K:10秒シーク -/+:音量", white, 1);
    draw_text(c, 40, 660, "マウス:クリック/ドラッグ/ホイール R:リピート S:シャッフル V:環境音 M:モード P:調整 [ ]:暖色・寒色 T:タイマー D:暗転", soft, 1);
    let _ = now;
}

fn draw_ui(c: &mut Canvas, state: &State, player: &Player, synth: &Synth, now: u64, perf: &Perf, clock: (u32, u32, u32)) {
    let place = &PLACES[state.place];
    let white = rgb(242, 244, 248);
    let soft = rgb(205, 212, 224);

    if state.mode == Mode::Player {
        draw_player(c, state, player, synth, now);
    } else {
        // Title block (top-left), place is the hero.
        if state.lite {
            c.rounded_rect(24, 22, 470, 118, 18, rgb(10, 15, 24));
        } else {
            c.rounded_rect_alpha(24, 22, 470, 118, 18, rgb(8, 12, 20), 118);
        }
        draw_text(c, 44, 34, "響OS（HibikiOS） v0.4.1 環境音モード", soft, 1);
        draw_text(c, 44, 58, place.name, white, 2);
        draw_text(c, 44, 104, place.subtitle, soft, 1);
    }

    // Status + clock + perf (top-right).
    let (hh, mm, ss) = clock;
    let mut buf = FmtBuf::new();
    let _ = write!(
        buf,
        "{}  {:02}:{:02}:{:02}",
        if player.playing || (state.playing && state.ambience_on) { "再生中" } else { "停止中" },
        hh, mm, ss
    );
    let w = text_width(buf.as_str(), 1);
    c.rounded_rect_alpha(W as i32 - w - 52, 22, w + 28, 34, 12, rgb(8, 12, 20), 118);
    draw_text(c, W as i32 - w - 38, 29, buf.as_str(), white, 1);

    // Top action chips: settings / timer / dim / mode, mouse-clickable.
    for (target, label, rect) in top_chips(state) {
        draw_chip(c, state, target, label, rect);
    }

    if let Some(deadline) = state.timer_deadline_ms {
        let remain = deadline.saturating_sub(now) / 1000;
        let mut tbuf = FmtBuf::new();
        let _ = write!(tbuf, "スリープタイマー あと {}:{:02}", remain / 60, remain % 60);
        let tw = text_width(tbuf.as_str(), 1);
        let ty = if state.mode == Mode::Ambience { 108 } else { 64 };
        c.rounded_rect_alpha(W as i32 - tw - 52, ty, tw + 28, 34, 12, rgb(8, 12, 20), 118);
        draw_text(c, W as i32 - tw - 38, ty + 7, tbuf.as_str(), rgb(255, 214, 150), 1);
    }

    if !state.audio_ok {
        let msg = "音声デバイスが見つかりません（画面のみ）";
        let mw = text_width(msg, 1);
        c.rounded_rect_alpha(24, 150, mw + 28, 34, 12, rgb(60, 24, 18), 170);
        draw_text(c, 38, 157, msg, rgb(255, 205, 180), 1);
    }

    // ---- settings panel, growing out of the Dock (genie, simplified) ----
    let panel_t = ease_out_cubic(state.panel.pos.clamp(0.0, 1.0));
    if panel_t > 0.01 {
        let rect = panel_rect(state);
        let (x, y, w, h) = (rect.x, rect.y, rect.w, rect.h);
        let alpha = (235.0 * panel_t) as u32;
        if state.lite {
            c.rounded_rect(x, y, w, h, 22, rgb(16, 20, 30));
        } else {
            c.rounded_rect_alpha(x + 4, y + 10, w, h, 22, rgb(0, 0, 0), alpha * 110 / 255);
            c.rounded_rect_alpha(x, y, w, h, 22, rgb(16, 20, 30), alpha * 205 / 255);
        }
        c.rounded_rect_alpha(x + 2, y + 2, w - 4, 44, 20, rgb(255, 255, 255), alpha * 26 / 255);

        if panel_t > 0.55 {
            let ca = ((panel_t - 0.55) / 0.45 * 255.0) as u32;
            let ix = x + 24;
            let iw = w - 48;
            draw_text(c, ix, y + 16, "調整", blend(rgb(16, 20, 30), white, ca), 1);
            let hint = "P: 閉じる";
            draw_text(c, x + w - 24 - text_width(hint, 1), y + 16, hint, blend(rgb(16, 20, 30), soft, ca), 1);

            // Warm / cool — the headline slider, always visible here.
            let mut row_y = y + 58;
            if state.row == 0 {
                c.rounded_rect_alpha(ix - 10, row_y - 8, iw + 20, 76, 14, rgb(255, 255, 255), ca * 34 / 255);
            }
            let temp_label = if state.temp.pos < -4.0 {
                "寒色"
            } else if state.temp.pos > 4.0 {
                "暖色"
            } else {
                "標準"
            };
            let mut tbuf = FmtBuf::new();
            let _ = write!(tbuf, "暖色・寒色  {} {}", temp_label, state.temp.pos as i32);
            draw_text(c, ix, row_y, tbuf.as_str(), blend(rgb(16, 20, 30), white, ca), 1);
            draw_temp_slider(c, ix, row_y + 30, iw, state.temp.pos, state.row == 0, ca, state.pointer.hover == Some(Target::TempSlider) || state.pointer.dragging == Some(Target::TempSlider));
            draw_text(c, ix, row_y + 50, "6:寒い夜  7:標準  8:暖かい部屋", blend(rgb(16, 20, 30), soft, ca), 1);
            row_y += 78;

            // Layer / wall / master sliders.
            let rows: [(&str, f32); 7] = [
                (LAYER_NAMES[0], state.layer_disp[0].pos),
                (LAYER_NAMES[1], state.layer_disp[1].pos),
                (LAYER_NAMES[2], state.layer_disp[2].pos),
                (LAYER_NAMES[3], state.layer_disp[3].pos),
                ("ファイル音量", state.file_gain_disp.pos),
                ("壁越し・反響", state.wall_disp.pos),
                ("音量", state.master_disp.pos),
            ];
            for (i, (label, value)) in rows.iter().enumerate() {
                let selected = state.row == i + 1;
                if selected {
                    c.rounded_rect_alpha(ix - 10, row_y - 6, iw + 20, 44, 14, rgb(255, 255, 255), ca * 34 / 255);
                }
                let mut vbuf = FmtBuf::new();
                let _ = write!(vbuf, "{}  {}%", label, (*value * 100.0) as i32);
                draw_text(c, ix, row_y, vbuf.as_str(), blend(rgb(16, 20, 30), white, ca), 1);
                draw_slider(c, ix, row_y + 22, iw, *value, selected, ca, state.pointer.hover == Some(Target::PanelSlider(i + 1)) || state.pointer.dragging == Some(Target::PanelSlider(i + 1)));
                row_y += 44;
            }
            // Technical details live here, not on the home screen.
            let dim = blend(rgb(16, 20, 30), rgb(150, 160, 178), ca);
            if player.display_current.is_some() {
                let mut dbuf = FmtBuf::new();
                if player.format_name == "MP4" {
                    let _ = write!(
                        dbuf,
                        "MP4 {}x{} {}Hz {}ch",
                        player.video_src_w, player.video_src_h,
                        player.sample_rate, player.channels
                    );
                } else if player.format_name == "MP3" {
                    let _ = write!(
                        dbuf,
                        "{} {}kbps {}Hz {}ch",
                        player.format_name, player.bits_or_bitrate, player.sample_rate,
                        player.channels
                    );
                } else {
                    let _ = write!(
                        dbuf,
                        "{} {}Hz {}bit {}ch",
                        player.format_name, player.sample_rate, player.bits_or_bitrate,
                        player.channels
                    );
                }
                draw_text(c, ix, row_y + 6, dbuf.as_str(), dim, 1);
                let mut dbuf2 = FmtBuf::new();
                let source_label = match player.display_current {
                    Some(track) if player.track_source[track] == player::SOURCE_USB => {
                        "USBメモリ"
                    }
                    _ => "music",
                };
                let fs_name = match player.display_current {
                    Some(track) if player.track_source[track] == player::SOURCE_USB => {
                        player.usb_fs_name
                    }
                    _ => player.disk_fs_name,
                };
                let _ = write!(
                    dbuf2,
                    "自作デコーダ → {} → HD Audio",
                    if player.sample_rate == 48000 { "変換なし" } else { "48kHz変換" }
                );
                draw_text(c, ix, row_y + 30, dbuf2.as_str(), dim, 1);
                let mut dbuf3 = FmtBuf::new();
                let _ = write!(dbuf3, "読み込み元: {} ({})", source_label, fs_name);
                draw_text(c, ix, row_y + 54, dbuf3.as_str(), dim, 1);
            }
            let mut pbuf = FmtBuf::new();
            let _ = write!(
                pbuf,
                "{}.{} fps  {}.{}ms",
                perf.fps_tenths / 10,
                perf.fps_tenths % 10,
                perf.work_ms_tenths / 10,
                perf.work_ms_tenths % 10
            );
            draw_text(c, ix, row_y + 78, pbuf.as_str(), dim, 1);
            draw_text(c, ix, row_y + 102, "上下: 項目選択   - / + : 調整", blend(rgb(16, 20, 30), soft, ca), 1);
        }
    }

    // ---- help (bottom-left, ambience mode) ----
    if state.mode == Mode::Ambience {
    if state.lite {
        c.rounded_rect(16, 612, 356, 84, 16, rgb(10, 15, 24));
    } else {
        c.rounded_rect_alpha(16, 612, 356, 84, 16, rgb(8, 12, 20), 112);
    }
    draw_text(c, 30, 622, "左右/1-5/Dockクリック:場所  Space:再生/停止", white, 1);
    draw_text(c, 30, 648, "[ ]:暖色・寒色  上下:項目  -/+:調整", soft, 1);
    draw_text(c, 30, 674, "T:タイマー D:暗転 P:調整 M:再生画面", soft, 1);

    // ---- Dock ----
    let dock_w = 500;
    let dock_x = 640 - dock_w / 2;
    let dock_y = DOCK_Y;
    if state.lite {
        c.rounded_rect(dock_x, dock_y, dock_w, 82, 24, rgb(52, 60, 76));
    } else {
        c.rounded_rect_alpha(dock_x + 3, dock_y + 8, dock_w, 82, 24, rgb(0, 0, 0), 90);
        c.rounded_rect_alpha(dock_x, dock_y, dock_w, 82, 24, rgb(240, 244, 250), 66);
    }
    c.rounded_rect_alpha(dock_x + 2, dock_y + 2, dock_w - 4, 36, 22, rgb(255, 255, 255), 44);
    for i in 0..5 {
        let cx = dock_center(i);
        let size = (56.0 * state.dock_scale[i].pos) as i32;
        dock_icon(c, i, cx, DOCK_ICON_BOTTOM, size, i == state.place);
    }
    // Place label above the Dock: hovered place wins over selected.
    let label_place = match state.pointer.hover {
        Some(Target::Dock(place)) => place,
        _ => state.place,
    };
    let label = PLACES[label_place].short;
    let lw = text_width(label, 1);
    let lx = dock_center(label_place) - lw / 2;
    c.rounded_rect_alpha(lx - 12, dock_y - 44, lw + 24, 32, 10, rgb(10, 14, 22), 170);
    draw_text(c, lx, dock_y - 37, label, white, 1);
    }

    // ---- dim / clock mode ----
    let dim_t = state.dim_anim.pos.clamp(0.0, 1.0);
    if dim_t > 0.01 {
        c.rect_alpha(0, 0, W as i32, H as i32, rgb(0, 0, 0), (dim_t * 238.0) as u32);
        let (hh, mm, _ss) = clock;
        let mut cbuf = FmtBuf::new();
        let _ = write!(cbuf, "{:02}:{:02}", hh, mm);
        let cw = text_width(cbuf.as_str(), 4);
        let clock_color = blend(rgb(0, 0, 0), rgb(235, 238, 244), (dim_t * 255.0) as u32);
        draw_text(c, (W as i32 - cw) / 2, 270, cbuf.as_str(), clock_color, 4);
        let sub = PLACES[state.place].name;
        let sw = text_width(sub, 1);
        draw_text(c, (W as i32 - sw) / 2, 392, sub, blend(rgb(0, 0, 0), soft, (dim_t * 255.0) as u32), 1);
        let hint = "D / Esc / クリック: 戻る";
        let hw = text_width(hint, 1);
        draw_text(c, (W as i32 - hw) / 2, 660, hint, blend(rgb(0, 0, 0), soft, (dim_t * 200.0) as u32), 1);
    }

    draw_cursor(c, state, now);
}

// ---------------------------------------------------------------- present

fn present(fb: &uefi::FrameBufferInfo, lut: &TempLut, temp_disp: f32) {
    let fb_w = fb.width as usize;
    let fb_h = fb.height as usize;
    let stride = fb.stride as usize;
    let back = back_buffer();
    let dst = unsafe { core::slice::from_raw_parts_mut(fb.base as *mut u32, stride * fb_h) };
    let neutral = temp_disp.abs() < 0.5;
    if fb_w == W && fb_h == H && stride == W && neutral {
        match fb.format {
            uefi::PixelFormat::Bgr => {
                dst.copy_from_slice(back);
                return;
            }
            _ => {}
        }
    }
    // Pixel-format conversion, resolved once per present instead of
    // per run/pixel (BitMask shifts included).
    let (mask_r, mask_g, mask_b) = match fb.format {
        uefi::PixelFormat::BitMask { red, green, blue } => {
            (red.trailing_zeros(), green.trailing_zeros(), blue.trailing_zeros())
        }
        _ => (16, 8, 0),
    };
    let convert = |pixel: u32| -> u32 {
        match fb.format {
            uefi::PixelFormat::Rgb => {
                ((pixel & 0xff) << 16) | (pixel & 0xff00) | ((pixel >> 16) & 0xff)
            }
            uefi::PixelFormat::Bgr => pixel,
            uefi::PixelFormat::BitMask { .. } => {
                (((pixel >> 16) & 0xff) << mask_r)
                    | (((pixel >> 8) & 0xff) << mask_g)
                    | ((pixel & 0xff) << mask_b)
            }
        }
    };
    if fb_w == W && fb_h == H && stride == W {
        // Run-length present: flat scene areas become slice fills.
        // Video pixels are nearly all singleton runs, so those take
        // a direct store instead of a fill call.
        for y in 0..H {
            let src_row = &back[y * W..(y + 1) * W];
            let dst_row = &mut dst[y * W..(y + 1) * W];
            let mut x = 0usize;
            while x < W {
                let src = src_row[x];
                let mut end = x + 1;
                while end < W && src_row[end] == src {
                    end += 1;
                }
                let value = convert(lut.apply(src));
                if end - x == 1 {
                    dst_row[x] = value;
                } else {
                    dst_row[x..end].fill(value);
                }
                x = end;
            }
        }
        unsafe { asm!("sfence", options(nostack)) };
        return;
    }
    // Direct-mapped cache: scenes are mostly flat colour, so most pixels
    // hit the cache and skip the three LUT lookups. The x mapping is
    // tabled once (it used to divide per pixel), and when upscaling,
    // destination rows that repeat the previous source row are copied
    // from the row above instead of being recomputed.
    let mut cache_key = [u32::MAX; 2048];
    let mut cache_val = [0u32; 2048];
    let mut xmap = [0u16; 4096];
    let use_xmap = fb_w <= xmap.len();
    if use_xmap {
        for (x, sx) in xmap[..fb_w].iter_mut().enumerate() {
            *sx = (x * W / fb_w) as u16;
        }
    }
    let mut prev_sy = usize::MAX;
    for y in 0..fb_h {
        let sy = y * H / fb_h;
        if sy == prev_sy {
            dst.copy_within((y - 1) * stride..(y - 1) * stride + fb_w, y * stride);
            continue;
        }
        prev_sy = sy;
        let src_row = &back[sy * W..(sy + 1) * W];
        let dst_row = &mut dst[y * stride..y * stride + fb_w];
        for (x, dst_px) in dst_row.iter_mut().enumerate() {
            let sx = if use_xmap { xmap[x] as usize } else { x * W / fb_w };
            let src = src_row[sx];
            let slot = ((src ^ (src >> 11)) & 2047) as usize;
            let pixel = if cache_key[slot] == src {
                cache_val[slot]
            } else {
                let graded = lut.apply(src);
                cache_key[slot] = src;
                cache_val[slot] = graded;
                graded
            };
            *dst_px = convert(pixel);
        }
    }
    unsafe { asm!("sfence", options(nostack)) };
}

// ---------------------------------------------------------------- keys

fn apply_key(state: &mut State, player: &mut Player, synth: &mut Synth, key: Key, now: u64) {
    match key {
        Key::Place(index) => switch_place(state, index.min(4), now),
        Key::NextPlace => {
            if state.mode == Mode::Player {
                player.seek_relative(synth, 10.0);
            } else {
                switch_place(state, (state.place + 1) % 5, now)
            }
        }
        Key::PrevPlace => {
            if state.mode == Mode::Player {
                player.seek_relative(synth, -10.0);
            } else {
                switch_place(state, (state.place + 4) % 5, now)
            }
        }
        Key::PlayStop => {
            if state.mode == Mode::Player {
                player.toggle_play(synth);
            } else {
                state.playing = !state.playing;
                state.ambience_on = true;
                if state.playing {
                    state.timer_deadline_ms = None;
                }
            }
        }
        Key::Enter => {
            if player.track_count > 0 {
                let track = player.order[player.selected.min(player.track_count - 1)];
                player.play_track(track, synth);
                state.jacket_scale.snap(0.86);
            }
        }
        Key::NextTrack => player.next(synth, true),
        Key::PrevTrack => player.prev(synth),
        Key::SeekBack => player.seek_relative(synth, -10.0),
        Key::SeekForward => player.seek_relative(synth, 10.0),
        Key::RepeatCycle => {
            player.repeat = match player.repeat {
                Repeat::Off => Repeat::All,
                Repeat::All => Repeat::One,
                Repeat::One => Repeat::Off,
            };
            state.mark_dirty(now);
        }
        Key::ShuffleToggle => {
            player.shuffle = !player.shuffle;
            state.mark_dirty(now);
        }
        Key::ModeToggle => {
            state.mode = if state.mode == Mode::Player {
                Mode::Ambience
            } else {
                Mode::Player
            };
            serial::log_fmt(format_args!(
                "[hibiki-os] mode -> {}\n",
                if state.mode == Mode::Player { "player" } else { "ambience" }
            ));
        }
        Key::GroupingCycle => {
            player.grouping = match player.grouping {
                Grouping::Folder => Grouping::Album,
                Grouping::Album => Grouping::Artist,
                Grouping::Artist => Grouping::All,
                Grouping::All => Grouping::Folder,
            };
            player.rebuild_order();
        }
        Key::AmbienceToggle => {
            state.ambience_on = !state.ambience_on;
            if state.ambience_on {
                state.playing = true;
            }
            state.mark_dirty(now);
        }
        Key::ChimeToggle => {
            state.chime_on = !state.chime_on;
            if state.chime_on {
                synth.play_departure_melody();
            }
            state.mark_dirty(now);
        }
        Key::TempDown => {
            state.temp_target = (state.temp_target - 5.0).clamp(-100.0, 100.0);
            state.mark_dirty(now);
        }
        Key::TempUp => {
            state.temp_target = (state.temp_target + 5.0).clamp(-100.0, 100.0);
            state.mark_dirty(now);
        }
        Key::TempPreset(value) => {
            state.temp_target = value as f32;
            state.mark_dirty(now);
        }
        Key::RowUp | Key::RowDown => {
            let down = key == Key::RowDown;
            if state.panel_open {
                state.row = if down {
                    (state.row + 1) % 8
                } else {
                    (state.row + 7) % 8
                };
            } else if state.mode == Mode::Player && player.track_count > 0 {
                if down {
                    player.selected = (player.selected + 1).min(player.track_count - 1);
                } else {
                    player.selected = player.selected.saturating_sub(1);
                }
            } else {
                state.row = if down {
                    (state.row + 1) % 8
                } else {
                    (state.row + 7) % 8
                };
            }
        }
        Key::AdjustUp | Key::AdjustDown => {
            let dir = if key == Key::AdjustUp { 1.0 } else { -1.0 };
            if state.mode == Mode::Player && !state.panel_open {
                state.master = (state.master + dir * 0.05).clamp(0.0, 1.0);
            } else {
                match state.row {
                    0 => state.temp_target = (state.temp_target + dir * 5.0).clamp(-100.0, 100.0),
                    1..=4 => {
                        let i = state.row - 1;
                        state.layers[i] = (state.layers[i] + dir * 0.05).clamp(0.0, 1.0);
                        state.ambience_on = true;
                    }
                    5 => state.file_gain = (state.file_gain + dir * 0.05).clamp(0.0, 1.0),
                    6 => state.wall = (state.wall + dir * 0.05).clamp(0.0, 1.0),
                    _ => state.master = (state.master + dir * 0.05).clamp(0.0, 1.0),
                }
            }
            state.mark_dirty(now);
        }
        Key::Panel => state.panel_open = !state.panel_open,
        Key::Timer => {
            const CHOICES: [u64; 4] = [0, 15, 30, 60];
            state.timer_choice = (state.timer_choice + 1) % CHOICES.len();
            let minutes = CHOICES[state.timer_choice];
            if minutes == 0 {
                state.timer_deadline_ms = None;
                state.timer_total_ms = 0;
            } else {
                state.timer_total_ms = minutes * 60_000;
                state.timer_deadline_ms = Some(now + state.timer_total_ms);
            }
        }
        Key::Dim => state.dim = !state.dim,
        Key::TestRainSolo => {
            state.layers = [0.85, 0.0, 0.0, 0.0];
            state.playing = true;
            state.ambience_on = true;
        }
        Key::TestPadSolo => {
            state.layers = [0.0, 0.0, 0.9, 0.0];
            state.playing = true;
            state.ambience_on = true;
        }
        Key::TestRestore => {
            state.layers = PLACES[state.place].layers;
            state.wall = PLACES[state.place].wall;
            state.playing = true;
        }
        Key::TestStop => {
            state.playing = false;
            player.playing = false;
        }
        Key::TestGo => {
            state.playing = true;
            if player.current.is_some() {
                player.playing = true;
            }
        }
        Key::TestWarmMax => state.temp_target = 100.0,
        Key::TestCoolMax => state.temp_target = -100.0,
        Key::TestNeutral => state.temp_target = 0.0,
        Key::TestTimerShort => {
            state.timer_total_ms = 6_000;
            state.timer_deadline_ms = Some(now + 6_000);
        }
        Key::TestPerf => {}
        Key::TestMousePos => {}
    }
}

/// Drain every input source once: PS/2 keyboard + mouse, USB HID
/// (xHCI) keyboard/mouse/tablet, and the serial test keys. Mouse
/// movement/buttons/wheel go through the pointer state machine;
/// keys act immediately. Returns true if the perf test key arrived.
fn poll_inputs(
    state: &mut State,
    player: &mut Player,
    synth: &mut Synth,
    extended: &mut bool,
    parser: &mut Ps2MouseParser,
    usb: &mut Option<&'static mut xhci::Xhci>,
    now: u64,
) -> bool {
    let mut perf_requested = false;
    for _ in 0..256 {
        match ps2_poll(extended, parser) {
            Some(Ps2Input::Key(key)) => apply_key(state, player, synth, key, now),
            Some(Ps2Input::Mouse(packet)) => {
                state.pointer.move_relative(packet.dx, packet.dy, W as i32 - 1, H as i32 - 1, now);
                handle_pointer(state, player, synth, Some(packet.buttons), packet.wheel, now);
            }
            None => break,
        }
    }
    if let Some(xhci) = usb.as_deref_mut() {
        let mut events = [InputEvent::Key(oto_os::input::Key::Escape); 16];
        for _ in 0..8 {
            let count = xhci.poll(&mut events);
            if count == 0 {
                break;
            }
            for event in &events[..count] {
                match *event {
                    InputEvent::MouseRelative { dx, dy, buttons, wheel } => {
                        state.pointer.move_relative(dx, dy, W as i32 - 1, H as i32 - 1, now);
                        // HID wheel: positive = up; UI convention flips.
                        handle_pointer(state, player, synth, Some(buttons), -wheel, now);
                    }
                    InputEvent::MouseAbsolute { x, y, buttons } => {
                        let px = x as i32 * (W as i32 - 1) / 32767;
                        let py = y as i32 * (H as i32 - 1) / 32767;
                        state.pointer.move_to(px, py, W as i32 - 1, H as i32 - 1, now);
                        handle_pointer(state, player, synth, Some(buttons), 0, now);
                    }
                    InputEvent::Key(oto_os::input::Key::Char(ch)) => {
                        if let Some(key) = char_to_key(ch) {
                            apply_key(state, player, synth, key, now);
                        }
                    }
                    InputEvent::Key(oto_os::input::Key::Enter) => {
                        apply_key(state, player, synth, Key::Enter, now)
                    }
                    InputEvent::Key(oto_os::input::Key::Escape) => {
                        apply_key(state, player, synth, Key::Dim, now)
                    }
                    InputEvent::Key(oto_os::input::Key::Tab) => {
                        apply_key(state, player, synth, Key::Panel, now)
                    }
                    InputEvent::Key(oto_os::input::Key::ArrowUp) => {
                        apply_key(state, player, synth, Key::RowUp, now)
                    }
                    InputEvent::Key(oto_os::input::Key::ArrowDown) => {
                        apply_key(state, player, synth, Key::RowDown, now)
                    }
                    InputEvent::Key(oto_os::input::Key::ArrowLeft) => {
                        apply_key(state, player, synth, Key::PrevPlace, now)
                    }
                    InputEvent::Key(oto_os::input::Key::ArrowRight) => {
                        apply_key(state, player, synth, Key::NextPlace, now)
                    }
                    InputEvent::Key(oto_os::input::Key::PageUp) => {
                        apply_key(state, player, synth, Key::SeekForward, now)
                    }
                    InputEvent::Key(oto_os::input::Key::PageDown) => {
                        apply_key(state, player, synth, Key::SeekBack, now)
                    }
                    InputEvent::Key(_) => {}
                }
            }
        }
    }
    while let Some(key) = serial_poll() {
        match key {
            Key::TestPerf => perf_requested = true,
            Key::TestMousePos => {
                serial::log_fmt(format_args!(
                    "[mouse] pos={} {} hover={:?} buttons={}\n",
                    state.pointer.x, state.pointer.y, state.pointer.hover, state.pointer.buttons
                ));
            }
            _ => apply_key(state, player, synth, key, now),
        }
    }
    perf_requested
}

// ---------------------------------------------------------------- entry

#[no_mangle]
pub extern "efiapi" fn efi_main(
    image_handle: uefi::Handle,
    system_table: *mut uefi::SystemTable,
) -> uefi::Status {
    serial::init();
    serial::write_str("\n[hibiki-os] 響OS (HibikiOS) v0.4.1 EFI entry\n");
    if system_table.is_null() {
        return 1;
    }
    let (boot_info, dma) = unsafe {
        let boot_services = (*system_table).boot_services;
        if boot_services.is_null() {
            return 1;
        }
        let framebuffer = match uefi::init_framebuffer(boot_services) {
            Ok(fb) => fb,
            Err(status) => {
                serial::write_str("[hibiki-os] ERROR no framebuffer\n");
                return status;
            }
        };
        serial::write_str("[hibiki-os] framebuffer ");
        serial::write_u64(framebuffer.width as u64);
        serial::write_str("x");
        serial::write_u64(framebuffer.height as u64);
        serial::write_str("\n");
        let dma = uefi::allocate_below_4gb(boot_services, hda::DMA_PAGES + ahci::DMA_PAGES);
        let map_buffer = &mut *core::ptr::addr_of_mut!(MEMORY_MAP);
        let runtime_services = (*system_table).runtime_services as usize;
        match uefi::exit_boot_services(
            image_handle,
            boot_services,
            runtime_services,
            framebuffer,
            map_buffer,
        ) {
            Ok(info) => (info, dma),
            Err(status) => {
                serial::write_str("[hibiki-os] ERROR ExitBootServices\n");
                return status;
            }
        }
    };
    unsafe { asm!("cli", options(nomem, nostack)) };
    serial::write_str("[hibiki-os] bare metal; kernel + software all from scratch\n");
    calibrate_tsc();
    let boot_tsc = read_tsc();

    // PS/2 keyboard: enable first port + scanning (polled).
    unsafe {
        for _ in 0..100_000 {
            if inb(0x64) & 0x02 == 0 {
                break;
            }
        }
        outb(0x64, 0xae);
        for _ in 0..100_000 {
            if inb(0x64) & 0x02 == 0 {
                break;
            }
        }
        outb(0x60, 0xf4);
        // Drain ACK / stale bytes.
        for _ in 0..200_000 {
            if inb(0x64) & 0x01 != 0 {
                let _ = inb(0x60);
            }
        }
    }

    // PS/2 mouse (auxiliary port), self-written driver.
    let (ps2_mouse_ok, ps2_wheel) = ps2_mouse_init();
    let mut mouse_parser = Ps2MouseParser::new();
    mouse_parser.wheel_mode = ps2_wheel;
    serial::write_str("[hibiki-os] ps2 mouse=");
    serial::write_u64(ps2_mouse_ok as u64);
    serial::write_str(" wheel=");
    serial::write_u64(ps2_wheel as u64);
    serial::write_str("\n");

    let settings = settings_load(boot_info.runtime_services).unwrap_or_else(|| {
        serial::write_str("[hibiki-os] no saved settings, defaults\n");
        Settings::defaults()
    });
    let mut state = State::new(&settings);
    state.mouse_ok = ps2_mouse_ok;
    let paint_start = now_ms(boot_tsc);
    for place in 0..5 {
        scene::paint_background(place, bg_buffer(place));
    }
    serial::write_str("[hibiki-os] backgrounds painted in ");
    serial::write_u64(now_ms(boot_tsc).saturating_sub(paint_start));
    serial::write_str(" ms\n");

    // Synth + HD Audio: sound starts as soon as the stream runs.
    let synth = unsafe {
        let slot = &mut *core::ptr::addr_of_mut!(SYNTH);
        Synth::init_at(slot.as_mut_ptr(), 0x5eed_2026);
        slot.assume_init_mut()
    };
    synth.set_target(state.synth_params(1.0, false));
    let mut audio = match hda::Hda::init(dma) {
        Ok(mut hda) => {
            hda.start(synth);
            state.audio_ok = true;
            Some(hda)
        }
        Err(message) => {
            serial::write_str("[hda] unavailable: ");
            serial::write_str(message);
            serial::write_str("\n");
            None
        }
    };

    // USB via xHCI: HID mouse/tablet/keyboard and mass storage
    // (USB memory stick read directly). Initialised before the
    // library scan so a stick plugged in at boot joins the library.
    // Absence is fine: PS/2 mouse + AHCI music disk still work.
    let mut usb = xhci::init_global();
    if let Some(xhci) = usb.as_deref_mut() {
        let status = xhci.status();
        serial::log_fmt(format_args!(
            "[hibiki-os] usb xhci devices={} mice={} keyboards={} storage={}\n",
            status.devices, status.mice, status.keyboards, status.storage
        ));
        if status.mice > 0 {
            state.mouse_ok = true;
        }
    }

    // Music library: AHCI music disk + USB stick; resume last track.
    let player = unsafe {
        let slot = &mut *core::ptr::addr_of_mut!(PLAYER);
        Player::init_at(slot.as_mut_ptr());
        slot.assume_init_mut()
    };
    player.repeat = match settings.repeat {
        0 => Repeat::Off,
        2 => Repeat::One,
        _ => Repeat::All,
    };
    player.shuffle = settings.shuffle;
    let ahci_dma = dma as usize + hda::DMA_PAGES * 4096;
    if player.init_storage(ahci_dma) && player.track_count > 0 {
        // resume: find last track by path hash, else first in order
        let mut start_track = player.order[0];
        let mut start_pos = 0.0f32;
        if settings.last_track_hash != 0 {
            for i in 0..player.track_count {
                if path_hash(player.tracks[i].path_str()) == settings.last_track_hash {
                    start_track = i;
                    start_pos = settings.last_position_sec as f32;
                    break;
                }
            }
        }
        player.play_track(start_track, synth);
        if start_pos > 1.0 && start_pos < player.duration_sec - 1.0 {
            player.seek_to(synth, start_pos);
        }
        serial::log_fmt(format_args!(
            "[hibiki-os] library ready: {} tracks, playing {}\n",
            player.track_count,
            player.meta[start_track].title_str()
        ));
    }
    if let Some(xhci) = usb.as_deref_mut() {
        let _ = xhci.take_storage_event();
    }

    let mut particles = Particles::new();
    let mut lut = TempLut::build(state.temp.pos / 100.0);
    let mut lut_temp = state.temp.pos;
    let mut extended = false;

    // Perf window.
    let mut perf = Perf { fps_tenths: 0, work_ms_tenths: 0, work_max_ms_tenths: 0 };
    let mut window_frames: u64 = 0;
    let mut window_work_us: u64 = 0;
    let mut window_max_us: u64 = 0;
    let mut window_start_ms = now_ms(boot_tsc);
    let mut last_log_ms = window_start_ms;

    let mut clock = rtc_jst();
    let mut clock_updated_ms = now_ms(boot_tsc);
    let mut last_resume_save_ms = now_ms(boot_tsc);
    let mut t_service_us = 0u64;
    let mut t_hda_us = 0u64;
    let mut t_render_us = 0u64;
    let mut t_present_us = 0u64;
    let frame_budget_us: u64 = 16_667; // 60 fps pacing
    let mut deadline_us = now_us(boot_tsc);
    let mut last_frame_ms = now_ms(boot_tsc);

    serial::write_str("[hibiki-os] ready: tracks=");
    serial::write_u64(player.track_count as u64);
    serial::write_str(" place=");
    serial::write_u64(state.place as u64);
    serial::write_str(" temp=");
    serial::write_u64((state.temp_target + 100.0) as u64);
    serial::write_str(" audio=");
    serial::write_u64(state.audio_ok as u64);
    serial::write_str(" mouse=");
    serial::write_u64(state.mouse_ok as u64);
    serial::write_str("\n");

    loop {
        let frame_start_us = now_us(boot_tsc);
        let now = now_ms(boot_tsc);
        let dt_raw = now.saturating_sub(last_frame_ms) as f32 / 1000.0;
        let dt = dt_raw.clamp(0.001, 0.1);
        last_frame_ms = now;

        // Input first: reaction is immediate, animations never block it.
        if poll_inputs(&mut state, player, synth, &mut extended, &mut mouse_parser, &mut usb, now) {
            log_perf(&perf, &mut audio);
        }
        // USB stick inserted/removed: refresh the USB part of the
        // library (stops gracefully if the playing stick vanished).
        let storage_changed = match usb.as_deref_mut() {
            Some(xhci) => xhci.take_storage_event(),
            None => false,
        };
        if storage_changed {
            player.rescan_usb(synth);
            if player.usb_present() && player.usb_track_count() > 0 {
                state.mouse_ok = state.mouse_ok || usb.as_deref().map(|x| x.status().mice > 0).unwrap_or(false);
            }
        }

        // Sleep timer fade.
        let mut fade = 1.0f32;
        if let Some(deadline) = state.timer_deadline_ms {
            if now >= deadline {
                state.playing = false;
                player.playing = false;
                state.timer_deadline_ms = None;
                serial::write_str("[hibiki-os] sleep timer expired, stopped\n");
            } else {
                let remain_ms = deadline - now;
                let fade_window = state.timer_total_ms.min(60_000).max(1);
                if remain_ms < fade_window {
                    fade = remain_ms as f32 / fade_window as f32;
                }
            }
        }
        synth.set_target(state.synth_params(fade, player.playing));
        let t0 = now_us(boot_tsc);
        player.service(synth, if state.lite { 1 } else { 4 }, now);
        t_service_us += now_us(boot_tsc).saturating_sub(t0);
        let t0 = now_us(boot_tsc);
        if let Some(hda) = audio.as_mut() {
            hda.service(synth);
        }
        t_hda_us += now_us(boot_tsc).saturating_sub(t0);

        // Needle VU meters: true output level (post volume/limiter)
        // with real elapsed time, so the ballistics stay correct even
        // when frames are slow under emulation.
        {
            let (rms_l, rms_r, peak_l, peak_r) = synth.take_levels();
            let vu_dt = dt_raw.clamp(0.001, 0.5);
            state.vu[0].update(vu_dt, rms_l, peak_l);
            state.vu[1].update(vu_dt, rms_r, peak_r);
        }

        // Animation springs (all interruptible).
        state.temp.step(state.temp_target, dt);
        for i in 0..4 {
            state.layer_disp[i].step(state.layers[i], dt);
        }
        state.wall_disp.step(state.wall, dt);
        state.master_disp.step(state.master, dt);
        state.file_gain_disp.step(state.file_gain, dt);
        state.jacket_scale.step(1.0, dt);
        // library selection highlight follows the selected row
        {
            let mut sel_row = 0usize;
            let mut last_group = "";
            for pos in 0..player.track_count {
                let track = player.order[pos];
                let group = player.group_label(track);
                if group != last_group {
                    sel_row += 1;
                    last_group = group;
                }
                if pos == player.selected {
                    break;
                }
                sel_row += 1;
            }
            state.sel_y.step(sel_row as f32, dt);
        }
        state.panel.step(if state.panel_open { 1.0 } else { 0.0 }, dt);
        state.dim_anim.step(if state.dim { 1.0 } else { 0.0 }, dt);
        for i in 0..5 {
            let distance = (i as i32 - state.place as i32).abs();
            let mut target: f32 = match distance {
                0 => 1.5,
                1 => 1.22,
                _ => 1.05,
            };
            if let Some(Target::Dock(hovered)) = state.pointer.hover {
                let hover_distance = (i as i32 - hovered as i32).abs();
                let hover_target: f32 = match hover_distance {
                    0 => 1.55,
                    1 => 1.28,
                    _ => 1.05,
                };
                target = target.max(hover_target);
            }
            state.dock_scale[i].step(target, dt);
        }
        let play_target = if state.pointer.pressed == Some(Target::Play)
            && state.pointer.buttons & 1 != 0
        {
            0.92
        } else if matches!(state.pointer.hover, Some(Target::Play) | Some(Target::Jacket)) {
            1.08
        } else {
            1.0
        };
        state.play_scale.step(play_target, dt);
        state.pointer.step_display(dt);
        state.pointer.hover = hit_test(&state, player, state.pointer.x, state.pointer.y);
        if state.transition < 1.0 {
            state.transition = (state.transition + dt / 0.9).min(1.0);
        }

        // Settings save, debounced 1.5 s after the last change.
        if let Some(changed_at) = state.settings_dirty_at_ms {
            if now.saturating_sub(changed_at) >= 1500 {
                if settings_save(boot_info.runtime_services, &state.settings(player, synth)) {
                    serial::write_str("[hibiki-os] settings saved\n");
                }
                state.settings_dirty_at_ms = None;
            }
        }

        if now.saturating_sub(clock_updated_ms) >= 250 {
            let prev_clock = clock;
            clock = rtc_jst();
            clock_updated_ms = now;
            if state.chime_on && clock.1 == 0 && clock.2 < 2 && prev_clock.1 != 0 {
                synth.play_time_signal();
                serial::log("[hibiki-os] time signal\n");
            }
            // periodic resume-position save while playing
            if player.playing && now.saturating_sub(last_resume_save_ms) >= 10_000 {
                last_resume_save_ms = now;
                state.mark_dirty(now);
            }
        }
        // ---- render ----
        let t_render_start = now_us(boot_tsc);
        {
            let back = back_buffer();
            if state.transition < 1.0 {
                let alpha = ease_out_cubic(state.transition);
                let prev_slice: &[u32] = if state.prev_is_snapshot {
                    snap_slice()
                } else {
                    bg_slice(state.prev_place)
                };
                blend_zoom(
                    back,
                    prev_slice,
                    bg_slice(state.place),
                    alpha,
                    1.0 + 0.02 * alpha,
                    1.035 - 0.035 * alpha,
                );
            } else {
                back.copy_from_slice(bg_slice(state.place));
            }
            let mut canvas = Canvas::new(back);
            let time = now as f32 / 1000.0;
            if !state.lite {
                particles.update_draw(&mut canvas, PLACES[state.place].particles, dt, time);
            }
            draw_ui(&mut canvas, &state, player, synth, now, &perf, clock);
        }

        // Warm/cool LUT: rebuilt only when the displayed temperature moved.
        if (state.temp.pos - lut_temp).abs() > 0.4 {
            lut = TempLut::build(state.temp.pos / 100.0);
            lut_temp = state.temp.pos;
        }
        t_render_us += now_us(boot_tsc).saturating_sub(t_render_start);
        let t_present_start = now_us(boot_tsc);
        present(&boot_info.framebuffer, &lut, state.temp.pos);
        t_present_us += now_us(boot_tsc).saturating_sub(t_present_start);

        // ---- perf accounting ----
        let work_us = now_us(boot_tsc).saturating_sub(frame_start_us);
        window_frames += 1;
        window_work_us += work_us;
        window_max_us = window_max_us.max(work_us);
        if now.saturating_sub(window_start_ms) >= 1000 {
            let elapsed = now.saturating_sub(window_start_ms).max(1);
            perf.fps_tenths = (window_frames * 10_000 / elapsed) as u32;
            perf.work_ms_tenths = (window_work_us / window_frames.max(1) / 100) as u32;
            perf.work_max_ms_tenths = (window_max_us / 100) as u32;
            // Adaptive quality: smoothness first. If frames are heavy
            // (slow emulator), drop translucency/particles; restore when
            // there is headroom again.
            if perf.work_ms_tenths > 400 && !state.lite {
                state.lite = true;
                serial::write_str("[perf] lite mode on (smoothness first)\n");
            } else if perf.work_ms_tenths < 180 && state.lite {
                state.lite = false;
                serial::write_str("[perf] lite mode off\n");
            }
            window_frames = 0;
            window_work_us = 0;
            window_max_us = 0;
            window_start_ms = now;
            serial::log_fmt(format_args!(
                "[vu] l={} r={} lamp_l={} lamp_r={}\n",
                (state.vu[0].pos * 1000.0) as i32,
                (state.vu[1].pos * 1000.0) as i32,
                (state.vu[0].lamp * 1000.0) as i32,
                (state.vu[1].lamp * 1000.0) as i32
            ));
        }
        if now.saturating_sub(last_log_ms) >= 5000 {
            last_log_ms = now;
            log_perf(&perf, &mut audio);
            serial::log_fmt(format_args!(
                "[perf-split] decode_ms={} hda_ms={} render_ms={} present_ms={} buffered={} underruns_file={}\n",
                t_service_us / 1000,
                t_hda_us / 1000,
                t_render_us / 1000,
                t_present_us / 1000,
                synth.file_buffered_frames(),
                synth.file_underruns
            ));
            t_service_us = 0;
            t_hda_us = 0;
            t_render_us = 0;
            t_present_us = 0;
        }

        // ---- 60 fps pacing: wait until the deadline, but keep polling
        // input and servicing audio so nothing ever feels stuck. ----
        deadline_us += frame_budget_us;
        let now_us_now = now_us(boot_tsc);
        if deadline_us < now_us_now {
            // Fell behind (heavy frame): resync instead of spiralling.
            deadline_us = now_us_now;
        }
        while now_us(boot_tsc) < deadline_us {
            // Use pacing slack for decode-ahead + audio service so the
            // render path stays short and audio never starves. Input
            // is polled here too so the cursor stays responsive.
            let slack_now = now_ms(boot_tsc);
            let _ = poll_inputs(
                &mut state,
                player,
                synth,
                &mut extended,
                &mut mouse_parser,
                &mut usb,
                slack_now,
            );
            player.service(synth, if state.lite { 1 } else { 2 }, slack_now);
            if let Some(hda) = audio.as_mut() {
                hda.service(synth);
            }
            core::hint::spin_loop();
        }
    }
}

fn log_perf(perf: &Perf, audio: &mut Option<hda::Hda>) {
    serial::write_str("[perf] fps=");
    serial::write_u64((perf.fps_tenths / 10) as u64);
    serial::write_str(".");
    serial::write_u64((perf.fps_tenths % 10) as u64);
    serial::write_str(" work_avg_ms=");
    serial::write_u64((perf.work_ms_tenths / 10) as u64);
    serial::write_str(".");
    serial::write_u64((perf.work_ms_tenths % 10) as u64);
    serial::write_str(" work_max_ms=");
    serial::write_u64((perf.work_max_ms_tenths / 10) as u64);
    serial::write_str(".");
    serial::write_u64((perf.work_max_ms_tenths % 10) as u64);
    if let Some(hda) = audio.as_mut() {
        serial::write_str(" audio_frames=");
        serial::write_u64(hda.position_frames());
        serial::write_str(" underruns=");
        serial::write_u64(hda.underruns);
    }
    serial::write_str("\n");
}
