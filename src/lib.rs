#![no_std]

//! Host-testable pure logic for HibikiOS (crate name oto-os):
//! procedural ambience synthesis, warm/cool colour grading, and the
//! spring/easing animation language. The kernel binary is `src/main.rs`;
//! everything here is also compiled into it. No external crates.

pub mod aac;
pub mod anim;
pub mod color;
pub mod exfat;
pub mod fat;
pub mod msc;
pub mod flac;
pub mod font;
pub mod h264;
pub mod image;
pub mod hid;
pub mod input;
pub mod jpfont;
pub mod mouse;
pub mod mp4;
pub mod mp3;
pub mod mp3_tables;
pub mod source;
pub mod synth;
pub mod vu;
pub mod fft;
pub mod resample;
pub mod wav;
