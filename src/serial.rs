//! COM1 serial port.
//!
//! Serial output is the kernel's debug log. Serial input is also accepted by
//! the shell, which makes automated QEMU tests possible even though the
//! primary input device is a PS/2 keyboard.

use core::arch::asm;

const COM1: u16 = 0x3f8;

#[inline]
unsafe fn outb(port: u16, value: u8) {
    asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack));
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let value: u8;
    asm!("in al, dx", out("al") value, in("dx") port, options(nomem, nostack));
    value
}

/// Initialize COM1 to 115200 baud, 8 data bits, no parity, 1 stop bit.
pub fn init() {
    unsafe {
        outb(COM1 + 1, 0x00); // Disable UART interrupts; we poll.
        outb(COM1 + 3, 0x80); // Enable DLAB to set the baud-rate divisor.
        outb(COM1, 0x01); // Divisor low byte: 115200 baud.
        outb(COM1 + 1, 0x00); // Divisor high byte.
        outb(COM1 + 3, 0x03); // 8N1, DLAB off.
        outb(COM1 + 2, 0xc7); // Enable and clear FIFOs.
        outb(COM1 + 4, 0x0b); // DTR, RTS, and OUT2.
    }
}

pub fn write_byte(byte: u8) {
    unsafe {
        // Bound the wait so a missing UART cannot hang the whole OS.
        for _ in 0..100_000 {
            if inb(COM1 + 5) & 0x20 != 0 {
                outb(COM1, byte);
                return;
            }
        }
    }
}

pub fn write_str(text: &str) {
    for byte in text.bytes() {
        if byte == b'\n' {
            write_byte(b'\r');
        }
        write_byte(byte);
    }
}

pub fn write_u64(mut value: u64) {
    if value == 0 {
        write_byte(b'0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut count = 0;
    while value > 0 {
        digits[count] = b'0' + (value % 10) as u8;
        value /= 10;
        count += 1;
    }
    while count > 0 {
        count -= 1;
        write_byte(digits[count]);
    }
}

/// Enable the received-data interrupt (IRQ4) once the IDT/PIC are up.
pub fn enable_receive_interrupt() {
    unsafe {
        outb(COM1 + 1, 0x01);
    }
}

pub fn read_byte() -> Option<u8> {
    // Polled receive (this kernel runs with interrupts masked).
    unsafe {
        if inb(COM1 + 5) & 0x01 != 0 {
            Some(inb(COM1))
        } else {
            None
        }
    }
}

pub fn write_hex_u64(value: u64, digits: usize) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for shift in (0..digits).rev() {
        write_byte(HEX[((value >> (shift * 4)) & 0xf) as usize]);
    }
}

pub fn log(text: &str) {
    write_str(text);
}

pub fn log_fmt(args: core::fmt::Arguments) {
    use core::fmt::Write;
    struct SerialWriter;
    impl Write for SerialWriter {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            write_str(s);
            Ok(())
        }
    }
    let _ = SerialWriter.write_fmt(args);
}
