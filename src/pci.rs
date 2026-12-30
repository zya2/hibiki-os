//! Minimal PCI configuration-space access (mechanism #1, ports 0xCF8/0xCFC).
//!
//! Enough to find the xHCI controller, read its BAR, and enable memory
//! decoding plus bus mastering so it can DMA.

use core::arch::asm;

const CONFIG_ADDRESS: u16 = 0xcf8;
const CONFIG_DATA: u16 = 0xcfc;

#[derive(Clone, Copy, Debug)]
pub struct PciDevice {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

#[inline]
unsafe fn outl(port: u16, value: u32) {
    asm!("out dx, eax", in("dx") port, in("eax") value, options(nomem, nostack));
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let value: u32;
    asm!("in eax, dx", out("eax") value, in("dx") port, options(nomem, nostack));
    value
}

impl PciDevice {
    pub fn read32(&self, offset: u8) -> u32 {
        let address = 0x8000_0000u32
            | ((self.bus as u32) << 16)
            | ((self.device as u32) << 11)
            | ((self.function as u32) << 8)
            | ((offset & 0xfc) as u32);
        unsafe {
            outl(CONFIG_ADDRESS, address);
            inl(CONFIG_DATA)
        }
    }

    pub fn write32(&self, offset: u8, value: u32) {
        let address = 0x8000_0000u32
            | ((self.bus as u32) << 16)
            | ((self.device as u32) << 11)
            | ((self.function as u32) << 8)
            | ((offset & 0xfc) as u32);
        unsafe {
            outl(CONFIG_ADDRESS, address);
            outl(CONFIG_DATA, value);
        }
    }

    pub fn vendor_id(&self) -> u16 {
        self.read32(0x00) as u16
    }

    pub fn device_id(&self) -> u16 {
        (self.read32(0x00) >> 16) as u16
    }

    /// (base class, sub class, programming interface)
    pub fn class(&self) -> (u8, u8, u8) {
        let value = self.read32(0x08);
        ((value >> 24) as u8, (value >> 16) as u8, (value >> 8) as u8)
    }

    /// Base address register `index`, handling 64-bit BARs.
    pub fn bar(&self, index: u8) -> u64 {
        let offset = 0x10 + index * 4;
        let low = self.read32(offset);
        if low & 0x1 != 0 {
            return (low & !0x3) as u64; // I/O BAR; not used for xHCI.
        }
        let mut address = (low & !0xf) as u64;
        if (low >> 1) & 0x3 == 0x2 {
            // 64-bit memory BAR: high half is in the next register.
            address |= (self.read32(offset + 4) as u64) << 32;
        }
        address
    }

    /// Enable memory-space decoding and bus mastering (DMA).
    pub fn enable_mmio_and_dma(&self) {
        let command = self.read32(0x04);
        self.write32(0x04, command | 0x0000_0006);
    }
}

/// Find the first device matching a class triple, scanning buses 0..=7.
/// That covers both chipset-integrated controllers (bus 0) and the root
/// ports of typical laptops; deep bridge topologies are out of scope.
pub fn find_by_class(base: u8, sub: u8, prog_if: u8) -> Option<PciDevice> {
    find_first(|device| device.class() == (base, sub, prog_if))
}

/// Find the first device whose vendor/device IDs appear in `ids`.
pub fn find_by_ids(vendor: u16, ids: &[u16]) -> Option<PciDevice> {
    find_first(|device| device.vendor_id() == vendor && ids.contains(&device.device_id()))
}

pub fn find_by_class_nth(base: u8, sub: u8, prog_if: u8, nth: usize) -> Option<PciDevice> {
    let mut seen = 0usize;
    find_first(|device| {
        if device.class() == (base, sub, prog_if) {
            if seen == nth {
                return true;
            }
            seen += 1;
        }
        false
    })
}

fn find_first(mut matches: impl FnMut(&PciDevice) -> bool) -> Option<PciDevice> {
    for bus in 0..=7u8 {
        for device in 0..32u8 {
            for function in 0..8u8 {
                let candidate = PciDevice {
                    bus,
                    device,
                    function,
                };
                if candidate.vendor_id() == 0xffff {
                    if function == 0 {
                        break;
                    }
                    continue;
                }
                if matches(&candidate) {
                    return Some(candidate);
                }
                if function == 0 {
                    // Header type bit 7: multi-function device?
                    let header_type = (candidate.read32(0x0c) >> 16) as u8;
                    if header_type & 0x80 == 0 {
                        break;
                    }
                }
            }
        }
    }
    None
}
