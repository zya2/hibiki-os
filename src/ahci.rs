//! From-scratch AHCI (SATA) read-only driver: enough to stream music
//! files from a SATA disk / QEMU virtual disk (including a host folder
//! presented as a FAT disk). One port, one command at a time,
//! READ DMA EXT (LBA48). No writes, ever — the user's disk is safe.

use oto_os::fat::BlockDevice;
use crate::pci;
use crate::serial;

pub const DMA_PAGES: usize = 20; // cmd list + FIS + cmd table + 64KiB data

const HBA_CAP: usize = 0x00;
const HBA_GHC: usize = 0x04;
const HBA_PI: usize = 0x0c;
const PORT_BASE: usize = 0x100;
const PORT_SIZE: usize = 0x80;
// port registers
const PX_CLB: usize = 0x00;
const PX_FB: usize = 0x08;
const PX_IS: usize = 0x10;
const PX_IE: usize = 0x14;
const PX_CMD: usize = 0x18;
const PX_TFD: usize = 0x20;
const PX_SIG: usize = 0x24;
const PX_SSTS: usize = 0x28;
const PX_SERR: usize = 0x30;
const PX_CI: usize = 0x38;

const CMD_ST: u32 = 1 << 0;
const CMD_FRE: u32 = 1 << 4;
const CMD_FR: u32 = 1 << 14;
const CMD_CR: u32 = 1 << 15;

pub struct AhciDisk {
    abar: usize,
    port: usize,
    dma: usize, // base of DMA region (below 4 GiB, identity mapped)
    pub sector_count: u64,
    pub model: [u8; 41],
    pub model_len: usize,
}

impl AhciDisk {
    /// Find an AHCI controller and its first SATA disk.
    /// `dma` must point to DMA_PAGES zeroed pages below 4 GiB.
    pub fn init(dma: usize) -> Option<Self> {
        Self::init_nth(dma, 0)
    }

    /// The `nth` SATA disk across all AHCI controllers/ports, so the
    /// caller can pick the volume that actually holds music (the boot
    /// disk's EFI partition must not shadow the music disk).
    pub fn init_nth(dma: usize, nth: usize) -> Option<Self> {
        let mut seen = 0usize;
        for ctrl in 0..8 {
            let Some(dev) = pci::find_by_class_nth(0x01, 0x06, 0x01, ctrl) else {
                break;
            };
            if let Some(disk) = Self::init_on(dma, dev, nth, &mut seen) {
                return Some(disk);
            }
        }
        None
    }

    fn init_on(dma: usize, dev: pci::PciDevice, nth: usize, seen: &mut usize) -> Option<Self> {
        dev.enable_mmio_and_dma();
        let abar = dev.bar(5) as usize;
        if abar == 0 {
            return None;
        }
        serial::log_fmt(format_args!(
            "[oto] AHCI at {:02x}:{:02x}.{} ABAR {:#x}\n",
            dev.bus, dev.device, dev.function, abar
        ));
        let mut disk = Self {
            abar,
            port: 0,
            dma,
            sector_count: 0,
            model: [0; 41],
            model_len: 0,
        };
        // enable AHCI mode
        let ghc = disk.read32(HBA_GHC);
        disk.write32(HBA_GHC, ghc | (1 << 31));
        let cap = disk.read32(HBA_CAP);
        let pi = disk.read32(HBA_PI);
        let nports = ((cap & 0x1f) + 1) as usize;
        for port in 0..nports.min(32) {
            if pi & (1 << port) == 0 {
                continue;
            }
            let base = PORT_BASE + port * PORT_SIZE;
            let ssts = disk.read32(base + PX_SSTS);
            let det = ssts & 0xf;
            let sig = disk.read32(base + PX_SIG);
            if det != 3 {
                continue;
            }
            if sig != 0x0000_0101 {
                serial::log_fmt(format_args!(
                    "[oto] AHCI port {} sig {:#010x} (not SATA disk, skip)\n",
                    port, sig
                ));
                continue;
            }
            if *seen < nth {
                *seen += 1;
                continue;
            }
            disk.port = port;
            if disk.init_port() && disk.identify() {
                serial::log_fmt(format_args!(
                    "[oto] AHCI disk port {} sectors {} model {}\n",
                    port,
                    disk.sector_count,
                    core::str::from_utf8(&disk.model[..disk.model_len]).unwrap_or("?")
                ));
                return Some(disk);
            }
        }
        None
    }

    fn read32(&self, offset: usize) -> u32 {
        unsafe { core::ptr::read_volatile((self.abar + offset) as *const u32) }
    }
    fn write32(&self, offset: usize, value: u32) {
        unsafe { core::ptr::write_volatile((self.abar + offset) as *mut u32, value) }
    }
    fn port_base(&self) -> usize {
        PORT_BASE + self.port * PORT_SIZE
    }
    fn pread(&self, reg: usize) -> u32 {
        self.read32(self.port_base() + reg)
    }
    fn pwrite(&self, reg: usize, value: u32) {
        self.write32(self.port_base() + reg, value)
    }

    fn stop_port(&self) {
        let mut cmd = self.pread(PX_CMD);
        cmd &= !(CMD_ST | CMD_FRE);
        self.pwrite(PX_CMD, cmd);
        for _ in 0..1_000_000 {
            if self.pread(PX_CMD) & (CMD_CR | CMD_FR) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
    }

    fn init_port(&mut self) -> bool {
        self.stop_port();
        // DMA layout: +0 command list (1K), +1024 received FIS (256),
        // +2048 command table, +4096 data buffer (64K)
        let clb = self.dma;
        let fb = self.dma + 1024;
        unsafe {
            core::ptr::write_bytes(self.dma as *mut u8, 0, DMA_PAGES * 4096);
        }
        self.pwrite(PX_CLB, clb as u32);
        self.write32(self.port_base() + PX_CLB + 4, (clb >> 32) as u32);
        self.pwrite(PX_FB, fb as u32);
        self.write32(self.port_base() + PX_FB + 4, (fb >> 32) as u32);
        self.pwrite(PX_IE, 0);
        self.pwrite(PX_IS, 0xffff_ffff);
        self.pwrite(PX_SERR, 0xffff_ffff);
        // start: FRE then ST
        let cmd = self.pread(PX_CMD);
        self.pwrite(PX_CMD, cmd | CMD_FRE);
        let cmd = self.pread(PX_CMD);
        self.pwrite(PX_CMD, cmd | CMD_ST);
        true
    }

    /// Issue one ATA command with a single PRDT entry.
    /// `data_len` bytes move into the DMA data buffer (read) .
    fn ata_command(&mut self, command: u8, lba: u64, sector_count: u16, data_len: usize) -> bool {
        // wait for port ready (BSY/DRQ clear)
        for _ in 0..2_000_000 {
            let tfd = self.pread(PX_TFD);
            if tfd & 0x88 == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        let cmd_list = self.dma;
        let cmd_table = self.dma + 2048;
        let data_buf = self.dma + 4096;
        unsafe {
            core::ptr::write_bytes(cmd_list as *mut u8, 0, 1024);
            core::ptr::write_bytes(cmd_table as *mut u8, 0, 2048);
            // command header (slot 0): FIS length 5 dwords, PRDTL 1
            let header = cmd_list as *mut u32;
            header.write_volatile(5 | (1 << 16));
            header.add(1).write_volatile(0);
            header.add(2).write_volatile(cmd_table as u32);
            header.add(3).write_volatile((cmd_table >> 32) as u32);
            // command FIS: Register Host-to-Device
            let fis = cmd_table as *mut u8;
            fis.write_volatile(0x27); // FIS type
            fis.add(1).write_volatile(0x80); // command bit
            fis.add(2).write_volatile(command);
            fis.add(3).write_volatile(0); // features low
            fis.add(4).write_volatile(lba as u8);
            fis.add(5).write_volatile((lba >> 8) as u8);
            fis.add(6).write_volatile((lba >> 16) as u8);
            fis.add(7).write_volatile(0x40); // LBA mode
            fis.add(8).write_volatile((lba >> 24) as u8);
            fis.add(9).write_volatile((lba >> 32) as u8);
            fis.add(10).write_volatile((lba >> 40) as u8);
            fis.add(11).write_volatile(0); // features high
            fis.add(12).write_volatile(sector_count as u8);
            fis.add(13).write_volatile((sector_count >> 8) as u8);
            // PRDT entry at cmd_table + 0x80
            let prdt = (cmd_table + 0x80) as *mut u32;
            prdt.write_volatile(data_buf as u32);
            prdt.add(1).write_volatile((data_buf >> 32) as u32);
            prdt.add(2).write_volatile(0);
            prdt.add(3).write_volatile((data_len as u32 - 1) | (1 << 31));
        }
        self.pwrite(PX_IS, 0xffff_ffff);
        self.pwrite(PX_CI, 1);
        // poll completion
        for _ in 0..20_000_000u64 {
            if self.pread(PX_CI) & 1 == 0 {
                let tfd = self.pread(PX_TFD);
                if tfd & 1 != 0 {
                    serial::log_fmt(format_args!("[oto] AHCI error tfd {:#x}\n", tfd));
                    return false;
                }
                return true;
            }
            core::hint::spin_loop();
        }
        serial::log("[oto] AHCI command timeout\n");
        false
    }

    fn identify(&mut self) -> bool {
        if !self.ata_command(0xec, 0, 0, 512) {
            return false;
        }
        let data = (self.dma + 4096) as *const u16;
        let mut words = [0u16; 256];
        for i in 0..256 {
            words[i] = unsafe { data.add(i).read_volatile() };
        }
        // LBA48 sector count: words 100..103
        self.sector_count = (words[100] as u64)
            | ((words[101] as u64) << 16)
            | ((words[102] as u64) << 32)
            | ((words[103] as u64) << 48);
        if self.sector_count == 0 {
            self.sector_count = (words[60] as u64) | ((words[61] as u64) << 16);
        }
        // model: words 27..46, byte-swapped ASCII
        let mut len = 0usize;
        for w in &words[27..47] {
            for b in [(*w >> 8) as u8, *w as u8] {
                if len < 40 {
                    self.model[len] = b;
                    len += 1;
                }
            }
        }
        while len > 0 && self.model[len - 1] == b' ' {
            len -= 1;
        }
        self.model_len = len;
        true
    }
}

impl BlockDevice for AhciDisk {
    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        let sectors = buf.len() / 512;
        if sectors == 0 {
            return true;
        }
        let mut done = 0usize;
        while done < sectors {
            let chunk = (sectors - done).min(128); // 64 KiB DMA buffer
            if !self.ata_command(0x25, lba + done as u64, chunk as u16, chunk * 512) {
                return false;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.dma + 4096) as *const u8,
                    buf.as_mut_ptr().add(done * 512),
                    chunk * 512,
                );
            }
            done += chunk;
        }
        true
    }
    fn sector_count(&self) -> u64 {
        self.sector_count
    }
}
