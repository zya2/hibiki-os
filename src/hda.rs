//! Intel HD Audio (HDA) output driver, written from the specification.
//!
//! Scope for v0.1.0: find the controller on PCI (class 04:03), reset it,
//! talk to the codec over CORB/RIRB, pick an output pin + converter, and
//! stream 48 kHz / 16-bit / stereo PCM from a DMA ring that the synth
//! refills ahead of the hardware position. QEMU's `intel-hda` +
//! `hda-output`/`hda-duplex` is the verified target; real hardware uses
//! the same register model but is not yet verified (see README).

use crate::pci;
use crate::serial;
use oto_os::synth::Synth;
use core::arch::asm;

pub const BUFFER_FRAMES: usize = 2048; // 42.7 ms at 48 kHz
pub const BUFFER_COUNT: usize = 16; // ~683 ms ring: drawing can never starve it
const BUFFER_BYTES: usize = BUFFER_FRAMES * 4;
pub const DMA_PAGES: usize = 40; // CORB+RIRB+BDL+PCM ring, below 4 GiB

const OFF_CORB: usize = 0x0000;
const OFF_RIRB: usize = 0x1000;
const OFF_BDL: usize = 0x2000;
const OFF_PCM: usize = 0x3000;

fn spin(iterations: u32) {
    for _ in 0..iterations {
        core::hint::spin_loop();
    }
}

pub struct Hda {
    mmio: u64,
    dma: u64,
    sd: usize, // stream descriptor offset
    corb_entries: usize,
    rirb_entries: usize,
    corb_wp: usize,
    rirb_rp: usize,
    codec: u8,
    pub pin_nid: u8,
    pub converter_nid: u8,
    filled_frames: u64,
    last_lpib_frames: u64,
    wraps: u64,
    started: bool,
    pub underruns: u64,
}

impl Hda {
    fn read8(&self, offset: usize) -> u8 {
        unsafe { core::ptr::read_volatile((self.mmio + offset as u64) as *const u8) }
    }
    fn read16(&self, offset: usize) -> u16 {
        unsafe { core::ptr::read_volatile((self.mmio + offset as u64) as *const u16) }
    }
    fn read32(&self, offset: usize) -> u32 {
        unsafe { core::ptr::read_volatile((self.mmio + offset as u64) as *const u32) }
    }
    fn write8(&self, offset: usize, value: u8) {
        unsafe { core::ptr::write_volatile((self.mmio + offset as u64) as *mut u8, value) }
    }
    fn write16(&self, offset: usize, value: u16) {
        unsafe { core::ptr::write_volatile((self.mmio + offset as u64) as *mut u16, value) }
    }
    fn write32(&self, offset: usize, value: u32) {
        unsafe { core::ptr::write_volatile((self.mmio + offset as u64) as *mut u32, value) }
    }

    /// Send one codec verb and wait for its solicited response.
    fn verb(&mut self, nid: u8, verb12: u32, payload: u32) -> Option<u32> {
        let command = ((self.codec as u32) << 28)
            | ((nid as u32) << 20)
            | ((verb12 & 0xfff) << 8)
            | (payload & 0xff);
        self.send_raw(command)
    }

    /// 4-bit verb with 16-bit payload (format / amp gain).
    fn verb16(&mut self, nid: u8, verb4: u32, payload16: u32) -> Option<u32> {
        let command = ((self.codec as u32) << 28)
            | ((nid as u32) << 20)
            | ((verb4 & 0xf) << 16)
            | (payload16 & 0xffff);
        self.send_raw(command)
    }

    fn send_raw(&mut self, command: u32) -> Option<u32> {
        let next_wp = (self.corb_wp + 1) % self.corb_entries;
        let corb = (self.dma + OFF_CORB as u64) as *mut u32;
        unsafe {
            core::ptr::write_volatile(corb.add(next_wp), command);
            asm!("mfence", options(nostack));
        }
        self.corb_wp = next_wp;
        self.write16(0x48, next_wp as u16); // CORBWP
        // Poll RIRB for the response.
        for _ in 0..300_000u32 {
            let wp = self.read16(0x58) as usize; // RIRBWP
            if wp != self.rirb_rp {
                let next_rp = (self.rirb_rp + 1) % self.rirb_entries;
                let rirb = (self.dma + OFF_RIRB as u64) as *const u32;
                let response = unsafe { core::ptr::read_volatile(rirb.add(next_rp * 2)) };
                let tag = unsafe { core::ptr::read_volatile(rirb.add(next_rp * 2 + 1)) };
                self.rirb_rp = next_rp;
                // Clear RIRB/CORB status so DMA keeps flowing.
                self.write8(0x5d, 0x05);
                self.write8(0x4d, 0x01);
                if tag & 0x10 == 0 {
                    return Some(response); // solicited
                }
                // Unsolicited response: keep waiting for ours.
            }
            core::hint::spin_loop();
        }
        None
    }

    fn param(&mut self, nid: u8, parameter: u32) -> u32 {
        self.verb(nid, 0xf00, parameter).unwrap_or(0)
    }

    /// Initialise controller + codec + stream. `dma` is a physical address
    /// below 4 GiB of DMA_PAGES pages, identity-mapped.
    pub fn init(dma: u64) -> Result<Self, &'static str> {
        if dma == 0 {
            return Err("no DMA memory");
        }
        let device = pci::find_by_class(0x04, 0x03, 0x00)
            .ok_or("no HD Audio controller on PCI")?;
        serial::write_str("[hda] controller ");
        serial::write_hex_u64(device.vendor_id() as u64, 4);
        serial::write_str(":");
        serial::write_hex_u64(device.device_id() as u64, 4);
        serial::write_str("\n");
        device.enable_mmio_and_dma();
        let mmio = device.bar(0);
        if mmio == 0 {
            return Err("HDA BAR0 is zero");
        }
        // Zero the DMA area.
        unsafe {
            core::ptr::write_bytes(dma as *mut u8, 0, DMA_PAGES * 4096);
        }

        let mut hda = Self {
            mmio,
            dma,
            sd: 0x80,
            corb_entries: 256,
            rirb_entries: 256,
            corb_wp: 0,
            rirb_rp: 0,
            codec: 0,
            pin_nid: 0,
            converter_nid: 0,
            filled_frames: 0,
            last_lpib_frames: 0,
            wraps: 0,
            started: false,
            underruns: 0,
        };

        // Controller reset: CRST 0 -> wait -> 1 -> wait.
        hda.write32(0x08, hda.read32(0x08) & !1); // GCTL
        for _ in 0..100_000 {
            if hda.read32(0x08) & 1 == 0 {
                break;
            }
            spin(100);
        }
        spin(50_000);
        hda.write32(0x08, hda.read32(0x08) | 1);
        let mut up = false;
        for _ in 0..100_000 {
            if hda.read32(0x08) & 1 != 0 {
                up = true;
                break;
            }
            spin(100);
        }
        if !up {
            return Err("HDA controller did not leave reset");
        }
        spin(200_000); // codecs need time to appear in STATESTS
        let statests = hda.read16(0x0e);
        serial::write_str("[hda] STATESTS=");
        serial::write_hex_u64(statests as u64, 4);
        serial::write_str("\n");
        if statests == 0 {
            return Err("no HDA codec present");
        }
        hda.codec = statests.trailing_zeros() as u8;

        // Stream descriptor: first output stream follows the input streams.
        let gcap = hda.read16(0x00);
        let input_streams = ((gcap >> 8) & 0xf) as usize;
        let output_streams = ((gcap >> 12) & 0xf) as usize;
        serial::write_str("[hda] GCAP=");
        serial::write_hex_u64(gcap as u64, 4);
        serial::write_str(" in=");
        serial::write_u64(input_streams as u64);
        serial::write_str(" out=");
        serial::write_u64(output_streams as u64);
        serial::write_str("\n");
        if output_streams == 0 {
            return Err("HDA has no output streams");
        }
        hda.sd = 0x80 + input_streams * 0x20;

        serial::write_str("[hda] dma=");
        serial::write_hex_u64(dma, 8);
        serial::write_str(" mmio=");
        serial::write_hex_u64(mmio, 8);
        serial::write_str("\n");
        hda.setup_corb_rirb()?;
        serial::write_str("[hda] corbctl=");
        serial::write_hex_u64(hda.read8(0x4c) as u64, 2);
        serial::write_str(" rirbctl=");
        serial::write_hex_u64(hda.read8(0x5c) as u64, 2);
        serial::write_str(" corbsize=");
        serial::write_hex_u64(hda.read8(0x4e) as u64, 2);
        serial::write_str(" rirbsize=");
        serial::write_hex_u64(hda.read8(0x5e) as u64, 2);
        serial::write_str("\n");
        hda.setup_codec()?;
        hda.setup_stream();
        Ok(hda)
    }

    fn setup_corb_rirb(&mut self) -> Result<(), &'static str> {
        // CORB size: prefer 256 entries (size code 2), else 16 (code 1).
        let corbsize = self.read8(0x4e);
        let (corb_entries, corb_code) = if corbsize & 0x40 != 0 {
            (256, 2)
        } else if corbsize & 0x20 != 0 {
            (16, 1)
        } else {
            (2, 0)
        };
        self.corb_entries = corb_entries;
        self.write8(0x4c, 0); // CORBCTL: stop DMA
        spin(10_000);
        self.write32(0x40, (self.dma + OFF_CORB as u64) as u32);
        self.write32(0x44, ((self.dma + OFF_CORB as u64) >> 32) as u32);
        self.write8(0x4e, corb_code);
        // Reset CORB read pointer.
        self.write16(0x4a, 0x8000);
        spin(10_000);
        self.write16(0x4a, 0);
        self.write16(0x48, 0); // CORBWP
        self.corb_wp = 0;
        self.write8(0x4c, 0x02); // CORBCTL: run DMA

        let rirbsize = self.read8(0x5e);
        let (rirb_entries, rirb_code) = if rirbsize & 0x40 != 0 {
            (256, 2)
        } else if rirbsize & 0x20 != 0 {
            (16, 1)
        } else {
            (2, 0)
        };
        self.rirb_entries = rirb_entries;
        self.write8(0x5c, 0); // RIRBCTL: stop
        spin(10_000);
        self.write32(0x50, (self.dma + OFF_RIRB as u64) as u32);
        self.write32(0x54, ((self.dma + OFF_RIRB as u64) >> 32) as u32);
        self.write8(0x5e, rirb_code);
        self.write16(0x58, 0x8000); // RIRBWP reset
        spin(10_000);
        self.rirb_rp = 0;
        self.write16(0x5a, 255); // RINTCNT: effectively never interrupt (polled)
        self.write8(0x5d, 0x05); // clear RIRBSTS
        self.write8(0x5c, 0x02); // RIRBCTL: DMA enable (polled, no IRQ)
        spin(10_000);
        Ok(())
    }

    fn setup_codec(&mut self) -> Result<(), &'static str> {
        // Root -> audio function group.
        let root_resp = self.verb(0, 0xf00, 0x04);
        serial::write_str("[hda] root subordinate resp=");
        match root_resp {
            Some(v) => serial::write_hex_u64(v as u64, 8),
            None => serial::write_str("TIMEOUT"),
        }
        serial::write_str(" corbwp=");
        serial::write_u64(self.read16(0x48) as u64);
        serial::write_str(" corbrp=");
        serial::write_u64(self.read16(0x4a) as u64);
        serial::write_str(" rirbwp=");
        serial::write_u64(self.read16(0x58) as u64);
        serial::write_str("\n");
        let root_sub = root_resp.unwrap_or(0);
        let fg_start = ((root_sub >> 16) & 0xff) as u8;
        let fg_count = (root_sub & 0xff) as u8;
        let mut afg = 0u8;
        for i in 0..fg_count {
            let nid = fg_start + i;
            let fg_type = self.param(nid, 0x05);
            serial::write_str("[hda] fg nid=");
            serial::write_u64(nid as u64);
            serial::write_str(" type=");
            serial::write_hex_u64(fg_type as u64, 8);
            serial::write_str("\n");
            // QEMU's codec reports 0 here; accept anything that is not a
            // modem function group (type 2) and verify via its widgets.
            if fg_type & 0x7f != 0x02 {
                afg = nid;
                break;
            }
        }
        if afg == 0 {
            return Err("no audio function group");
        }
        let _ = self.verb(afg, 0x705, 0x00); // AFG power D0
        spin(50_000);

        let sub = self.param(afg, 0x04);
        let (start, count) = if sub == 0 {
            // Some codecs (QEMU's) do not report the AFG subordinate
            // count; scan the usual widget range directly instead.
            (2u8, 30u8)
        } else {
            (((sub >> 16) & 0xff) as u8, (sub & 0xff) as u8)
        };
        serial::write_str("[hda] AFG nid=");
        serial::write_u64(afg as u64);
        serial::write_str(" widgets ");
        serial::write_u64(start as u64);
        serial::write_str("..");
        serial::write_u64((start + count) as u64);
        serial::write_str("\n");

        // Pick the best output pin.
        let mut best_pin = 0u8;
        let mut best_score = -1i32;
        for i in 0..count {
            let nid = start + i;
            let caps = self.param(nid, 0x09);
            let widget_type = (caps >> 20) & 0xf;
            if widget_type != 4 {
                continue; // not a pin complex (type 4)
            }
            let pin_caps = self.param(nid, 0x0c);
            if pin_caps & 0x10 == 0 {
                continue; // no output capability
            }
            let config = self.verb(nid, 0xf1c, 0).unwrap_or(0);
            let connectivity = (config >> 30) & 0x3;
            let device_type = (config >> 20) & 0xf;
            if connectivity == 1 {
                continue; // no physical connection
            }
            let mut score = 0i32;
            match device_type {
                0 => score += 30, // line out
                2 => score += 25, // headphone out
                1 => score += 20, // speaker
                _ => score += 5,
            }
            if connectivity == 0 {
                score += 10; // jack
            }
            if pin_caps & 0x40 != 0 {
                score += 3; // headphone capable
            }
            serial::write_str("[hda] pin nid=");
            serial::write_u64(nid as u64);
            serial::write_str(" caps=");
            serial::write_hex_u64(pin_caps as u64, 8);
            serial::write_str(" config=");
            serial::write_hex_u64(config as u64, 8);
            serial::write_str("\n");
            if score > best_score {
                best_score = score;
                best_pin = nid;
            }
        }
        if best_pin == 0 {
            return Err("no output pin found");
        }
        self.pin_nid = best_pin;

        // Find an output converter feeding the pin (one mixer/selector
        // hop allowed).
        let converter = self.find_converter(best_pin, start, count)
            .ok_or("no output converter feeds the pin")?;
        self.converter_nid = converter;
        serial::write_str("[hda] using pin=");
        serial::write_u64(best_pin as u64);
        serial::write_str(" converter=");
        serial::write_u64(converter as u64);
        serial::write_str("\n");

        // Converter: 48 kHz / 16-bit / stereo, stream 1 channel 0.
        let _ = self.verb(converter, 0x705, 0x00);
        let _ = self.verb16(converter, 0x2, 0x0011);
        let _ = self.verb(converter, 0x706, 0x10);
        self.unmute_output_amp(converter);
        serial::write_str("[hda] converter configured\n");

        // Pin: select connection if needed, enable output + headphone,
        // EAPD on, unmute.
        let _ = self.verb(best_pin, 0x705, 0x00);
        let _ = self.verb(best_pin, 0x707, 0xc0);
        let pin_caps = self.param(best_pin, 0x0c);
        if pin_caps & 0x1_0000 != 0 {
            let _ = self.verb(best_pin, 0x70c, 0x02); // EAPD enable
        }
        self.unmute_output_amp(best_pin);
        serial::write_str("[hda] pin configured\n");
        Ok(())
    }

    fn connections(&mut self, nid: u8) -> ([u8; 16], usize) {
        let mut out = [0u8; 16];
        let len_param = self.param(nid, 0x0e);
        let total = (len_param & 0x7f) as usize;
        let long_form = len_param & 0x80 != 0;
        let mut found = 0usize;
        let mut index = 0usize;
        while index < total && found < 16 {
            let response = self.verb(nid, 0xf02, index as u32).unwrap_or(0);
            if long_form {
                for shift in [0, 16] {
                    if index < total && found < 16 {
                        out[found] = ((response >> shift) & 0x7fff) as u8;
                        found += 1;
                        index += 1;
                    }
                }
            } else {
                for shift in [0, 8, 16, 24] {
                    if index < total && found < 16 {
                        out[found] = ((response >> shift) & 0x7f) as u8;
                        found += 1;
                        index += 1;
                    }
                }
            }
        }
        (out, found)
    }

    fn widget_type(&mut self, nid: u8) -> u32 {
        (self.param(nid, 0x09) >> 20) & 0xf
    }

    fn find_converter(&mut self, pin: u8, _start: u8, _count: u8) -> Option<u8> {
        let (conns, n) = self.connections(pin);
        for i in 0..n {
            if self.widget_type(conns[i]) == 0 {
                if n > 1 {
                    let _ = self.verb(pin, 0x701, i as u32);
                }
                return Some(conns[i]);
            }
        }
        // One hop through a mixer (2) or selector (3).
        for i in 0..n {
            let mid = conns[i];
            let t = self.widget_type(mid);
            if t == 2 || t == 3 {
                let (sub_conns, m) = self.connections(mid);
                for j in 0..m {
                    if self.widget_type(sub_conns[j]) == 0 {
                        if n > 1 {
                            let _ = self.verb(pin, 0x701, i as u32);
                        }
                        if t == 3 && m > 1 {
                            let _ = self.verb(mid, 0x701, j as u32);
                        }
                        self.unmute_output_amp(mid);
                        return Some(sub_conns[j]);
                    }
                }
            }
        }
        None
    }

    fn unmute_output_amp(&mut self, nid: u8) {
        let caps = self.param(nid, 0x12); // output amp capabilities
        if caps == 0 {
            return;
        }
        let steps = ((caps >> 8) & 0x7f) as u32;
        let gain = if steps == 0 { 0x40 } else { (steps - 1).min(0x7f) };
        // Output amp, left+right, unmuted, gain.
        let _ = self.verb16(nid, 0x3, 0xb000 | gain);
    }

    fn setup_stream(&mut self) {
        // BDL entries point at the PCM ring buffers.
        let bdl = (self.dma + OFF_BDL as u64) as *mut u32;
        for i in 0..BUFFER_COUNT {
            let addr = self.dma + OFF_PCM as u64 + (i * BUFFER_BYTES) as u64;
            unsafe {
                core::ptr::write_volatile(bdl.add(i * 4), addr as u32);
                core::ptr::write_volatile(bdl.add(i * 4 + 1), (addr >> 32) as u32);
                core::ptr::write_volatile(bdl.add(i * 4 + 2), BUFFER_BYTES as u32);
                core::ptr::write_volatile(bdl.add(i * 4 + 3), 0); // no IOC; polled
            }
        }
        let sd = self.sd;
        // Reset the stream descriptor.
        self.write32(sd, 0x1 << 20 | 0x01); // stream 1, SRST
        spin(50_000);
        self.write32(sd, 0x1 << 20);
        spin(50_000);
        self.write32(sd + 0x08, (BUFFER_BYTES * BUFFER_COUNT) as u32); // CBL
        self.write16(sd + 0x0c, (BUFFER_COUNT - 1) as u16); // LVI
        self.write16(sd + 0x12, 0x0011); // FMT 48k/16bit/stereo
        let bdl_addr = self.dma + OFF_BDL as u64;
        self.write32(sd + 0x18, bdl_addr as u32); // BDPL
        self.write32(sd + 0x1c, (bdl_addr >> 32) as u32); // BDPU
    }

    fn fill_buffer(&mut self, index: usize, synth: &mut Synth) {
        static mut TEMP: [i16; BUFFER_FRAMES * 2] = [0; BUFFER_FRAMES * 2];
        let temp = unsafe { &mut *core::ptr::addr_of_mut!(TEMP) };
        synth.render(temp);
        let dst = (self.dma + OFF_PCM as u64 + (index * BUFFER_BYTES) as u64) as *mut i16;
        for (i, &sample) in temp.iter().enumerate() {
            unsafe { core::ptr::write_volatile(dst.add(i), sample) };
        }
        unsafe { asm!("mfence", options(nostack)) };
    }

    /// Fill the whole ring, then start DMA. Audio begins immediately.
    pub fn start(&mut self, synth: &mut Synth) {
        for i in 0..BUFFER_COUNT {
            self.fill_buffer(i, synth);
        }
        self.filled_frames = (BUFFER_FRAMES * BUFFER_COUNT) as u64;
        self.last_lpib_frames = 0;
        self.wraps = 0;
        self.write8(self.sd + 0x03, 0x1c); // clear stream status bits
        self.write32(self.sd, 0x1 << 20 | 0x02); // stream 1, RUN
        self.started = true;
        serial::write_str("[hda] stream running, ring=");
        serial::write_u64((BUFFER_FRAMES * BUFFER_COUNT) as u64);
        serial::write_str(" frames\n");
    }

    fn hardware_frames(&mut self) -> u64 {
        let lpib = self.read32(self.sd + 0x04) as u64 / 4;
        let total = (BUFFER_FRAMES * BUFFER_COUNT) as u64;
        if lpib + total / 2 < self.last_lpib_frames {
            self.wraps += 1;
        }
        self.last_lpib_frames = lpib;
        self.wraps * total + lpib
    }

    /// Refill buffers the hardware has finished. Call every frame (and
    /// during pacing waits); cheap when nothing needs filling.
    pub fn service(&mut self, synth: &mut Synth) {
        if !self.started {
            return;
        }
        let hw = self.hardware_frames();
        let total = (BUFFER_FRAMES * BUFFER_COUNT) as u64;
        if self.filled_frames <= hw {
            self.underruns += 1;
            // Resync: refill everything ahead of the hardware.
            let next = hw / BUFFER_FRAMES as u64 + 1;
            self.filled_frames = next * BUFFER_FRAMES as u64;
        }
        while self.filled_frames - hw < total - BUFFER_FRAMES as u64 {
            let index = (self.filled_frames / BUFFER_FRAMES as u64) as usize % BUFFER_COUNT;
            self.fill_buffer(index, synth);
            self.filled_frames += BUFFER_FRAMES as u64;
        }
    }

    pub fn position_frames(&mut self) -> u64 {
        self.hardware_frames()
    }
}
