//! xHCI USB host controller driver with HID boot-protocol and USB
//! Mass Storage (Bulk-Only Transport) support.
//!
//! This is the controller in essentially every modern x86_64 laptop and in
//! QEMU (`qemu-xhci`). The driver polls the event ring instead of using
//! interrupts, matching the rest of the kernel. It enumerates devices
//! on root-hub ports, configures HID keyboard/mouse/tablet interrupt
//! endpoints (turning reports into [`InputEvent`]s) and MSC bulk
//! endpoints (so a USB memory stick can be read directly, alongside
//! the mouse/keyboard on the same controller).
//!
//! DMA structures live in static, aligned buffers. UEFI leaves us with an
//! identity page map, so virtual addresses are physical addresses here.

use crate::pci;
use crate::serial;
use core::arch::asm;
use core::sync::atomic::{fence, Ordering};
use oto_os::hid::{parse_boot_mouse, parse_tablet, BootKeyboard};
use oto_os::input::InputEvent;
use oto_os::msc;

const MAX_DEVICES: usize = 4;
const MAX_ENDPOINTS: usize = 4;
const RING_TRBS: usize = 64;
const EVENT_TRBS: usize = 256;
const REPORT_SIZE: usize = 64;
const OUTSTANDING_REPORTS: usize = 4;

// TRB types.
const TRB_NORMAL: u32 = 1;
const TRB_SETUP: u32 = 2;
const TRB_DATA: u32 = 3;
const TRB_STATUS: u32 = 4;
const TRB_LINK: u32 = 6;
const TRB_ENABLE_SLOT: u32 = 9;
const TRB_DISABLE_SLOT: u32 = 10;
const TRB_ADDRESS_DEVICE: u32 = 11;
const TRB_CONFIGURE_ENDPOINT: u32 = 12;
const TRB_EVALUATE_CONTEXT: u32 = 13;
const TRB_RESET_ENDPOINT: u32 = 14;
const TRB_SET_TR_DEQUEUE: u32 = 16;
const TRB_TRANSFER_EVENT: u32 = 32;
const TRB_COMMAND_COMPLETION: u32 = 33;
const TRB_PORT_STATUS_CHANGE: u32 = 34;

const COMPLETION_SUCCESS: u32 = 1;
const COMPLETION_SHORT_PACKET: u32 = 13;
const COMPLETION_STALL: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct Trb {
    param: u64,
    status: u32,
    control: u32,
}

impl Trb {
    const ZERO: Self = Self {
        param: 0,
        status: 0,
        control: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ErstEntry {
    base: u64,
    size: u32,
    _reserved: u32,
}

#[repr(C, align(64))]
struct Aligned64<T>(T);

#[repr(C, align(4096))]
struct AlignedPage<T>(T);

// DMA-visible static storage. Single-threaded kernel, identity-mapped.
static mut DCBAA: Aligned64<[u64; 256]> = Aligned64([0; 256]);
static mut SCRATCHPAD_PTRS: Aligned64<[u64; 64]> = Aligned64([0; 64]);
static mut SCRATCHPAD_PAGES: AlignedPage<[[u8; 4096]; 64]> = AlignedPage([[0; 4096]; 64]);
static mut COMMAND_RING: Aligned64<[Trb; RING_TRBS]> = Aligned64([Trb::ZERO; RING_TRBS]);
static mut EVENT_RING: Aligned64<[Trb; EVENT_TRBS]> = Aligned64([Trb::ZERO; EVENT_TRBS]);
static mut ERST: Aligned64<[ErstEntry; 1]> = Aligned64([ErstEntry {
    base: 0,
    size: 0,
    _reserved: 0,
}]);
static mut DEVICE_CONTEXTS: Aligned64<[[u8; 4096]; MAX_DEVICES]> =
    Aligned64([[0; 4096]; MAX_DEVICES]);
static mut INPUT_CONTEXTS: Aligned64<[[u8; 4096]; MAX_DEVICES]> =
    Aligned64([[0; 4096]; MAX_DEVICES]);
static mut EP0_RINGS: Aligned64<[[Trb; RING_TRBS]; MAX_DEVICES]> =
    Aligned64([[Trb::ZERO; RING_TRBS]; MAX_DEVICES]);
static mut EP_RINGS: Aligned64<[[[Trb; RING_TRBS]; MAX_ENDPOINTS]; MAX_DEVICES]> =
    Aligned64([[[Trb::ZERO; RING_TRBS]; MAX_ENDPOINTS]; MAX_DEVICES]);
static mut REPORT_BUFFERS: Aligned64<
    [[[[u8; REPORT_SIZE]; RING_TRBS]; MAX_ENDPOINTS]; MAX_DEVICES],
> = Aligned64([[[[0; REPORT_SIZE]; RING_TRBS]; MAX_ENDPOINTS]; MAX_DEVICES]);
static mut CONTROL_BUFFERS: Aligned64<[[u8; 512]; MAX_DEVICES]> =
    Aligned64([[0; 512]; MAX_DEVICES]);
/// Bulk data-stage buffer for mass storage (one 64 KiB chunk max,
/// matching the player's read-ahead cache refill size).
static mut MSC_BUFFER: Aligned64<[u8; 65536]> = Aligned64([0; 65536]);
static mut MSC_CBW: Aligned64<[u8; 64]> = Aligned64([0; 64]);
static mut MSC_CSW: Aligned64<[u8; 64]> = Aligned64([0; 64]);

fn phys<T>(ptr: *const T) -> u64 {
    ptr as u64
}

fn read_tsc() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        asm!("rdtsc", out("eax") low, out("edx") high, options(nomem, nostack));
    }
    ((high as u64) << 32) | low as u64
}

/// Busy-wait deadline. TSC frequency is unknown; assuming at least 1 GHz
/// keeps these timeouts in a sane range on real hardware and QEMU.
fn deadline(milliseconds: u64) -> u64 {
    read_tsc() + milliseconds * 1_000_000
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HidKind {
    Keyboard,
    Mouse,
    Tablet,
}

impl HidKind {
    pub fn name(&self) -> &'static str {
        match self {
            HidKind::Keyboard => "keyboard",
            HidKind::Mouse => "mouse",
            HidKind::Tablet => "tablet",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EpKind {
    Hid(HidKind),
    BulkIn,
    BulkOut,
}

impl EpKind {
    fn name(&self) -> &'static str {
        match self {
            EpKind::Hid(kind) => kind.name(),
            EpKind::BulkIn => "msc-in",
            EpKind::BulkOut => "msc-out",
        }
    }
}

struct Endpoint {
    dci: u8,
    kind: EpKind,
    /// USB endpoint address (number | 0x80 for IN).
    address: u8,
    max_packet: u16,
    enqueue: usize,
    cycle: bool,
    report_len: usize,
}

/// One logical unit of a mass-storage device.
#[derive(Clone, Copy)]
pub struct LunInfo {
    pub sector_size: u32,
    pub sector_count: u64,
}

/// Mass-storage state for one enumerated device.
struct MscDevice {
    interface: u8,
    bulk_in_slot: usize,
    bulk_out_slot: usize,
    max_lun: u8,
    luns: [Option<LunInfo>; 4],
    vendor: [u8; 8],
    product: [u8; 16],
    tag: u32,
}

/// Public description of one readable USB storage volume, handed to
/// the player so it can mount FAT/exFAT on it.
#[derive(Clone, Copy)]
pub struct StorageInfo {
    /// Index into the controller's device table (stable while plugged).
    pub device_index: usize,
    pub port: u8,
    pub lun: u8,
    pub sector_size: u32,
    pub sector_count: u64,
    pub vendor: [u8; 8],
    pub product: [u8; 16],
}

impl StorageInfo {
    pub fn label(&self, out: &mut [u8; 41]) -> usize {
        let mut n = 0usize;
        for part in [&self.vendor[..], &self.product[..]] {
            let mut end = part.len();
            while end > 0 && (part[end - 1] == b' ' || part[end - 1] == 0) {
                end -= 1;
            }
            let mut start = 0;
            while start < end && part[start] == b' ' {
                start += 1;
            }
            if n > 0 && end > start && n < 40 {
                out[n] = b' ';
                n += 1;
            }
            for &b in &part[start..end] {
                if n < 40 {
                    out[n] = b;
                    n += 1;
                }
            }
        }
        n
    }
    /// Identity used to tell "same stick still plugged" from a swap.
    pub fn key(&self) -> (u8, u8, u64, u32) {
        (self.port, self.lun, self.sector_count, self.sector_size)
    }
}

struct Device {
    slot: u8,
    port: u8,
    speed: u8,
    vendor_id: u16,
    product_id: u16,
    ep0_enqueue: usize,
    ep0_cycle: bool,
    endpoints: [Option<Endpoint>; MAX_ENDPOINTS],
    keyboard: BootKeyboard,
    reports: u64,
    msc: Option<MscDevice>,
}

#[derive(Clone, Copy)]
struct RawEvent {
    trb_type: u32,
    param: u64,
    completion_code: u32,
    residual: u32,
    slot: u8,
    endpoint_id: u8,
}

pub struct UsbStatus {
    pub max_ports: u8,
    pub devices: usize,
    pub keyboards: usize,
    pub mice: usize,
    pub storage: usize,
    pub reports: u64,
}

pub struct Xhci {
    mmio: usize,
    op: usize,
    runtime: usize,
    doorbell: usize,
    context_size: usize,
    max_ports: u8,
    cmd_enqueue: usize,
    cmd_cycle: bool,
    event_dequeue: usize,
    event_cycle: bool,
    devices: [Option<Device>; MAX_DEVICES],
    pending: [Option<RawEvent>; 64],
    pending_head: usize,
    pending_tail: usize,
    port_change_pending: bool,
    /// Set when a mass-storage device appears or disappears; the
    /// player rescans the USB library when this is taken.
    storage_event: bool,
    total_reports: u64,
}

impl Xhci {
    // ---- MMIO helpers -------------------------------------------------

    fn read32(&self, address: usize) -> u32 {
        unsafe { core::ptr::read_volatile(address as *const u32) }
    }

    fn write32(&self, address: usize, value: u32) {
        unsafe { core::ptr::write_volatile(address as *mut u32, value) }
    }

    fn write64(&self, address: usize, value: u64) {
        self.write32(address, value as u32);
        self.write32(address + 4, (value >> 32) as u32);
    }

    fn op_read(&self, offset: usize) -> u32 {
        self.read32(self.op + offset)
    }

    fn op_write(&self, offset: usize, value: u32) {
        self.write32(self.op + offset, value)
    }

    fn portsc(&self, port: u8) -> u32 {
        self.op_read(0x400 + (port as usize - 1) * 0x10)
    }

    /// Write PORTSC without accidentally disabling the port: the PED bit
    /// is write-1-to-disable, so it is always written as 0 here.
    fn portsc_write(&self, port: u8, value: u32) {
        self.op_write(0x400 + (port as usize - 1) * 0x10, value & !(1 << 1));
    }

    fn clear_port_changes(&self, port: u8) {
        let value = self.portsc(port);
        // Change bits 17..=23 are write-1-to-clear; keep power (bit 9).
        let keep = value & (1 << 9);
        self.portsc_write(port, keep | (value & 0x00fe_0000));
    }

    fn ring_doorbell(&self, slot: u8, target: u8) {
        fence(Ordering::SeqCst);
        self.write32(self.doorbell + slot as usize * 4, target as u32);
    }

    // ---- Initialisation ----------------------------------------------

    pub fn init() -> Result<Self, &'static str> {
        let device = pci::find_by_class(0x0c, 0x03, 0x30).ok_or("no xHCI controller")?;
        let bar = device.bar(0);
        if bar == 0 {
            return Err("xHCI BAR0 is empty");
        }
        device.enable_mmio_and_dma();
        serial::write_str("[usb] xHCI at PCI ");
        serial::write_u64(device.bus as u64);
        serial::write_str(":");
        serial::write_u64(device.device as u64);
        serial::write_str(".");
        serial::write_u64(device.function as u64);
        serial::write_str(", BAR ");
        serial::write_u64(bar);
        serial::write_str("\n");

        let mmio = bar as usize;
        let read =
            |offset: usize| unsafe { core::ptr::read_volatile((mmio + offset) as *const u32) };
        let cap_length = (read(0x00) & 0xff) as usize;
        let hcsparams1 = read(0x04);
        let hcsparams2 = read(0x08);
        let hccparams1 = read(0x10);
        let doorbell_offset = (read(0x14) & !0x3) as usize;
        let runtime_offset = (read(0x18) & !0x1f) as usize;
        let max_slots = (hcsparams1 & 0xff) as u8;
        let max_ports = (hcsparams1 >> 24) as u8;
        let context_size = if hccparams1 & (1 << 2) != 0 { 64 } else { 32 };
        let scratchpad_count =
            (((hcsparams2 >> 27) & 0x1f) << 5 | ((hcsparams2 >> 21) & 0x1f)) as usize;

        let mut xhci = Self {
            mmio,
            op: mmio + cap_length,
            runtime: mmio + runtime_offset,
            doorbell: mmio + doorbell_offset,
            context_size,
            max_ports,
            cmd_enqueue: 0,
            cmd_cycle: true,
            event_dequeue: 0,
            event_cycle: true,
            devices: [None, None, None, None],
            pending: [None; 64],
            pending_head: 0,
            pending_tail: 0,
            port_change_pending: false,
            storage_event: false,
            total_reports: 0,
        };

        xhci.take_ownership(hccparams1);

        // Wait until the controller is ready, stop it, and reset it.
        xhci.wait_until(|x| x.op_read(0x04) & (1 << 11) == 0, 1000)
            .ok_or("xHCI stuck not-ready")?;
        xhci.op_write(0x00, xhci.op_read(0x00) & !1);
        xhci.wait_until(|x| x.op_read(0x04) & 1 != 0, 1000)
            .ok_or("xHCI did not halt")?;
        xhci.op_write(0x00, 1 << 1); // HCRST
        xhci.wait_until(
            |x| x.op_read(0x00) & (1 << 1) == 0 && x.op_read(0x04) & (1 << 11) == 0,
            1000,
        )
        .ok_or("xHCI reset timed out")?;

        // Device context base address array + scratchpad buffers.
        unsafe {
            let dcbaa = &mut *core::ptr::addr_of_mut!(DCBAA);
            dcbaa.0 = [0; 256];
            if scratchpad_count > 0 {
                if scratchpad_count > 64 {
                    return Err("xHCI wants too many scratchpad buffers");
                }
                let ptrs = &mut *core::ptr::addr_of_mut!(SCRATCHPAD_PTRS);
                let pages = &*core::ptr::addr_of!(SCRATCHPAD_PAGES);
                for i in 0..scratchpad_count {
                    ptrs.0[i] = phys(&pages.0[i]);
                }
                dcbaa.0[0] = phys(&ptrs.0);
            }
        }
        xhci.op_write(0x38, max_slots.min(64) as u32); // CONFIG: MaxSlotsEn
        xhci.write64(
            xhci.op + 0x30,
            phys(unsafe { &*core::ptr::addr_of!(DCBAA) }.0.as_ptr()),
        ); // DCBAAP

        // Command ring.
        unsafe {
            let ring = &mut *core::ptr::addr_of_mut!(COMMAND_RING);
            ring.0 = [Trb::ZERO; RING_TRBS];
            ring.0[RING_TRBS - 1] = Trb {
                param: phys(ring.0.as_ptr()),
                status: 0,
                control: (TRB_LINK << 10) | (1 << 1) | 1, // toggle cycle, cycle=1
            };
        }
        xhci.write64(
            xhci.op + 0x18, // CRCR
            phys(unsafe { &*core::ptr::addr_of!(COMMAND_RING) }.0.as_ptr()) | 1,
        );

        // Event ring + interrupter 0 (polled, but the ring must be set up).
        unsafe {
            let ring = &mut *core::ptr::addr_of_mut!(EVENT_RING);
            ring.0 = [Trb::ZERO; EVENT_TRBS];
            let erst = &mut *core::ptr::addr_of_mut!(ERST);
            erst.0[0] = ErstEntry {
                base: phys(ring.0.as_ptr()),
                size: EVENT_TRBS as u32,
                _reserved: 0,
            };
        }
        let interrupter = xhci.runtime + 0x20;
        xhci.write32(interrupter + 0x08, 1); // ERSTSZ
        xhci.write64(
            interrupter + 0x18, // ERDP
            phys(unsafe { &*core::ptr::addr_of!(EVENT_RING) }.0.as_ptr()),
        );
        xhci.write64(
            interrupter + 0x10, // ERSTBA
            phys(unsafe { &*core::ptr::addr_of!(ERST) }.0.as_ptr()),
        );
        xhci.write32(interrupter + 0x04, 0); // IMOD: no moderation
        xhci.write32(interrupter, 0x3); // IMAN: clear pending, enable

        xhci.op_write(0x14, 0xffff); // DNCTRL: all notifications
        xhci.op_write(0x00, 1); // USBCMD: Run
        xhci.wait_until(|x| x.op_read(0x04) & 1 == 0, 1000)
            .ok_or("xHCI did not start")?;

        serial::write_str("[usb] controller running, ports=");
        serial::write_u64(max_ports as u64);
        serial::write_str(" slots=");
        serial::write_u64(max_slots as u64);
        serial::write_str("\n");

        xhci.scan_ports();
        Ok(xhci)
    }

    fn wait_until(&self, condition: impl Fn(&Self) -> bool, timeout_ms: u64) -> Option<()> {
        let limit = deadline(timeout_ms);
        while !condition(self) {
            if read_tsc() > limit {
                return None;
            }
            core::hint::spin_loop();
        }
        Some(())
    }

    /// Claim the controller from firmware via the USB legacy-support
    /// extended capability, when present.
    fn take_ownership(&self, hccparams1: u32) {
        let mut offset = ((hccparams1 >> 16) & 0xffff) as usize * 4;
        for _ in 0..32 {
            if offset == 0 {
                return;
            }
            let value = self.read32(self.mmio + offset);
            let cap_id = value & 0xff;
            let next = ((value >> 8) & 0xff) as usize * 4;
            if cap_id == 1 {
                // USBLEGSUP: bit 16 BIOS-owned, bit 24 OS-owned.
                if value & (1 << 16) != 0 {
                    self.write32(self.mmio + offset, value | (1 << 24));
                    let limit = deadline(1000);
                    while self.read32(self.mmio + offset) & (1 << 16) != 0 && read_tsc() < limit {
                        core::hint::spin_loop();
                    }
                }
                // USBLEGCTLSTS: disable firmware SMIs.
                let control = self.read32(self.mmio + offset + 4);
                self.write32(self.mmio + offset + 4, control & !0xe011);
                return;
            }
            if next == 0 {
                return;
            }
            offset += next;
        }
    }

    pub fn status(&self) -> UsbStatus {
        let mut devices = 0;
        let mut keyboards = 0;
        let mut mice = 0;
        let mut storage = 0;
        for device in self.devices.iter().flatten() {
            devices += 1;
            if device.msc.is_some() {
                storage += 1;
            }
            for endpoint in device.endpoints.iter().flatten() {
                match endpoint.kind {
                    EpKind::Hid(HidKind::Keyboard) => keyboards += 1,
                    EpKind::Hid(HidKind::Mouse) | EpKind::Hid(HidKind::Tablet) => mice += 1,
                    _ => {}
                }
            }
        }
        UsbStatus {
            max_ports: self.max_ports,
            devices,
            keyboards,
            mice,
            storage,
            reports: self.total_reports,
        }
    }

    /// One line per enumerated device, for the shell `usb` command.
    pub fn describe_devices(&self, mut write: impl FnMut(&str)) {
        for device in self.devices.iter().flatten() {
            write("  slot ");
            write_u64_str(device.slot as u64, &mut write);
            write(" port ");
            write_u64_str(device.port as u64, &mut write);
            write(" ");
            write_hex16(device.vendor_id, &mut write);
            write(":");
            write_hex16(device.product_id, &mut write);
            for endpoint in device.endpoints.iter().flatten() {
                write(" ");
                write(endpoint.kind.name());
            }
            write("\n");
        }
    }

    // ---- Rings and events --------------------------------------------

    fn push_trb(
        ring: &mut [Trb; RING_TRBS],
        enqueue: &mut usize,
        cycle: &mut bool,
        mut trb: Trb,
    ) -> u64 {
        let index = *enqueue;
        trb.control = (trb.control & !1) | (*cycle as u32);
        let address = phys(&ring[index]);
        unsafe {
            core::ptr::write_volatile(&mut ring[index].param, trb.param);
            core::ptr::write_volatile(&mut ring[index].status, trb.status);
            fence(Ordering::SeqCst);
            core::ptr::write_volatile(&mut ring[index].control, trb.control);
        }
        *enqueue += 1;
        if *enqueue == RING_TRBS - 1 {
            // Update the link TRB's cycle for this lap, then wrap.
            let link_control = (TRB_LINK << 10) | (1 << 1) | (*cycle as u32);
            unsafe {
                core::ptr::write_volatile(&mut ring[RING_TRBS - 1].control, link_control);
            }
            *enqueue = 0;
            *cycle = !*cycle;
        }
        address
    }

    fn next_event(&mut self) -> Option<RawEvent> {
        let ring = unsafe { &*core::ptr::addr_of!(EVENT_RING) };
        let trb = unsafe { core::ptr::read_volatile(&ring.0[self.event_dequeue]) };
        if (trb.control & 1) != (self.event_cycle as u32) {
            return None;
        }
        self.event_dequeue += 1;
        if self.event_dequeue == EVENT_TRBS {
            self.event_dequeue = 0;
            self.event_cycle = !self.event_cycle;
        }
        // Tell the controller where we have consumed up to.
        let erdp = phys(&ring.0[self.event_dequeue]) | (1 << 3);
        self.write64(self.runtime + 0x20 + 0x18, erdp);
        Some(RawEvent {
            trb_type: (trb.control >> 10) & 0x3f,
            param: trb.param,
            completion_code: trb.status >> 24,
            residual: trb.status & 0x00ff_ffff,
            slot: (trb.control >> 24) as u8,
            endpoint_id: ((trb.control >> 16) & 0x1f) as u8,
        })
    }

    fn stash(&mut self, event: RawEvent) {
        let next = (self.pending_tail + 1) % self.pending.len();
        if next != self.pending_head {
            self.pending[self.pending_tail] = Some(event);
            self.pending_tail = next;
        }
    }

    fn unstash(&mut self) -> Option<RawEvent> {
        let event = self.pending[self.pending_head].take()?;
        self.pending_head = (self.pending_head + 1) % self.pending.len();
        Some(event)
    }

    /// Run a command TRB and wait for its completion.
    /// Returns (completion code, slot id).
    fn command(&mut self, param: u64, control: u32) -> Result<(u32, u8), &'static str> {
        let address = {
            let ring = unsafe { &mut *core::ptr::addr_of_mut!(COMMAND_RING) };
            Self::push_trb(
                &mut ring.0,
                &mut self.cmd_enqueue,
                &mut self.cmd_cycle,
                Trb {
                    param,
                    status: 0,
                    control,
                },
            )
        };
        self.ring_doorbell(0, 0);
        let limit = deadline(1000);
        loop {
            if let Some(event) = self.next_event() {
                match event.trb_type {
                    TRB_COMMAND_COMPLETION if event.param == address => {
                        return Ok((event.completion_code, event.slot));
                    }
                    TRB_PORT_STATUS_CHANGE => self.port_change_pending = true,
                    TRB_TRANSFER_EVENT => self.stash(event),
                    _ => {}
                }
            } else if read_tsc() > limit {
                return Err("xHCI command timed out");
            } else {
                core::hint::spin_loop();
            }
        }
    }

    /// Wait for a transfer event on one endpoint.
    fn wait_transfer(&mut self, slot: u8, dci: u8) -> Result<RawEvent, &'static str> {
        self.wait_transfer_timeout(slot, dci, 1000, None)
    }

    fn wait_transfer_timeout(
        &mut self,
        slot: u8,
        dci: u8,
        timeout_ms: u64,
        watch_port: Option<u8>,
    ) -> Result<RawEvent, &'static str> {
        // A matching event may already be stashed.
        let mut checked = 0;
        while checked < 64 {
            match self.unstash() {
                Some(event) if event.slot == slot && event.endpoint_id == dci => {
                    return Ok(event);
                }
                Some(event) => {
                    self.stash(event);
                    checked += 1;
                }
                None => break,
            }
        }
        let limit = deadline(timeout_ms);
        loop {
            if let Some(event) = self.next_event() {
                match event.trb_type {
                    TRB_TRANSFER_EVENT if event.slot == slot && event.endpoint_id == dci => {
                        return Ok(event);
                    }
                    TRB_TRANSFER_EVENT => self.stash(event),
                    TRB_PORT_STATUS_CHANGE => self.port_change_pending = true,
                    _ => {}
                }
            } else if read_tsc() > limit {
                return Err("USB transfer timed out");
            } else {
                // A stick pulled mid-transfer must fail fast, not hang
                // the player until the full timeout.
                if let Some(port) = watch_port {
                    if self.portsc(port) & 1 == 0 {
                        self.port_change_pending = true;
                        return Err("USB device removed");
                    }
                }
                core::hint::spin_loop();
            }
        }
    }

    // ---- Enumeration --------------------------------------------------

    fn scan_ports(&mut self) {
        // Remove devices whose port is now empty first, so a stick
        // swapped on the same port is re-enumerated below.
        for index in 0..MAX_DEVICES {
            let gone = match &self.devices[index] {
                Some(device) => self.portsc(device.port) & 1 == 0,
                None => false,
            };
            if gone {
                let device = self.devices[index].take().unwrap();
                serial::write_str("[usb] device removed from port ");
                serial::write_u64(device.port as u64);
                serial::write_str("\n");
                if device.msc.is_some() {
                    self.storage_event = true;
                    serial::write_str("[usb] storage removed\n");
                }
                let _ = self.command(0, (TRB_DISABLE_SLOT << 10) | ((device.slot as u32) << 24));
                unsafe {
                    let dcbaa = &mut *core::ptr::addr_of_mut!(DCBAA);
                    dcbaa.0[device.slot as usize] = 0;
                }
            }
        }
        for port in 1..=self.max_ports {
            let value = self.portsc(port);
            if value & 1 == 0 {
                continue; // Nothing connected.
            }
            if self.devices.iter().flatten().any(|d| d.port == port) {
                continue;
            }
            match self.enumerate_port(port) {
                Ok(()) => {}
                Err(message) => {
                    serial::write_str("[usb] port ");
                    serial::write_u64(port as u64);
                    serial::write_str(": ");
                    serial::write_str(message);
                    serial::write_str("\n");
                }
            }
        }
    }

    fn reset_port(&mut self, port: u8) -> Result<u8, &'static str> {
        let mut value = self.portsc(port);
        if value & (1 << 9) == 0 {
            // Port power on.
            self.portsc_write(port, value | (1 << 9));
            let limit = deadline(100);
            while read_tsc() < limit {
                core::hint::spin_loop();
            }
            value = self.portsc(port);
        }
        if value & 1 == 0 {
            return Err("device disappeared");
        }
        let speed = ((value >> 10) & 0xf) as u8;
        // USB3 ports may need a warm reset when the link is not up.
        let link_state = (value >> 5) & 0xf;
        if speed >= 4 && link_state != 0 && value & (1 << 1) == 0 {
            self.portsc_write(port, (value & (1 << 9)) | (1 << 31));
        } else {
            self.portsc_write(port, (value & (1 << 9)) | (1 << 4));
        }
        self.wait_until(
            |x| {
                let v = x.portsc(port);
                v & (1 << 21) != 0 || v & (1 << 1) != 0
            },
            500,
        )
        .ok_or("port reset timed out")?;
        self.clear_port_changes(port);
        let value = self.portsc(port);
        if value & 1 == 0 || value & (1 << 1) == 0 {
            return Err("port did not enable");
        }
        Ok(((value >> 10) & 0xf) as u8)
    }

    fn context_mut(&self, base: *mut u8, index: usize) -> *mut u32 {
        unsafe { base.add(index * self.context_size) as *mut u32 }
    }

    fn write_context_dword(&self, base: *mut u8, context: usize, dword: usize, value: u32) {
        unsafe {
            core::ptr::write_volatile(self.context_mut(base, context).add(dword), value);
        }
    }

    fn enumerate_port(&mut self, port: u8) -> Result<(), &'static str> {
        let free_index = self
            .devices
            .iter()
            .position(|d| d.is_none())
            .ok_or("too many USB devices")?;
        let speed = self.reset_port(port)?;

        let (code, slot) = self.command(0, TRB_ENABLE_SLOT << 10)?;
        if code != COMPLETION_SUCCESS || slot == 0 {
            return Err("enable slot failed");
        }
        match self.enumerate_device(free_index, port, speed, slot) {
            Ok(device) => {
                serial::write_str("[usb] slot ");
                serial::write_u64(slot as u64);
                serial::write_str(" port ");
                serial::write_u64(port as u64);
                serial::write_str(" speed ");
                serial::write_u64(speed as u64);
                serial::write_str(" device ");
                serial::write_u64(device.vendor_id as u64);
                serial::write_str(":");
                serial::write_u64(device.product_id as u64);
                for endpoint in device.endpoints.iter().flatten() {
                    serial::write_str(" ");
                    serial::write_str(endpoint.kind.name());
                }
                serial::write_str("\n");
                if device.msc.is_some() {
                    self.storage_event = true;
                }
                self.devices[free_index] = Some(device);
                Ok(())
            }
            Err(message) => {
                let _ = self.command(0, (TRB_DISABLE_SLOT << 10) | ((slot as u32) << 24));
                unsafe {
                    let dcbaa = &mut *core::ptr::addr_of_mut!(DCBAA);
                    dcbaa.0[slot as usize] = 0;
                }
                Err(message)
            }
        }
    }

    fn enumerate_device(
        &mut self,
        index: usize,
        port: u8,
        speed: u8,
        slot: u8,
    ) -> Result<Device, &'static str> {
        // Prepare device + input contexts and the EP0 ring.
        let device_context = unsafe {
            let contexts = &mut *core::ptr::addr_of_mut!(DEVICE_CONTEXTS);
            contexts.0[index] = [0; 4096];
            contexts.0[index].as_mut_ptr()
        };
        let input_context = unsafe {
            let contexts = &mut *core::ptr::addr_of_mut!(INPUT_CONTEXTS);
            contexts.0[index] = [0; 4096];
            contexts.0[index].as_mut_ptr()
        };
        unsafe {
            let rings = &mut *core::ptr::addr_of_mut!(EP0_RINGS);
            rings.0[index] = [Trb::ZERO; RING_TRBS];
            rings.0[index][RING_TRBS - 1] = Trb {
                param: phys(rings.0[index].as_ptr()),
                status: 0,
                control: (TRB_LINK << 10) | (1 << 1) | 1,
            };
            let dcbaa = &mut *core::ptr::addr_of_mut!(DCBAA);
            dcbaa.0[slot as usize] = phys(device_context);
        }

        let ep0_mps: u32 = match speed {
            1 | 2 => 8, // full / low speed: start small, refine later
            3 => 64,    // high speed
            _ => 512,   // super speed and beyond
        };
        // Input control context: add slot (A0) and EP0 (A1).
        self.write_context_dword(input_context, 0, 1, 0b11);
        // Slot context (input index 1).
        self.write_context_dword(
            input_context,
            1,
            0,
            ((speed as u32) << 20) | (1 << 27), // speed, context entries = 1
        );
        self.write_context_dword(input_context, 1, 1, (port as u32) << 16);
        // EP0 context (input index 2).
        self.write_ep_context(input_context, 2, 4, ep0_mps, 0, index, None);

        let (code, _) = self.command(
            phys(input_context),
            (TRB_ADDRESS_DEVICE << 10) | ((slot as u32) << 24),
        )?;
        if code != COMPLETION_SUCCESS {
            return Err("address device failed");
        }

        let mut device = Device {
            slot,
            port,
            speed,
            vendor_id: 0,
            product_id: 0,
            ep0_enqueue: 0,
            ep0_cycle: true,
            endpoints: core::array::from_fn(|_| None),
            keyboard: BootKeyboard::new(),
            reports: 0,
            msc: None,
        };

        // Device descriptor, first 8 bytes to learn the real EP0 size.
        let descriptor = self.control_transfer(
            index,
            &mut device,
            0x80,
            6,      // GET_DESCRIPTOR
            0x0100, // device descriptor
            0,
            18,
            true,
        )?;
        if descriptor < 18 {
            return Err("short device descriptor");
        }
        let (vendor_id, product_id, device_class, real_mps) = unsafe {
            let buffer = &*core::ptr::addr_of!(CONTROL_BUFFERS);
            let data = &buffer.0[index];
            (
                u16::from_le_bytes([data[8], data[9]]),
                u16::from_le_bytes([data[10], data[11]]),
                data[4],
                data[7] as u32,
            )
        };
        device.vendor_id = vendor_id;
        device.product_id = product_id;
        if device_class == 0x09 {
            return Err("USB hubs are not supported yet");
        }
        // For SuperSpeed bMaxPacketSize0 is an exponent.
        let real_mps = if speed >= 4 {
            1u32 << real_mps
        } else {
            real_mps
        };
        if real_mps != 0 && real_mps != ep0_mps {
            self.write_context_dword(input_context, 0, 1, 0b11);
            self.write_ep_context(input_context, 2, 4, real_mps, 0, index, None);
            let (code, _) = self.command(
                phys(input_context),
                (TRB_EVALUATE_CONTEXT << 10) | ((slot as u32) << 24),
            )?;
            if code != COMPLETION_SUCCESS {
                return Err("evaluate context failed");
            }
        }

        // Configuration descriptor: header first for the total length.
        let header = self.control_transfer(index, &mut device, 0x80, 6, 0x0200, 0, 9, true)?;
        if header < 9 {
            return Err("short configuration descriptor");
        }
        let total_length = unsafe {
            let buffer = &*core::ptr::addr_of!(CONTROL_BUFFERS);
            u16::from_le_bytes([buffer.0[index][2], buffer.0[index][3]]) as usize
        }
        .min(512);
        let received = self.control_transfer(
            index,
            &mut device,
            0x80,
            6,
            0x0200,
            0,
            total_length as u16,
            true,
        )?;
        if received < 9 {
            return Err("short configuration descriptor");
        }

        let config = unsafe {
            let buffer = &*core::ptr::addr_of!(CONTROL_BUFFERS);
            let mut copy = [0u8; 512];
            copy[..received].copy_from_slice(&buffer.0[index][..received]);
            copy
        };
        let configuration_value = config[5];
        let interfaces = parse_interfaces(&config[..received]);
        if interfaces.is_empty() {
            return Err("no HID or mass-storage interface");
        }

        // SET_CONFIGURATION, then boot protocol + idle per HID interface.
        self.control_transfer(
            index,
            &mut device,
            0x00,
            9, // SET_CONFIGURATION
            configuration_value as u16,
            0,
            0,
            false,
        )?;
        for interface in interfaces.iter() {
            if let IfaceKind::Hid(kind) = interface.kind {
                // SET_PROTOCOL (boot = 0). Some tablets reject it; ignore errors.
                let _ = self.control_transfer(
                    index,
                    &mut device,
                    0x21,
                    0x0b,
                    0,
                    interface.interface as u16,
                    0,
                    false,
                );
                if kind == HidKind::Keyboard {
                    // SET_IDLE 0: report only on change.
                    let _ = self.control_transfer(
                        index,
                        &mut device,
                        0x21,
                        0x0a,
                        0,
                        interface.interface as u16,
                        0,
                        false,
                    );
                }
            }
        }

        self.configure_endpoints(index, &mut device, &interfaces)?;
        // Mass storage: BOT/SCSI bring-up (INQUIRY, capacity per LUN).
        // A stick that fails this is dropped unless it also has HID.
        if interfaces.iter().any(|i| i.kind == IfaceKind::Msc) {
            match self.msc_init(index, &mut device) {
                Ok(()) => {}
                Err(message) => {
                    serial::write_str("[usb] storage init failed: ");
                    serial::write_str(message);
                    serial::write_str("\n");
                    device.msc = None;
                    if !interfaces.iter().any(|i| matches!(i.kind, IfaceKind::Hid(_))) {
                        return Err("mass-storage init failed");
                    }
                }
            }
        }
        Ok(device)
    }

    fn write_ep_context(
        &self,
        input_context: *mut u8,
        context_index: usize,
        ep_type: u32,
        max_packet: u32,
        interval: u32,
        device_index: usize,
        endpoint_slot: Option<usize>,
    ) {
        let ring_address = match endpoint_slot {
            None => unsafe {
                let rings = &*core::ptr::addr_of!(EP0_RINGS);
                phys(rings.0[device_index].as_ptr())
            },
            Some(slot) => unsafe {
                let rings = &*core::ptr::addr_of!(EP_RINGS);
                phys(rings.0[device_index][slot].as_ptr())
            },
        };
        self.write_context_dword(input_context, context_index, 0, interval << 16);
        self.write_context_dword(
            input_context,
            context_index,
            1,
            (3 << 1) | (ep_type << 3) | (max_packet << 16), // CErr=3
        );
        let dequeue = ring_address | 1; // DCS = 1
        self.write_context_dword(input_context, context_index, 2, dequeue as u32);
        self.write_context_dword(input_context, context_index, 3, (dequeue >> 32) as u32);
        self.write_context_dword(
            input_context,
            context_index,
            4,
            max_packet | (max_packet << 16), // average TRB length, max ESIT payload
        );
    }

    fn configure_endpoints(
        &mut self,
        index: usize,
        device: &mut Device,
        interfaces: &FixedVec<UsbInterface, 4>,
    ) -> Result<(), &'static str> {
        let input_context = unsafe {
            let contexts = &mut *core::ptr::addr_of_mut!(INPUT_CONTEXTS);
            contexts.0[index] = [0; 4096];
            contexts.0[index].as_mut_ptr()
        };
        let device_context = unsafe {
            let contexts = &*core::ptr::addr_of!(DEVICE_CONTEXTS);
            contexts.0[index].as_ptr()
        };

        // Flatten interfaces into the endpoints we will configure:
        // HID interrupt-IN, MSC bulk-IN + bulk-OUT.
        struct EpSpec {
            kind: EpKind,
            address: u8,
            max_packet: u16,
            interval: u8,
            ep_type: u32,
        }
        let mut specs: [Option<EpSpec>; MAX_ENDPOINTS] = core::array::from_fn(|_| None);
        let mut spec_count = 0usize;
        let mut msc_interface: Option<(u8, usize, usize)> = None; // iface, in slot, out slot
        for interface in interfaces.iter() {
            match interface.kind {
                IfaceKind::Hid(kind) => {
                    if let Some(ep) = interface.endpoints.iter().flatten().find(|ep| {
                        ep.address & 0x80 != 0 && ep.attributes & 0x03 == 0x03
                    }) {
                        if kind != HidKind::Tablet || ep.max_packet >= 5 {
                            if spec_count < MAX_ENDPOINTS {
                                specs[spec_count] = Some(EpSpec {
                                    kind: EpKind::Hid(kind),
                                    address: ep.address,
                                    max_packet: ep.max_packet,
                                    interval: ep.interval,
                                    ep_type: 7, // interrupt IN
                                });
                                spec_count += 1;
                            }
                        }
                    }
                }
                IfaceKind::Msc => {
                    let bulk_in = interface.endpoints.iter().flatten().find(|ep| {
                        ep.address & 0x80 != 0 && ep.attributes & 0x03 == 0x02
                    });
                    let bulk_out = interface.endpoints.iter().flatten().find(|ep| {
                        ep.address & 0x80 == 0 && ep.attributes & 0x03 == 0x02
                    });
                    if let (Some(ep_in), Some(ep_out)) = (bulk_in, bulk_out) {
                        if spec_count + 2 <= MAX_ENDPOINTS && msc_interface.is_none() {
                            let in_slot = spec_count;
                            specs[spec_count] = Some(EpSpec {
                                kind: EpKind::BulkIn,
                                address: ep_in.address,
                                max_packet: ep_in.max_packet,
                                interval: 0,
                                ep_type: 6, // bulk IN
                            });
                            spec_count += 1;
                            let out_slot = spec_count;
                            specs[spec_count] = Some(EpSpec {
                                kind: EpKind::BulkOut,
                                address: ep_out.address,
                                max_packet: ep_out.max_packet,
                                interval: 0,
                                ep_type: 2, // bulk OUT
                            });
                            spec_count += 1;
                            msc_interface = Some((interface.interface, in_slot, out_slot));
                        }
                    }
                }
            }
        }
        if spec_count == 0 {
            return Err("no usable endpoints");
        }

        let mut add_flags = 1u32; // slot context
        let mut max_dci = 1u8;
        for slot in 0..spec_count {
            let spec = specs[slot].as_ref().unwrap();
            let ep_number = spec.address & 0x0f;
            let dci = ep_number * 2 + if spec.address & 0x80 != 0 { 1 } else { 0 };
            add_flags |= 1 << dci;
            max_dci = max_dci.max(dci);

            unsafe {
                let rings = &mut *core::ptr::addr_of_mut!(EP_RINGS);
                rings.0[index][slot] = [Trb::ZERO; RING_TRBS];
                rings.0[index][slot][RING_TRBS - 1] = Trb {
                    param: phys(rings.0[index][slot].as_ptr()),
                    status: 0,
                    control: (TRB_LINK << 10) | (1 << 1) | 1,
                };
            }
            let interval = if matches!(spec.kind, EpKind::Hid(_)) {
                xhci_interval(device.speed, spec.interval)
            } else {
                0
            };
            self.write_ep_context(
                input_context,
                (dci + 1) as usize,
                spec.ep_type,
                spec.max_packet as u32,
                interval,
                index,
                Some(slot),
            );
            device.endpoints[slot] = Some(Endpoint {
                dci,
                kind: spec.kind,
                address: spec.address,
                max_packet: spec.max_packet,
                enqueue: 0,
                cycle: true,
                report_len: (spec.max_packet as usize).min(REPORT_SIZE),
            });
        }
        self.write_context_dword(input_context, 0, 1, add_flags);
        // Slot context: copy the current one, raise context entries.
        for dword in 0..8 {
            let value = unsafe {
                core::ptr::read_volatile(self.context_mut(device_context as *mut u8, 0).add(dword))
            };
            self.write_context_dword(input_context, 1, dword, value);
        }
        let slot_dword0 =
            unsafe { core::ptr::read_volatile(self.context_mut(device_context as *mut u8, 0)) };
        self.write_context_dword(
            input_context,
            1,
            0,
            (slot_dword0 & !(0x1f << 27)) | ((max_dci as u32) << 27),
        );

        let (code, _) = self.command(
            phys(input_context),
            (TRB_CONFIGURE_ENDPOINT << 10) | ((device.slot as u32) << 24),
        )?;
        if code != COMPLETION_SUCCESS {
            return Err("configure endpoint failed");
        }

        if let Some((interface, in_slot, out_slot)) = msc_interface {
            device.msc = Some(MscDevice {
                interface,
                bulk_in_slot: in_slot,
                bulk_out_slot: out_slot,
                max_lun: 0,
                luns: [None; 4],
                vendor: [0; 8],
                product: [0; 16],
                tag: 1,
            });
        }

        // Queue the first batch of HID report transfers.
        for slot in 0..MAX_ENDPOINTS {
            let is_hid = matches!(
                device.endpoints[slot].as_ref().map(|ep| ep.kind),
                Some(EpKind::Hid(_))
            );
            if is_hid {
                for _ in 0..OUTSTANDING_REPORTS {
                    self.queue_report(index, device, slot);
                }
                let dci = device.endpoints[slot].as_ref().unwrap().dci;
                self.ring_doorbell(device.slot, dci);
            }
        }
        Ok(())
    }

    fn queue_report(&mut self, index: usize, device: &mut Device, slot: usize) {
        let endpoint = device.endpoints[slot].as_mut().unwrap();
        let buffer_index = endpoint.enqueue;
        let buffer_address = unsafe {
            let buffers = &*core::ptr::addr_of!(REPORT_BUFFERS);
            phys(buffers.0[index][slot][buffer_index].as_ptr())
        };
        let report_len = endpoint.report_len;
        let ring = unsafe { &mut *core::ptr::addr_of_mut!(EP_RINGS) };
        Self::push_trb(
            &mut ring.0[index][slot],
            &mut endpoint.enqueue,
            &mut endpoint.cycle,
            Trb {
                param: buffer_address,
                status: report_len as u32,
                control: (TRB_NORMAL << 10) | (1 << 5), // IOC
            },
        );
    }

    /// One control transfer on EP0. Data (if any) lands in / comes from
    /// the per-device control buffer. Returns bytes transferred.
    #[allow(clippy::too_many_arguments)]
    fn control_transfer(
        &mut self,
        index: usize,
        device: &mut Device,
        request_type: u8,
        request: u8,
        value: u16,
        interface: u16,
        length: u16,
        data_in: bool,
    ) -> Result<usize, &'static str> {
        let setup = (request_type as u64)
            | ((request as u64) << 8)
            | ((value as u64) << 16)
            | ((interface as u64) << 32)
            | ((length as u64) << 48);
        let transfer_type: u32 = if length == 0 {
            0
        } else if data_in {
            2
        } else {
            3
        };
        let buffer_address = unsafe {
            let buffers = &*core::ptr::addr_of!(CONTROL_BUFFERS);
            phys(buffers.0[index].as_ptr())
        };

        let ring = unsafe { &mut *core::ptr::addr_of_mut!(EP0_RINGS) };
        Self::push_trb(
            &mut ring.0[index],
            &mut device.ep0_enqueue,
            &mut device.ep0_cycle,
            Trb {
                param: setup,
                status: 8,
                control: (TRB_SETUP << 10) | (1 << 6) | (transfer_type << 16),
            },
        );
        if length > 0 {
            Self::push_trb(
                &mut ring.0[index],
                &mut device.ep0_enqueue,
                &mut device.ep0_cycle,
                Trb {
                    param: buffer_address,
                    status: length as u32,
                    control: (TRB_DATA << 10) | if data_in { 1 << 16 } else { 0 },
                },
            );
        }
        // Status stage direction is opposite the data stage; with no data
        // stage it is IN.
        let status_in = length == 0 || !data_in;
        Self::push_trb(
            &mut ring.0[index],
            &mut device.ep0_enqueue,
            &mut device.ep0_cycle,
            Trb {
                param: 0,
                status: 0,
                control: (TRB_STATUS << 10) | (1 << 5) | if status_in { 1 << 16 } else { 0 },
            },
        );
        self.ring_doorbell(device.slot, 1);
        let event = self.wait_transfer(device.slot, 1)?;
        match event.completion_code {
            COMPLETION_SUCCESS => Ok(length as usize),
            COMPLETION_SHORT_PACKET => {
                Ok((length as usize).saturating_sub(event.residual as usize))
            }
            _ => Err("control transfer failed"),
        }
    }


    // ---- Mass storage (Bulk-Only Transport + SCSI) -------------------

    /// One bulk transfer on an MSC endpoint. Data moves through the
    /// static MSC buffer; `data` is copied in (OUT) or out (IN).
    /// Returns bytes actually transferred.
    fn bulk_transfer(
        &mut self,
        index: usize,
        device: &mut Device,
        ep_slot: usize,
        data: &mut [u8],
        data_in: bool,
    ) -> Result<usize, &'static str> {
        debug_assert!(data.len() <= 65536);
        let (dci, buffer_address) = {
            let endpoint = device.endpoints[ep_slot].as_mut().ok_or("no bulk endpoint")?;
            let buffer_address = if data.len() <= 64 {
                // CBW/CSW ride in their own small buffers so a data
                // stage never overwrites them.
                if data_in {
                    phys(unsafe { &*core::ptr::addr_of!(MSC_CSW) }.0.as_ptr())
                } else {
                    phys(unsafe { &*core::ptr::addr_of!(MSC_CBW) }.0.as_ptr())
                }
            } else {
                phys(unsafe { &*core::ptr::addr_of!(MSC_BUFFER) }.0.as_ptr())
            };
            if !data_in {
                unsafe {
                    let dst = buffer_address as *mut u8;
                    core::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
            }
            let ring = unsafe { &mut *core::ptr::addr_of_mut!(EP_RINGS) };
            Self::push_trb(
                &mut ring.0[index][ep_slot],
                &mut endpoint.enqueue,
                &mut endpoint.cycle,
                Trb {
                    param: buffer_address,
                    status: data.len() as u32,
                    control: (TRB_NORMAL << 10) | (1 << 5), // IOC
                },
            );
            (endpoint.dci, buffer_address)
        };
        self.ring_doorbell(device.slot, dci);
        let event = self.wait_transfer_timeout(device.slot, dci, 5000, Some(device.port))?;
        match event.completion_code {
            COMPLETION_SUCCESS | COMPLETION_SHORT_PACKET => {
                let transferred = data.len().saturating_sub(event.residual as usize);
                if data_in && transferred > 0 {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            buffer_address as *const u8,
                            data.as_mut_ptr(),
                            transferred,
                        );
                    }
                }
                Ok(transferred)
            }
            COMPLETION_STALL => Err("bulk endpoint stalled"),
            _ => Err("bulk transfer failed"),
        }
    }

    /// Clear a halted bulk endpoint (CLEAR_FEATURE + Reset Endpoint +
    /// Set TR Dequeue), part of BOT reset recovery.
    fn clear_bulk_halt(&mut self, index: usize, device: &mut Device, ep_slot: usize) {
        let (dci, address) = match device.endpoints[ep_slot].as_ref() {
            Some(ep) => (ep.dci, ep.address),
            None => return,
        };
        let _ = self.control_transfer(index, device, 0x02, 1, 0, address as u16, 0, false);
        let _ = self.command(
            0,
            (TRB_RESET_ENDPOINT << 10) | ((dci as u32) << 16) | ((device.slot as u32) << 24),
        );
        let (dequeue, cycle) = {
            let endpoint = device.endpoints[ep_slot].as_ref().unwrap();
            let ring_base = unsafe {
                let rings = &*core::ptr::addr_of!(EP_RINGS);
                phys(rings.0[index][ep_slot].as_ptr())
            };
            (ring_base + (endpoint.enqueue as u64) * 16, endpoint.cycle)
        };
        let _ = self.command(
            dequeue | (cycle as u64),
            (TRB_SET_TR_DEQUEUE << 10) | ((dci as u32) << 16) | ((device.slot as u32) << 24),
        );
    }

    /// BOT reset recovery: Mass Storage Reset + clear both halts.
    fn msc_reset_recovery(&mut self, index: usize, device: &mut Device) {
        let (interface, in_slot, out_slot) = match device.msc.as_ref() {
            Some(msc) => (msc.interface, msc.bulk_in_slot, msc.bulk_out_slot),
            None => return,
        };
        let _ = self.control_transfer(index, device, 0x21, 0xff, 0, interface as u16, 0, false);
        self.clear_bulk_halt(index, device, in_slot);
        self.clear_bulk_halt(index, device, out_slot);
    }

    /// Run one SCSI command over BOT. `data` is the data stage
    /// (device->host when `data_in`). Returns bytes transferred.
    /// A failed CSW status is reported as Err("scsi check condition")
    /// so the caller can REQUEST SENSE.
    fn bot_command(
        &mut self,
        index: usize,
        device: &mut Device,
        lun: u8,
        cdb: &[u8],
        data: &mut [u8],
        data_in: bool,
    ) -> Result<usize, &'static str> {
        let (in_slot, out_slot, tag) = {
            let msc = device.msc.as_mut().ok_or("not a storage device")?;
            let tag = msc.tag;
            msc.tag = msc.tag.wrapping_add(1).max(1);
            (msc.bulk_in_slot, msc.bulk_out_slot, tag)
        };
        let mut cbw = msc::build_cbw(tag, data.len() as u32, data_in, lun, cdb);
        self.bulk_transfer(index, device, out_slot, &mut cbw, false)
            .map_err(|e| {
                if e == "bulk endpoint stalled" {
                    self.msc_reset_recovery(index, device);
                }
                e
            })?;
        let mut transferred = 0usize;
        if !data.is_empty() {
            let slot = if data_in { in_slot } else { out_slot };
            match self.bulk_transfer(index, device, slot, data, data_in) {
                Ok(n) => transferred = n,
                Err(e) => {
                    // A stall on the data stage still owes us a CSW
                    // after clearing the halt (BOT spec 6.7).
                    if e == "bulk endpoint stalled" {
                        self.clear_bulk_halt(index, device, slot);
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        let mut csw_data = [0u8; msc::CSW_LEN];
        match self.bulk_transfer(index, device, in_slot, &mut csw_data, true) {
            Ok(_) => {}
            Err(e) => {
                if e == "bulk endpoint stalled" {
                    self.clear_bulk_halt(index, device, in_slot);
                    self.bulk_transfer(index, device, in_slot, &mut csw_data, true)?;
                } else {
                    return Err(e);
                }
            }
        }
        let csw = match msc::parse_csw(&csw_data) {
            Some(csw) if csw.tag == tag => csw,
            _ => {
                self.msc_reset_recovery(index, device);
                return Err("bad CSW (phase error)");
            }
        };
        match csw.status {
            msc::CSW_PASSED => Ok(transferred),
            msc::CSW_FAILED => Err("scsi check condition"),
            _ => {
                self.msc_reset_recovery(index, device);
                Err("CSW phase error")
            }
        }
    }

    fn request_sense(
        &mut self,
        index: usize,
        device: &mut Device,
        lun: u8,
    ) -> Option<msc::Sense> {
        let mut data = [0u8; 18];
        let n = self
            .bot_command(index, device, lun, &msc::cdb_request_sense(18), &mut data, true)
            .ok()?;
        msc::parse_sense(&data[..n.min(18)])
    }

    /// Bring up a mass-storage device: Get Max LUN, INQUIRY, wait for
    /// ready, READ CAPACITY per LUN (up to 4 LUNs are probed).
    fn msc_init(&mut self, index: usize, device: &mut Device) -> Result<(), &'static str> {
        let interface = device.msc.as_ref().ok_or("no msc")?.interface;
        // Get Max LUN (class request). Sticks that stall it have 1 LUN.
        let max_lun = match self.control_transfer(index, device, 0xa1, 0xfe, 0, interface as u16, 1, true) {
            Ok(n) if n >= 1 => unsafe {
                let buffer = &*core::ptr::addr_of!(CONTROL_BUFFERS);
                buffer.0[index][0].min(3)
            },
            _ => 0,
        };
        if let Some(msc) = device.msc.as_mut() {
            msc.max_lun = max_lun;
        }
        let mut any_lun = false;
        for lun in 0..=max_lun {
            // INQUIRY (retry through unit-attention).
            let mut inquiry = None;
            for _ in 0..4 {
                let mut data = [0u8; 36];
                match self.bot_command(index, device, lun, &msc::cdb_inquiry(36), &mut data, true) {
                    Ok(n) if n >= 36 => {
                        inquiry = msc::parse_inquiry(&data);
                        break;
                    }
                    Ok(_) => break,
                    Err(_) => {
                        let _ = self.request_sense(index, device, lun);
                    }
                }
            }
            let inquiry = match inquiry {
                Some(inq) if inq.device_type == 0 => inq,
                _ => continue,
            };
            if lun == 0 {
                if let Some(msc) = device.msc.as_mut() {
                    msc.vendor = inquiry.vendor;
                    msc.product = inquiry.product;
                }
            }
            // TEST UNIT READY, waiting out becoming-ready / unit attention.
            let mut ready = false;
            for attempt in 0..50 {
                match self.bot_command(index, device, lun, &msc::cdb_test_unit_ready(), &mut [], true) {
                    Ok(_) => {
                        ready = true;
                        break;
                    }
                    Err(_) => {
                        match self.request_sense(index, device, lun) {
                            Some(sense) if sense.is_no_medium() => break,
                            Some(sense)
                                if sense.is_unit_attention() || sense.is_becoming_ready() =>
                            {
                                let limit = deadline(100);
                                while read_tsc() < limit {
                                    core::hint::spin_loop();
                                }
                                let _ = attempt;
                            }
                            _ => break,
                        }
                    }
                }
            }
            if !ready {
                continue;
            }
            // READ CAPACITY (10), escalating to (16) past 2 TiB.
            let mut capacity = None;
            for _ in 0..4 {
                let mut data = [0u8; 8];
                match self.bot_command(index, device, lun, &msc::cdb_read_capacity10(), &mut data, true) {
                    Ok(n) if n >= 8 => {
                        if let Some((last_lba, block_len)) = msc::parse_capacity10(&data) {
                            if last_lba == u32::MAX {
                                let mut data16 = [0u8; 32];
                                if let Ok(n16) = self.bot_command(
                                    index,
                                    device,
                                    lun,
                                    &msc::cdb_read_capacity16(32),
                                    &mut data16,
                                    true,
                                ) {
                                    if n16 >= 12 {
                                        if let Some((last16, block16)) =
                                            msc::parse_capacity16(&data16)
                                        {
                                            capacity = Some((last16 + 1, block16));
                                        }
                                    }
                                }
                            } else {
                                capacity = Some((last_lba as u64 + 1, block_len));
                            }
                        }
                        break;
                    }
                    Ok(_) => break,
                    Err(_) => {
                        let _ = self.request_sense(index, device, lun);
                    }
                }
            }
            if let Some((sector_count, sector_size)) = capacity {
                if sector_count > 0 && (512..=4096).contains(&sector_size)
                    && sector_size.is_power_of_two()
                {
                    if let Some(msc) = device.msc.as_mut() {
                        msc.luns[lun as usize] = Some(LunInfo {
                            sector_size,
                            sector_count,
                        });
                    }
                    any_lun = true;
                    serial::write_str("[usb] storage lun ");
                    serial::write_u64(lun as u64);
                    serial::write_str(" sectors=");
                    serial::write_u64(sector_count);
                    serial::write_str(" sector_size=");
                    serial::write_u64(sector_size as u64);
                    serial::write_str(" ");
                    serial::write_str(inquiry.vendor_str());
                    serial::write_str(" ");
                    serial::write_str(inquiry.product_str());
                    serial::write_str("\n");
                }
            }
        }
        if any_lun {
            Ok(())
        } else {
            Err("no readable LUN")
        }
    }

    /// List readable storage volumes currently plugged in.
    pub fn storage_volumes(&self, out: &mut [StorageInfo; 8]) -> usize {
        let mut count = 0usize;
        for (index, device) in self.devices.iter().enumerate() {
            let Some(device) = device else { continue };
            let Some(msc) = device.msc.as_ref() else { continue };
            for (lun, info) in msc.luns.iter().enumerate() {
                if let Some(info) = info {
                    if count < out.len() {
                        out[count] = StorageInfo {
                            device_index: index,
                            port: device.port,
                            lun: lun as u8,
                            sector_size: info.sector_size,
                            sector_count: info.sector_count,
                            vendor: msc.vendor,
                            product: msc.product,
                        };
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// True (once) after a storage device was plugged or unplugged.
    pub fn take_storage_event(&mut self) -> bool {
        let event = self.storage_event;
        self.storage_event = false;
        event
    }

    /// Read device sectors (in the device's own sector size) from a
    /// storage volume. `buf.len()` must be a multiple of the sector
    /// size and at most 64 KiB per call is transferred per BOT round;
    /// larger buffers are chunked internally.
    pub fn storage_read(
        &mut self,
        info: &StorageInfo,
        lba: u64,
        buf: &mut [u8],
    ) -> bool {
        let index = info.device_index;
        if index >= MAX_DEVICES {
            return false;
        }
        // Take the device out so bot_command can borrow self mutably.
        let mut device = match self.devices[index].take() {
            Some(device) => device,
            None => return false,
        };
        let still_there = device.port == info.port && device.msc.is_some();
        let mut ok = still_there;
        if ok {
            let sector_size = info.sector_size as usize;
            let mut done = 0usize;
            while done < buf.len() {
                let chunk = (buf.len() - done).min(65536);
                let blocks = (chunk / sector_size) as u32;
                if blocks == 0 {
                    ok = false;
                    break;
                }
                let chunk_lba = lba + (done / sector_size) as u64;
                let (cdb, cdb_len) = msc::cdb_read(chunk_lba, blocks);
                let mut attempt = 0;
                loop {
                    attempt += 1;
                    match self.bot_command(
                        index,
                        &mut device,
                        info.lun,
                        &cdb[..cdb_len],
                        &mut buf[done..done + chunk],
                        true,
                    ) {
                        Ok(n) if n >= chunk => break,
                        Ok(_) => {
                            ok = false;
                            break;
                        }
                        Err(e) => {
                            if e == "scsi check condition" && attempt < 3 {
                                match self.request_sense(index, &mut device, info.lun) {
                                    Some(sense) if sense.is_unit_attention() => continue,
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok {
                    break;
                }
                done += chunk;
            }
        }
        self.devices[index] = Some(device);
        ok
    }

    // ---- Runtime polling ----------------------------------------------

    /// Collect pending HID input events. Also handles hot-plug: a port
    /// status change triggers a rescan.
    pub fn poll(&mut self, out: &mut [InputEvent]) -> usize {
        let mut count = 0;
        // Events stashed while waiting for commands/transfers.
        while let Some(event) = self.unstash() {
            count += self.handle_transfer_event(event, &mut out[count..]);
            if count >= out.len() {
                return count;
            }
        }
        while let Some(event) = self.next_event() {
            match event.trb_type {
                TRB_TRANSFER_EVENT => {
                    count += self.handle_transfer_event(event, &mut out[count..]);
                    if count >= out.len() {
                        return count;
                    }
                }
                TRB_PORT_STATUS_CHANGE => self.port_change_pending = true,
                _ => {}
            }
        }
        if self.port_change_pending {
            self.port_change_pending = false;
            self.scan_ports();
        }
        count
    }

    fn handle_transfer_event(&mut self, event: RawEvent, out: &mut [InputEvent]) -> usize {
        // Find the device and endpoint this report belongs to.
        let mut found = None;
        for (index, device) in self.devices.iter().enumerate() {
            if let Some(device) = device {
                if device.slot == event.slot {
                    for (slot, endpoint) in device.endpoints.iter().enumerate() {
                        if let Some(endpoint) = endpoint {
                            if endpoint.dci == event.endpoint_id {
                                found = Some((index, slot));
                            }
                        }
                    }
                }
            }
        }
        let Some((index, slot)) = found else {
            return 0;
        };

        if event.completion_code != COMPLETION_SUCCESS
            && event.completion_code != COMPLETION_SHORT_PACKET
        {
            serial::write_str("[usb] transfer error code ");
            serial::write_u64(event.completion_code as u64);
            serial::write_str("\n");
            self.recover_endpoint(index, slot);
            return 0;
        }

        let (kind, report_len, ring_base) = {
            let device = self.devices[index].as_ref().unwrap();
            let endpoint = device.endpoints[slot].as_ref().unwrap();
            let kind = match endpoint.kind {
                EpKind::Hid(kind) => kind,
                // Bulk events are consumed by the MSC wait path; a
                // stray one here needs no handling.
                _ => return 0,
            };
            let ring_base = unsafe {
                let rings = &*core::ptr::addr_of!(EP_RINGS);
                phys(rings.0[index][slot].as_ptr())
            };
            (kind, endpoint.report_len, ring_base)
        };
        let buffer_index = ((event.param - ring_base) / 16) as usize % RING_TRBS;
        let received = report_len.saturating_sub(event.residual as usize);
        let mut report = [0u8; REPORT_SIZE];
        unsafe {
            let buffers = &*core::ptr::addr_of!(REPORT_BUFFERS);
            report[..received].copy_from_slice(&buffers.0[index][slot][buffer_index][..received]);
        }

        self.total_reports += 1;
        let mut count = 0;
        {
            // Take the device out so queue_report can borrow self mutably.
            let mut device = self.devices[index].take().unwrap();
            device.reports += 1;
            match kind {
                HidKind::Keyboard => {
                    count = device.keyboard.parse(&report[..received], out);
                }
                HidKind::Mouse => {
                    if let Some(event) = parse_boot_mouse(&report[..received]) {
                        if !out.is_empty() {
                            out[0] = event;
                            count = 1;
                        }
                    }
                }
                HidKind::Tablet => {
                    if let Some(event) = parse_tablet(&report[..received]) {
                        if !out.is_empty() {
                            out[0] = event;
                            count = 1;
                        }
                    }
                }
            }
            // Requeue a fresh report transfer.
            self.queue_report(index, &mut device, slot);
            let dci = device.endpoints[slot].as_ref().unwrap().dci;
            let device_slot = device.slot;
            self.devices[index] = Some(device);
            self.ring_doorbell(device_slot, dci);
        }
        count
    }

    fn recover_endpoint(&mut self, index: usize, slot: usize) {
        let (device_slot, dci) = {
            let device = self.devices[index].as_ref().unwrap();
            (device.slot, device.endpoints[slot].as_ref().unwrap().dci)
        };
        let _ = self.command(
            0,
            (TRB_RESET_ENDPOINT << 10) | ((dci as u32) << 16) | ((device_slot as u32) << 24),
        );
        // Point the controller at our current enqueue position and requeue.
        let (dequeue, cycle) = {
            let device = self.devices[index].as_ref().unwrap();
            let endpoint = device.endpoints[slot].as_ref().unwrap();
            let ring_base = unsafe {
                let rings = &*core::ptr::addr_of!(EP_RINGS);
                phys(rings.0[index][slot].as_ptr())
            };
            (ring_base + (endpoint.enqueue as u64) * 16, endpoint.cycle)
        };
        let _ = self.command(
            dequeue | (cycle as u64),
            (TRB_SET_TR_DEQUEUE << 10) | ((dci as u32) << 16) | ((device_slot as u32) << 24),
        );
        let mut device = self.devices[index].take().unwrap();
        for _ in 0..OUTSTANDING_REPORTS {
            self.queue_report(index, &mut device, slot);
        }
        self.devices[index] = Some(device);
        self.ring_doorbell(device_slot, dci);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IfaceKind {
    Hid(HidKind),
    /// Mass storage, SCSI transparent command set, Bulk-Only Transport.
    Msc,
}

#[derive(Clone, Copy)]
struct EpDesc {
    address: u8,
    attributes: u8,
    max_packet: u16,
    interval: u8,
}

struct UsbInterface {
    interface: u8,
    kind: IfaceKind,
    endpoints: [Option<EpDesc>; 4],
}

/// Walk a configuration descriptor collecting HID boot keyboard/mouse,
/// absolute-pointer, and mass-storage (BOT) interfaces with their
/// endpoints. Alternate settings other than 0 are ignored.
fn parse_interfaces(config: &[u8]) -> FixedVec<UsbInterface, 4> {
    let mut result: FixedVec<UsbInterface, 4> = FixedVec::new();
    let mut offset = 0usize;
    let mut current: Option<UsbInterface> = None;
    while offset + 2 <= config.len() {
        let length = config[offset] as usize;
        if length < 2 || offset + length > config.len() {
            break;
        }
        let descriptor_type = config[offset + 1];
        match descriptor_type {
            4 if length >= 9 => {
                if let Some(done) = current.take() {
                    result.push(done);
                }
                let interface = config[offset + 2];
                let alternate = config[offset + 3];
                let class = config[offset + 5];
                let subclass = config[offset + 6];
                let protocol = config[offset + 7];
                let kind = if alternate != 0 {
                    None
                } else if class == 0x03 && subclass == 1 && protocol == 1 {
                    Some(IfaceKind::Hid(HidKind::Keyboard))
                } else if class == 0x03 && subclass == 1 && protocol == 2 {
                    Some(IfaceKind::Hid(HidKind::Mouse))
                } else if class == 0x03 && protocol == 0 {
                    Some(IfaceKind::Hid(HidKind::Tablet))
                } else if class == 0x08 && subclass == 0x06 && protocol == 0x50 {
                    Some(IfaceKind::Msc)
                } else {
                    None
                };
                current = kind.map(|kind| UsbInterface {
                    interface,
                    kind,
                    endpoints: [None; 4],
                });
            }
            5 if length >= 7 => {
                if let Some(interface) = current.as_mut() {
                    let ep = EpDesc {
                        address: config[offset + 2],
                        attributes: config[offset + 3],
                        max_packet: u16::from_le_bytes([
                            config[offset + 4],
                            config[offset + 5],
                        ]) & 0x07ff,
                        interval: config[offset + 6],
                    };
                    if let Some(slot) = interface.endpoints.iter_mut().find(|s| s.is_none()) {
                        *slot = Some(ep);
                    }
                }
            }
            _ => {}
        }
        offset += length;
    }
    if let Some(done) = current.take() {
        result.push(done);
    }
    result
}

/// Tiny fixed-capacity vector so descriptor parsing needs no allocator.
struct FixedVec<T, const N: usize> {
    items: [Option<T>; N],
    len: usize,
}

impl<T, const N: usize> FixedVec<T, N> {
    fn new() -> Self {
        Self {
            items: core::array::from_fn(|_| None),
            len: 0,
        }
    }
    fn push(&mut self, item: T) {
        if self.len < N {
            self.items[self.len] = Some(item);
            self.len += 1;
        }
    }
    fn is_empty(&self) -> bool {
        self.len == 0
    }
    fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter().filter_map(|item| item.as_ref())
    }
}

/// Convert a USB interrupt endpoint bInterval to the xHCI interval field
/// (log2 of the period in 125 µs units).
fn xhci_interval(speed: u8, b_interval: u8) -> u32 {
    if speed >= 3 {
        // High/super speed: period is 2^(bInterval-1) microframes.
        (b_interval.saturating_sub(1)).min(15) as u32
    } else {
        // Full/low speed: bInterval is in milliseconds (frames).
        let units = (b_interval as u32).max(1) * 8;
        (31 - units.leading_zeros()).min(15)
    }
}

fn write_u64_str(value: u64, write: &mut impl FnMut(&str)) {
    let mut digits = [0u8; 20];
    let mut count = 0;
    let mut value = value;
    if value == 0 {
        write("0");
        return;
    }
    while value > 0 {
        digits[count] = b'0' + (value % 10) as u8;
        value /= 10;
        count += 1;
    }
    while count > 0 {
        count -= 1;
        let text = [digits[count]];
        write(core::str::from_utf8(&text).unwrap_or("?"));
    }
}

fn write_hex16(value: u16, write: &mut impl FnMut(&str)) {
    let digits = b"0123456789abcdef";
    let text = [
        digits[(value >> 12) as usize & 0xf],
        digits[(value >> 8) as usize & 0xf],
        digits[(value >> 4) as usize & 0xf],
        digits[value as usize & 0xf],
    ];
    write(core::str::from_utf8(&text).unwrap_or("????"));
}

// ---- Global controller instance -------------------------------------
//
// The kernel is single-threaded and the controller lives for the whole
// session, so one static instance is the simplest ownership story:
// main polls it for input/hot-plug, and the player's USB block device
// reads through it. Identity-mapped memory, like the DMA buffers.

static mut GLOBAL_XHCI: core::mem::MaybeUninit<Xhci> = core::mem::MaybeUninit::uninit();
static mut GLOBAL_XHCI_READY: bool = false;

/// Initialise the controller into the global slot.
/// Returns a handle for the main loop, or None when absent.
pub fn init_global() -> Option<&'static mut Xhci> {
    match Xhci::init() {
        Ok(xhci) => unsafe {
            core::ptr::addr_of_mut!(GLOBAL_XHCI)
                .write(core::mem::MaybeUninit::new(xhci));
            *core::ptr::addr_of_mut!(GLOBAL_XHCI_READY) = true;
            Some((*core::ptr::addr_of_mut!(GLOBAL_XHCI)).assume_init_mut())
        },
        Err(message) => {
            serial::write_str("[hibiki-os] usb unavailable: ");
            serial::write_str(message);
            serial::write_str("\n");
            None
        }
    }
}

/// Borrow the global controller (for USB storage reads from the
/// player). None when no controller was initialised.
pub fn global() -> Option<&'static mut Xhci> {
    unsafe {
        if *core::ptr::addr_of!(GLOBAL_XHCI_READY) {
            Some((*core::ptr::addr_of_mut!(GLOBAL_XHCI)).assume_init_mut())
        } else {
            None
        }
    }
}
