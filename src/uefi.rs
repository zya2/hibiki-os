//! The small slice of UEFI that rust-os needs.
//!
//! UEFI is used only as a bootloader: find the framebuffer, read the memory
//! map, then call `ExitBootServices`. After that point no firmware service
//! is used again; the kernel talks to hardware directly.
//!
//! The structures below follow the UEFI specification layouts. Fields we do
//! not call are kept as opaque pointers so the offsets of the fields we do
//! call stay correct.

use core::ffi::c_void;

pub type Status = usize;
pub type Handle = *mut c_void;

pub const SUCCESS: Status = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

/// EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID
const GOP_GUID: Guid = Guid {
    data1: 0x9042_a9de,
    data2: 0x23dc,
    data3: 0x4a38,
    data4: [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a],
};

#[repr(C)]
struct TableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

type GetMemoryMapFn = unsafe extern "efiapi" fn(
    *mut usize,
    *mut MemoryDescriptor,
    *mut usize,
    *mut usize,
    *mut u32,
) -> Status;
type FreePoolFn = unsafe extern "efiapi" fn(*mut c_void) -> Status;
type AllocatePagesFn = unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> Status;
type ExitBootServicesFn = unsafe extern "efiapi" fn(Handle, usize) -> Status;
type SetWatchdogTimerFn = unsafe extern "efiapi" fn(usize, u64, usize, *mut u16) -> Status;
type LocateProtocolFn =
    unsafe extern "efiapi" fn(*const Guid, *mut c_void, *mut *mut c_void) -> Status;

#[repr(C)]
pub struct BootServices {
    _header: TableHeader,
    _raise_tpl: *mut c_void,
    _restore_tpl: *mut c_void,
    allocate_pages: AllocatePagesFn,
    _free_pages: *mut c_void,
    get_memory_map: GetMemoryMapFn,
    _allocate_pool: *mut c_void,
    free_pool: FreePoolFn,
    _create_event: *mut c_void,
    _set_timer: *mut c_void,
    _wait_for_event: *mut c_void,
    _signal_event: *mut c_void,
    _close_event: *mut c_void,
    _check_event: *mut c_void,
    _install_protocol_interface: *mut c_void,
    _reinstall_protocol_interface: *mut c_void,
    _uninstall_protocol_interface: *mut c_void,
    _handle_protocol: *mut c_void,
    _reserved: *mut c_void,
    _register_protocol_notify: *mut c_void,
    _locate_handle: *mut c_void,
    _locate_device_path: *mut c_void,
    _install_configuration_table: *mut c_void,
    _load_image: *mut c_void,
    _start_image: *mut c_void,
    _exit: *mut c_void,
    _unload_image: *mut c_void,
    exit_boot_services: ExitBootServicesFn,
    _get_next_monotonic_count: *mut c_void,
    _stall: *mut c_void,
    set_watchdog_timer: SetWatchdogTimerFn,
    _connect_controller: *mut c_void,
    _disconnect_controller: *mut c_void,
    _open_protocol: *mut c_void,
    _close_protocol: *mut c_void,
    _open_protocol_information: *mut c_void,
    _protocols_per_handle: *mut c_void,
    _locate_handle_buffer: *mut c_void,
    locate_protocol: LocateProtocolFn,
}

#[repr(C)]
pub struct SystemTable {
    _header: TableHeader,
    _firmware_vendor: *mut u16,
    _firmware_revision: u32,
    _padding: u32,
    _console_in_handle: Handle,
    _con_in: *mut c_void,
    _console_out_handle: Handle,
    _con_out: *mut c_void,
    _standard_error_handle: Handle,
    _std_err: *mut c_void,
    pub runtime_services: *mut c_void,
    pub boot_services: *mut BootServices,
    _number_of_table_entries: usize,
    _configuration_table: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryDescriptor {
    pub memory_type: u32,
    _padding: u32,
    pub physical_start: u64,
    pub virtual_start: u64,
    pub number_of_pages: u64,
    pub attribute: u64,
}

/// EFI_MEMORY_TYPE value for free, general-purpose RAM.
pub const CONVENTIONAL_MEMORY: u32 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Bytes in memory: red, green, blue, reserved.
    Rgb,
    /// Bytes in memory: blue, green, red, reserved.
    Bgr,
    /// Channel positions described by bit masks (some firmware).
    BitMask { red: u32, green: u32, blue: u32 },
}

#[derive(Clone, Copy)]
pub struct FrameBufferInfo {
    pub base: u64,
    pub size: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
}

#[repr(C)]
struct PixelBitmask {
    red: u32,
    green: u32,
    blue: u32,
    reserved: u32,
}

#[repr(C)]
struct ModeInfo {
    _version: u32,
    horizontal_resolution: u32,
    vertical_resolution: u32,
    pixel_format: u32,
    _pixel_information: PixelBitmask,
    pixels_per_scan_line: u32,
}

#[repr(C)]
struct GopMode {
    max_mode: u32,
    mode: u32,
    info: *mut ModeInfo,
    _size_of_info: usize,
    frame_buffer_base: u64,
    frame_buffer_size: usize,
}

type QueryModeFn =
    unsafe extern "efiapi" fn(*mut GraphicsOutput, u32, *mut usize, *mut *mut ModeInfo) -> Status;
type SetModeFn = unsafe extern "efiapi" fn(*mut GraphicsOutput, u32) -> Status;

#[repr(C)]
struct GraphicsOutput {
    query_mode: QueryModeFn,
    set_mode: SetModeFn,
    _blt: *mut c_void,
    mode: *mut GopMode,
}

pub struct BootInfo {
    pub framebuffer: FrameBufferInfo,
    pub conventional_memory: u64,
    pub described_memory: u64,
    pub memory_regions: usize,
    /// Geometry of the memory map left in the caller's buffer.
    pub map_size: usize,
    pub descriptor_size: usize,
    /// EFI_RUNTIME_SERVICES pointer (valid after ExitBootServices).
    pub runtime_services: usize,
}

/// Allocate pages below 4 GiB for 32-bit DMA devices (RTL8139).
/// Returns the physical address, or 0 on failure. Must be called
/// before `exit_boot_services`.
pub unsafe fn allocate_below_4gb(boot_services: *mut BootServices, pages: usize) -> u64 {
    // AllocateMaxAddress = 1, EfiLoaderData = 2.
    let mut address: u64 = 0xffff_ffff;
    let status = ((*boot_services).allocate_pages)(1, 2, pages, &mut address);
    if status == SUCCESS {
        address
    } else {
        0
    }
}

/// Locate the Graphics Output Protocol and pick a good display mode.
/// Must be called before `exit_boot_services`.
pub unsafe fn init_framebuffer(
    boot_services: *mut BootServices,
) -> Result<FrameBufferInfo, Status> {
    let mut interface: *mut c_void = core::ptr::null_mut();
    let status =
        ((*boot_services).locate_protocol)(&GOP_GUID, core::ptr::null_mut(), &mut interface);
    if status != SUCCESS || interface.is_null() {
        return Err(if status == SUCCESS { 1 } else { status });
    }
    let gop = interface as *mut GraphicsOutput;

    choose_mode(boot_services, gop);
    read_framebuffer(gop)
}

/// Prefer 1280x720, then the largest mode up to 1920x1080. Failure to change
/// mode is not fatal: the firmware's current mode is used instead.
unsafe fn choose_mode(boot_services: *mut BootServices, gop: *mut GraphicsOutput) {
    let mode = (*gop).mode;
    if mode.is_null() {
        return;
    }
    let max_mode = (*mode).max_mode;
    let current = (*mode).mode;

    let mut best: Option<(i64, u32)> = None;
    for candidate in 0..=max_mode {
        let mut size = 0usize;
        let mut info: *mut ModeInfo = core::ptr::null_mut();
        let status = ((*gop).query_mode)(gop, candidate, &mut size, &mut info);
        if status != SUCCESS || info.is_null() {
            continue;
        }
        let width = (*info).horizontal_resolution as i64;
        let height = (*info).vertical_resolution as i64;
        let format = (*info).pixel_format;
        let _ = ((*boot_services).free_pool)(info as *mut c_void);

        if format > 2 || width == 0 || height == 0 {
            continue; // Only direct RGB/BGR framebuffers are supported.
        }
        // Exact 1280x720 wins; otherwise prefer larger modes, penalising
        // anything beyond 1920x1080 so text stays readable.
        let mut score = width * height;
        if width == 1280 && height == 720 {
            score += 10_000_000;
        }
        if width > 1920 || height > 1080 {
            score -= 5_000_000;
        }
        if best.map_or(true, |(best_score, _)| score > best_score) {
            best = Some((score, candidate));
        }
    }

    if let Some((_, candidate)) = best {
        if candidate != current {
            let _ = ((*gop).set_mode)(gop, candidate);
        }
    }
}

unsafe fn read_framebuffer(gop: *mut GraphicsOutput) -> Result<FrameBufferInfo, Status> {
    let mode = (*gop).mode;
    if mode.is_null() || (*mode).info.is_null() {
        return Err(2);
    }
    let info = (*mode).info;
    let format = match (*info).pixel_format {
        0 => PixelFormat::Rgb,
        1 => PixelFormat::Bgr,
        2 => PixelFormat::BitMask {
            red: (*info)._pixel_information.red,
            green: (*info)._pixel_information.green,
            blue: (*info)._pixel_information.blue,
        },
        _ => return Err(3),
    };
    let framebuffer = FrameBufferInfo {
        base: (*mode).frame_buffer_base,
        size: (*mode).frame_buffer_size,
        width: (*info).horizontal_resolution,
        height: (*info).vertical_resolution,
        stride: (*info).pixels_per_scan_line,
        format,
    };
    if framebuffer.base == 0
        || framebuffer.width == 0
        || framebuffer.height == 0
        || framebuffer.stride < framebuffer.width
    {
        return Err(4);
    }
    Ok(framebuffer)
}

/// Read the memory map and leave firmware boot services behind.
///
/// `map_buffer` must stay valid for the call; it is only used while talking
/// to the firmware. The returned totals are copied out before exiting.
pub unsafe fn exit_boot_services(
    image_handle: Handle,
    boot_services: *mut BootServices,
    runtime_services: usize,
    framebuffer: FrameBufferInfo,
    map_buffer: &mut [u8],
) -> Result<BootInfo, Status> {
    // The firmware watchdog would reset the machine after five minutes.
    let _ = ((*boot_services).set_watchdog_timer)(0, 0, 0, core::ptr::null_mut());

    let mut last_status = 5;
    for _ in 0..8 {
        let mut map_size = map_buffer.len();
        let mut map_key = 0usize;
        let mut descriptor_size = 0usize;
        let mut descriptor_version = 0u32;
        let status = ((*boot_services).get_memory_map)(
            &mut map_size,
            map_buffer.as_mut_ptr() as *mut MemoryDescriptor,
            &mut map_key,
            &mut descriptor_size,
            &mut descriptor_version,
        );
        if status != SUCCESS {
            return Err(status);
        }
        if descriptor_size < core::mem::size_of::<MemoryDescriptor>() {
            return Err(6);
        }

        let mut conventional_memory = 0u64;
        let mut described_memory = 0u64;
        let mut memory_regions = 0usize;
        let mut offset = 0usize;
        while offset + descriptor_size <= map_size {
            let descriptor = &*(map_buffer.as_ptr().add(offset) as *const MemoryDescriptor);
            let bytes = descriptor.number_of_pages.saturating_mul(4096);
            // Count only RAM-backed types. Memory-mapped I/O regions can
            // span gigabytes of address space and are not usable memory.
            // 1..=7: loader/boot-services/runtime code+data, conventional
            // 9: ACPI reclaim, 10: ACPI NVS
            if matches!(descriptor.memory_type, 1..=7 | 9 | 10) {
                described_memory = described_memory.saturating_add(bytes);
            }
            if descriptor.memory_type == CONVENTIONAL_MEMORY {
                conventional_memory = conventional_memory.saturating_add(bytes);
            }
            memory_regions += 1;
            offset += descriptor_size;
        }

        // Nothing may allocate firmware memory between GetMemoryMap and
        // ExitBootServices, or the map key becomes stale.
        let status = ((*boot_services).exit_boot_services)(image_handle, map_key);
        if status == SUCCESS {
            return Ok(BootInfo {
                framebuffer,
                conventional_memory,
                described_memory,
                memory_regions,
                map_size,
                descriptor_size,
                runtime_services,
            });
        }
        last_status = status;
    }
    Err(last_status)
}
