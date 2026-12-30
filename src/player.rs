//! Music player core for 響OS (HibikiOS): library scan on the music volume
//! (AHCI disk / starter music folder) plus a USB memory stick read
//! directly over USB mass storage, streaming decode (WAV/MP3/FLAC,
//! all from-scratch decoders), resampling to 48 kHz, gapless track
//! changes, repeat/shuffle, jacket art. The UI lives in
//! main.rs. Volumes may be FAT16/FAT32 or exFAT, all read-only.

use crate::ahci::AhciDisk;
use crate::serial;
use crate::xhci::{self, StorageInfo};
use oto_os::aac::AacDecoder;
use oto_os::exfat::ExFatFs;
use oto_os::fat::{BlockDevice, DirEntry, FatFs, FileHandle};
use oto_os::flac::FlacDecoder;
use oto_os::h264::H264Decoder;
use oto_os::image::decode_image;
use oto_os::mp3::Mp3Decoder;
use oto_os::mp4::{find_sample_at, find_sync_sample, Mp4, SampleCursor, SampleInfo};
use oto_os::resample::Resampler;
use oto_os::source::{set_tag, ByteSource, Tags};
use oto_os::synth::Synth;
use oto_os::wav::WavDecoder;

pub const MAX_TRACKS: usize = 128;
pub const JACKET_MAX: usize = 300;
/// Video display area on the home screen (16:9-ish stage).
pub const VIDEO_W: usize = 764;
pub const VIDEO_H: usize = 344;
const VIDEO_SLOTS: usize = 4;

/// Track origin: the AHCI music disk (starter music folder) or a USB
/// memory stick plugged into the machine.
pub const SOURCE_DISK: u8 = 0;
pub const SOURCE_USB: u8 = 1;

/// A USB memory stick as a 512-byte-sector block device, translating
/// to the device's own sector size when it is larger (4Kn sticks).
pub struct UsbDisk {
    info: StorageInfo,
    cache_dev_lba: u64,
    cache: [u8; 4096],
}

impl UsbDisk {
    fn new(info: StorageInfo) -> Self {
        Self {
            info,
            cache_dev_lba: u64::MAX,
            cache: [0; 4096],
        }
    }
}

impl BlockDevice for UsbDisk {
    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        let Some(xhci) = xhci::global() else {
            return false;
        };
        if self.info.sector_size == 512 {
            return xhci.storage_read(&self.info, lba, buf);
        }
        // Translate 512-byte logical sectors into device sectors.
        let ratio = (self.info.sector_size / 512) as u64;
        let mut done = 0usize;
        while done < buf.len() {
            let logical = lba + (done / 512) as u64;
            let dev_lba = logical / ratio;
            if self.cache_dev_lba != dev_lba {
                let sector_size = self.info.sector_size as usize;
                if !xhci.storage_read(&self.info, dev_lba, &mut self.cache[..sector_size]) {
                    self.cache_dev_lba = u64::MAX;
                    return false;
                }
                self.cache_dev_lba = dev_lba;
            }
            let within = ((logical % ratio) as usize) * 512;
            buf[done..done + 512].copy_from_slice(&self.cache[within..within + 512]);
            done += 512;
        }
        true
    }
    fn sector_count(&self) -> u64 {
        self.info.sector_count * (self.info.sector_size as u64 / 512)
    }
}

/// Either block device the player can mount.
pub enum AnyDisk {
    Ahci(AhciDisk),
    Usb(UsbDisk),
}

impl BlockDevice for AnyDisk {
    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        match self {
            AnyDisk::Ahci(disk) => disk.read_sectors(lba, buf),
            AnyDisk::Usb(disk) => disk.read_sectors(lba, buf),
        }
    }
    fn sector_count(&self) -> u64 {
        match self {
            AnyDisk::Ahci(disk) => disk.sector_count(),
            AnyDisk::Usb(disk) => disk.sector_count(),
        }
    }
}

/// A mounted music volume, FAT or exFAT, behind one interface.
pub enum Volume {
    Fat(FatFs<AnyDisk>),
    ExFat(ExFatFs<AnyDisk>),
}

impl Volume {
    pub fn name(&self) -> &'static str {
        match self {
            Volume::Fat(fs) => {
                if fs.fat32 {
                    "FAT32"
                } else {
                    "FAT16"
                }
            }
            Volume::ExFat(_) => "exFAT",
        }
    }
    pub fn list_files(&mut self, out: &mut [DirEntry], max_depth: usize) -> usize {
        match self {
            Volume::Fat(fs) => fs.list_files(out, max_depth),
            Volume::ExFat(fs) => fs.list_files(out, max_depth),
        }
    }
    pub fn read_file(&mut self, handle: &mut FileHandle, buf: &mut [u8]) -> usize {
        match self {
            Volume::Fat(fs) => fs.read_file(handle, buf),
            Volume::ExFat(fs) => fs.read_file(handle, buf),
        }
    }
    pub fn seek_file(&mut self, handle: &mut FileHandle, pos: u64) -> bool {
        match self {
            Volume::Fat(fs) => fs.seek_file(handle, pos),
            Volume::ExFat(fs) => fs.seek_file(handle, pos),
        }
    }
}

/// Mount FAT or exFAT on a disk, whichever signature is present.
fn mount_volume(mut disk: AnyDisk) -> Option<Volume> {
    let exfat = {
        let mut candidates = [u64::MAX; 16];
        let n = oto_os::fat::scan_partition_lbas(&mut disk, &mut candidates);
        let mut found = false;
        for &lba in candidates.iter().take(n) {
            let mut boot = [0u8; 512];
            if disk.read_sectors(lba, &mut boot) && &boot[3..11] == b"EXFAT   " {
                found = true;
                break;
            }
        }
        found
    };
    if exfat {
        ExFatFs::mount_scan(disk).map(Volume::ExFat)
    } else {
        FatFs::mount_scan(disk).map(Volume::Fat)
    }
}

fn is_audio(entry: &DirEntry) -> bool {
    entry.extension_is("mp3")
        || entry.extension_is("flac")
        || entry.extension_is("wav")
        || entry.extension_is("mp4")
        || entry.extension_is("m4v")
}

#[derive(Clone, Copy, PartialEq)]
pub enum Repeat {
    Off,
    All,
    One,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Grouping {
    Folder,
    Album,
    Artist,
    All,
}

#[derive(Clone, Copy)]
pub struct TrackMeta {
    pub title: [u8; 96],
    pub title_len: usize,
    pub artist: [u8; 96],
    pub artist_len: usize,
    pub album: [u8; 96],
    pub album_len: usize,
    pub duration_sec: f32,
    pub format: &'static str,
    pub has_video: bool,
}

impl TrackMeta {
    const fn empty() -> Self {
        Self {
            title: [0; 96],
            title_len: 0,
            artist: [0; 96],
            artist_len: 0,
            album: [0; 96],
            album_len: 0,
            duration_sec: 0.0,
            format: "",
            has_video: false,
        }
    }
    pub fn title_str(&self) -> &str {
        core::str::from_utf8(&self.title[..self.title_len]).unwrap_or("")
    }
    pub fn artist_str(&self) -> &str {
        core::str::from_utf8(&self.artist[..self.artist_len]).unwrap_or("")
    }
    pub fn album_str(&self) -> &str {
        core::str::from_utf8(&self.album[..self.album_len]).unwrap_or("")
    }
}

#[derive(Clone, Copy, PartialEq)]
enum DecoderKind {
    None,
    Mp3,
    Flac,
    Wav,
    Mp4,
}

static mut MP3_DEC: core::mem::MaybeUninit<Mp3Decoder> = core::mem::MaybeUninit::uninit();
static mut FLAC_DEC: core::mem::MaybeUninit<FlacDecoder> = core::mem::MaybeUninit::uninit();
static mut WAV_DEC: core::mem::MaybeUninit<WavDecoder> = core::mem::MaybeUninit::uninit();
static mut AAC_DEC: core::mem::MaybeUninit<AacDecoder> = core::mem::MaybeUninit::uninit();
static mut H264_DEC: core::mem::MaybeUninit<H264Decoder> = core::mem::MaybeUninit::uninit();
/// One MP4 video sample (a 1080p keyframe can be several MB).
static mut SAMPLE_BUF: [u8; 4 * 1024 * 1024] = [0; 4 * 1024 * 1024];
static mut AUDIO_SAMPLE_BUF: [u8; 256 * 1024] = [0; 256 * 1024];
static mut AVCC_BUF: [u8; 64 * 1024] = [0; 64 * 1024];
/// Embedded/folder picture bytes (capped; larger art is skipped).
static mut PICTURE_BUF: [u8; 1024 * 1024] = [0; 1024 * 1024];

fn mp3_dec() -> &'static mut Mp3Decoder {
    unsafe { (*core::ptr::addr_of_mut!(MP3_DEC)).assume_init_mut() }
}
fn flac_dec() -> &'static mut FlacDecoder {
    unsafe { (*core::ptr::addr_of_mut!(FLAC_DEC)).assume_init_mut() }
}
fn wav_dec() -> &'static mut WavDecoder {
    unsafe { (*core::ptr::addr_of_mut!(WAV_DEC)).assume_init_mut() }
}
fn aac_dec() -> &'static mut AacDecoder {
    unsafe { (*core::ptr::addr_of_mut!(AAC_DEC)).assume_init_mut() }
}
fn h264_dec() -> &'static mut H264Decoder {
    unsafe { (*core::ptr::addr_of_mut!(H264_DEC)).assume_init_mut() }
}

/// 64 KiB read-ahead cache over the FAT file. Decoders pull small
/// pieces (an MP3 frame is ~600 bytes); without this every pull was
/// an AHCI command and frame time exploded in emulation. Keyed by
/// (first_cluster, size, start) so track changes/seeks refill.
static mut READ_BUF: [u8; 65536] = [0; 65536];
static mut READ_BUF_KEY: (u8, u32, u64, u64, usize) = (0, 0, 0, 0, 0); // source,cluster,size,start,len

pub struct BufferedSource<'a> {
    vol: &'a mut Volume,
    handle: &'a mut FileHandle,
    source: u8,
}

impl ByteSource for BufferedSource<'_> {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        unsafe {
            let (source, cluster, size, start, len) = *core::ptr::addr_of!(READ_BUF_KEY);
            let pos = self.handle.pos;
            if source != self.source
                || cluster != self.handle.first_cluster
                || size != self.handle.size
                || pos < start
                || pos >= start + len as u64
            {
                // refill from current position (multi-sector AHCI reads)
                let cache = &mut *core::ptr::addr_of_mut!(READ_BUF);
                let mut done = 0usize;
                while done < cache.len() {
                    let n = self.vol.read_file(self.handle, &mut cache[done..]);
                    if n == 0 {
                        break;
                    }
                    done += n;
                }
                // rewind handle to the refill start; pos tracked logically
                self.handle.pos = pos;
                *core::ptr::addr_of_mut!(READ_BUF_KEY) =
                    (self.source, self.handle.first_cluster, self.handle.size, pos, done);
                if done == 0 {
                    return 0;
                }
            }
            let (_, _, _, start, len) = *core::ptr::addr_of!(READ_BUF_KEY);
            let offset = (self.handle.pos - start) as usize;
            let avail = len.saturating_sub(offset);
            let n = avail.min(buf.len());
            let cache = &*core::ptr::addr_of!(READ_BUF);
            buf[..n].copy_from_slice(&cache[offset..offset + n]);
            self.handle.pos += n as u64;
            n
        }
    }
    fn seek(&mut self, pos: u64) -> bool {
        if pos > self.handle.size {
            return false;
        }
        self.handle.pos = pos;
        true
    }
    fn len(&self) -> u64 {
        self.handle.size
    }
    fn pos(&self) -> u64 {
        self.handle.pos
    }
}

pub struct Player {
    disk_fs: Option<Volume>,
    usb_fs: Option<Volume>,
    /// Identity of the mounted USB stick, for hot-plug change checks.
    usb_key: Option<(u8, u8, u64, u32)>,
    pub disk_model: [u8; 41],
    pub disk_model_len: usize,
    pub usb_model: [u8; 41],
    pub usb_model_len: usize,
    pub disk_fs_name: &'static str,
    pub usb_fs_name: &'static str,
    pub tracks: [DirEntry; MAX_TRACKS],
    /// SOURCE_DISK / SOURCE_USB per track.
    pub track_source: [u8; MAX_TRACKS],
    pub meta: [TrackMeta; MAX_TRACKS],
    pub track_count: usize,
    /// Display order (indices into tracks), rebuilt on grouping change.
    pub order: [usize; MAX_TRACKS],
    pub grouping: Grouping,
    pub selected: usize, // position in order
    pub current: Option<usize>, // track index being decoded
    pub display_current: Option<usize>, // track index being heard
    pending_display: Option<(usize, u64)>, // (track, switch at played frames)
    pub playing: bool,
    pub repeat: Repeat,
    pub shuffle: bool,
    shuffle_order: [usize; MAX_TRACKS],
    rng_state: u32,
    kind: DecoderKind,
    handle: FileHandle,
    resampler: Resampler,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_or_bitrate: u32, // bits for WAV/FLAC, kbps for MP3
    pub format_name: &'static str,
    pub duration_sec: f32,
    base_position_sec: f32,
    pushed_frames: u64, // total frames pushed to ring (monotonic)
    track_pushed_frames: u64,
    eof_reached: bool,
    stop_when_drained: bool,
    pcm_in: [f32; 4096],
    pcm_out: [f32; 8192],
    pub jacket: [u32; JACKET_MAX * JACKET_MAX],
    pub jacket_w: usize,
    pub jacket_h: usize,
    pub jacket_track: Option<usize>,
    pub status: [u8; 96],
    pub status_len: usize,
    // ---- MP4 video state ----
    mp4: Option<Mp4>,
    mp4_has_audio: bool,
    mp4_has_video: bool,
    audio_cursor: SampleCursor,
    video_cursor: SampleCursor,
    audio_eof: bool,
    video_eof: bool,
    video_flushed: bool,
    peek_audio: Option<SampleInfo>,
    peek_video: Option<SampleInfo>,
    /// Presentation times of video samples fed to the decoder whose
    /// frames have not come out yet (B-frame reorder). The decoder
    /// emits in presentation order, so the smallest pending pts
    /// belongs to the next emitted frame.
    pending_pts: [f32; 32],
    pending_count: usize,
    /// Decoded RGB frames ready to show, ring of slots.
    pub video_frames: [[u32; VIDEO_W * VIDEO_H]; VIDEO_SLOTS],
    video_slot_pts: [f32; VIDEO_SLOTS],
    video_slot_dims: [(u16, u16); VIDEO_SLOTS],
    video_slot_valid: [bool; VIDEO_SLOTS],
    video_write_slot: usize,
    pub video_display_slot: Option<usize>,
    pub video_src_w: u32,
    pub video_src_h: u32,
    pub video_frames_decoded: u64,
    pub video_frames_dropped: u64,
    /// Wall-clock position for video-only files (no audio clock).
    video_clock_sec: f32,
    last_service_ms: u64,
    /// Frames before this pts are decoded but not shown (seek).
    video_discard_before: f32,
    audio_trim_frames: usize,
}

impl Player {
    /// # Safety
    /// `slot` must point to writable memory of `size_of::<Self>()`.
    pub unsafe fn init_at(slot: *mut Self) {
        core::ptr::write_bytes(slot as *mut u8, 0, core::mem::size_of::<Self>());
        let p = &mut *slot;
        p.grouping = Grouping::Folder;
        p.repeat = Repeat::All;
        p.rng_state = 0x2545_f491;
        p.resampler = Resampler::new();
        p.handle = FileHandle {
            first_cluster: 0,
            size: 0,
            pos: 0,
            cur_cluster: 0,
            cur_cluster_index: 0,
            no_fat_chain: false,
        };
        p.disk_fs_name = "";
        p.usb_fs_name = "";
        p.format_name = "";
        p.kind = DecoderKind::None;
        // Zeroed memory is not a valid None for every Option layout;
        // write the empty states explicitly.
        core::ptr::write(core::ptr::addr_of_mut!(p.disk_fs), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.usb_fs), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.usb_key), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.current), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.display_current), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.pending_display), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.jacket_track), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.mp4), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.peek_audio), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.peek_video), None);
        core::ptr::write(core::ptr::addr_of_mut!(p.video_display_slot), None);
        p.audio_cursor = SampleCursor::new();
        p.video_cursor = SampleCursor::new();
        for i in 0..MAX_TRACKS {
            p.order[i] = i;
            p.shuffle_order[i] = i;
        }
        // decoders
        Mp3Decoder::init_at(core::ptr::addr_of_mut!(MP3_DEC) as *mut Mp3Decoder);
        core::ptr::addr_of_mut!(WAV_DEC).write(core::mem::MaybeUninit::new(WavDecoder::new()));
        core::ptr::addr_of_mut!(AAC_DEC).write(core::mem::MaybeUninit::new(AacDecoder::new()));
        // H264Decoder holds multi-MB frame buffers: initialise in
        // place without building it on the stack.
        let h264_slot = core::ptr::addr_of_mut!(H264_DEC) as *mut H264Decoder;
        H264Decoder::init_at(h264_slot);
    }

    pub fn status_str(&self) -> &str {
        core::str::from_utf8(&self.status[..self.status_len]).unwrap_or("")
    }

    fn set_status(&mut self, text: &str) {
        let n = text.len().min(95);
        self.status[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.status_len = n;
    }

    pub fn disk_track_count(&self) -> usize {
        self.track_source[..self.track_count]
            .iter()
            .filter(|&&src| src == SOURCE_DISK)
            .count()
    }

    pub fn usb_track_count(&self) -> usize {
        self.track_source[..self.track_count]
            .iter()
            .filter(|&&src| src == SOURCE_USB)
            .count()
    }

    pub fn usb_present(&self) -> bool {
        self.usb_fs.is_some()
    }

    /// Scan AHCI disks (keep the volume with the most audio tracks,
    /// so the boot ESP cannot shadow the music), then merge in any
    /// USB memory stick already plugged in.
    pub fn init_storage(&mut self, dma: usize) -> bool {
        let mut best_count = 0usize;
        let mut any_disk = false;
        let mut any_volume = false;
        for nth in 0..6 {
            let disk = match AhciDisk::init_nth(dma, nth) {
                Some(d) => d,
                None => break,
            };
            any_disk = true;
            let model = disk.model;
            let model_len = disk.model_len;
            let mut volume = match mount_volume(AnyDisk::Ahci(disk)) {
                Some(volume) => volume,
                None => continue,
            };
            any_volume = true;
            let mut all = [DirEntry::empty(); 256];
            let total = volume.list_files(&mut all, 4);
            let count = all.iter().take(total).filter(|e| is_audio(e)).count();
            serial::log_fmt(format_args!(
                "[hibiki-os] disk {} {} files={} audio={}\n",
                nth,
                volume.name(),
                total,
                count
            ));
            if count > best_count || (count == best_count && self.disk_fs.is_none()) {
                best_count = count;
                self.disk_fs_name = volume.name();
                self.disk_model = model;
                self.disk_model_len = model_len;
                let mut kept = 0usize;
                for entry in all.iter().take(total) {
                    if kept >= MAX_TRACKS {
                        break;
                    }
                    if is_audio(entry) {
                        self.tracks[kept] = *entry;
                        self.track_source[kept] = SOURCE_DISK;
                        kept += 1;
                        serial::log_fmt(format_args!(
                            "[hibiki-os] track {} {}\n",
                            kept - 1,
                            entry.path_str()
                        ));
                    }
                }
                self.track_count = kept;
                self.disk_fs = Some(volume);
                if count >= MAX_TRACKS {
                    break;
                }
            }
        }
        if !any_disk {
            serial::log("[hibiki-os] no AHCI disk\n");
        } else if !any_volume {
            serial::log("[hibiki-os] no FAT/exFAT volume on AHCI\n");
        }
        self.scan_tags_range(0, self.track_count);
        // USB memory stick plugged in at boot joins the library.
        let usb_added = self.mount_best_usb();
        if usb_added > 0 {
            serial::log_fmt(format_args!(
                "[hibiki-os] usb library merged: {} usb tracks, {} total\n",
                usb_added, self.track_count
            ));
        }
        self.rebuild_order();
        if self.track_count == 0 {
            self.set_status("曲がありません。USBメモリかmusicに曲を入れてください");
        } else {
            self.set_status("");
        }
        self.track_count > 0
    }

    /// Mount the plugged-in USB stick with the most audio tracks and
    /// append its tracks to the library. Returns tracks added.
    /// Caller must have removed any previous USB tracks first.
    fn mount_best_usb(&mut self) -> usize {
        let Some(xhci) = xhci::global() else {
            return 0;
        };
        let mut volumes = [StorageInfo {
            device_index: 0,
            port: 0,
            lun: 0,
            sector_size: 512,
            sector_count: 0,
            vendor: [0; 8],
            product: [0; 16],
        }; 8];
        let volume_count = xhci.storage_volumes(&mut volumes);
        let mut best: Option<(Volume, StorageInfo, [DirEntry; 256], usize, usize)> = None;
        for info in volumes.iter().take(volume_count) {
            let mut volume = match mount_volume(AnyDisk::Usb(UsbDisk::new(*info))) {
                Some(volume) => volume,
                None => {
                    serial::log_fmt(format_args!(
                        "[hibiki-os] usb port {} lun {}: no FAT/exFAT volume\n",
                        info.port, info.lun
                    ));
                    continue;
                }
            };
            let mut all = [DirEntry::empty(); 256];
            let total = volume.list_files(&mut all, 4);
            let audio = all.iter().take(total).filter(|e| is_audio(e)).count();
            let mut label = [0u8; 41];
            let label_len = info.label(&mut label);
            serial::log_fmt(format_args!(
                "[hibiki-os] usb volume port={} lun={} fs={} files={} audio={} label={}\n",
                info.port,
                info.lun,
                volume.name(),
                total,
                audio,
                core::str::from_utf8(&label[..label_len]).unwrap_or("")
            ));
            let better = match &best {
                None => true,
                Some((_, _, _, _, best_audio)) => audio > *best_audio,
            };
            if better {
                best = Some((volume, *info, all, total, audio));
            }
        }
        let Some((volume, info, all, total, _audio)) = best else {
            return 0;
        };
        self.usb_fs_name = volume.name();
        self.usb_key = Some(info.key());
        self.usb_model_len = info.label(&mut self.usb_model);
        self.usb_fs = Some(volume);
        let start = self.track_count;
        let mut kept = start;
        for entry in all.iter().take(total) {
            if kept >= MAX_TRACKS {
                break;
            }
            if is_audio(entry) {
                self.tracks[kept] = *entry;
                self.track_source[kept] = SOURCE_USB;
                kept += 1;
                serial::log_fmt(format_args!(
                    "[hibiki-os] usb track {} {}\n",
                    kept - 1,
                    entry.path_str()
                ));
            }
        }
        self.track_count = kept;
        self.scan_tags_range(start, kept);
        kept - start
    }

    /// Hot-plug: a USB stick was inserted or removed. Rebuild the USB
    /// part of the library, preserving playback of disk tracks and
    /// stopping gracefully when the playing stick disappears.
    pub fn rescan_usb(&mut self, synth: &mut Synth) {
        let old_key = self.usb_key;
        let old_usb_tracks = self.usb_track_count();
        // Identities to restore after indices shift.
        let identity = |player: &Player, track: Option<usize>| {
            track.map(|t| (player.track_source[t], player.tracks[t]))
        };
        let current_id = identity(self, self.current);
        let display_id = identity(self, self.display_current);
        let selected_id = if self.track_count > 0 {
            identity(self, Some(self.order[self.selected.min(self.track_count - 1)]))
        } else {
            None
        };
        let pending_id = self.pending_display.map(|(t, at)| {
            ((self.track_source[t], self.tracks[t]), at)
        });
        let was_playing_usb = matches!(current_id, Some((SOURCE_USB, _)));

        // Compact: keep disk tracks (with their metadata), drop USB.
        let mut kept = 0usize;
        for i in 0..self.track_count {
            if self.track_source[i] == SOURCE_DISK {
                if kept != i {
                    self.tracks[kept] = self.tracks[i];
                    self.meta[kept] = self.meta[i];
                    self.track_source[kept] = SOURCE_DISK;
                }
                kept += 1;
            }
        }
        self.track_count = kept;
        self.usb_fs = None;
        self.usb_key = None;
        self.usb_fs_name = "";
        self.usb_model_len = 0;

        let added = self.mount_best_usb();
        self.rebuild_order();
        if self.shuffle {
            self.reshuffle();
        }

        let find = |player: &Player, id: Option<(u8, DirEntry)>| -> Option<usize> {
            let (source, entry) = id?;
            (0..player.track_count).find(|&i| {
                player.track_source[i] == source
                    && player.tracks[i].path_str() == entry.path_str()
                    && player.tracks[i].size == entry.size
            })
        };
        self.current = find(self, current_id);
        self.display_current = find(self, display_id);
        self.pending_display = pending_id.and_then(|(id, at)| find(self, Some(id)).map(|t| (t, at)));
        if let Some(selected_track) = find(self, selected_id) {
            for pos in 0..self.track_count {
                if self.order[pos] == selected_track {
                    self.selected = pos;
                    break;
                }
            }
        }
        if self.selected >= self.track_count && self.track_count > 0 {
            self.selected = self.track_count - 1;
        }

        let same_stick = old_key.is_some() && old_key == self.usb_key;
        if was_playing_usb && (self.current.is_none() || !same_stick) {
            // The stick being played is gone (or swapped): stop
            // quietly and say so, never freeze or keep decoding air.
            self.playing = false;
            self.current = None;
            self.display_current = None;
            self.pending_display = None;
            self.kind = DecoderKind::None;
            self.eof_reached = false;
            self.stop_when_drained = false;
            self.jacket_w = 0;
            self.jacket_h = 0;
            self.jacket_track = None;
            self.video_display_slot = None;
            self.video_slot_valid = [false; VIDEO_SLOTS];
            self.mp4_has_video = false;
            self.mp4_has_audio = false;
            synth.clear_file();
            self.set_status("USBメモリが抜かれました。再生を止めました");
            serial::log("[hibiki-os] usb removed during playback: stopped\n");
        } else if added > 0 && !same_stick {
            self.set_status("USBメモリの曲を読み込みました");
        } else if self.usb_present() && added == 0 && !same_stick {
            self.set_status("USBメモリに曲が見つかりません");
        } else if old_usb_tracks > 0 && added == 0 {
            self.set_status("USBメモリが抜かれました");
        }
        serial::log_fmt(format_args!(
            "[hibiki-os] usb rescan: usb_tracks={} total={} present={}\n",
            self.usb_track_count(),
            self.track_count,
            self.usb_present() as u8
        ));
    }

    fn scan_tags_range(&mut self, start: usize, end: usize) {
        for i in start..end.min(self.track_count) {
            let entry = self.tracks[i];
            let source = self.track_source[i];
            let mut meta = TrackMeta::empty();
            // default title from file name without extension
            let name = entry.name_str();
            let stem = match name.rfind('.') {
                Some(dot) => &name[..dot],
                None => name,
            };
            set_tag(&mut meta.title, &mut meta.title_len, stem);
            if let Some(vol) = if source == SOURCE_USB {
                    self.usb_fs.as_mut()
                } else {
                    self.disk_fs.as_mut()
                } {
                let mut handle = FileHandle::new(&entry);
                let mut src = BufferedSource { vol, handle: &mut handle, source };
                if entry.extension_is("mp3") {
                    meta.format = "MP3";
                    if mp3_dec().open(&mut src).is_ok() {
                        apply_tags(&mut meta, &mp3_dec().tags);
                        meta.duration_sec = mp3_dec().duration_seconds();
                    }
                } else if entry.extension_is("flac") {
                    meta.format = "FLAC";
                    match FlacDecoder::open(&mut src) {
                        Ok(dec) => {
                            unsafe {
                                core::ptr::addr_of_mut!(FLAC_DEC)
                                    .write(core::mem::MaybeUninit::new(dec));
                            }
                            apply_tags(&mut meta, flac_dec().tags());
                            if flac_dec().sample_rate() > 0 {
                                meta.duration_sec = flac_dec().total_samples() as f32
                                    / flac_dec().sample_rate() as f32;
                            }
                        }
                        Err(_) => {}
                    }
                } else if entry.extension_is("wav") {
                    meta.format = "WAV";
                    if wav_dec().open(&mut src).is_ok() {
                        apply_tags(&mut meta, &wav_dec().tags);
                        meta.duration_sec = wav_dec().duration_seconds();
                    }
                } else if entry.extension_is("mp4") || entry.extension_is("m4v") {
                    meta.format = "MP4";
                    if let Ok(mp4) = Mp4::parse(&mut src) {
                        apply_tags(&mut meta, &mp4.tags);
                        meta.duration_sec = mp4.duration_sec;
                        meta.has_video = mp4
                            .video
                            .map(|v| v.codec_is(b"avc1") || v.codec_is(b"avc3"))
                            .unwrap_or(false);
                    }
                }
            }
            self.meta[i] = meta;
        }
    }

    pub fn rebuild_order(&mut self) {
        for i in 0..self.track_count {
            self.order[i] = i;
        }
        // insertion sort by grouping key then path
        for i in 1..self.track_count {
            let mut j = i;
            while j > 0 && self.order_key(self.order[j - 1]) > self.order_key(self.order[j]) {
                self.order.swap(j - 1, j);
                j -= 1;
            }
        }
        if self.selected >= self.track_count && self.track_count > 0 {
            self.selected = self.track_count - 1;
        }
    }

    fn order_key(&self, track: usize) -> (&str, &str) {
        match self.grouping {
            Grouping::Folder => (folder_of(self.tracks[track].path_str()), self.tracks[track].path_str()),
            Grouping::Album => (self.meta[track].album_str(), self.meta[track].title_str()),
            Grouping::Artist => (self.meta[track].artist_str(), self.meta[track].title_str()),
            Grouping::All => ("", self.meta[track].title_str()),
        }
    }

    pub fn group_label(&self, track: usize) -> &str {
        match self.grouping {
            Grouping::Folder => {
                let f = folder_of(self.tracks[track].path_str());
                if f.is_empty() { "ルート" } else { f }
            }
            Grouping::Album => {
                let a = self.meta[track].album_str();
                if a.is_empty() { "アルバム不明" } else { a }
            }
            Grouping::Artist => {
                let a = self.meta[track].artist_str();
                if a.is_empty() { "アーティスト不明" } else { a }
            }
            Grouping::All => "すべての曲",
        }
    }

    fn next_random(&mut self) -> u32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        x
    }

    fn reshuffle(&mut self) {
        for i in 0..self.track_count {
            self.shuffle_order[i] = i;
        }
        for i in (1..self.track_count).rev() {
            let j = (self.next_random() as usize) % (i + 1);
            self.shuffle_order.swap(i, j);
        }
    }

    /// Open a track for decoding. Does not clear the PCM ring
    /// (gapless); callers clear when they want an immediate switch.
    fn open_track(&mut self, track: usize) -> bool {
        let entry = self.tracks[track];
        let source = self.track_source[track];
        self.handle = FileHandle::new(&entry);
        let vol = match if source == SOURCE_USB {
            self.usb_fs.as_mut()
        } else {
            self.disk_fs.as_mut()
        } {
            Some(vol) => vol,
            None => return false,
        };
        let mut src = BufferedSource { vol, handle: &mut self.handle, source };
        let ok = if entry.extension_is("mp3") {
            self.kind = DecoderKind::Mp3;
            self.format_name = "MP3";
            match mp3_dec().open(&mut src) {
                Ok(()) => {
                    self.sample_rate = mp3_dec().sample_rate();
                    self.channels = mp3_dec().channels();
                    self.bits_or_bitrate = mp3_dec().bitrate_kbps;
                    self.duration_sec = mp3_dec().duration_seconds();
                    true
                }
                Err(e) => {
                    serial::log_fmt(format_args!("[hibiki-os] mp3 open failed: {}\n", e));
                    false
                }
            }
        } else if entry.extension_is("flac") {
            self.kind = DecoderKind::Flac;
            self.format_name = "FLAC";
            match FlacDecoder::open(&mut src) {
                Ok(dec) => {
                    unsafe {
                        core::ptr::addr_of_mut!(FLAC_DEC).write(core::mem::MaybeUninit::new(dec));
                    }
                    self.sample_rate = flac_dec().sample_rate();
                    self.channels = flac_dec().channels();
                    self.bits_or_bitrate = flac_dec().bits_per_sample();
                    self.duration_sec = if self.sample_rate > 0 {
                        flac_dec().total_samples() as f32 / self.sample_rate as f32
                    } else {
                        0.0
                    };
                    true
                }
                Err(e) => {
                    serial::log_fmt(format_args!("[hibiki-os] flac open failed: {}\n", e));
                    false
                }
            }
        } else if entry.extension_is("mp4") || entry.extension_is("m4v") {
            self.kind = DecoderKind::Mp4;
            self.format_name = "MP4";
            match Mp4::parse(&mut src) {
                Ok(mp4) => {
                    let video_ok = mp4
                        .video
                        .map(|v| v.codec_is(b"avc1") || v.codec_is(b"avc3"))
                        .unwrap_or(false);
                    let audio_ok = mp4
                        .audio
                        .map(|a| a.codec_is(b"mp4a") && a.asc_len > 0)
                        .unwrap_or(false);
                    let mut configured_video = false;
                    let mut configured_audio = false;
                    if video_ok {
                        let v = mp4.video.unwrap();
                        let len = (v.codec_config_len as usize).min(64 * 1024);
                        let buf = unsafe { &mut *core::ptr::addr_of_mut!(AVCC_BUF) };
                        if len > 0
                            && src.seek(v.codec_config_offset)
                            && src.read_exact(&mut buf[..len])
                        {
                            match h264_dec().configure(&buf[..len]) {
                                Ok(()) => {
                                    configured_video = true;
                                    self.video_src_w = h264_dec().width().max(v.width);
                                    self.video_src_h = h264_dec().height().max(v.height);
                                }
                                Err(e) => {
                                    serial::log_fmt(format_args!(
                                        "[hibiki-os] h264 configure failed: {}\n",
                                        e
                                    ));
                                }
                            }
                        }
                    }
                    if audio_ok {
                        let a = mp4.audio.unwrap();
                        match aac_dec().configure(&a.asc[..a.asc_len]) {
                            Ok(()) => {
                                configured_audio = true;
                                self.sample_rate = aac_dec().sample_rate();
                                self.channels = aac_dec().channels();
                            }
                            Err(e) => {
                                serial::log_fmt(format_args!(
                                    "[hibiki-os] aac configure failed: {}\n",
                                    e
                                ));
                            }
                        }
                    }
                    if !configured_video && !configured_audio {
                        write_status(&mut self.status, &mut self.status_len, "この動画は再生できません");
                        serial::log("[hibiki-os] mp4: no supported video/audio track\n");
                        false
                    } else {
                        if !configured_audio {
                            self.sample_rate = 48_000;
                            self.channels = 2;
                        }
                        self.bits_or_bitrate = 0;
                        self.duration_sec = mp4.duration_sec;
                        let had_video_track = mp4.video.is_some();
                        let had_audio_track = mp4.audio.is_some();
                        self.mp4_has_video = configured_video;
                        self.mp4_has_audio = configured_audio;
                        self.mp4 = Some(mp4);
                        self.audio_cursor = SampleCursor::new();
                        self.video_cursor = SampleCursor::new();
                        self.audio_eof = !configured_audio;
                        self.video_eof = !configured_video;
                        self.video_flushed = false;
                        self.peek_audio = None;
                        self.peek_video = None;
                        self.pending_count = 0;
                        self.video_slot_valid = [false; VIDEO_SLOTS];
                        self.video_write_slot = 0;
                        self.video_display_slot = None;
                        self.video_frames_decoded = 0;
                        self.video_frames_dropped = 0;
                        self.video_clock_sec = 0.0;
                        self.video_discard_before = 0.0;
                        self.audio_trim_frames = 0;
                        if had_video_track && !configured_video {
                            write_status(&mut self.status, &mut self.status_len, "映像は出ませんが、音だけ再生します");
                        } else if had_audio_track && !configured_audio {
                            write_status(&mut self.status, &mut self.status_len, "音は出ませんが、映像だけ再生します");
                        } else {
                            write_status(&mut self.status, &mut self.status_len, "");
                        }
                        serial::log_fmt(format_args!(
                            "[hibiki-os] mp4 open video={} {}x{} audio={} {}Hz\n",
                            configured_video as u8,
                            self.video_src_w,
                            self.video_src_h,
                            configured_audio as u8,
                            self.sample_rate
                        ));
                        true
                    }
                }
                Err(e) => {
                    serial::log_fmt(format_args!("[hibiki-os] mp4 open failed: {}\n", e));
                    write_status(&mut self.status, &mut self.status_len, "この動画は再生できません");
                    false
                }
            }
        } else {
            self.kind = DecoderKind::Wav;
            self.format_name = "WAV";
            match wav_dec().open(&mut src) {
                Ok(()) => {
                    self.sample_rate = wav_dec().sample_rate();
                    self.channels = wav_dec().channels();
                    self.bits_or_bitrate = wav_dec().bits_per_sample();
                    self.duration_sec = wav_dec().duration_seconds();
                    true
                }
                Err(e) => {
                    serial::log_fmt(format_args!("[hibiki-os] wav open failed: {}\n", e));
                    false
                }
            }
        };
        if ok {
            self.current = Some(track);
            self.eof_reached = false;
            self.stop_when_drained = false;
            self.base_position_sec = 0.0;
            self.track_pushed_frames = 0;
            self.resampler.reset(self.sample_rate, 48_000);
            serial::log_fmt(format_args!(
                "[hibiki-os] open track {} {} {}Hz ch{} dur={:.1}s\n",
                track, self.format_name, self.sample_rate, self.channels, self.duration_sec
            ));
        }
        ok
    }

    /// Start playing a track immediately (ring cleared).
    pub fn play_track(&mut self, track: usize, synth: &mut Synth) {
        if track >= self.track_count {
            return;
        }
        synth.clear_file();
        if self.open_track(track) {
            self.display_current = Some(track);
            self.pending_display = None;
            self.playing = true;
            self.load_jacket(track);
            self.sync_selection_to_current();
        } else {
            self.playing = false;
            self.current = None;
            self.display_current = Some(track);
            self.pending_display = None;
            self.video_display_slot = None;
            self.sync_selection_to_current();
        }
    }

    pub fn video_slot_dims_pub(&self, slot: usize) -> (i32, i32) {
        let (w, h) = self.video_slot_dims[slot.min(VIDEO_SLOTS - 1)];
        (w as i32, h as i32)
    }

    /// The track on screen is a video whose picture should show.
    pub fn display_is_video(&self) -> bool {
        if self.pending_display.is_some() {
            return false;
        }
        match self.display_current {
            Some(track) => {
                self.meta[track].has_video
                    && self.kind == DecoderKind::Mp4
                    && self.mp4_has_video
            }
            None => false,
        }
    }

    fn sync_selection_to_current(&mut self) {
        if let Some(cur) = self.current {
            for i in 0..self.track_count {
                if self.order[i] == cur {
                    self.selected = i;
                    break;
                }
            }
        }
    }

    pub fn toggle_play(&mut self, synth: &mut Synth) {
        if self.current.is_none() {
            if self.track_count > 0 {
                let track = self.order[self.selected.min(self.track_count - 1)];
                self.play_track(track, synth);
            }
            return;
        }
        self.playing = !self.playing;
    }

    fn next_track_index(&mut self, manual: bool) -> Option<usize> {
        if self.track_count == 0 {
            return None;
        }
        let cur = self.current?;
        if self.repeat == Repeat::One && !manual {
            return Some(cur);
        }
        if self.shuffle {
            // position of cur in shuffle order
            let mut pos = 0usize;
            for i in 0..self.track_count {
                if self.shuffle_order[i] == cur {
                    pos = i;
                    break;
                }
            }
            if pos + 1 < self.track_count {
                return Some(self.shuffle_order[pos + 1]);
            }
            if self.repeat == Repeat::All || manual {
                self.reshuffle();
                return Some(self.shuffle_order[0]);
            }
            return None;
        }
        // follow display order
        let mut pos = 0usize;
        for i in 0..self.track_count {
            if self.order[i] == cur {
                pos = i;
                break;
            }
        }
        if pos + 1 < self.track_count {
            Some(self.order[pos + 1])
        } else if self.repeat == Repeat::All || manual {
            Some(self.order[0])
        } else {
            None
        }
    }

    pub fn next(&mut self, synth: &mut Synth, manual: bool) {
        if manual {
            synth.clear_file();
        }
        // Skip tracks that cannot play (e.g. an MP4 with an
        // unsupported codec) instead of stopping dead.
        for _ in 0..self.track_count.max(1) {
            match self.next_track_index(manual) {
                Some(track) => {
                    let switch_at = self.pushed_frames;
                    // next_track_index walks from self.current; park
                    // it on the candidate so a failure advances.
                    let previous = self.current;
                    self.current = Some(track);
                    if self.open_track(track) {
                        if manual {
                            self.display_current = Some(track);
                            self.pending_display = None;
                            self.load_jacket(track);
                            self.sync_selection_to_current();
                        } else {
                            self.pending_display = Some((track, switch_at));
                        }
                        self.playing = true;
                        return;
                    }
                    if previous == Some(track) {
                        break;
                    }
                }
                None => break,
            }
        }
        self.stop_when_drained = true;
        self.eof_reached = true;
        if manual {
            self.playing = false;
        }
    }

    pub fn prev(&mut self, synth: &mut Synth) {
        // restart if >3s in, else previous track
        if self.position_seconds(synth) > 3.0 {
            if let Some(cur) = self.current {
                self.play_track(cur, synth);
            }
            return;
        }
        if self.track_count == 0 {
            return;
        }
        let cur = self.current.unwrap_or(0);
        let mut pos = 0usize;
        for i in 0..self.track_count {
            if self.order[i] == cur {
                pos = i;
                break;
            }
        }
        let prev = if pos > 0 {
            self.order[pos - 1]
        } else {
            self.order[self.track_count - 1]
        };
        self.play_track(prev, synth);
    }

    pub fn seek_relative(&mut self, synth: &mut Synth, delta_sec: f32) {
        let target = (self.position_seconds(synth) + delta_sec).max(0.0);
        self.seek_to(synth, target);
    }

    pub fn seek_to(&mut self, synth: &mut Synth, seconds: f32) {
        let source = self.current.map(|t| self.track_source[t]).unwrap_or(SOURCE_DISK);
        let vol = match if source == SOURCE_USB {
            self.usb_fs.as_mut()
        } else {
            self.disk_fs.as_mut()
        } {
            Some(vol) => vol,
            None => return,
        };
        let mut src = BufferedSource { vol, handle: &mut self.handle, source };
        let ok = match self.kind {
            DecoderKind::Mp3 => mp3_dec().seek_to_seconds(&mut src, seconds),
            DecoderKind::Flac => {
                let sample = (seconds * self.sample_rate as f32) as u64;
                flac_dec().seek_to_sample(&mut src, sample)
            }
            DecoderKind::Wav => wav_dec().seek_to_seconds(&mut src, seconds),
            DecoderKind::Mp4 => {
                // Video: jump to the keyframe at/before the target
                // and decode forward, discarding pictures before the
                // target. Audio: first sample at/after the target.
                let Some(mp4) = self.mp4.as_ref() else {
                    return;
                };
                let movie_ts = mp4.movie_timescale;
                if self.mp4_has_video {
                    if let Some(video) = mp4.video {
                        let (index, _pts) =
                            find_sync_sample(&mut src, &video, movie_ts, seconds);
                        self.video_cursor.seek_to(&mut src, &video, movie_ts, index);
                    }
                    h264_dec().reset();
                }
                if self.mp4_has_audio {
                    if let Some(audio) = mp4.audio {
                        let index = find_sample_at(&mut src, &audio, movie_ts, seconds);
                        self.audio_cursor.seek_to(&mut src, &audio, movie_ts, index);
                    }
                    aac_dec().reset();
                }
                self.audio_eof = !self.mp4_has_audio;
                self.video_eof = !self.mp4_has_video;
                self.video_flushed = false;
                self.peek_audio = None;
                self.peek_video = None;
                self.pending_count = 0;
                self.video_slot_valid = [false; VIDEO_SLOTS];
                self.video_display_slot = None;
                self.video_discard_before = seconds;
                self.video_clock_sec = 0.0;
                self.audio_trim_frames = 0;
                true
            }
            DecoderKind::None => false,
        };
        if ok {
            synth.clear_file();
            self.resampler.reset(self.sample_rate, 48_000);
            self.base_position_sec = seconds;
            self.track_pushed_frames = 0;
            self.eof_reached = false;
            self.stop_when_drained = false;
            self.pending_display = None;
            if let Some(cur) = self.current {
                self.display_current = Some(cur);
            }
        }
    }

    pub fn position_seconds(&self, synth: &Synth) -> f32 {
        if self.kind == DecoderKind::Mp4 && !self.mp4_has_audio {
            return (self.base_position_sec + self.video_clock_sec).max(0.0);
        }
        let buffered = synth.file_buffered_frames() as f32 / 48_000.0;
        let pushed = self.track_pushed_frames as f32 / 48_000.0;
        (self.base_position_sec + pushed - buffered).max(0.0)
    }

    /// Decode ahead into the synth ring. `max_chunks` bounds work per
    /// UI frame so animation stays smooth.
    pub fn service(&mut self, synth: &mut Synth, max_chunks: usize, now_ms: u64) {
        // pending display switch (gapless): when played frames pass
        // the switch point, the new track is what is heard.
        if let Some((track, switch_at)) = self.pending_display {
            let played = self.pushed_frames - synth.file_buffered_frames() as u64;
            if played >= switch_at {
                self.display_current = Some(track);
                self.pending_display = None;
                self.load_jacket(track);
                self.sync_selection_to_current();
            }
        }
        if !self.playing || self.current.is_none() {
            return;
        }
        if self.stop_when_drained {
            if synth.file_buffered_frames() == 0 {
                self.playing = false;
                self.stop_when_drained = false;
            }
            return;
        }
        if self.kind == DecoderKind::Mp4 {
            self.service_mp4(synth, max_chunks, now_ms);
            return;
        }
        let target = 48_000usize; // keep ~1s buffered
        let mut chunks = 0usize;
        while synth.file_buffered_frames() < target && chunks < max_chunks {
            chunks += 1;
            if self.eof_reached {
                self.next(synth, false);
                if self.stop_when_drained {
                    break;
                }
                continue;
            }
            let source = self.current.map(|t| self.track_source[t]).unwrap_or(SOURCE_DISK);
            let vol = match if source == SOURCE_USB {
                self.usb_fs.as_mut()
            } else {
                self.disk_fs.as_mut()
            } {
                Some(vol) => vol,
                None => return,
            };
            let mut src = BufferedSource { vol, handle: &mut self.handle, source };
            let n = match self.kind {
                DecoderKind::Mp3 => mp3_dec().decode(&mut src, &mut self.pcm_in),
                DecoderKind::Flac => flac_dec().decode(&mut src, &mut self.pcm_in),
                DecoderKind::Wav => wav_dec().decode(&mut src, &mut self.pcm_in),
                DecoderKind::Mp4 | DecoderKind::None => 0,
            };
            if n == 0 {
                self.eof_reached = true;
                continue;
            }
            // resample into ring (may need multiple passes)
            let mut consumed = 0usize;
            while consumed < n {
                let (c, w) = self
                    .resampler
                    .process(&self.pcm_in[consumed * 2..n * 2], &mut self.pcm_out, false);
                if w > 0 {
                    let pushed = synth.push_file(&self.pcm_out[..w * 2]);
                    self.pushed_frames += pushed as u64;
                    self.track_pushed_frames += pushed as u64;
                    if pushed < w {
                        // ring full; drop the rest of this chunk
                        break;
                    }
                }
                consumed += c;
                if c == 0 && w == 0 {
                    break;
                }
            }
        }
    }

    /// MP4 playback service: audio is the master clock. Fill the PCM
    /// ring first (sound never starves for picture), then decode
    /// video samples whose presentation time is near, converting
    /// frames into the slot ring. Late frames are dropped at the
    /// conversion stage; decoding itself always runs in order.
    fn service_mp4(&mut self, synth: &mut Synth, max_chunks: usize, now_ms: u64) {
        // Video-only clock.
        if self.last_service_ms != 0 && now_ms > self.last_service_ms {
            let dt = (now_ms - self.last_service_ms) as f32 / 1000.0;
            if dt < 1.0 {
                self.video_clock_sec += dt;
            }
        }
        self.last_service_ms = now_ms;
        let position = self.position_seconds(synth);

        // Present the newest queued frame whose time has come.
        for _ in 0..VIDEO_SLOTS {
            let mut best: Option<usize> = None;
            for slot in 0..VIDEO_SLOTS {
                if self.video_slot_valid[slot]
                    && Some(slot) != self.video_display_slot
                    && self.video_slot_pts[slot] <= position + 0.04
                {
                    if best.map(|b| self.video_slot_pts[slot] > self.video_slot_pts[b]).unwrap_or(true) {
                        best = Some(slot);
                    }
                }
            }
            match best {
                Some(slot) => {
                    if let Some(old) = self.video_display_slot {
                        self.video_slot_valid[old] = false;
                    }
                    self.video_display_slot = Some(slot);
                }
                None => break,
            }
        }

        let Some(mp4) = self.mp4.as_ref() else {
            return;
        };
        let movie_ts = mp4.movie_timescale;
        let audio_track = mp4.audio;
        let video_track = mp4.video;
        // Separate budgets: audio must never starve, but it must
        // not eat the video budget either (in slow emulation the
        // shared budget meant the picture never appeared).
        let mut audio_budget = max_chunks.max(1) * 32;
        let mut budget = 1usize; // video samples per call

        // ---- audio first ----
        if self.mp4_has_audio && !self.audio_eof {
            if let Some(track) = audio_track {
                while synth.file_buffered_frames() < 38_400 && audio_budget > 0 {
                    audio_budget -= 1;
                    let source = self.current.map(|t| self.track_source[t]).unwrap_or(SOURCE_DISK);
                    let vol = match if source == SOURCE_USB {
                        self.usb_fs.as_mut()
                    } else {
                        self.disk_fs.as_mut()
                    } {
                        Some(vol) => vol,
                        None => return,
                    };
                    let mut src = BufferedSource { vol, handle: &mut self.handle, source };
                    let info = match self.peek_audio.take() {
                        Some(info) => Some(info),
                        None => self.audio_cursor.next(&mut src, &track, movie_ts),
                    };
                    let Some(info) = info else {
                        self.audio_eof = true;
                        break;
                    };
                    if info.size as usize > 256 * 1024 {
                        continue;
                    }
                    let buf = unsafe { &mut *core::ptr::addr_of_mut!(AUDIO_SAMPLE_BUF) };
                    if !src.seek(info.offset) || !src.read_exact(&mut buf[..info.size as usize]) {
                        self.audio_eof = true;
                        break;
                    }
                    // AAC priming: samples before time zero are trimmed.
                    if info.pts_sec < self.base_position_sec && self.track_pushed_frames == 0 {
                        let trim = ((self.base_position_sec - info.pts_sec)
                            * self.sample_rate as f32) as usize;
                        self.audio_trim_frames = trim.min(2048);
                    }
                    match aac_dec().decode_frame(&buf[..info.size as usize], &mut self.pcm_in) {
                        Ok(frames) => {
                            let skip = self.audio_trim_frames.min(frames);
                            self.audio_trim_frames -= skip;
                            let usable = frames - skip;
                            if usable == 0 {
                                continue;
                            }
                            // pcm_in holds at most 2048 frames; resample.
                            let mut consumed = 0usize;
                            while consumed < usable {
                                let (c, w) = self.resampler.process(
                                    &self.pcm_in[(skip + consumed) * 2..(skip + usable) * 2],
                                    &mut self.pcm_out,
                                    false,
                                );
                                if w > 0 {
                                    let pushed = synth.push_file(&self.pcm_out[..w * 2]);
                                    self.pushed_frames += pushed as u64;
                                    self.track_pushed_frames += pushed as u64;
                                    if pushed < w {
                                        break;
                                    }
                                }
                                consumed += c;
                                if c == 0 && w == 0 {
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            serial::log_fmt(format_args!("[hibiki-os] aac decode error: {}\n", e));
                        }
                    }
                }
            }
        }

        // ---- video ----
        if self.mp4_has_video && !self.video_flushed {
            if let Some(track) = video_track {
                let mut frames_this_call = 0usize;
                while budget > 0 && frames_this_call < 3 {
                    // Stop when the slot ring is full of future frames.
                    let queued = self
                        .video_slot_valid
                        .iter()
                        .filter(|&&valid| valid)
                        .count();
                    if queued >= VIDEO_SLOTS - 1 {
                        break;
                    }
                    let source = self.current.map(|t| self.track_source[t]).unwrap_or(SOURCE_DISK);
                    let vol = match if source == SOURCE_USB {
                        self.usb_fs.as_mut()
                    } else {
                        self.disk_fs.as_mut()
                    } {
                        Some(vol) => vol,
                        None => return,
                    };
                    let mut src = BufferedSource { vol, handle: &mut self.handle, source };
                    if self.peek_video.is_none() && !self.video_eof {
                        self.peek_video = self.video_cursor.next(&mut src, &track, movie_ts);
                        if self.peek_video.is_none() {
                            self.video_eof = true;
                        }
                    }
                    if self.video_eof {
                        drop(src);
                        // Drain the reorder buffer.
                        match h264_dec().flush() {
                            Some(_info) => {
                                budget -= 1;
                                frames_this_call += 1;
                                self.accept_video_frame(position);
                                continue;
                            }
                            None => {
                                self.video_flushed = true;
                                break;
                            }
                        }
                    }
                    let info = self.peek_video.unwrap();
                    // Decode a little ahead of the audio clock only.
                    if info.pts_sec > position + 1.5 && self.video_frames_decoded > 0 {
                        break;
                    }
                    // Far behind (slow emulation): jump to the
                    // keyframe at the audio clock instead of
                    // decoding seconds of stale picture.
                    if info.pts_sec < position - 2.5 {
                        {
                            let (index, _pts) =
                                find_sync_sample(&mut src, &track, movie_ts, position);
                            self.video_cursor.seek_to(&mut src, &track, movie_ts, index);
                            h264_dec().reset();
                            self.peek_video = None;
                            self.pending_count = 0;
                            self.video_discard_before = position;
                            for slot in 0..VIDEO_SLOTS {
                                if Some(slot) != self.video_display_slot {
                                    self.video_slot_valid[slot] = false;
                                }
                            }
                            continue;
                        }
                    }
                    self.peek_video = None;
                    budget -= 1;
                    frames_this_call += 1;
                    if info.size as usize > 4 * 1024 * 1024 {
                        serial::log("[hibiki-os] mp4 video sample too large, skipped\n");
                        continue;
                    }
                    let buf = unsafe { &mut *core::ptr::addr_of_mut!(SAMPLE_BUF) };
                    if !src.seek(info.offset) || !src.read_exact(&mut buf[..info.size as usize]) {
                        self.video_eof = true;
                        continue;
                    }
                    // Behind schedule: skip non-reference frames
                    // (most B-frames) without decoding them; the
                    // reference chain stays intact.
                    if info.pts_sec < position - 0.25
                        && sample_all_nonref(&buf[..info.size as usize])
                    {
                        drop(src);
                        continue;
                    }
                    drop(src);
                    if self.pending_count < self.pending_pts.len() {
                        self.pending_pts[self.pending_count] = info.pts_sec;
                        self.pending_count += 1;
                    }
                    match h264_dec().decode_sample(&buf[..info.size as usize]) {
                        Ok(Some(_frame)) => {
                            self.accept_video_frame(position);
                        }
                        Ok(None) => {}
                        Err(e) => {
                            serial::log_fmt(format_args!("[hibiki-os] h264 decode error: {}\n", e));
                            self.pending_count = self.pending_count.saturating_sub(1);
                        }
                    }
                }
            }
        }

        // ---- end of stream ----
        let audio_done = !self.mp4_has_audio
            || (self.audio_eof && synth.file_buffered_frames() == 0);
        let video_done = !self.mp4_has_video
            || (self.video_flushed
                && !self
                    .video_slot_valid
                    .iter()
                    .enumerate()
                    .any(|(slot, &valid)| valid && Some(slot) != self.video_display_slot));
        let clock_done = self.mp4_has_audio || position >= self.duration_sec;
        if audio_done && video_done && clock_done && !self.eof_reached {
            self.eof_reached = true;
            serial::log_fmt(format_args!(
                "[hibiki-os] mp4 ended: frames={} dropped={}\n",
                self.video_frames_decoded, self.video_frames_dropped
            ));
            self.next(synth, false);
        }
    }

    /// Take the decoder's newest display frame, stamp it with the
    /// smallest pending presentation time, and convert it into a
    /// free slot (unless it is already too late to show).
    fn accept_video_frame(&mut self, position: f32) {
        // smallest pending pts belongs to this frame
        let mut pts = position;
        if self.pending_count > 0 {
            let mut min_idx = 0usize;
            for i in 1..self.pending_count {
                if self.pending_pts[i] < self.pending_pts[min_idx] {
                    min_idx = i;
                }
            }
            pts = self.pending_pts[min_idx];
            self.pending_count -= 1;
            self.pending_pts[min_idx] = self.pending_pts[self.pending_count];
        }
        self.video_frames_decoded += 1;
        if self.video_frames_decoded == 1 {
            serial::log_fmt(format_args!("[hibiki-os] mp4 first frame pts={:.3}\n", pts));
        }
        if (pts < self.video_discard_before - 0.001 || pts < position - 1.0)
            && self.video_display_slot.is_some()
        {
            self.video_frames_dropped += 1;
            return;
        }
        // find a free slot (not the one on screen)
        let mut slot = None;
        for i in 0..VIDEO_SLOTS {
            let candidate = (self.video_write_slot + i) % VIDEO_SLOTS;
            if !self.video_slot_valid[candidate] {
                slot = Some(candidate);
                break;
            }
        }
        let Some(slot) = slot else {
            self.video_frames_dropped += 1;
            return;
        };
        let Some((y, u, v, y_stride, uv_stride, width, height)) = h264_dec().display_planes()
        else {
            return;
        };
        let (fit_w, fit_h) = fit_dims(width as usize, height as usize, VIDEO_W, VIDEO_H);
        convert_yuv420(
            y, u, v, y_stride, uv_stride, width as usize, height as usize,
            &mut self.video_frames[slot], fit_w, fit_h,
        );
        self.video_slot_pts[slot] = pts;
        self.video_slot_dims[slot] = (fit_w as u16, fit_h as u16);
        self.video_slot_valid[slot] = true;
        self.video_write_slot = (slot + 1) % VIDEO_SLOTS;
        self.video_src_w = width;
        self.video_src_h = height;
    }

    fn load_jacket(&mut self, track: usize) {
        self.jacket_w = 0;
        self.jacket_h = 0;
        self.jacket_track = Some(track);
        let entry = self.tracks[track];
        // 1) embedded picture
        let mut picture: Option<(u64, u64)> = None;
        if entry.extension_is("mp3") && mp3_dec().tags.picture_len > 0 {
            picture = Some((mp3_dec().tags.picture_offset, mp3_dec().tags.picture_len));
        } else if entry.extension_is("flac") && flac_dec().tags().picture_len > 0 {
            picture = Some((flac_dec().tags().picture_offset, flac_dec().tags().picture_len));
        } else if (entry.extension_is("mp4") || entry.extension_is("m4v"))
            && self.mp4.as_ref().map(|m| m.tags.picture_len).unwrap_or(0) > 0
        {
            let tags = &self.mp4.as_ref().unwrap().tags;
            picture = Some((tags.picture_offset, tags.picture_len));
        }
        if let Some((offset, len)) = picture {
            if len as usize <= 1024 * 1024 {
                let jacket_source = self.track_source[track];
                if let Some(vol) = if jacket_source == SOURCE_USB {
                    self.usb_fs.as_mut()
                } else {
                    self.disk_fs.as_mut()
                } {
                    let mut handle = FileHandle::new(&entry);
                    handle.pos = offset;
                    let buf = unsafe { &mut *core::ptr::addr_of_mut!(PICTURE_BUF) };
                    let read = vol.read_file(&mut handle, &mut buf[..len as usize]);
                    if read == len as usize {
                        if let Some((w, h)) =
                            decode_image(&buf[..read], &mut self.jacket, JACKET_MAX, JACKET_MAX)
                        {
                            self.jacket_w = w;
                            self.jacket_h = h;
                        }
                    }
                }
            }
        }
        // 2) folder cover image: rescan file list cheaply
        //    (we kept only tracks; scan again for cover names)
        if self.jacket_w == 0 {
            self.load_sidecars(track);
        }
    }

    fn load_sidecars(&mut self, track: usize) {
        let entry = self.tracks[track];
        let folder = folder_of(entry.path_str());
        let source = self.track_source[track];
        let mut all = [DirEntry::empty(); 256];
        let total = match if source == SOURCE_USB {
            self.usb_fs.as_mut()
        } else {
            self.disk_fs.as_mut()
        } {
            Some(vol) => vol.list_files(&mut all, 4),
            None => return,
        };
        for candidate in all.iter().take(total) {
            let cand_folder = folder_of(candidate.path_str());
            if cand_folder != folder {
                continue;
            }
            let name = candidate.name_str();
            let is_cover = self.jacket_w == 0
                && (name.eq_ignore_ascii_case("cover.jpg")
                    || name.eq_ignore_ascii_case("cover.png")
                    || name.eq_ignore_ascii_case("folder.jpg")
                    || name.eq_ignore_ascii_case("folder.png")
                    || name.eq_ignore_ascii_case("front.jpg"));
            if is_cover && candidate.size as usize <= 1024 * 1024 {
                if let Some(vol) = if source == SOURCE_USB {
                    self.usb_fs.as_mut()
                } else {
                    self.disk_fs.as_mut()
                } {
                    let mut handle = FileHandle::new(candidate);
                    let buf = unsafe { &mut *core::ptr::addr_of_mut!(PICTURE_BUF) };
                    let read = vol.read_file(&mut handle, &mut buf[..candidate.size as usize]);
                    if read == candidate.size as usize {
                        if let Some((w, h)) =
                            decode_image(&buf[..read], &mut self.jacket, JACKET_MAX, JACKET_MAX)
                        {
                            self.jacket_w = w;
                            self.jacket_h = h;
                        }
                    }
                }
            }
        }
    }

}

/// Fit (w,h) inside (max_w,max_h) keeping aspect.
pub fn fit_dims(w: usize, h: usize, max_w: usize, max_h: usize) -> (usize, usize) {
    if w == 0 || h == 0 {
        return (0, 0);
    }
    let scale_w = max_w as f32 / w as f32;
    let scale_h = max_h as f32 / h as f32;
    let scale = scale_w.min(scale_h);
    (
        ((w as f32 * scale) as usize).clamp(1, max_w),
        ((h as f32 * scale) as usize).clamp(1, max_h),
    )
}

/// Convert a YUV420p frame to packed RGB (0x00RRGGBB), bilinearly
/// scaled to fit_w x fit_h. Limited range; BT.709 for HD-sized
/// pictures, BT.601 otherwise (the usual download-video split).
///
/// Output is bit-identical to the straightforward per-pixel version
/// when downscaling. When upscaling, the leading rows/columns differ:
/// the old code computed the sample position in u32, so a negative
/// centre offset wrapped and those pixels sampled the far edge of
/// the picture. Positions are signed now, so edges clamp correctly.
///
/// Speed (1080p -> 611x344 stage, host-measured): the x mapping
/// (source columns + fraction) is built once per frame instead of
/// per pixel, rows are sliced once, bounds checks are hoisted into
/// one up-front plane-size validation, and each bilinear uses
/// a*256+(b-a)*fx form (3 multiplies per plane instead of 6).
/// Planes too small for the claimed geometry (or a fit wider than
/// the stage) fall back to the checked per-pixel path.
#[allow(clippy::too_many_arguments)]
pub fn convert_yuv420(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    y_stride: usize,
    uv_stride: usize,
    src_w: usize,
    src_h: usize,
    out: &mut [u32],
    fit_w: usize,
    fit_h: usize,
) {
    if src_w == 0 || src_h == 0 || fit_w == 0 || fit_h == 0 {
        return;
    }
    let hd = src_h >= 720;
    // Fixed-point coefficients (x256) for limited-range conversion.
    // 709: R=1.5748V, G=-0.1873U-0.4681V, B=1.8556U (on Y-16, U/V-128, Y scaled 1.164)
    // 601: R=1.596V,  G=-0.391U-0.813V,  B=2.018U
    let (cr_r, cg_u, cg_v, cb_u): (i32, i32, i32, i32) = if hd {
        (403, -48, -120, 475)
    } else {
        (409, -100, -208, 517)
    };
    // Sample position of output pixel i, 16.16 fixed point, centred:
    // i*step + step/2 - 0.5. Signed: upscaling makes the first
    // position negative, which must clamp to the edge, not wrap.
    let x_step = (((src_w as u64) << 16) / fit_w as u64) as i64;
    let y_step = (((src_h as u64) << 16) / fit_h as u64) as i64;

    // Bilinear over a/b (top row) and c/d (bottom row), fx/fy 0..=255.
    // Algebraically the textbook weights, rearranged to 3 multiplies:
    // a*(256-fx)+b*fx == a*256+(b-a)*fx, likewise vertically.
    #[inline(always)]
    fn bilinear(a: i32, b: i32, c: i32, d: i32, fx: i32, fy: i32) -> i32 {
        let top = a * 256 + (b - a) * fx;
        let bottom = c * 256 + (d - c) * fx;
        (top * 256 + (bottom - top) * fy) >> 16
    }
    #[inline(always)]
    fn to_rgb(yy: i32, uu: i32, vv: i32, cr_r: i32, cg_u: i32, cg_v: i32, cb_u: i32) -> u32 {
        let y_scaled = (yy - 16).max(0) * 298;
        let r = ((y_scaled + cr_r * vv) >> 8).clamp(0, 255) as u32;
        let g = ((y_scaled + cg_u * uu + cg_v * vv) >> 8).clamp(0, 255) as u32;
        let b = ((y_scaled + cb_u * uu) >> 8).clamp(0, 255) as u32;
        (r << 16) | (g << 8) | b
    }

    // Fast path needs every index provably inside its plane:
    // luma rows up to (src_h-1)*y_stride+src_w, chroma rows up to
    // ((src_h-1)/2)*uv_stride+(src_w+1)/2, out rows up to
    // (fit_h-1)*VIDEO_W+fit_w.
    let chroma_w = (src_w + 1) / 2;
    let planes_ok = fit_w <= VIDEO_W
        && (src_h - 1)
            .checked_mul(y_stride)
            .and_then(|n| n.checked_add(src_w))
            .map(|n| n <= y_plane.len())
            .unwrap_or(false)
        && ((src_h - 1) / 2)
            .checked_mul(uv_stride)
            .and_then(|n| n.checked_add(chroma_w))
            .map(|n| n <= u_plane.len() && n <= v_plane.len())
            .unwrap_or(false)
        && (fit_h - 1)
            .checked_mul(VIDEO_W)
            .and_then(|n| n.checked_add(fit_w))
            .map(|n| n <= out.len())
            .unwrap_or(false);

    if planes_ok {
        // X mapping, built once: clamped source columns + fraction.
        let mut x0s = [0u32; VIDEO_W];
        let mut x1s = [0u32; VIDEO_W];
        let mut fxs = [0u16; VIDEO_W];
        for ox in 0..fit_w {
            let sx_fixed = ox as i64 * x_step + (x_step >> 1) - 32768;
            let sx = (sx_fixed >> 16) as i32;
            x0s[ox] = sx.clamp(0, src_w as i32 - 1) as u32;
            x1s[ox] = (sx + 1).clamp(0, src_w as i32 - 1) as u32;
            fxs[ox] = ((sx_fixed >> 8) & 0xff) as u16;
        }
        for oy in 0..fit_h {
            let sy_fixed = oy as i64 * y_step + (y_step >> 1) - 32768;
            let sy = (sy_fixed >> 16) as i32;
            let fy = ((sy_fixed >> 8) & 0xff) as i32;
            let y0 = sy.clamp(0, src_h as i32 - 1) as usize;
            let y1 = (sy + 1).clamp(0, src_h as i32 - 1) as usize;
            // Row slices; lengths validated above, so the unchecked
            // reads below stay inside them (x0/x1 < src_w,
            // x0/2 and x1/2 < chroma_w).
            let y_row0 = &y_plane[y0 * y_stride..y0 * y_stride + src_w];
            let y_row1 = &y_plane[y1 * y_stride..y1 * y_stride + src_w];
            let u_row0 = &u_plane[(y0 / 2) * uv_stride..(y0 / 2) * uv_stride + chroma_w];
            let u_row1 = &u_plane[(y1 / 2) * uv_stride..(y1 / 2) * uv_stride + chroma_w];
            let v_row0 = &v_plane[(y0 / 2) * uv_stride..(y0 / 2) * uv_stride + chroma_w];
            let v_row1 = &v_plane[(y1 / 2) * uv_stride..(y1 / 2) * uv_stride + chroma_w];
            let out_row = &mut out[oy * VIDEO_W..oy * VIDEO_W + fit_w];
            for (((dst, &x0), &x1), &fx) in out_row
                .iter_mut()
                .zip(x0s[..fit_w].iter())
                .zip(x1s[..fit_w].iter())
                .zip(fxs[..fit_w].iter())
            {
                let (x0, x1, fx) = (x0 as usize, x1 as usize, fx as i32);
                // SAFETY: indices bounded as noted above.
                let (yy, uu, vv) = unsafe {
                    let yy = bilinear(
                        *y_row0.get_unchecked(x0) as i32,
                        *y_row0.get_unchecked(x1) as i32,
                        *y_row1.get_unchecked(x0) as i32,
                        *y_row1.get_unchecked(x1) as i32,
                        fx,
                        fy,
                    );
                    let uu = bilinear(
                        *u_row0.get_unchecked(x0 / 2) as i32,
                        *u_row0.get_unchecked(x1 / 2) as i32,
                        *u_row1.get_unchecked(x0 / 2) as i32,
                        *u_row1.get_unchecked(x1 / 2) as i32,
                        fx,
                        fy,
                    ) - 128;
                    let vv = bilinear(
                        *v_row0.get_unchecked(x0 / 2) as i32,
                        *v_row0.get_unchecked(x1 / 2) as i32,
                        *v_row1.get_unchecked(x0 / 2) as i32,
                        *v_row1.get_unchecked(x1 / 2) as i32,
                        fx,
                        fy,
                    ) - 128;
                    (yy, uu, vv)
                };
                *dst = to_rgb(yy, uu, vv, cr_r, cg_u, cg_v, cb_u);
            }
        }
        return;
    }

    // Checked fallback: short planes read as 0, as before.
    for oy in 0..fit_h {
        let sy_fixed = oy as i64 * y_step + (y_step >> 1) - 32768;
        let sy = (sy_fixed >> 16) as i32;
        let fy = ((sy_fixed >> 8) & 0xff) as i32;
        let y0 = sy.clamp(0, src_h as i32 - 1) as usize;
        let y1 = (sy + 1).clamp(0, src_h as i32 - 1) as usize;
        for ox in 0..fit_w {
            let sx_fixed = ox as i64 * x_step + (x_step >> 1) - 32768;
            let sx = (sx_fixed >> 16) as i32;
            let fx = ((sx_fixed >> 8) & 0xff) as i32;
            let x0 = sx.clamp(0, src_w as i32 - 1) as usize;
            let x1 = (sx + 1).clamp(0, src_w as i32 - 1) as usize;
            let sample = |plane: &[u8], stride: usize, px: usize, py: usize| -> i32 {
                plane.get(py * stride + px).copied().unwrap_or(0) as i32
            };
            let yy = bilinear(
                sample(y_plane, y_stride, x0, y0),
                sample(y_plane, y_stride, x1, y0),
                sample(y_plane, y_stride, x0, y1),
                sample(y_plane, y_stride, x1, y1),
                fx,
                fy,
            );
            let uu = bilinear(
                sample(u_plane, uv_stride, x0 / 2, y0 / 2),
                sample(u_plane, uv_stride, x1 / 2, y0 / 2),
                sample(u_plane, uv_stride, x0 / 2, y1 / 2),
                sample(u_plane, uv_stride, x1 / 2, y1 / 2),
                fx,
                fy,
            ) - 128;
            let vv = bilinear(
                sample(v_plane, uv_stride, x0 / 2, y0 / 2),
                sample(v_plane, uv_stride, x1 / 2, y0 / 2),
                sample(v_plane, uv_stride, x0 / 2, y1 / 2),
                sample(v_plane, uv_stride, x1 / 2, y1 / 2),
                fx,
                fy,
            ) - 128;
            if let Some(dst) = out.get_mut(oy * VIDEO_W + ox) {
                *dst = to_rgb(yy, uu, vv, cr_r, cg_u, cg_v, cb_u);
            }
        }
    }
}

/// True when every slice NAL in the sample is non-reference
/// (nal_ref_idc == 0), so skipping it cannot break prediction.
/// Assumes 4-byte length prefixes; anything else returns false.
fn sample_all_nonref(data: &[u8]) -> bool {
    let mut offset = 0usize;
    let mut saw_slice = false;
    while offset + 5 <= data.len() {
        let nlen = u32::from_be_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        if nlen == 0 || offset + 4 + nlen > data.len() {
            return false;
        }
        let nal = data[offset + 4];
        let nal_type = nal & 0x1f;
        let ref_idc = (nal >> 5) & 3;
        if (1..=5).contains(&nal_type) {
            saw_slice = true;
            if ref_idc != 0 {
                return false;
            }
        }
        offset += 4 + nlen;
    }
    saw_slice && offset == data.len()
}

fn write_status(status: &mut [u8; 96], status_len: &mut usize, text: &str) {
    let n = text.len().min(95);
    status[..n].copy_from_slice(&text.as_bytes()[..n]);
    *status_len = n;
}

fn apply_tags(meta: &mut TrackMeta, tags: &Tags) {
    if tags.title_len > 0 {
        set_tag(&mut meta.title, &mut meta.title_len, tags.title_str());
    }
    if tags.artist_len > 0 {
        set_tag(&mut meta.artist, &mut meta.artist_len, tags.artist_str());
    }
    if tags.album_len > 0 {
        set_tag(&mut meta.album, &mut meta.album_len, tags.album_str());
    }
}

pub fn folder_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(idx) => &path[..idx],
        None => "",
    }
}
