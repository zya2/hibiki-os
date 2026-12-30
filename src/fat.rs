//! From-scratch read-only FAT16/FAT32 filesystem over a block device
//! (AHCI disk in the kernel, memory image in host tests). Supports
//! MBR partitions, GPT, superfloppy layout, long file names (UTF-16
//! to UTF-8, Japanese names included), subdirectories, and streaming
//! cluster-chain reads with seek — multi-hour audio files are never
//! loaded whole.

use crate::source::ByteSource;

pub trait BlockDevice {
    /// Read `buf.len()/512` sectors starting at `lba`. False on error.
    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> bool;
    fn sector_count(&self) -> u64;
}

/// In-memory block device (host tests).
pub struct SliceDisk<'a> {
    pub data: &'a [u8],
}

impl BlockDevice for SliceDisk<'_> {
    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        let start = lba as usize * 512;
        if start + buf.len() > self.data.len() {
            return false;
        }
        buf.copy_from_slice(&self.data[start..start + buf.len()]);
        true
    }
    fn sector_count(&self) -> u64 {
        (self.data.len() / 512) as u64
    }
}

#[derive(Clone, Copy)]
pub struct DirEntry {
    pub name: [u8; 128],
    pub name_len: usize,
    /// Display path including folders, e.g. "Album/曲名.mp3".
    pub path: [u8; 192],
    pub path_len: usize,
    pub size: u64,
    pub first_cluster: u32,
    pub is_dir: bool,
    /// exFAT NoFatChain: clusters are contiguous from first_cluster.
    pub no_fat_chain: bool,
}

impl DirEntry {
    pub const fn empty() -> Self {
        Self {
            name: [0; 128],
            name_len: 0,
            path: [0; 192],
            path_len: 0,
            size: 0,
            first_cluster: 0,
            is_dir: false,
            no_fat_chain: false,
        }
    }
    pub fn name_str(&self) -> &str {
        core::str::from_utf8(&self.name[..self.name_len]).unwrap_or("")
    }
    pub fn path_str(&self) -> &str {
        core::str::from_utf8(&self.path[..self.path_len]).unwrap_or("")
    }
    pub fn extension_is(&self, ext: &str) -> bool {
        let name = self.name_str();
        match name.rfind('.') {
            Some(dot) => name[dot + 1..].eq_ignore_ascii_case(ext),
            None => false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct FileHandle {
    pub first_cluster: u32,
    pub size: u64,
    pub pos: u64,
    pub cur_cluster: u32,
    pub cur_cluster_index: u64, // index of cur_cluster in the chain
    /// exFAT NoFatChain (contiguous clusters); false on FAT.
    pub no_fat_chain: bool,
}

impl FileHandle {
    pub fn new(entry: &DirEntry) -> Self {
        Self {
            first_cluster: entry.first_cluster,
            size: entry.size,
            pos: 0,
            cur_cluster: entry.first_cluster,
            cur_cluster_index: 0,
            no_fat_chain: entry.no_fat_chain,
        }
    }
}

pub struct FatFs<D: BlockDevice> {
    pub dev: D,
    partition_lba: u64,
    sectors_per_cluster: u32,
    fat_start: u64, // relative to partition
    fat_sectors: u32,
    root_dir_sectors: u32, // FAT16 only
    root_cluster: u32,     // FAT32 only
    data_start: u64,       // relative to partition
    cluster_count: u32,
    pub fat32: bool,
    fat_cache: [u8; 512],
    fat_cache_lba: u64,
    sector_cache: [u8; 512],
    sector_cache_lba: u64,
    lfn_buf: [u16; 128],
    lfn_len: usize,
}


/// Enumerate candidate partition start LBAs: 0 (superfloppy) first,
/// then MBR partitions, then GPT entries. Shared by the FAT and
/// exFAT mount scans.
pub fn scan_partition_lbas<D: BlockDevice>(dev: &mut D, out: &mut [u64; 16]) -> usize {
    let mut n = 0usize;
    let mut push = |lba: u64, n: &mut usize| {
        if *n < out.len() && !out[..*n].contains(&lba) {
            out[*n] = lba;
            *n += 1;
        }
    };
    push(0, &mut n);
    let mut sector = [0u8; 512];
    if !dev.read_sectors(0, &mut sector) {
        return n;
    }
    if sector[510] != 0x55 || sector[511] != 0xaa {
        return n;
    }
    let mut protective = false;
    for i in 0..4 {
        let off = 446 + i * 16;
        let ptype = sector[off + 4];
        let lba = rd32(&sector, off + 8) as u64;
        if ptype == 0xee {
            protective = true;
        } else if ptype != 0 && lba != 0 {
            push(lba, &mut n);
        }
    }
    if protective {
        let mut header = [0u8; 512];
        if dev.read_sectors(1, &mut header) && &header[0..8] == b"EFI PART" {
            let entries_lba = rd64_le(&header, 72);
            let entry_count = rd32(&header, 80);
            let entry_size = rd32(&header, 84) as usize;
            if (128..=512).contains(&entry_size) {
                let per_sector = 512 / entry_size;
                let mut entries = [0u8; 512];
                for i in 0..entry_count.min(128) {
                    let lba = entries_lba + (i as usize / per_sector) as u64;
                    if !dev.read_sectors(lba, &mut entries) {
                        break;
                    }
                    let off = (i as usize % per_sector) * entry_size;
                    if entries[off..off + 16].iter().all(|&b| b == 0) {
                        continue;
                    }
                    let first_lba = rd64_le(&entries, off + 32);
                    if first_lba != 0 {
                        push(first_lba, &mut n);
                    }
                }
            }
        }
    }
    n
}

fn rd64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3],
        b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

impl<D: BlockDevice> FatFs<D> {
    fn try_bpb(mut dev: D, partition_lba: u64, boot: &[u8; 512]) -> Option<Self> {
        let bytes_per_sector = rd16(boot, 11);
        let spc = boot[13] as u32;
        let reserved = rd16(boot, 14) as u64;
        let fats = boot[16] as u64;
        let root_entries = rd16(boot, 17) as u32;
        let total16 = rd16(boot, 19) as u64;
        let fat16_sectors = rd16(boot, 22) as u32;
        let total32 = rd32(boot, 32) as u64;
        let fat32_sectors = rd32(boot, 36);
        if bytes_per_sector != 512 || spc == 0 || !spc.is_power_of_two() || reserved == 0 || fats == 0 {
            return None;
        }
        let total = if total16 != 0 { total16 } else { total32 };
        if total == 0 {
            return None;
        }
        let fat_sectors = if fat16_sectors != 0 { fat16_sectors } else { fat32_sectors };
        if fat_sectors == 0 {
            return None;
        }
        let root_dir_sectors = (root_entries * 32).div_ceil(512);
        let fat_start = reserved;
        let data_start = reserved + fats * fat_sectors as u64 + root_dir_sectors as u64;
        if data_start >= total {
            return None;
        }
        let cluster_count = ((total - data_start) / spc as u64) as u32;
        let fat32 = cluster_count >= 65525;
        if !fat32 && cluster_count < 4085 {
            return None; // FAT12 not supported
        }
        let root_cluster = if fat32 { rd32(boot, 44) } else { 0 };
        // sanity: first FAT sector should start with media byte
        let mut fat0 = [0u8; 512];
        if !dev.read_sectors(partition_lba + fat_start, &mut fat0) {
            return None;
        }
        if fat0[0] < 0xf0 {
            return None;
        }
        Some(Self {
            dev,
            partition_lba,
            sectors_per_cluster: spc,
            fat_start,
            fat_sectors,
            root_dir_sectors,
            root_cluster,
            data_start,
            cluster_count,
            fat32,
            fat_cache: [0; 512],
            fat_cache_lba: u64::MAX,
            sector_cache: [0; 512],
            sector_cache_lba: u64::MAX,
            lfn_buf: [0; 128],
            lfn_len: 0,
        })
    }

    /// Mount by scanning partition tables. `dev` is consumed; on
    /// failure returns None (device is dropped).
    pub fn mount_scan(mut dev: D) -> Option<Self> {
        let mut sector = [0u8; 512];
        if !dev.read_sectors(0, &mut sector) {
            return None;
        }
        // Try superfloppy first (also covers vvfat images).
        // We need the device back if it fails, so check BPB plausibility
        // before committing.
        if Self::bpb_plausible(&sector) {
            if let Some(fs) = Self::try_bpb(dev, 0, &sector) {
                return Some(fs);
            }
            return None;
        }
        // MBR partitions
        if sector[510] == 0x55 && sector[511] == 0xaa {
            let mut candidates = [(0u64, 0u8); 4];
            for i in 0..4 {
                let off = 446 + i * 16;
                candidates[i] = (rd32(&sector, off + 8) as u64, sector[off + 4]);
            }
            // GPT protective?
            if candidates.iter().any(|&(_, t)| t == 0xee) {
                return Self::mount_gpt(dev);
            }
            for &(lba, ptype) in candidates.iter() {
                if lba == 0 || ptype == 0 {
                    continue;
                }
                let mut boot = [0u8; 512];
                if dev.read_sectors(lba, &mut boot) && Self::bpb_plausible(&boot) {
                    return Self::try_bpb(dev, lba, &boot);
                }
            }
        }
        None
    }

    fn mount_gpt(mut dev: D) -> Option<Self> {
        let mut header = [0u8; 512];
        if !dev.read_sectors(1, &mut header) || &header[0..8] != b"EFI PART" {
            return None;
        }
        let entries_lba = u64::from_le_bytes([
            header[72], header[73], header[74], header[75], header[76], header[77], header[78], header[79],
        ]);
        let entry_count = rd32(&header, 80);
        let entry_size = rd32(&header, 84) as usize;
        if entry_size < 128 || entry_size > 512 {
            return None;
        }
        let mut sector = [0u8; 512];
        let per_sector = 512 / entry_size;
        for i in 0..entry_count.min(128) {
            let lba = entries_lba + (i as usize / per_sector) as u64;
            if !dev.read_sectors(lba, &mut sector) {
                return None;
            }
            let off = (i as usize % per_sector) * entry_size;
            let type_guid = &sector[off..off + 16];
            if type_guid.iter().all(|&b| b == 0) {
                continue;
            }
            let first_lba = u64::from_le_bytes([
                sector[off + 32], sector[off + 33], sector[off + 34], sector[off + 35],
                sector[off + 36], sector[off + 37], sector[off + 38], sector[off + 39],
            ]);
            let mut boot = [0u8; 512];
            if dev.read_sectors(first_lba, &mut boot) && Self::bpb_plausible(&boot) {
                return Self::try_bpb(dev, first_lba, &boot);
            }
        }
        None
    }

    fn bpb_plausible(boot: &[u8; 512]) -> bool {
        rd16(boot, 11) == 512
            && boot[13] != 0
            && (boot[13] as u32).is_power_of_two()
            && rd16(boot, 14) != 0
            && boot[16] != 0
            && (boot[510] == 0x55 && boot[511] == 0xaa || boot[0] == 0xeb || boot[0] == 0xe9)
    }

    fn read_sector_cached(&mut self, lba: u64) -> Option<&[u8; 512]> {
        if self.sector_cache_lba != lba {
            let mut buf = [0u8; 512];
            if !self.dev.read_sectors(lba, &mut buf) {
                return None;
            }
            self.sector_cache = buf;
            self.sector_cache_lba = lba;
        }
        Some(&self.sector_cache)
    }

    fn cluster_lba(&self, cluster: u32) -> u64 {
        self.partition_lba
            + self.data_start
            + (cluster.saturating_sub(2) as u64) * self.sectors_per_cluster as u64
    }

    fn next_cluster(&mut self, cluster: u32) -> Option<u32> {
        let (offset, fat32) = if self.fat32 {
            (cluster as u64 * 4, true)
        } else {
            (cluster as u64 * 2, false)
        };
        let lba = self.partition_lba + self.fat_start + offset / 512;
        if self.fat_cache_lba != lba {
            let mut buf = [0u8; 512];
            if !self.dev.read_sectors(lba, &mut buf) {
                return None;
            }
            self.fat_cache = buf;
            self.fat_cache_lba = lba;
        }
        let within = (offset % 512) as usize;
        let next = if fat32 {
            rd32(&self.fat_cache, within) & 0x0fff_ffff
        } else {
            rd16(&self.fat_cache, within) as u32
        };
        let eof = if fat32 { 0x0fff_fff8 } else { 0xfff8 };
        if next >= eof || next < 2 {
            None
        } else {
            Some(next)
        }
    }

    /// Collect files (recursive, depth-limited) into `out`.
    /// Returns count. Entries are sorted by path.
    pub fn list_files(&mut self, out: &mut [DirEntry], max_depth: usize) -> usize {
        let mut count = 0usize;
        let mut path = [0u8; 192];
        if self.fat32 {
            let root = self.root_cluster;
            self.list_dir_cluster(root, &mut path, 0, 0, max_depth, out, &mut count);
        } else {
            let start = self.partition_lba + self.fat_start
                + (self.fat_sectors as u64) * 2; // assumes 2 FATs for root offset calc below
            let _ = start;
            self.lfn_len = 0;
            let root_lba = self.partition_lba + self.data_start - self.root_dir_sectors as u64;
            for s in 0..self.root_dir_sectors as u64 {
                if count >= out.len() {
                    break;
                }
                let mut sector = [0u8; 512];
                if !self.dev.read_sectors(root_lba + s, &mut sector) {
                    break;
                }
                if !self.parse_dir_sector(&sector, &mut path, 0, 0, max_depth, out, &mut count) {
                    break;
                }
            }
        }
        // insertion sort by path
        for i in 1..count {
            let mut j = i;
            while j > 0 && out[j - 1].path_str() > out[j].path_str() {
                out.swap(j - 1, j);
                j -= 1;
            }
        }
        count
    }

    fn list_dir_cluster(
        &mut self,
        first_cluster: u32,
        path: &mut [u8; 192],
        path_len: usize,
        depth: usize,
        max_depth: usize,
        out: &mut [DirEntry],
        count: &mut usize,
    ) {
        self.lfn_len = 0;
        let mut cluster = first_cluster;
        let mut guard = 0u32;
        loop {
            guard += 1;
            if guard > self.cluster_count + 2 || cluster < 2 {
                break;
            }
            let lba = self.cluster_lba(cluster);
            let mut done = false;
            for s in 0..self.sectors_per_cluster as u64 {
                if *count >= out.len() {
                    return;
                }
                let mut sector = [0u8; 512];
                if !self.dev.read_sectors(lba + s, &mut sector) {
                    return;
                }
                if !self.parse_dir_sector(&sector, path, path_len, depth, max_depth, out, count) {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
            match self.next_cluster(cluster) {
                Some(next) => cluster = next,
                None => break,
            }
        }
    }

    /// Parse one directory sector. Returns false when the end-of-dir
    /// marker is hit. Subdirectories are recursed into immediately
    /// (their entries are collected, the dir itself is not listed).
    fn parse_dir_sector(
        &mut self,
        sector: &[u8; 512],
        path: &mut [u8; 192],
        path_len: usize,
        depth: usize,
        max_depth: usize,
        out: &mut [DirEntry],
        count: &mut usize,
    ) -> bool {
        // LFN state persists across sectors of one directory (it is
        // reset when a directory scan starts and after each entry).
        for i in 0..16 {
            let e = &sector[i * 32..i * 32 + 32];
            if e[0] == 0x00 {
                return false;
            }
            if e[0] == 0xe5 {
                self.lfn_len = 0;
                continue;
            }
            let attr = e[11];
            if attr == 0x0f {
                // LFN entry
                let seq = e[0] & 0x1f;
                if seq >= 1 && seq <= 20 {
                    let base = (seq as usize - 1) * 13;
                    let positions = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                    for (k, &p) in positions.iter().enumerate() {
                        if base + k < 128 {
                            self.lfn_buf[base + k] = rd16(e, p);
                        }
                    }
                    if e[0] & 0x40 != 0 {
                        self.lfn_len = base + 13;
                    }
                }
                continue;
            }
            if attr & 0x08 != 0 {
                self.lfn_len = 0; // volume label
                continue;
            }
            let is_dir = attr & 0x10 != 0;
            let first_cluster = ((rd16(e, 20) as u32) << 16) | rd16(e, 26) as u32;
            let size = rd32(e, 28) as u64;
            // build name
            let mut entry = DirEntry::empty();
            if self.lfn_len > 0 {
                let lfn_copy = self.lfn_buf;
                let lfn_len = self.lfn_len;
                entry.name_len = utf16_to_utf8(&lfn_copy[..lfn_len], &mut entry.name);
            }
            if entry.name_len == 0 {
                entry.name_len = short_name(e, &mut entry.name);
            }
            self.lfn_len = 0;
            if entry.name_str() == "." || entry.name_str() == ".." {
                continue;
            }
            // path
            let mut plen = path_len;
            entry.path[..plen].copy_from_slice(&path[..plen]);
            if plen > 0 && plen < 191 {
                entry.path[plen] = b'/';
                plen += 1;
            }
            let copy_n = entry.name_len.min(192 - plen);
            entry.path[plen..plen + copy_n].copy_from_slice(&entry.name[..copy_n]);
            entry.path_len = plen + copy_n;
            entry.size = size;
            entry.first_cluster = first_cluster;
            entry.is_dir = is_dir;
            if is_dir {
                if depth < max_depth && first_cluster >= 2 {
                    let saved_path = *path;
                    let new_len = entry.path_len;
                    path[..new_len].copy_from_slice(&entry.path[..new_len]);
                    // collect subdir entries after current position
                    let sub_cluster = first_cluster;
                    self.list_dir_cluster(sub_cluster, path, new_len, depth + 1, max_depth, out, count);
                    *path = saved_path;
                }
            } else if *count < out.len() {
                out[*count] = entry;
                *count += 1;
            }
            if *count >= out.len() {
                return false;
            }
        }
        true
    }

    // ------------------------------------------------------------ files

    fn cluster_at(&mut self, handle: &mut FileHandle, index: u64) -> Option<u32> {
        if index < handle.cur_cluster_index {
            handle.cur_cluster = handle.first_cluster;
            handle.cur_cluster_index = 0;
        }
        while handle.cur_cluster_index < index {
            let next = self.next_cluster(handle.cur_cluster)?;
            handle.cur_cluster = next;
            handle.cur_cluster_index += 1;
        }
        Some(handle.cur_cluster)
    }

    pub fn read_file(&mut self, handle: &mut FileHandle, buf: &mut [u8]) -> usize {
        let mut done = 0usize;
        let cluster_bytes = self.sectors_per_cluster as u64 * 512;
        while done < buf.len() && handle.pos < handle.size {
            let index = handle.pos / cluster_bytes;
            let within = (handle.pos % cluster_bytes) as usize;
            let cluster = match self.cluster_at(handle, index) {
                Some(c) => c,
                None => break,
            };
            let lba = self.cluster_lba(cluster) + (within / 512) as u64;
            let sector_off = within % 512;
            let want = (buf.len() - done)
                .min(512 - sector_off)
                .min((handle.size - handle.pos) as usize);
            // Multi-sector direct read when aligned: one AHCI command
            // for the whole contiguous run inside this cluster instead
            // of one command per 512 bytes (that was a frame killer).
            if sector_off == 0 && want >= 512 {
                let cluster_remaining = (cluster_bytes - within as u64) as usize;
                let run = (buf.len() - done)
                    .min(cluster_remaining)
                    .min((handle.size - handle.pos) as usize)
                    & !511;
                if run >= 512 {
                    if !self.dev.read_sectors(lba, &mut buf[done..done + run]) {
                        break;
                    }
                    done += run;
                    handle.pos += run as u64;
                    continue;
                }
            }
            if sector_off == 0 && want == 512 {
                let mut tmp = [0u8; 512];
                if !self.dev.read_sectors(lba, &mut tmp) {
                    break;
                }
                buf[done..done + 512].copy_from_slice(&tmp);
            } else {
                let sector = match self.read_sector_cached(lba) {
                    Some(s) => *s,
                    None => break,
                };
                buf[done..done + want].copy_from_slice(&sector[sector_off..sector_off + want]);
            }
            done += want;
            handle.pos += want as u64;
        }
        done
    }

    pub fn seek_file(&mut self, handle: &mut FileHandle, pos: u64) -> bool {
        if pos > handle.size {
            return false;
        }
        handle.pos = pos;
        true
    }
}

/// ByteSource adapter over a FAT file.
pub struct FatSource<'a, D: BlockDevice> {
    pub fs: &'a mut FatFs<D>,
    pub handle: &'a mut FileHandle,
}

impl<D: BlockDevice> ByteSource for FatSource<'_, D> {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        self.fs.read_file(self.handle, buf)
    }
    fn seek(&mut self, pos: u64) -> bool {
        self.fs.seek_file(self.handle, pos)
    }
    fn len(&self) -> u64 {
        self.handle.size
    }
    fn pos(&self) -> u64 {
        self.handle.pos
    }
}

fn utf16_to_utf8(units: &[u16], out: &mut [u8; 128]) -> usize {
    let mut written = 0usize;
    let mut i = 0usize;
    while i < units.len() {
        let u = units[i];
        i += 1;
        if u == 0 || u == 0xffff {
            break;
        }
        let cp = if (0xd800..0xdc00).contains(&u) && i < units.len() {
            let lo = units[i];
            if (0xdc00..0xe000).contains(&lo) {
                i += 1;
                0x10000 + (((u as u32 - 0xd800) << 10) | (lo as u32 - 0xdc00))
            } else {
                u as u32
            }
        } else {
            u as u32
        };
        if let Some(c) = char::from_u32(cp) {
            let mut tmp = [0u8; 4];
            let enc = c.encode_utf8(&mut tmp);
            if written + enc.len() > out.len() {
                break;
            }
            out[written..written + enc.len()].copy_from_slice(enc.as_bytes());
            written += enc.len();
        }
    }
    written
}

fn short_name(e: &[u8], out: &mut [u8; 128]) -> usize {
    let mut n = 0usize;
    let mut first = e[0];
    if first == 0x05 {
        first = 0xe5;
    }
    let mut name = [0u8; 11];
    name.copy_from_slice(&e[..11]);
    name[0] = first;
    for &b in &name[..8] {
        if b != b' ' && n < 120 {
            out[n] = b;
            n += 1;
        }
    }
    let ext: &[u8] = &name[8..11];
    if ext.iter().any(|&b| b != b' ') {
        out[n] = b'.';
        n += 1;
        for &b in ext {
            if b != b' ' && n < 127 {
                out[n] = b;
                n += 1;
            }
        }
    }
    n
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    fn put16(img: &mut [u8], off: usize, v: u16) {
        img[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put32(img: &mut [u8], off: usize, v: u32) {
        img[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn lfn_entries(name: &str) -> Vec<[u8; 32]> {
        let units: Vec<u16> = name.encode_utf16().collect();
        let chunks = (units.len() + 13) / 13;
        let positions = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
        let mut out = Vec::new();
        for seq in (1..=chunks).rev() {
            let mut e = [0xffu8; 32];
            e[0] = seq as u8 | if seq == chunks { 0x40 } else { 0 };
            e[11] = 0x0f;
            e[12] = 0;
            e[13] = 0;
            put16(&mut e, 26, 0);
            for (k, &p) in positions.iter().enumerate() {
                let idx = (seq - 1) * 13 + k;
                let v = if idx < units.len() {
                    units[idx]
                } else if idx == units.len() {
                    0
                } else {
                    0xffff
                };
                put16(&mut e, p, v);
            }
            out.push(e);
        }
        out
    }

    fn short_entry(name: &[u8; 11], attr: u8, cluster: u16, size: u32) -> [u8; 32] {
        let mut e = [0u8; 32];
        e[..11].copy_from_slice(name);
        e[11] = attr;
        put16(&mut e, 26, cluster);
        put32(&mut e, 28, size);
        e
    }

    /// Synthetic FAT16 superfloppy: root has SHORT.MP3 and a Japanese
    /// LFN subdir containing a fragmented Japanese LFN file.
    fn build_image() -> Vec<u8> {
        let total = 8192usize;
        let mut img = vec![0u8; total * 512];
        img[0] = 0xeb;
        put16(&mut img, 11, 512);
        img[13] = 1; // sectors per cluster
        put16(&mut img, 14, 1); // reserved
        img[16] = 2; // FATs
        put16(&mut img, 17, 512); // root entries
        put16(&mut img, 19, total as u16);
        img[21] = 0xf8;
        put16(&mut img, 22, 32); // FAT sectors
        img[510] = 0x55;
        img[511] = 0xaa;
        // FATs at lba 1 and 33; root dir lba 65; data lba 97 (cluster 2)
        for fat_base in [512usize, 33 * 512] {
            put16(&mut img, fat_base, 0xfff8);
            put16(&mut img, fat_base + 2, 0xffff);
            put16(&mut img, fat_base + 2 * 2, 0xffff); // cluster2 subdir EOF
            put16(&mut img, fat_base + 3 * 2, 5); // cluster3 -> 5 (fragmented)
            put16(&mut img, fat_base + 4 * 2, 0xffff); // cluster4 root file
            put16(&mut img, fat_base + 5 * 2, 6); // cluster5 -> 6
            put16(&mut img, fat_base + 6 * 2, 0xffff); // cluster6 EOF
        }
        let cluster_off = |c: usize| (97 + (c - 2)) * 512;
        // root dir
        let mut off = 65 * 512;
        for e in lfn_entries("サンプル") {
            img[off..off + 32].copy_from_slice(&e);
            off += 32;
        }
        img[off..off + 32].copy_from_slice(&short_entry(b"SAMPLE     ", 0x10, 2, 0));
        off += 32;
        img[off..off + 32].copy_from_slice(&short_entry(b"SHORT   MP3", 0x20, 4, 100));
        // subdir cluster 2
        let mut off = cluster_off(2);
        img[off..off + 32].copy_from_slice(&short_entry(b".          ", 0x10, 2, 0));
        off += 32;
        img[off..off + 32].copy_from_slice(&short_entry(b"..         ", 0x10, 0, 0));
        off += 32;
        for e in lfn_entries("日本語の曲.mp3") {
            img[off..off + 32].copy_from_slice(&e);
            off += 32;
        }
        img[off..off + 32].copy_from_slice(&short_entry(b"JPFILE  MP3", 0x20, 3, 1500));
        // file contents: pattern byte = position / 256
        for i in 0..1500usize {
            let cluster = if i < 512 { 3 } else if i < 1024 { 5 } else { 6 };
            let within = i % 512;
            img[cluster_off(cluster) + within] = (i / 256) as u8;
        }
        for i in 0..100usize {
            img[cluster_off(4) + i] = 0xa5;
        }
        img
    }

    #[test]
    fn fat16_japanese_lfn_subdir_fragmented_seek() {
        let img = build_image();
        let mut fs = FatFs::mount_scan(SliceDisk { data: &img }).expect("mount");
        assert!(!fs.fat32);
        let mut out = [DirEntry::empty(); 16];
        let n = fs.list_files(&mut out, 4);
        assert_eq!(n, 2, "paths: {:?} {:?}", out[0].path_str(), out[1].path_str());
        let jp = out.iter().take(n).find(|e| e.path_str().contains("日本語")).expect("jp file");
        assert_eq!(jp.path_str(), "サンプル/日本語の曲.mp3");
        assert!(jp.extension_is("mp3"));
        assert_eq!(jp.size, 1500);
        let mut handle = FileHandle::new(jp);
        let mut buf = [0u8; 1500];
        let mut done = 0;
        while done < 1500 {
            let r = fs.read_file(&mut handle, &mut buf[done..]);
            assert!(r > 0);
            done += r;
        }
        for i in 0..1500 {
            assert_eq!(buf[i], (i / 256) as u8, "byte {i}");
        }
        // seek into the second fragment
        assert!(fs.seek_file(&mut handle, 1200));
        let mut b = [0u8; 16];
        assert_eq!(fs.read_file(&mut handle, &mut b), 16);
        assert_eq!(b[0], (1200 / 256) as u8);
        // short-name root file
        let short = out.iter().take(n).find(|e| e.path_str() == "SHORT.MP3").expect("short");
        let mut h2 = FileHandle::new(short);
        let mut b2 = [0u8; 100];
        assert_eq!(fs.read_file(&mut h2, &mut b2), 100);
        assert!(b2.iter().all(|&x| x == 0xa5));
    }
}
