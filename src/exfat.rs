//! From-scratch read-only exFAT filesystem (Microsoft exFAT
//! specification), because most USB memory sticks sold today are
//! formatted exFAT rather than FAT32. Supports MBR/GPT partitions and
//! superfloppy layout, Japanese long names (UTF-16), subdirectories,
//! FAT-chain and NoFatChain (contiguous) files, and streaming reads
//! with seek. Read-only: nothing here can modify the volume.

use crate::fat::{BlockDevice, DirEntry, FileHandle};
use crate::source::ByteSource;

fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3],
        b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

pub struct ExFatFs<D: BlockDevice> {
    pub dev: D,
    /// Byte offset of the partition within the device.
    partition_offset: u64,
    /// Bytes per sector (512..=4096).
    /// Bytes per cluster.
    cluster_bytes: u64,
    /// Byte offset (from partition start) of the first FAT.
    fat_offset: u64,
    /// Byte offset (from partition start) of cluster 2.
    heap_offset: u64,
    cluster_count: u32,
    root_cluster: u32,
    fat_cache: [u8; 512],
    fat_cache_lba: u64,
    sector_cache: [u8; 512],
    sector_cache_lba: u64,
}

impl<D: BlockDevice> ExFatFs<D> {
    /// Read `buf.len()` bytes at a device byte offset that is a
    /// multiple of 512 (all exFAT structures we touch are).
    fn read_at(&mut self, byte_offset: u64, buf: &mut [u8]) -> bool {
        debug_assert!(byte_offset % 512 == 0 && buf.len() % 512 == 0);
        self.dev.read_sectors(byte_offset / 512, buf)
    }

    fn try_mount(mut dev: D, partition_lba: u64) -> Option<Self> {
        let mut boot = [0u8; 512];
        if !dev.read_sectors(partition_lba, &mut boot) {
            return None;
        }
        if &boot[3..11] != b"EXFAT   " {
            return None;
        }
        // The BPB area of an exFAT boot sector must be zero.
        if boot[11..64].iter().any(|&b| b != 0) {
            return None;
        }
        let fat_offset_sectors = rd32(&boot, 80) as u64;
        let fat_length_sectors = rd32(&boot, 84) as u64;
        let heap_offset_sectors = rd32(&boot, 88) as u64;
        let cluster_count = rd32(&boot, 92);
        let root_cluster = rd32(&boot, 96);
        let bytes_per_sector_shift = boot[108];
        let sectors_per_cluster_shift = boot[109];
        let num_fats = boot[110];
        if !(9..=12).contains(&bytes_per_sector_shift)
            || sectors_per_cluster_shift > 25
            || num_fats == 0
            || fat_offset_sectors == 0
            || fat_length_sectors == 0
            || heap_offset_sectors == 0
            || cluster_count == 0
            || root_cluster < 2
            || root_cluster >= cluster_count + 2
        {
            return None;
        }
        let sector_bytes = 1u64 << bytes_per_sector_shift;
        let cluster_bytes = sector_bytes << sectors_per_cluster_shift;
        if cluster_bytes > 64 * 1024 * 1024 {
            return None;
        }
        Some(Self {
            dev,
            partition_offset: partition_lba * 512,
            cluster_bytes,
            fat_offset: fat_offset_sectors * sector_bytes,
            heap_offset: heap_offset_sectors * sector_bytes,
            cluster_count,
            root_cluster,
            fat_cache: [0; 512],
            fat_cache_lba: u64::MAX,
            sector_cache: [0; 512],
            sector_cache_lba: u64::MAX,
        })
    }

    /// Mount by scanning partition tables (superfloppy, MBR, GPT).
    pub fn mount_scan(mut dev: D) -> Option<Self> {
        let mut candidates = [u64::MAX; 16];
        let n = crate::fat::scan_partition_lbas(&mut dev, &mut candidates);
        for &lba in candidates.iter().take(n) {
            // try_mount consumes the device; only the first plausible
            // candidate can be attempted without a way to get it back,
            // so check the signature first with a borrowed read.
            let mut boot = [0u8; 512];
            if dev.read_sectors(lba, &mut boot) && &boot[3..11] == b"EXFAT   " {
                return Self::try_mount(dev, lba);
            }
        }
        None
    }

    fn cluster_offset(&self, cluster: u32) -> u64 {
        self.partition_offset
            + self.heap_offset
            + (cluster.saturating_sub(2) as u64) * self.cluster_bytes
    }

    fn next_cluster(&mut self, cluster: u32) -> Option<u32> {
        let offset = self.partition_offset + self.fat_offset + cluster as u64 * 4;
        let lba = offset / 512;
        if self.fat_cache_lba != lba {
            let mut buf = [0u8; 512];
            if !self.dev.read_sectors(lba, &mut buf) {
                return None;
            }
            self.fat_cache = buf;
            self.fat_cache_lba = lba;
        }
        let within = (offset % 512) as usize;
        let next = rd32(&self.fat_cache, within);
        if next >= 0xffff_fff8 || next < 2 || next >= self.cluster_count + 2 {
            None
        } else {
            Some(next)
        }
    }

    fn read_sector_cached(&mut self, byte_offset: u64) -> Option<[u8; 512]> {
        let lba = byte_offset / 512;
        if self.sector_cache_lba != lba {
            let mut buf = [0u8; 512];
            if !self.dev.read_sectors(lba, &mut buf) {
                return None;
            }
            self.sector_cache = buf;
            self.sector_cache_lba = lba;
        }
        Some(self.sector_cache)
    }

    /// Collect files (recursive, depth-limited), sorted by path.
    /// Same contract as FatFs::list_files.
    pub fn list_files(&mut self, out: &mut [DirEntry], max_depth: usize) -> usize {
        let mut count = 0usize;
        let mut path = [0u8; 192];
        let root = self.root_cluster;
        self.list_dir(root, false, 0, &mut path, 0, 0, max_depth, out, &mut count);
        for i in 1..count {
            let mut j = i;
            while j > 0 && out[j - 1].path_str() > out[j].path_str() {
                out.swap(j - 1, j);
                j -= 1;
            }
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    fn list_dir(
        &mut self,
        first_cluster: u32,
        no_fat_chain: bool,
        data_len: u64,
        path: &mut [u8; 192],
        path_len: usize,
        depth: usize,
        max_depth: usize,
        out: &mut [DirEntry],
        count: &mut usize,
    ) {
        // Entry-set assembly state, carried across sectors/clusters.
        let mut pending = PendingSet::new();
        let mut cluster = first_cluster;
        let mut cluster_index = 0u64;
        let max_clusters = if no_fat_chain && data_len > 0 {
            data_len.div_ceil(self.cluster_bytes)
        } else {
            self.cluster_count as u64 + 2
        };
        loop {
            if cluster < 2 || cluster_index >= max_clusters || *count >= out.len() {
                return;
            }
            let base = self.cluster_offset(cluster);
            let mut offset = 0u64;
            while offset < self.cluster_bytes {
                let sector = match self.read_sector_cached(base + offset) {
                    Some(s) => s,
                    None => return,
                };
                for i in 0..16 {
                    let entry = &sector[i * 32..i * 32 + 32];
                    if entry[0] == 0x00 {
                        return; // end of directory
                    }
                    if let Some(done) = pending.feed(entry) {
                        self.emit(done, path, path_len, depth, max_depth, out, count);
                        if *count >= out.len() {
                            return;
                        }
                    }
                }
                offset += 512;
            }
            cluster_index += 1;
            if no_fat_chain {
                cluster += 1;
            } else {
                match self.next_cluster(cluster) {
                    Some(next) => cluster = next,
                    None => return,
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        set: CompletedSet,
        path: &mut [u8; 192],
        path_len: usize,
        depth: usize,
        max_depth: usize,
        out: &mut [DirEntry],
        count: &mut usize,
    ) {
        let mut entry = DirEntry::empty();
        entry.name_len = utf16_to_utf8(&set.name[..set.name_len], &mut entry.name);
        if entry.name_len == 0 {
            return;
        }
        let mut plen = path_len;
        entry.path[..plen].copy_from_slice(&path[..plen]);
        if plen > 0 && plen < 191 {
            entry.path[plen] = b'/';
            plen += 1;
        }
        let copy_n = entry.name_len.min(192 - plen);
        entry.path[plen..plen + copy_n].copy_from_slice(&entry.name[..copy_n]);
        entry.path_len = plen + copy_n;
        entry.size = set.data_len;
        entry.first_cluster = set.first_cluster;
        entry.is_dir = set.is_dir;
        entry.no_fat_chain = set.no_fat_chain;
        if set.is_dir {
            if depth < max_depth && set.first_cluster >= 2 {
                let saved_path = *path;
                let new_len = entry.path_len;
                path[..new_len].copy_from_slice(&entry.path[..new_len]);
                self.list_dir(
                    set.first_cluster,
                    set.no_fat_chain,
                    set.data_len,
                    path,
                    new_len,
                    depth + 1,
                    max_depth,
                    out,
                    count,
                );
                *path = saved_path;
            }
        } else if *count < out.len() {
            out[*count] = entry;
            *count += 1;
        }
    }

    fn cluster_at(&mut self, handle: &mut FileHandle, index: u64) -> Option<u32> {
        if handle.no_fat_chain {
            let cluster = handle.first_cluster as u64 + index;
            if cluster >= self.cluster_count as u64 + 2 {
                return None;
            }
            return Some(cluster as u32);
        }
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
        while done < buf.len() && handle.pos < handle.size {
            let index = handle.pos / self.cluster_bytes;
            let within = (handle.pos % self.cluster_bytes) as usize;
            let cluster = match self.cluster_at(handle, index) {
                Some(c) => c,
                None => break,
            };
            let byte_offset = self.cluster_offset(cluster) + within as u64;
            let sector_off = (byte_offset % 512) as usize;
            let want = (buf.len() - done)
                .min(512 - sector_off)
                .min((handle.size - handle.pos) as usize);
            if sector_off == 0 && want >= 512 {
                let cluster_remaining = (self.cluster_bytes - within as u64) as usize;
                let run = (buf.len() - done)
                    .min(cluster_remaining)
                    .min((handle.size - handle.pos) as usize)
                    & !511;
                if run >= 512 {
                    if !self.read_at(byte_offset, &mut buf[done..done + run]) {
                        break;
                    }
                    done += run;
                    handle.pos += run as u64;
                    continue;
                }
            }
            let sector = match self.read_sector_cached(byte_offset - sector_off as u64) {
                Some(s) => s,
                None => break,
            };
            buf[done..done + want].copy_from_slice(&sector[sector_off..sector_off + want]);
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

/// ByteSource adapter over an exFAT file.
pub struct ExFatSource<'a, D: BlockDevice> {
    pub fs: &'a mut ExFatFs<D>,
    pub handle: &'a mut FileHandle,
}

impl<D: BlockDevice> ByteSource for ExFatSource<'_, D> {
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

// ---- Directory entry sets ------------------------------------------

struct CompletedSet {
    is_dir: bool,
    no_fat_chain: bool,
    first_cluster: u32,
    data_len: u64,
    name: [u16; 128],
    name_len: usize,
}

/// Assembles one exFAT entry set (primary 0x85 + stream 0xC0 + name
/// 0xC1...) and verifies the set checksum before emitting it, so a
/// torn/corrupt directory never produces phantom tracks.
struct PendingSet {
    active: bool,
    in_use: bool,
    is_file_primary: bool,
    secondaries_left: usize,
    checksum_expected: u16,
    checksum: u32,
    is_dir: bool,
    // stream extension
    have_stream: bool,
    no_fat_chain: bool,
    first_cluster: u32,
    data_len: u64,
    name_units_expected: usize,
    name: [u16; 128],
    name_len: usize,
}

impl PendingSet {
    fn new() -> Self {
        Self {
            active: false,
            in_use: false,
            is_file_primary: false,
            secondaries_left: 0,
            checksum_expected: 0,
            checksum: 0,
            is_dir: false,
            have_stream: false,
            no_fat_chain: false,
            first_cluster: 0,
            data_len: 0,
            name_units_expected: 0,
            name: [0; 128],
            name_len: 0,
        }
    }

    fn accumulate(&mut self, entry: &[u8], skip_checksum_field: bool) {
        for (i, &byte) in entry.iter().enumerate() {
            if skip_checksum_field && (i == 2 || i == 3) {
                continue;
            }
            self.checksum = (self.checksum << 31) | (self.checksum >> 1);
            self.checksum = self.checksum.wrapping_add(byte as u32);
        }
    }

    /// Feed one 32-byte directory entry. Returns a completed file set.
    fn feed(&mut self, entry: &[u8]) -> Option<CompletedSet> {
        let entry_type = entry[0];
        let is_primary = entry_type & 0x40 == 0;
        if is_primary {
            // A new primary starts a new set (any previous incomplete
            // set is abandoned).
            *self = PendingSet::new();
            self.active = true;
            self.in_use = entry_type & 0x80 != 0;
            self.is_file_primary = entry_type == 0x85;
            self.secondaries_left = entry[1] as usize;
            self.checksum_expected = rd16(entry, 2);
            self.is_dir = rd16(entry, 4) & 0x10 != 0;
            self.accumulate(entry, true);
            if self.secondaries_left == 0 {
                self.active = false;
            }
            return None;
        }
        if !self.active || self.secondaries_left == 0 {
            return None;
        }
        self.accumulate(entry, false);
        self.secondaries_left -= 1;
        match entry_type {
            0xc0 => {
                // Stream extension.
                self.have_stream = true;
                self.no_fat_chain = entry[1] & 0x02 != 0;
                self.name_units_expected = entry[3] as usize;
                self.first_cluster = rd32(entry, 20);
                self.data_len = rd64(entry, 24);
            }
            0xc1 => {
                // File name extension: 15 UTF-16 units.
                for i in 0..15 {
                    if self.name_len < 128 {
                        self.name[self.name_len] = rd16(entry, 2 + i * 2);
                        self.name_len += 1;
                    }
                }
            }
            _ => {}
        }
        if self.secondaries_left > 0 {
            return None;
        }
        self.active = false;
        if !self.in_use || !self.is_file_primary || !self.have_stream {
            return None;
        }
        if (self.checksum & 0xffff) as u16 != self.checksum_expected {
            return None;
        }
        let name_len = self.name_len.min(self.name_units_expected).min(128);
        if name_len == 0 {
            return None;
        }
        Some(CompletedSet {
            is_dir: self.is_dir,
            no_fat_chain: self.no_fat_chain,
            first_cluster: self.first_cluster,
            data_len: self.data_len,
            name: self.name,
            name_len,
        })
    }
}

fn utf16_to_utf8(units: &[u16], out: &mut [u8; 128]) -> usize {
    let mut written = 0usize;
    let mut i = 0usize;
    while i < units.len() {
        let u = units[i];
        i += 1;
        if u == 0 {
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

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::fat::SliceDisk;
    use std::vec;
    use std::vec::Vec;

    const SECTOR: usize = 512;
    const SPC: usize = 8; // 4 KiB clusters
    const FAT_OFF: usize = 24; // sectors
    const HEAP_OFF: usize = 32; // sectors

    fn put16(img: &mut [u8], off: usize, v: u16) {
        img[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put32(img: &mut [u8], off: usize, v: u32) {
        img[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put64(img: &mut [u8], off: usize, v: u64) {
        img[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn cluster_off(cluster: usize) -> usize {
        (HEAP_OFF + (cluster - 2) * SPC) * SECTOR
    }

    fn set_checksum(entries: &[[u8; 32]]) -> u16 {
        let mut sum: u32 = 0;
        for (index, entry) in entries.iter().enumerate() {
            for (i, &byte) in entry.iter().enumerate() {
                if index == 0 && (i == 2 || i == 3) {
                    continue;
                }
                sum = (sum << 31) | (sum >> 1);
                sum = sum.wrapping_add(byte as u32);
            }
        }
        (sum & 0xffff) as u16
    }

    /// Build a file entry set (primary + stream + name entries).
    fn file_set(name: &str, is_dir: bool, first_cluster: u32, size: u64, no_fat: bool) -> Vec<[u8; 32]> {
        let units: Vec<u16> = name.encode_utf16().collect();
        let name_entries = units.len().div_ceil(15);
        let mut primary = [0u8; 32];
        primary[0] = 0x85;
        primary[1] = (1 + name_entries) as u8;
        put16(&mut primary, 4, if is_dir { 0x10 } else { 0x20 });
        let mut stream = [0u8; 32];
        stream[0] = 0xc0;
        stream[1] = 0x01 | if no_fat { 0x02 } else { 0 };
        stream[3] = units.len() as u8;
        put64(&mut stream, 8, size); // valid data length
        put32(&mut stream, 20, first_cluster);
        put64(&mut stream, 24, size);
        let mut entries = vec![primary, stream];
        for chunk in 0..name_entries {
            let mut e = [0u8; 32];
            e[0] = 0xc1;
            for i in 0..15 {
                let idx = chunk * 15 + i;
                if idx < units.len() {
                    put16(&mut e, 2 + i * 2, units[idx]);
                }
            }
            entries.push(e);
        }
        let checksum = set_checksum(&entries);
        put16(&mut entries[0], 2, checksum);
        entries
    }

    fn write_entries(img: &mut [u8], mut off: usize, entries: &[[u8; 32]]) -> usize {
        for e in entries {
            img[off..off + 32].copy_from_slice(e);
            off += 32;
        }
        off
    }

    /// Synthetic exFAT volume: root has a Japanese subdir and a
    /// NoFatChain root file; the subdir has a fragmented Japanese
    /// file, a deleted file, and a corrupt-checksum file.
    fn build_image() -> Vec<u8> {
        let cluster_count = 256usize;
        let total_sectors = HEAP_OFF + cluster_count * SPC;
        let mut img = vec![0u8; total_sectors * SECTOR];
        img[0] = 0xeb;
        img[1] = 0x76;
        img[2] = 0x90;
        img[3..11].copy_from_slice(b"EXFAT   ");
        put64(&mut img, 64, 0); // partition offset
        put64(&mut img, 72, total_sectors as u64); // volume length
        put32(&mut img, 80, FAT_OFF as u32);
        put32(&mut img, 84, 8); // fat length sectors
        put32(&mut img, 88, HEAP_OFF as u32);
        put32(&mut img, 92, cluster_count as u32);
        put32(&mut img, 96, 2); // root cluster
        put32(&mut img, 100, 0x1234_5678); // serial
        put16(&mut img, 104, 0x0100); // fs revision
        img[108] = 9; // 512 B sectors
        img[109] = 3; // 8 sectors/cluster
        img[110] = 1; // one FAT
        img[510] = 0x55;
        img[511] = 0xaa;
        // FAT: 2 root EOC, 3 subdir EOC, 4 -> 6 -> EOC (fragmented)
        let fat = FAT_OFF * SECTOR;
        put32(&mut img, fat, 0xffff_fff8);
        put32(&mut img, fat + 4, 0xffff_ffff);
        for cluster in [2usize, 3, 6] {
            put32(&mut img, fat + cluster * 4, 0xffff_ffff);
        }
        put32(&mut img, fat + 4 * 4, 6);
        // Root directory (cluster 2): label, bitmap, upcase, subdir, root file.
        let mut off = cluster_off(2);
        let mut label = [0u8; 32];
        label[0] = 0x83;
        label[1] = 3;
        for (i, u) in "OTO".encode_utf16().enumerate() {
            put16(&mut label, 2 + i * 2, u);
        }
        off = write_entries(&mut img, off, &[label]);
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0x81;
        put32(&mut bitmap, 20, 20);
        put64(&mut bitmap, 24, 32);
        off = write_entries(&mut img, off, &[bitmap]);
        let mut upcase = [0u8; 32];
        upcase[0] = 0x82;
        put32(&mut upcase, 20, 21);
        put64(&mut upcase, 24, 100);
        off = write_entries(&mut img, off, &[upcase]);
        off = write_entries(&mut img, off, &file_set("サンプル", true, 3, 4096, false));
        off = write_entries(
            &mut img,
            off,
            &file_set("ルート曲.wav", false, 8, 9000, true),
        );
        let _ = off;
        // Subdirectory (cluster 3).
        let mut off = cluster_off(3);
        off = write_entries(
            &mut img,
            off,
            &file_set("日本語の曲.mp3", false, 4, 5000, false),
        );
        // Deleted set: in-use bits cleared.
        let mut deleted = file_set("消えた曲.mp3", false, 12, 100, false);
        for e in deleted.iter_mut() {
            e[0] &= 0x7f;
        }
        off = write_entries(&mut img, off, &deleted);
        // Corrupt checksum set.
        let mut corrupt = file_set("壊れた曲.mp3", false, 13, 100, false);
        corrupt[0][2] ^= 0xff;
        write_entries(&mut img, off, &corrupt);
        // File contents: pattern byte = position / 256.
        for i in 0..5000usize {
            let cluster = if i < 4096 { 4 } else { 6 };
            img[cluster_off(cluster) + (i % 4096)] = (i / 256) as u8;
        }
        for i in 0..9000usize {
            let cluster = 8 + i / 4096;
            img[cluster_off(cluster) + (i % 4096)] = ((i / 256) ^ 0x5a) as u8;
        }
        img
    }

    #[test]
    fn exfat_japanese_subdir_fragmented_and_nofatchain() {
        let img = build_image();
        let mut fs = ExFatFs::mount_scan(SliceDisk { data: &img }).expect("mount exfat");
        let mut out = [DirEntry::empty(); 16];
        let n = fs.list_files(&mut out, 4);
        assert_eq!(n, 2, "paths: {:?} {:?}", out[0].path_str(), out[1].path_str());
        let jp = out.iter().take(n).find(|e| e.path_str().contains("日本語")).expect("jp");
        assert_eq!(jp.path_str(), "サンプル/日本語の曲.mp3");
        assert_eq!(jp.size, 5000);
        assert!(!jp.no_fat_chain);
        let mut handle = FileHandle::new(jp);
        let mut buf = [0u8; 5000];
        let mut done = 0;
        while done < 5000 {
            let r = fs.read_file(&mut handle, &mut buf[done..]);
            assert!(r > 0);
            done += r;
        }
        for i in 0..5000 {
            assert_eq!(buf[i], (i / 256) as u8, "byte {i}");
        }
        // Seek across the fragment boundary.
        assert!(fs.seek_file(&mut handle, 4500));
        let mut b = [0u8; 16];
        assert_eq!(fs.read_file(&mut handle, &mut b), 16);
        assert_eq!(b[0], (4500 / 256) as u8);
        // NoFatChain root file spanning 3 clusters.
        let root = out.iter().take(n).find(|e| e.path_str() == "ルート曲.wav").expect("root");
        assert!(root.no_fat_chain);
        let mut h2 = FileHandle::new(root);
        let mut buf2 = vec![0u8; 9000];
        let mut done = 0;
        while done < 9000 {
            let r = fs.read_file(&mut h2, &mut buf2[done..]);
            assert!(r > 0);
            done += r;
        }
        for i in 0..9000 {
            assert_eq!(buf2[i], ((i / 256) ^ 0x5a) as u8, "byte {i}");
        }
        assert!(fs.seek_file(&mut h2, 8192));
        let mut b2 = [0u8; 8];
        assert_eq!(fs.read_file(&mut h2, &mut b2), 8);
        assert_eq!(b2[0], ((8192 / 256) ^ 0x5a) as u8);
    }

    #[test]
    fn exfat_rejects_fat_and_garbage() {
        let zeros = vec![0u8; 64 * 512];
        assert!(ExFatFs::mount_scan(SliceDisk { data: &zeros }).is_none());
        let mut img = build_image();
        img[3] = b'X';
        assert!(ExFatFs::mount_scan(SliceDisk { data: &img }).is_none());
    }

    #[test]
    fn exfat_mbr_partition() {
        let inner = build_image();
        let part_lba = 2048usize;
        let mut img = vec![0u8; (part_lba + inner.len() / 512) * 512];
        img[446 + 4] = 0x07; // partition type
        put32(&mut img, 446 + 8, part_lba as u32);
        put32(&mut img, 446 + 12, (inner.len() / 512) as u32);
        img[510] = 0x55;
        img[511] = 0xaa;
        img[part_lba * 512..part_lba * 512 + inner.len()].copy_from_slice(&inner);
        let mut fs = ExFatFs::mount_scan(SliceDisk { data: &img }).expect("mount mbr exfat");
        let mut out = [DirEntry::empty(); 16];
        assert_eq!(fs.list_files(&mut out, 4), 2);
    }
}
