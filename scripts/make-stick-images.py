#!/usr/bin/env python3
"""Generate FAT32 / exFAT USB-stick test images from scratch.

Used by scripts/test-qemu.py to verify the OS's from-scratch USB
mass-storage + FAT/exFAT reading. No mkfs/mtools needed: the images
are laid out byte by byte here (superfloppy layout, Japanese long
file names, subdirectories). Files are given as
[(path_inside_image, host_path), ...].
"""
import os
import struct
import sys

SECTOR = 512


def _write_sparse(path, img):
    with open(path, "wb") as f:
        chunk = 1024 * 1024
        for off in range(0, len(img), chunk):
            block = img[off:off + chunk]
            if any(block):
                f.seek(off)
                f.write(block)
        f.truncate(len(img))


def _tree(files):
    """Nested dict: name -> dict (dir) or host path (file)."""
    root = {}
    for inner, host in files:
        parts = [p for p in inner.split("/") if p]
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = host
    return root


# ---------------------------------------------------------------- FAT32

def _lfn_entries(name):
    units = [ord(c) for c in name]
    # Encode as UTF-16 code units (BMP assumed for test names).
    raw = name.encode("utf-16-le")
    units = list(struct.unpack(f"<{len(raw) // 2}H", raw))
    chunks = (len(units) + 13) // 13
    positions = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30]
    entries = []
    for seq in range(chunks, 0, -1):
        e = bytearray([0xFF] * 32)
        e[0] = seq | (0x40 if seq == chunks else 0)
        e[11] = 0x0F
        e[12] = 0
        e[13] = 0
        struct.pack_into("<H", e, 26, 0)
        for k, pos in enumerate(positions):
            idx = (seq - 1) * 13 + k
            value = units[idx] if idx < len(units) else (0 if idx == len(units) else 0xFFFF)
            struct.pack_into("<H", e, pos, value)
        entries.append(bytes(e))
    return entries


def _short_name(name, index):
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = "".join(c for c in stem.upper() if c.isascii() and c.isalnum()) or "FILE"
    ext = "".join(c for c in ext.upper() if c.isascii() and c.isalnum())[:3]
    short = f"{stem[:6]}~{index}"[:8].ljust(8)
    return (short + ext.ljust(3)).encode("ascii")


def build_fat32_image(path, files, size_mb=256):
    total_sectors = size_mb * 1024 * 1024 // SECTOR
    spc = 4
    reserved = 32
    fats = 2
    # Solve FAT size iteratively.
    fat_sectors = 1
    while True:
        data_sectors = total_sectors - reserved - fats * fat_sectors
        clusters = data_sectors // spc
        needed = ((clusters + 2) * 4 + SECTOR - 1) // SECTOR
        if needed <= fat_sectors:
            break
        fat_sectors = needed
    data_start = reserved + fats * fat_sectors
    img = bytearray(total_sectors * SECTOR)

    # Boot sector (FAT32 BPB).
    img[0:3] = b"\xeb\x58\x90"
    img[3:11] = b"HIBIKI  "
    struct.pack_into("<H", img, 11, SECTOR)
    img[13] = spc
    struct.pack_into("<H", img, 14, reserved)
    img[16] = fats
    struct.pack_into("<H", img, 17, 0)          # root entries (FAT32: 0)
    struct.pack_into("<H", img, 19, 0)          # total16
    img[21] = 0xF8
    struct.pack_into("<H", img, 22, 0)          # fat16 sectors
    struct.pack_into("<H", img, 24, 63)
    struct.pack_into("<H", img, 26, 255)
    struct.pack_into("<I", img, 28, 0)          # hidden
    struct.pack_into("<I", img, 32, total_sectors)
    struct.pack_into("<I", img, 36, fat_sectors)
    struct.pack_into("<H", img, 40, 0)          # ext flags
    struct.pack_into("<H", img, 42, 0)          # fs version
    struct.pack_into("<I", img, 44, 2)          # root cluster
    struct.pack_into("<H", img, 48, 1)          # fsinfo sector
    struct.pack_into("<H", img, 50, 6)          # backup boot
    img[64] = 0x80
    img[66] = 0x29
    struct.pack_into("<I", img, 67, 0x20261228)
    img[71:82] = b"HIBIKI USB "
    img[82:90] = b"FAT32   "
    img[510] = 0x55
    img[511] = 0xAA
    # FSInfo (sector 1) + backup boot (sector 6).
    img[SECTOR:SECTOR + 4] = b"RRaA"
    img[SECTOR + 484:SECTOR + 488] = b"rrAa"
    struct.pack_into("<I", img, SECTOR + 488, 0xFFFFFFFF)
    struct.pack_into("<I", img, SECTOR + 492, 3)
    img[SECTOR + 510] = 0x55
    img[SECTOR + 511] = 0xAA
    img[6 * SECTOR:7 * SECTOR] = img[0:SECTOR]

    fat = [0] * (clusters + 2)
    fat[0] = 0x0FFFFFF8
    fat[1] = 0xFFFFFFFF
    next_cluster = [2]

    def cluster_off(cluster):
        return (data_start + (cluster - 2) * spc) * SECTOR

    def alloc(data):
        """Allocate a contiguous chain holding data; return first cluster."""
        count = max(1, (len(data) + spc * SECTOR - 1) // (spc * SECTOR))
        first = next_cluster[0]
        for i in range(count):
            fat[first + i] = first + i + 1 if i + 1 < count else 0x0FFFFFFF
        next_cluster[0] += count
        img[cluster_off(first):cluster_off(first) + len(data)] = data
        return first

    def dir_bytes(node, self_cluster, parent_cluster):
        entries = []
        if parent_cluster is not None:
            for name, cluster in ((".", self_cluster), ("..", parent_cluster)):
                e = bytearray(32)
                e[0:11] = name.ljust(11).encode("ascii")
                e[11] = 0x10
                struct.pack_into("<H", e, 20, cluster >> 16)
                struct.pack_into("<H", e, 26, cluster & 0xFFFF)
                entries.append(bytes(e))
        index = 0
        for name in sorted(node):
            index += 1
            value = node[name]
            entries.extend(_lfn_entries(name))
            e = bytearray(32)
            e[0:11] = _short_name(name, index)
            if isinstance(value, dict):
                e[11] = 0x10
                cluster = build_dir(value, self_cluster)
                size = 0
            else:
                e[11] = 0x20
                with open(value, "rb") as f:
                    data = f.read()
                cluster = alloc(data) if data else 0
                size = len(data)
            struct.pack_into("<H", e, 20, cluster >> 16)
            struct.pack_into("<H", e, 26, cluster & 0xFFFF)
            struct.pack_into("<I", e, 28, size)
            entries.append(bytes(e))
        return b"".join(entries)

    def build_dir(node, parent_cluster):
        # Reserve the cluster first so children can reference it.
        cluster = next_cluster[0]
        next_cluster[0] += 1
        fat[cluster] = 0x0FFFFFFF
        data = dir_bytes(node, cluster, parent_cluster)
        if len(data) > spc * SECTOR:
            raise ValueError("directory too large for one cluster in test image")
        img[cluster_off(cluster):cluster_off(cluster) + len(data)] = data
        return cluster

    root = _tree(files)
    root_cluster = build_dir(root, None)
    assert root_cluster == 2, root_cluster

    for fat_index in range(fats):
        base = (reserved + fat_index * fat_sectors) * SECTOR
        for i, value in enumerate(fat):
            if value:
                struct.pack_into("<I", img, base + i * 4, value)

    _write_sparse(path, img)
    return len(img)


# ---------------------------------------------------------------- exFAT

def _exfat_checksum(entries):
    total = 0
    for index, entry in enumerate(entries):
        for i, byte in enumerate(entry):
            if index == 0 and i in (2, 3):
                continue
            total = ((total << 31) | (total >> 1)) & 0xFFFFFFFF
            total = (total + byte) & 0xFFFFFFFF
    return total & 0xFFFF


def _exfat_file_set(name, is_dir, first_cluster, size, no_fat_chain):
    raw = name.encode("utf-16-le")
    units = list(struct.unpack(f"<{len(raw) // 2}H", raw))
    name_entries = (len(units) + 14) // 15
    primary = bytearray(32)
    primary[0] = 0x85
    primary[1] = 1 + name_entries
    struct.pack_into("<H", primary, 4, 0x10 if is_dir else 0x20)
    stream = bytearray(32)
    stream[0] = 0xC0
    stream[1] = 0x01 | (0x02 if no_fat_chain else 0)
    stream[3] = len(units)
    struct.pack_into("<Q", stream, 8, size)
    struct.pack_into("<I", stream, 20, first_cluster)
    struct.pack_into("<Q", stream, 24, size)
    entries = [primary, stream]
    for chunk in range(name_entries):
        e = bytearray(32)
        e[0] = 0xC1
        for i in range(15):
            idx = chunk * 15 + i
            if idx < len(units):
                struct.pack_into("<H", e, 2 + i * 2, units[idx])
        entries.append(e)
    struct.pack_into("<H", entries[0], 2, _exfat_checksum(entries))
    return b"".join(bytes(e) for e in entries)


def build_exfat_image(path, files, size_mb=64):
    total_sectors = size_mb * 1024 * 1024 // SECTOR
    spc = 8
    fat_offset = 24
    heap_offset = 2048
    cluster_count = (total_sectors - heap_offset) // spc
    fat_length = ((cluster_count + 2) * 4 + SECTOR - 1) // SECTOR
    img = bytearray(total_sectors * SECTOR)

    img[0:3] = b"\xeb\x76\x90"
    img[3:11] = b"EXFAT   "
    struct.pack_into("<Q", img, 64, 0)
    struct.pack_into("<Q", img, 72, total_sectors)
    struct.pack_into("<I", img, 80, fat_offset)
    struct.pack_into("<I", img, 84, fat_length)
    struct.pack_into("<I", img, 88, heap_offset)
    struct.pack_into("<I", img, 92, cluster_count)
    struct.pack_into("<I", img, 96, 2)       # root cluster
    struct.pack_into("<I", img, 100, 0x20261228)
    struct.pack_into("<H", img, 104, 0x0100)
    img[108] = 9                              # 512 B sectors
    img[109] = 3                              # 8 sectors/cluster
    img[110] = 1                              # one FAT
    img[111] = 0x80
    img[510] = 0x55
    img[511] = 0xAA
    # Backup boot region (sectors 12..23) mirrors 0..11.
    img[12 * SECTOR:24 * SECTOR] = img[0:12 * SECTOR]

    fat = [0] * (cluster_count + 2)
    fat[0] = 0xFFFFFFF8
    fat[1] = 0xFFFFFFFF
    next_cluster = [2]

    def cluster_off(cluster):
        return (heap_offset + (cluster - 2) * spc) * SECTOR

    def alloc(data, no_fat_chain):
        count = max(1, (len(data) + spc * SECTOR - 1) // (spc * SECTOR))
        first = next_cluster[0]
        for i in range(count):
            if no_fat_chain:
                fat[first + i] = 0xFFFFFFFF
            else:
                fat[first + i] = first + i + 1 if i + 1 < count else 0xFFFFFFFF
        next_cluster[0] += count
        img[cluster_off(first):cluster_off(first) + len(data)] = data
        return first

    def dir_bytes(node, is_root):
        entries = []
        if is_root:
            label = bytearray(32)
            label[0] = 0x83
            label[1] = 10
            for i, u in enumerate(struct.unpack("<10H", "HIBIKI USB".encode("utf-16-le"))):
                struct.pack_into("<H", label, 2 + i * 2, u)
            entries.append(bytes(label))
            bitmap = bytearray(32)
            bitmap[0] = 0x81
            struct.pack_into("<I", bitmap, 20, bitmap_cluster)
            struct.pack_into("<Q", bitmap, 24, (cluster_count + 7) // 8)
            entries.append(bytes(bitmap))
            upcase = bytearray(32)
            upcase[0] = 0x82
            struct.pack_into("<I", upcase, 20, upcase_cluster)
            struct.pack_into("<Q", upcase, 24, 0)
            entries.append(bytes(upcase))
        for name in sorted(node):
            value = node[name]
            if isinstance(value, dict):
                cluster = build_dir(value, False)
                entries.append(_exfat_file_set(name, True, cluster, spc * SECTOR, False))
            else:
                with open(value, "rb") as f:
                    data = f.read()
                # Alternate chain styles so both paths are exercised:
                # even-sized names contiguous (NoFatChain), odd via FAT.
                no_fat = len(name) % 2 == 0
                cluster = alloc(data, no_fat) if data else 0
                entries.append(_exfat_file_set(name, False, cluster, len(data), no_fat))
        return b"".join(entries)

    def build_dir(node, is_root):
        cluster = next_cluster[0]
        next_cluster[0] += 1
        fat[cluster] = 0xFFFFFFFF
        data = dir_bytes(node, is_root)
        if len(data) > spc * SECTOR:
            raise ValueError("directory too large for one cluster in test image")
        img[cluster_off(cluster):cluster_off(cluster) + len(data)] = data
        return cluster

    # Root (2), allocation bitmap (3), upcase table (4), then files.
    root = _tree(files)
    root_cluster = next_cluster[0]
    next_cluster[0] += 1
    fat[root_cluster] = 0xFFFFFFFF
    bitmap_cluster = alloc(bytes((cluster_count + 7) // 8), True)
    upcase_cluster = alloc(b"\x00" * SECTOR, True)
    data = dir_bytes(root, True)
    img[cluster_off(root_cluster):cluster_off(root_cluster) + len(data)] = data
    assert root_cluster == 2

    base = fat_offset * SECTOR
    for i, value in enumerate(fat):
        if value:
            struct.pack_into("<I", img, base + i * 4, value)

    _write_sparse(path, img)
    return len(img)


if __name__ == "__main__":
    # CLI: make-stick-images.py <fat32|exfat> <out.img> <inner=host>...
    kind, out = sys.argv[1], sys.argv[2]
    pairs = []
    for arg in sys.argv[3:]:
        inner, host = arg.split("=", 1)
        pairs.append((inner, host))
    builder = build_fat32_image if kind == "fat32" else build_exfat_image
    size = builder(out, pairs)
    print(out, size, "bytes")
