#!/usr/bin/env python3
"""Create a bootable HibikiOS USB image for real hardware.

Produces build/oto-os-usb.img: MBR + FAT16 partition containing
/EFI/BOOT/BOOTX64.EFI. Write it to a USB stick with balenaEtcher or
Rufus (DD mode), disable Secure Boot, and boot from USB.
"""

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Internal names kept on purpose: the Cargo bin is still "oto-os"
# (renaming it would ripple through src/), and scripts/test-qemu.py
# refers to build/oto-os-usb.img. User-facing names are hibiki-os-*;
# make-release.py renames on copy into dist/ and the starter zip.
EFI = ROOT / "target/x86_64-unknown-uefi/release/oto-os.efi"
OUT = ROOT / "build/oto-os-usb.img"

SECTOR = 512
TOTAL_SECTORS = 131072  # 64 MiB
PART_START = 2048
PART_SECTORS = TOTAL_SECTORS - PART_START
SECTORS_PER_CLUSTER = 4
RESERVED = 4
FATS = 2
ROOT_ENTRIES = 512


def build() -> None:
    efi_data = EFI.read_bytes()
    root_dir_sectors = ROOT_ENTRIES * 32 // SECTOR
    # Iterate FAT size until consistent.
    fat_sectors = 64
    while True:
        data_sectors = PART_SECTORS - RESERVED - FATS * fat_sectors - root_dir_sectors
        clusters = data_sectors // SECTORS_PER_CLUSTER
        needed = (clusters + 2) * 2
        needed_sectors = (needed + SECTOR - 1) // SECTOR
        if needed_sectors <= fat_sectors:
            break
        fat_sectors = needed_sectors

    image = bytearray(TOTAL_SECTORS * SECTOR)

    # MBR partition table: one bootable FAT16 LBA partition.
    mbr = bytearray(SECTOR)
    entry = struct.pack(
        "<B3sB3sII",
        0x80, b"\x00\x02\x00", 0x0E, b"\xff\xff\xff",
        PART_START, PART_SECTORS,
    )
    mbr[446:462] = entry
    mbr[510:512] = b"\x55\xaa"
    image[0:SECTOR] = mbr

    part = PART_START * SECTOR
    # FAT16 BPB.
    bpb = bytearray(SECTOR)
    bpb[0:3] = b"\xeb\x3c\x90"
    bpb[3:11] = b"HIBIKI  "
    struct.pack_into("<H", bpb, 11, SECTOR)
    bpb[13] = SECTORS_PER_CLUSTER
    struct.pack_into("<H", bpb, 14, RESERVED)
    bpb[16] = FATS
    struct.pack_into("<H", bpb, 17, ROOT_ENTRIES)
    struct.pack_into("<H", bpb, 19, 0)  # total16
    bpb[21] = 0xF8
    struct.pack_into("<H", bpb, 22, fat_sectors)
    struct.pack_into("<H", bpb, 24, 63)
    struct.pack_into("<H", bpb, 26, 255)
    struct.pack_into("<I", bpb, 28, PART_START)
    struct.pack_into("<I", bpb, 32, PART_SECTORS)
    bpb[36] = 0x80
    bpb[38] = 0x29
    struct.pack_into("<I", bpb, 39, 0x5253544F)
    bpb[43:54] = b"HIBIKI-OS  "
    bpb[54:62] = b"FAT16   "
    bpb[510:512] = b"\x55\xaa"
    image[part:part + SECTOR] = bpb

    fat_start = part + RESERVED * SECTOR
    root_start = fat_start + FATS * fat_sectors * SECTOR
    data_start = root_start + root_dir_sectors * SECTOR

    def cluster_offset(cluster: int) -> int:
        return data_start + (cluster - 2) * SECTORS_PER_CLUSTER * SECTOR

    # Allocate clusters: 2 = EFI dir, 3 = BOOT dir, 4.. = BOOTX64.EFI.
    file_clusters = (len(efi_data) + SECTORS_PER_CLUSTER * SECTOR - 1) // (
        SECTORS_PER_CLUSTER * SECTOR)
    fat = [0] * (clusters + 2)
    fat[0] = 0xFFF8
    fat[1] = 0xFFFF
    fat[2] = 0xFFFF
    fat[3] = 0xFFFF
    for i in range(file_clusters):
        fat[4 + i] = 0xFFFF if i == file_clusters - 1 else 5 + i
    fat_bytes = struct.pack(f"<{len(fat)}H", *fat)
    for index in range(FATS):
        start = fat_start + index * fat_sectors * SECTOR
        image[start:start + len(fat_bytes)] = fat_bytes

    def dir_entry(name: bytes, attr: int, cluster: int, size: int) -> bytes:
        entry = bytearray(32)
        entry[0:11] = name
        entry[11] = attr
        struct.pack_into("<H", entry, 26, cluster)
        struct.pack_into("<I", entry, 28, size)
        return bytes(entry)

    # Root directory: EFI/
    image[root_start:root_start + 32] = dir_entry(b"EFI        ", 0x10, 2, 0)
    # EFI/: ., .., BOOT/
    efi_dir = cluster_offset(2)
    image[efi_dir:efi_dir + 32] = dir_entry(b".          ", 0x10, 2, 0)
    image[efi_dir + 32:efi_dir + 64] = dir_entry(b"..         ", 0x10, 0, 0)
    image[efi_dir + 64:efi_dir + 96] = dir_entry(b"BOOT       ", 0x10, 3, 0)
    # EFI/BOOT/: ., .., BOOTX64.EFI
    boot_dir = cluster_offset(3)
    image[boot_dir:boot_dir + 32] = dir_entry(b".          ", 0x10, 3, 0)
    image[boot_dir + 32:boot_dir + 64] = dir_entry(b"..         ", 0x10, 2, 0)
    image[boot_dir + 64:boot_dir + 96] = dir_entry(
        b"BOOTX64 EFI", 0x20, 4, len(efi_data))
    # File data.
    image[cluster_offset(4):cluster_offset(4) + len(efi_data)] = efi_data

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(image)
    print(f"{OUT} ({len(image)} bytes, BOOTX64.EFI {len(efi_data)} bytes)")


if __name__ == "__main__":
    build()
