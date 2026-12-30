#!/usr/bin/env bash
# Build HibikiOS and boot in QEMU.
# (build/oto-os-usb.img is an internal intermediate name; see make-usb-image.py)
# music/ is an AHCI FAT disk; usb-music/ is a virtual USB memory stick.
# Usage: ./scripts/run-qemu.sh [--serial]
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

cargo build --release
python3 scripts/make-usb-image.py

OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS_SRC="${OVMF_VARS_SRC:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
if [ ! -f "$OVMF_CODE" ]; then
    echo "OVMF firmware not found at $OVMF_CODE (install the 'ovmf' package)" >&2
    exit 1
fi
mkdir -p build usb-music
if [ ! -f build/OVMF_VARS.fd ]; then
    cp "$OVMF_VARS_SRC" build/OVMF_VARS.fd
fi

ARGS=(
    -machine q35
    -m 512M
    -vga std
    -drive "if=pflash,format=raw,readonly=on,file=$OVMF_CODE"
    -drive "if=pflash,format=raw,file=build/OVMF_VARS.fd"
    -drive "id=bootdisk,format=raw,file=build/oto-os-usb.img,if=none"
    -device "ide-hd,drive=bootdisk,bootindex=0"
    -device "ich9-ahci,id=ahci"
    -drive "id=musicdisk,format=raw,file=fat:rw:music,if=none"
    -device "ide-hd,drive=musicdisk,bus=ahci.0,bootindex=1"
    -device qemu-xhci,id=xhci
    -device usb-tablet,bus=xhci.0
    -drive "id=usbstick,format=raw,file=fat:rw:usb-music,if=none"
    -device "usb-storage,drive=usbstick,bus=xhci.0"
    -audiodev "pa,id=snd0"
    -device intel-hda,id=hda
    -device hda-output,audiodev=snd0
)
if [ "${1:-}" = "--serial" ]; then
    ARGS+=(-serial stdio)
else
    ARGS+=(-serial none)
fi
exec qemu-system-x86_64 "${ARGS[@]}"
