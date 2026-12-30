#!/usr/bin/env python3
"""Build the Windows starter zip + standalone EFI/image.

Outputs in dist/ (user-facing names use hibiki-os):
  hibiki-os-v<VERSION>-windows.zip  (bat + usb image + OVMF pair + README)
  hibiki-os-v<VERSION>.efi
  hibiki-os-v<VERSION>-usb.img
  SHA256SUMS.txt
"""
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
# Bump together with Cargo.toml version, README title and the .bat
# at release time.
VERSION = "0.4.1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env["PATH"]
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "scripts/make-usb-image.py"], cwd=ROOT, check=True)

    os.makedirs(DIST, exist_ok=True)
    # Internal build artifacts keep the oto-os name (Cargo bin name;
    # test-qemu.py also refers to build/oto-os-usb.img). Everything
    # shipped to users is renamed to hibiki-os here.
    efi_src = os.path.join(ROOT, "target/x86_64-unknown-uefi/release/oto-os.efi")
    img_src = os.path.join(ROOT, "build/oto-os-usb.img")
    efi_out = os.path.join(DIST, f"hibiki-os-v{VERSION}.efi")
    img_out = os.path.join(DIST, f"hibiki-os-v{VERSION}-usb.img")
    shutil.copy(efi_src, efi_out)
    shutil.copy(img_src, img_out)

    zip_path = os.path.join(DIST, f"hibiki-os-v{VERSION}-windows.zip")
    folder = f"hibiki-os-v{VERSION}"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(ROOT, "run-hibiki-os.bat"), f"{folder}/run-hibiki-os.bat")
        z.write(img_src, f"{folder}/hibiki-os-usb.img")
        z.write(os.path.join(ROOT, "README.md"), f"{folder}/README.md")
        z.write(os.path.join(ROOT, "LICENSE"), f"{folder}/LICENSE")
        # Third-party license texts (fonts: OFL-1.1, bundled OVMF: EDK II).
        lic = os.path.join(ROOT, "licenses")
        if os.path.isdir(lic):
            for name in sorted(os.listdir(lic)):
                z.write(os.path.join(lic, name), f"{folder}/licenses/{name}")
        # music folder with copyright-free samples; user drops own tracks here
        # usb-music folder is presented as a virtual USB memory stick
        for top in ("music", "usb-music"):
            base = os.path.join(ROOT, top)
            for dirpath, _dirs, files in os.walk(base):
                for name in sorted(files):
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, ROOT)
                    z.write(full, f"{folder}/{rel}")
        shots = os.path.join(ROOT, "docs/screenshots")
        if os.path.isdir(shots):
            for name in sorted(os.listdir(shots)):
                if name.endswith(".png"):
                    z.write(os.path.join(shots, name), f"{folder}/docs/screenshots/{name}")
        # Bundle the OVMF pair used for verification, if present.
        for src, name in [
            (os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd"), "OVMF_CODE.fd"),
            (os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd"), "OVMF_VARS_TEMPLATE.fd"),
        ]:
            if os.path.exists(src):
                z.write(src, f"{folder}/{name}")

    lines = []
    for path in [zip_path, efi_out, img_out]:
        lines.append(f"{sha256(path)}  {os.path.basename(path)}")
        print(lines[-1], os.path.getsize(path), "bytes")
    with open(os.path.join(DIST, "SHA256SUMS.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # Verify the zip contents.
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        print("zip test:", "OK" if bad is None else f"BAD {bad}")
        for info in z.infolist():
            print(" ", info.filename, info.file_size)


if __name__ == "__main__":
    main()
