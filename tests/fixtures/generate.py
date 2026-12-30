#!/usr/bin/env python3
"""Regenerate the image-decoder test fixtures in this directory.

Primary tool is ffmpeg.  PIL is used only for things ffmpeg's encoders
cannot emit (progressive JPEG, JPEG restart markers, palette/1-bit PNG
with an exact known palette), and GraphicsMagick (`gm`) for true 4:1:1
and greyscale JPEG, which neither ffmpeg's mjpeg encoder nor PIL emit
(they silently substitute 4:2:2 / 4:4:4).  Adam7 is hand-written.  Sub-byte PNG bit depths
(1/2/4) are written with a tiny hand-rolled PNG writer below (zlib for
the IDAT payload).  Reference .rgb files are ffmpeg's own decode of the
JPEG fixtures, so the Rust tests compare against an independent decoder.

Pattern (48x32 unless noted), replicated in src/image.rs tests:
    r = min(255, x*4 + ((x>>3)&1)*40)
    g = min(255, y*6 + ((y>>3)&1)*40)
    b = min(255, (x+y)*2 + (((x>>3)+(y>>3))&1)*60)
"""
import os
import struct
import subprocess
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 48, 32


def pattern(x, y):
    r = min(255, x * 4 + ((x >> 3) & 1) * 40)
    g = min(255, y * 6 + ((y >> 3) & 1) * 40)
    b = min(255, (x + y) * 2 + (((x >> 3) + (y >> 3)) & 1) * 60)
    return r, g, b


def raw_rgb(w=W, h=H):
    return bytes(c for y in range(h) for x in range(w) for c in pattern(x, y))


def ff(args, inp=None):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args,
                   input=inp, check=True)


def encode_raw(raw, pix_fmt, w, h, out, extra=None):
    args = ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}", "-i", "-"]
    args += extra or []
    args.append(os.path.join(HERE, out))
    ff(args, raw)


def reference_rgb(jpg, out):
    ff(["-i", os.path.join(HERE, jpg), "-f", "rawvideo", "-pix_fmt", "rgb24",
        os.path.join(HERE, out)])


def main():
    rgb = raw_rgb()

    # ---- PNG colour types / filters (ffmpeg) ----
    encode_raw(rgb, "rgb24", W, H, "grad_rgb.png")
    for pred, name in [(0, "none"), (1, "sub"), (2, "up"), (3, "avg"),
                       (4, "paeth"), (5, "mixed")]:
        encode_raw(rgb, "rgb24", W, H, f"filter_{name}.png",
                   ["-pred", str(pred)])
    # stored (uncompressed) deflate blocks
    encode_raw(rgb, "rgb24", W, H, "stored.png", ["-compression_level", "0"])

    rgba = bytes(c for y in range(H) for x in range(W)
                 for c in (*pattern(x, y), 128 + x * 2))
    encode_raw(rgba, "rgba", W, H, "rgba.png")

    gray = bytes(pattern(x, y)[0] for y in range(H) for x in range(W))
    encode_raw(gray, "gray", W, H, "gray.png")

    ya = bytes(c for y in range(H) for x in range(W)
               for c in (pattern(x, y)[1], 200 - x))
    encode_raw(ya, "ya8", W, H, "ya.png")

    # 16-bit: value = (v << 8) | (255 - v); decoder must take the high byte.
    rgb48 = b"".join(struct.pack(">HHH", *[(v << 8) | (255 - v)
                                            for v in pattern(x, y)])
                     for y in range(H) for x in range(W))
    encode_raw(rgb48, "rgb48be", W, H, "rgb48.png")

    gray16 = b"".join(struct.pack(">H", (pattern(x, y)[2] << 8)
                                  | (255 - pattern(x, y)[2]))
                      for y in range(H) for x in range(W))
    encode_raw(gray16, "gray16be", W, H, "gray16.png")

    encode_raw(raw_rgb(37, 23), "rgb24", 37, 23, "odd.png")
    encode_raw(raw_rgb(320, 240), "rgb24", 320, 240, "big.png")

    # ---- JPEG subsamplings (ffmpeg mjpeg) ----
    for fmt, name in [("yuv444p", "444"), ("yuv422p", "422"),
                      ("yuv420p", "420")]:
        encode_raw(rgb, "rgb24", W, H, f"grad_{name}.jpg",
                   ["-pix_fmt", fmt, "-q:v", "3"])
        reference_rgb(f"grad_{name}.jpg", f"grad_{name}.rgb")
    encode_raw(raw_rgb(37, 23), "rgb24", 37, 23, "odd.jpg",
               ["-pix_fmt", "yuv420p", "-q:v", "3"])
    reference_rgb("odd.jpg", "odd.rgb")
    encode_raw(raw_rgb(320, 240), "rgb24", 320, 240, "big.jpg",
               ["-pix_fmt", "yuv420p", "-q:v", "3"])

    # ---- PIL-only fixtures ----
    from PIL import Image
    img = Image.frombytes("RGB", (W, H), rgb)
    # PIL cannot write Adam7; interlaced.png is hand-written below.
    img.save(os.path.join(HERE, "progressive.jpg"), quality=90,
             progressive=True)
    img.save(os.path.join(HERE, "restart.jpg"), quality=90,
             restart_marker_blocks=2)
    reference_rgb("restart.jpg", "restart.rgb")

    pal = Image.new("P", (W, H))
    palette = []
    for i in range(256):
        palette += [i, 255 - i, (i * 3) % 256]
    pal.putpalette(palette)
    pal.putdata([(x * 5 + y * 3) % 256 for y in range(H) for x in range(W)])
    pal.save(os.path.join(HERE, "pal8.png"))

    mono = Image.new("1", (W, H))
    mono.putdata([255 if (x // 4 + y // 4) % 2 else 0
                  for y in range(H) for x in range(W)])
    mono.save(os.path.join(HERE, "mono1.png"))

    # ---- hand-written sub-byte PNGs (grey 2/4, palette 2/4) ----
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    def subbyte_png(name, depth, colour_type, value, plte=None):
        # value(x, y) -> sample in [0, 2**depth); pack MSB-first, filter 0.
        per_byte = 8 // depth
        rows = b""
        for y in range(H):
            row = bytearray()
            for x0 in range(0, W, per_byte):
                byte = 0
                for i in range(per_byte):
                    byte = (byte << depth) | value(x0 + i, y)
                row.append(byte)
            rows += b"\x00" + bytes(row)
        ihdr = struct.pack(">IIBBBBB", W, H, depth, colour_type, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
        if plte is not None:
            png += chunk(b"PLTE", plte)
        png += chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
        with open(os.path.join(HERE, name), "wb") as f:
            f.write(png)

    subbyte_png("gray2.png", 2, 0, lambda x, y: (x // 6 + y // 6) % 4)
    subbyte_png("gray4.png", 4, 0, lambda x, y: (x // 3 + y) % 16)
    plte = bytes(c for i in range(16) for c in (i * 16, 255 - i * 16, i * 8))
    subbyte_png("pal4.png", 4, 3, lambda x, y: (x // 4 + y // 2) % 16, plte)
    plte2 = bytes([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])
    subbyte_png("pal2.png", 2, 3, lambda x, y: (x // 8 + y // 8) % 4, plte2)

    # ---- GraphicsMagick: true 4:1:1 and greyscale JPEG ----
    subprocess.run(["gm", "convert", os.path.join(HERE, "grad_rgb.png"),
                    "-sampling-factor", "4x1", "-quality", "92",
                    os.path.join(HERE, "grad_411.jpg")], check=True)
    reference_rgb("grad_411.jpg", "grad_411.rgb")
    subprocess.run(["gm", "convert", os.path.join(HERE, "gray.png"),
                    "-quality", "92",
                    os.path.join(HERE, "grad_gray.jpg")], check=True)
    reference_rgb("grad_gray.jpg", "grad_gray.rgb")

    # ---- hand-written Adam7 + fixed-Huffman PNGs ----
    def filter_row(ftype, row, prev, bpp=3):
        out = bytearray()
        for i, v in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i] if prev else 0
            c = prev[i - bpp] if prev and i >= bpp else 0
            if ftype == 0:
                pred = 0
            elif ftype == 1:
                pred = a
            elif ftype == 2:
                pred = b
            elif ftype == 3:
                pred = (a + b) // 2
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            out.append((v - pred) & 0xFF)
        return bytes([ftype]) + bytes(out)

    def write_png(name, raw, interlace, strategy=0):
        ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, interlace)
        comp = zlib.compressobj(9, zlib.DEFLATED, 15, 8, strategy)
        idat = comp.compress(raw) + comp.flush()
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", idat) + chunk(b"IEND", b""))
        with open(os.path.join(HERE, name), "wb") as f:
            f.write(png)

    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
              (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    raw, ftype = b"", 0
    for x0, y0, dx, dy in passes:
        prev = None
        for y in range(y0, H, dy):
            row = bytes(c for x in range(x0, W, dx) for c in pattern(x, y))
            raw += filter_row(ftype % 5, row, prev)
            prev, ftype = row, ftype + 1
    write_png("interlaced.png", raw, 1)

    raw, prev = b"", None
    for y in range(H):
        row = bytes(c for x in range(W) for c in pattern(x, y))
        raw += filter_row(1, row, prev)
        prev = row
    write_png("fixed.png", raw, 0, zlib.Z_FIXED)

    for name in sorted(os.listdir(HERE)):
        if name != "generate.py":
            print(name, os.path.getsize(os.path.join(HERE, name)))


if __name__ == "__main__":
    main()
