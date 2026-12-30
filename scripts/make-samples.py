#!/usr/bin/env python3
"""Generate the bundled copyright-free sample tracks for HibikiOS.

All sound is synthesized here (chord pads + filtered noise rain);
ffmpeg is used only to encode MP3/FLAC and embed tags/cover art.
The OS itself decodes everything with its own decoders.
"""
import math
import os
import random
import struct
import subprocess
import wave
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "music", "サンプル")
SR = 48000
DUR = 24.0


def render(chords, rain_level, seed, brightness=1.0):
    rng = random.Random(seed)
    n = int(SR * DUR)
    left = [0.0] * n
    right = [0.0] * n
    chord_len = DUR / len(chords)
    # filtered noise state for rain
    lp_l = lp_r = 0.0
    for i in range(n):
        t = i / SR
        ci = min(int(t / chord_len), len(chords) - 1)
        ct = (t - ci * chord_len) / chord_len
        env = min(1.0, ct * 4.0) * min(1.0, (1.0 - ct) * 4.0 + 0.25)
        fade = min(1.0, t / 1.5) * min(1.0, (DUR - t) / 2.0)
        sl = sr_ = 0.0
        for k, freq in enumerate(chords[ci]):
            for harm, amp in ((1, 0.16), (2, 0.05), (3, 0.02)):
                phase = 2 * math.pi * freq * harm * t + k * 0.7
                detune = 1.0 + 0.0015 * math.sin(2 * math.pi * 0.07 * t + k)
                sl += amp * math.sin(phase * detune)
                sr_ += amp * math.sin(phase / detune + 0.4)
        # rain: low-passed noise with slow swells
        swell = 0.75 + 0.25 * math.sin(2 * math.pi * 0.05 * t + seed)
        lp_l += 0.18 * brightness * (rng.uniform(-1, 1) - lp_l)
        lp_r += 0.18 * brightness * (rng.uniform(-1, 1) - lp_r)
        left[i] = (sl * env + lp_l * rain_level * swell) * fade
        right[i] = (sr_ * env + lp_r * rain_level * swell) * fade
    peak = max(max(abs(x) for x in left), max(abs(x) for x in right), 1e-9)
    scale = 0.72 / peak
    return [x * scale for x in left], [x * scale for x in right]


def write_wav(path, left, right):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        frames = bytearray()
        for l, r in zip(left, right):
            frames += struct.pack("<hh", int(l * 32767), int(r * 32767))
        w.writeframes(bytes(frames))


def write_cover_png(path, top, bottom, disc):
    size = 480
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        t = y / size
        for x in range(size):
            r = int(top[0] + (bottom[0] - top[0]) * t)
            g = int(top[1] + (bottom[1] - top[1]) * t)
            b = int(top[2] + (bottom[2] - top[2]) * t)
            dx, dy = x - size // 2, y - size // 2
            d2 = dx * dx + dy * dy
            if d2 < 130 ** 2:
                r, g, b = disc
            if d2 < 34 ** 2:
                r, g, b = 240, 210, 160
            raw += bytes((r, g, b))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def write_dreamcore_png(path):
    """A liminal dreamcore still: pastel sky, low sun, empty field,
    a still pool and white pillars. Drawn pixel by pixel here."""
    w, h = 1280, 720
    raw = bytearray()
    horizon = int(h * 0.62)
    sun_x, sun_y, sun_r = int(w * 0.68), int(h * 0.40), 74
    clouds = [(0.18, 0.20, 190, 34), (0.42, 0.13, 240, 40),
              (0.82, 0.24, 210, 36), (0.60, 0.30, 150, 26)]
    pillars = [0.10, 0.24, 0.86]
    for y in range(h):
        raw.append(0)
        for x in range(w):
            if y < horizon:
                t = y / horizon
                r = int(135 + (242 - 135) * t)
                g = int(181 + (216 - 181) * t)
                b = int(214 + (167 - 214) * t)
            else:
                t = (y - horizon) / (h - horizon)
                r = int(159 - 40 * t)
                g = int(216 - 60 * t)
                b = int(201 - 50 * t)
            # pool: a still rectangle of sky-blue in the field
            if int(w * 0.34) < x < int(w * 0.72) and int(h * 0.74) < y < int(h * 0.90):
                r, g, b = 150, 205, 225
                if (x + y) % 46 < 3:
                    r, g, b = 205, 235, 245
            # sun
            dx, dy = x - sun_x, y - sun_y
            if dx * dx + dy * dy < sun_r * sun_r:
                r, g, b = 250, 226, 170
            # clouds (flat ellipses)
            for cx, cy, cw, ch in clouds:
                ex = (x - cx * w) / cw
                ey = (y - cy * h) / ch
                if ex * ex + ey * ey < 1.0:
                    r, g, b = 248, 240, 238
            # white pillars standing in the field
            for px in pillars:
                if abs(x - px * w) < 13 and int(h * 0.44) < y < int(h * 0.86):
                    shade = 235 if x < px * w else 205
                    r, g, b = shade, shade, shade - 8
            raw += bytes((r, g, b))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    cover = os.path.join(OUT, "cover.png")
    write_cover_png(cover, (24, 34, 64), (10, 14, 28), (52, 72, 110))

    tracks = [
        # filename stem, chords(Hz), rain, seed, title, album
        ("01_雨の部屋", [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63],
                        [196.0, 246.94, 293.66], [164.81, 220.0, 261.63]],
         0.55, 11, "雨の部屋", "響OS サンプル"),
        ("02_夜の駅", [[146.83, 220.0, 293.66], [130.81, 196.0, 261.63],
                       [174.61, 261.63, 349.23], [164.81, 246.94, 329.63]],
         0.25, 23, "夜の駅", "響OS サンプル"),
        ("03_雪の朝", [[261.63, 329.63, 392.0], [220.0, 261.63, 329.63],
                       [246.94, 293.66, 369.99], [261.63, 329.63, 392.0]],
         0.12, 37, "雪の朝", "響OS サンプル"),
    ]
    wavs = []
    for stem, chords, rain, seed, _t, _a in tracks:
        left, right = render(chords, rain, seed)
        path = os.path.join(OUT, stem + ".wav")
        write_wav(path, left, right)
        wavs.append(path)

    meta = lambda title, album: [
        "-metadata", f"title={title}",
        "-metadata", "artist=響OS サンプル音源",
        "-metadata", f"album={album}",
    ]
    # MP3 with embedded cover
    run(["ffmpeg", "-y", "-v", "error", "-i", wavs[0], "-i", cover,
         "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame", "-b:a", "192k",
         "-c:v", "png", "-disposition:v", "attached_pic",
         *meta(tracks[0][4], tracks[0][5]),
         os.path.join(OUT, tracks[0][0] + ".mp3")])
    os.unlink(wavs[0])
    # FLAC with embedded cover
    run(["ffmpeg", "-y", "-v", "error", "-i", wavs[1], "-i", cover,
         "-map", "0:a", "-map", "1:v", "-c:a", "flac",
         "-c:v", "png", "-disposition:v", "attached_pic",
         *meta(tracks[1][4], tracks[1][5]),
         os.path.join(OUT, tracks[1][0] + ".flac")])
    os.unlink(wavs[1])
    # WAV stays WAV (LIST INFO tags)
    tmp = wavs[2] + ".tmp.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", wavs[2], "-c:a", "pcm_s16le",
         *meta(tracks[2][4], tracks[2][5]), tmp])
    os.replace(tmp, wavs[2])

    # MP4 sample: dreamcore still, slow zoom, AAC audio (the WAV
    # track's music). H.264 High profile with B-frames, like a
    # typical downloaded music video.
    dream = os.path.join(OUT, "dreamcore.png")
    write_dreamcore_png(dream)
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", dream,
         "-i", wavs[2],
         "-filter_complex",
         "[0:v]scale=2560:1440,zoompan=z='1+0.10*on/720':x='iw/2-(iw/zoom/2)':"
         "y='ih/2-(ih/zoom/2)':d=720:s=1280x720:fps=30,"
         "hue=h='8*sin(2*PI*t/24)',vignette=PI/5,format=yuv420p[v]",
         "-map", "[v]", "-map", "1:a", "-t", str(DUR),
         "-c:v", "libx264", "-profile:v", "high", "-bf", "3", "-refs", "4",
         "-g", "60", "-crf", "24", "-c:a", "aac", "-b:a", "160k",
         "-metadata", "title=ドリームコアの画",
         "-metadata", "artist=響OS サンプル音源",
         "-metadata", "album=響OS サンプル",
         "-movflags", "+faststart",
         os.path.join(OUT, "04_ドリームコアの画.mp4")])
    os.unlink(dream)

    print("samples in", OUT)
    for name in sorted(os.listdir(OUT)):
        print(" ", name, os.path.getsize(os.path.join(OUT, name)))


if __name__ == "__main__":
    main()
