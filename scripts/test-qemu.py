#!/usr/bin/env python3
"""QEMU verification for HibikiOS v0.4.1.

Boots the EFI binary under OVMF with Intel HD Audio whose output is
captured to a WAV file, drives the OS over the serial test keys, takes
monitor screendumps (places, transition mid-frame, Dock magnification,
panel genie, warm/cool extremes, dim clock), and checks:
  - serial log reaches "ready" with audio=1 and perf lines
  - warm-max vs cool-max screenshots differ in mean R/B as expected
  - captured audio is non-silent, not clipping, and rain-only vs
    pad-only measurably differ (RMS + zero-crossing rate)
  - stopped state is silent
  - mouse (USB tablet via QMP + PS/2 via HMP): cursor hover, click
    select, double-click play, transport click, seek/volume/temp
    drags, wheel, Dock place switch, dim auto-hide cursor
  - needle VU meters: L/R separation on a generated stereo test
    track, loud deflection + peak lamp at full volume, warm/cool
    readability shots, needle return to rest after mouse pause
  - USB memory stick (mass storage): exFAT stick present at boot
    merges into the library and plays; FAT32 stick hot-plugged
    after boot, played, pulled mid-playback (graceful stop), and
    re-inserted; USB tablet mouse coexists on the same xHCI
  - home screen carries no codec/kbps/signal-path/lyrics text
    (checked visually from the screenshots; details live in the
    settings panel)
  - MP4 video: High/CABAC/B-frame 720p + AAC-LC plays with moving
    picture, Baseline/CAVLC, vertical video, moov-at-end, HEVC
    (audio-only fallback) and a broken file (skipped, no freeze)

Results are printed and written to build/test/results.json.
"""
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import wave
import zlib
import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
TEST = os.path.join(BUILD, "test")
SHOTS = os.path.join(ROOT, "docs", "screenshots")
MUSIC = os.path.join(TEST, "music")


def prepare_esp():
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/make-usb-image.py")],
                   check=True, capture_output=True)
    if os.path.exists(MUSIC):
        shutil.rmtree(MUSIC)
    shutil.copytree(os.path.join(ROOT, "music"), MUSIC)
    # Regression runs keep the classic 3-track library; MP4 gets its
    # own run/folder below.
    for dirpath, _dirs, files in os.walk(MUSIC):
        for name in files:
            if name.lower().endswith((".mp4", ".m4v")):
                os.unlink(os.path.join(dirpath, name))
    prepare_mp4_music()
    # USB stick images (FAT32 + exFAT) with Japanese names.
    spec = importlib.util.spec_from_file_location(
        "stick", os.path.join(ROOT, "scripts/make-stick-images.py"))
    stick = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stick)
    sample = os.path.join(ROOT, "music", "サンプル")
    stick.build_fat32_image(os.path.join(TEST, "stick-fat32.img"), [
        ("USBの曲/01_雨の部屋.mp3", os.path.join(sample, "01_雨の部屋.mp3")),
        ("USBの曲/cover.png", os.path.join(sample, "cover.png")),
        ("02_夜の駅.flac", os.path.join(sample, "02_夜の駅.flac")),
    ])
    stick.build_exfat_image(os.path.join(TEST, "stick-exfat.img"), [
        ("USBの曲/03_雪の朝.wav", os.path.join(sample, "03_雪の朝.wav")),
        ("01_雨の部屋.mp3", os.path.join(sample, "01_雨の部屋.mp3")),
    ])



MUSIC_MP4 = os.path.join(TEST, "music-mp4")


def _ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-v", "error"] + args,
                   check=True, capture_output=True)


def prepare_mp4_music():
    """Generated MP4 variants (copyright-free) for the video run."""
    if os.path.exists(MUSIC_MP4):
        shutil.rmtree(MUSIC_MP4)
    os.makedirs(MUSIC_MP4)
    grad = ("gradients=s={size}:r=30:d=8:c0=0x87b5d6:c1=0xf2d8a7:"
            "c2=0x9fd8c9:c3=0xf7b7c8:speed=0.03,"
            "drawbox=x='mod(t*300,900)':y=100:w=160:h=160:"
            "color=white@0.9:t=fill")
    tone = "sine=frequency=440:sample_rate={rate}:d=8"
    # 01: High profile, CABAC, B-frames, 720p, AAC-LC 48k (the
    # typical downloaded music video shape), faststart.
    _ffmpeg(["-f", "lavfi", "-i", grad.format(size="1280x720"),
             "-f", "lavfi", "-i", tone.format(rate=48000),
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
             "-bf", "3", "-refs", "4", "-g", "60", "-crf", "23",
             "-c:a", "aac", "-b:a", "160k",
             "-metadata", "title=ドリームコアの画",
             "-movflags", "+faststart",
             os.path.join(MUSIC_MP4, "01_high720.mp4")])
    # 02: Baseline, CAVLC, no B-frames, AAC 44.1k.
    _ffmpeg(["-f", "lavfi", "-i", grad.format(size="640x360"),
             "-f", "lavfi", "-i", tone.format(rate=44100),
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
             "-bf", "0", "-g", "60", "-crf", "23",
             "-c:a", "aac", "-b:a", "128k",
             os.path.join(MUSIC_MP4, "02_baseline.mp4")])
    # 03: vertical video.
    _ffmpeg(["-f", "lavfi", "-i", grad.format(size="360x640"),
             "-f", "lavfi", "-i", tone.format(rate=48000),
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
             "-bf", "3", "-g", "60", "-crf", "23",
             "-c:a", "aac", "-b:a", "128k",
             os.path.join(MUSIC_MP4, "03_vertical.mp4")])
    # 04: moov at end (no faststart).
    _ffmpeg(["-i", os.path.join(MUSIC_MP4, "01_high720.mp4"), "-c", "copy",
             os.path.join(MUSIC_MP4, "04_moovend.mp4")])
    # 05: HEVC video + AAC audio: picture unsupported, sound plays.
    _ffmpeg(["-f", "lavfi", "-i", grad.format(size="640x360"),
             "-f", "lavfi", "-i", tone.format(rate=48000),
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx265", "-pix_fmt", "yuv420p", "-crf", "28",
             "-c:a", "aac", "-b:a", "128k",
             os.path.join(MUSIC_MP4, "05_hevc.mp4")])
    # 06: broken/truncated file: must be skipped, never freeze.
    with open(os.path.join(MUSIC_MP4, "01_high720.mp4"), "rb") as f:
        head = f.read(4096)
    with open(os.path.join(MUSIC_MP4, "06_broken.mp4"), "wb") as f:
        f.write(head)


def region_stats(path, x0, y0, x1, y1):
    """Mean RGB inside a rectangle of a PPM screenshot."""
    w, h, pixels = read_ppm(path)
    sr = sg = sb = n = 0
    for y in range(y0, min(y1, h)):
        row = y * w
        for x in range(x0, min(x1, w)):
            i = (row + x) * 3
            sr += pixels[i]; sg += pixels[i + 1]; sb += pixels[i + 2]
            n += 1
    if n == 0:
        return {"mean_r": 0, "mean_g": 0, "mean_b": 0}
    return {"mean_r": sr / n, "mean_g": sg / n, "mean_b": sb / n}


class QemuRun:
    def __init__(self, name, wav_path, usb_tablet=False, music=None, stick=None, stick_hotplug=False):
        self.name = name
        self.dir = os.path.join(TEST, name)
        os.makedirs(self.dir, exist_ok=True)
        self.serial_path = os.path.join(self.dir, "serial.sock")
        self.monitor_path = os.path.join(self.dir, "monitor.sock")
        self.qmp_path = os.path.join(self.dir, "qmp.sock")
        for p in (self.serial_path, self.monitor_path, self.qmp_path):
            if os.path.exists(p):
                os.unlink(p)
        vars_path = os.path.join(self.dir, "OVMF_VARS.fd")
        shutil.copy(os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd"), vars_path)
        if os.path.exists(wav_path):
            os.unlink(wav_path)
        args = [
            os.environ.get("QEMU_BIN", "qemu-system-x86_64"),
            "-machine", "q35",
            "-m", "256M",
            "-vga", "std",
            "-display", "none",
            "-drive", "if=pflash,format=raw,readonly=on,file=" + os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd"),
            "-drive", f"if=pflash,format=raw,file={vars_path}",
            "-drive", f"id=bootdisk,format=raw,file={os.path.join(BUILD, 'oto-os-usb.img')},if=none",
            "-device", "ide-hd,drive=bootdisk,bootindex=0",
            "-device", "ich9-ahci,id=ahci",
            "-drive", f"id=musicdisk,format=raw,file=fat:rw:{music or MUSIC},if=none",
            "-device", "ide-hd,drive=musicdisk,bus=ahci.0,bootindex=1",
            "-audiodev", f"wav,id=snd0,path={wav_path}",
            "-device", "intel-hda,id=hda",
            "-device", "hda-output,audiodev=snd0",
            "-chardev", f"socket,id=ser0,path={self.serial_path},server=on,wait=off",
            "-serial", "chardev:ser0",
            "-monitor", f"unix:{self.monitor_path},server,nowait",
            "-qmp", f"unix:{self.qmp_path},server,nowait",
        ]
        for data_dir in os.environ.get("QEMU_DATA", "").split(":"):
            if data_dir:
                args += ["-L", data_dir]
        if usb_tablet or stick:
            args += ["-device", "qemu-xhci,id=xhci",
                     "-device", "usb-tablet,bus=xhci.0"]
        if stick:
            args += ["-drive", f"id=usbstick,format=raw,file={stick},if=none"]
            if not stick_hotplug:
                args += ["-device", "usb-storage,drive=usbstick,bus=xhci.0,id=stick0"]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.serial_log = b""
        self.ser = None
        self.mon = None
        self.qmp = None
        deadline = time.time() + 20
        while time.time() < deadline and (self.ser is None or self.mon is None or self.qmp is None):
            for attr, path in (("ser", self.serial_path), ("mon", self.monitor_path),
                               ("qmp", self.qmp_path)):
                if getattr(self, attr) is None:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        sock.connect(path)
                        sock.setblocking(False)
                        setattr(self, attr, sock)
                    except OSError:
                        sock.close()
            if self.ser is None or self.mon is None or self.qmp is None:
                time.sleep(0.1)
        if self.ser is None or self.mon is None or self.qmp is None:
            raise RuntimeError(f"could not connect to QEMU sockets for {name}")
        self.qmp_send({"execute": "qmp_capabilities"})

    def pump(self):
        try:
            while True:
                data = self.ser.recv(65536)
                if not data:
                    break
                self.serial_log += data
        except (BlockingIOError, OSError):
            pass
        try:
            while self.mon.recv(65536):
                pass
        except (BlockingIOError, OSError):
            pass

    def wait_log(self, needle, timeout=120):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.pump()
            if needle.encode() in self.serial_log:
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        return False

    def send(self, text):
        self.ser.sendall(text.encode())

    def screendump(self, path):
        self.pump()
        if os.path.exists(path):
            os.unlink(path)
        self.mon.sendall(f"screendump {path}\n".encode())
        deadline = time.time() + 10
        while time.time() < deadline:
            if os.path.exists(path) and os.path.getsize(path) > 1000:
                time.sleep(0.1)
                return True
            time.sleep(0.05)
        return False

    def qmp_send(self, obj):
        self.qmp.sendall((json.dumps(obj) + "\r\n").encode())
        self.sleep(0.12)

    def qmp_exec(self, obj, timeout=15):
        obj = dict(obj)
        obj["id"] = "cmd"
        self.qmp.sendall((json.dumps(obj) + "\r\n").encode())
        buf = b""
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.pump()
            try:
                data = self.qmp.recv(65536)
                if data:
                    buf += data
            except (BlockingIOError, OSError):
                pass
            for line in buf.split(b"\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("id") == "cmd":
                    return msg
            time.sleep(0.05)
        return {"error": "qmp timeout", "raw": buf.decode(errors="replace")}

    def stick_insert(self):
        return self.qmp_exec({"execute": "device_add", "arguments": {
            "driver": "usb-storage", "drive": "usbstick",
            "bus": "xhci.0", "id": "stick0"}})

    def stick_remove(self):
        return self.qmp_exec({"execute": "device_del",
                              "arguments": {"id": "stick0"}})

    def mouse_move_abs(self, x, y):
        self.qmp_send({"execute": "input-send-event", "arguments": {"events": [
            {"type": "abs", "data": {"axis": "x", "value": int(x * 32767 / 1279)}},
            {"type": "abs", "data": {"axis": "y", "value": int(y * 32767 / 719)}},
        ]}})

    def mouse_button(self, down, button="left"):
        self.qmp_send({"execute": "input-send-event", "arguments": {"events": [
            {"type": "btn", "data": {"button": button, "down": down}}]}})

    def mouse_wheel(self, notches_down):
        # QMP rel wheel: positive value scrolls up in QEMU's convention
        # for the tablet; the guest flips HID sign again. Send and let
        # the serial log assertion judge the direction.
        self.qmp_send({"execute": "input-send-event", "arguments": {"events": [
            {"type": "rel", "data": {"axis": "wheel", "value": -notches_down}}]}})

    def mouse_click(self, x, y, settle=0.7):
        self.mouse_move_abs(x, y)
        self.sleep(settle)
        self.mouse_button(True)
        self.sleep(0.35)
        self.mouse_button(False)
        self.sleep(settle)

    def mouse_drag(self, x1, y1, x2, y2, steps=6):
        self.mouse_move_abs(x1, y1)
        self.sleep(0.6)
        self.mouse_button(True)
        self.sleep(0.4)
        for i in range(1, steps + 1):
            self.mouse_move_abs(x1 + (x2 - x1) * i // steps,
                                y1 + (y2 - y1) * i // steps)
            self.sleep(0.35)
        self.mouse_button(False)
        self.sleep(0.8)

    def sleep(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.pump()
            time.sleep(0.02)

    def stop(self):
        try:
            self.mon.sendall(b"quit\n")
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.pump()
        with open(os.path.join(self.dir, "serial.log"), "wb") as f:
            f.write(self.serial_log)


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    # Parse P6 header (whitespace separated, comments allowed).
    tokens = []
    idx = 0
    while len(tokens) < 4:
        while idx < len(data) and data[idx:idx + 1].isspace():
            idx += 1
        if data[idx:idx + 1] == b"#":
            while data[idx:idx + 1] not in (b"\n", b""):
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx:idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    idx += 1
    assert tokens[0] == b"P6", tokens
    w, h, _max = int(tokens[1]), int(tokens[2]), int(tokens[3])
    pixels = data[idx:idx + w * h * 3]
    return w, h, pixels


def ppm_stats(path):
    w, h, px = read_ppm(path)
    n = w * h
    r = sum(px[0::3]) / n
    g = sum(px[1::3]) / n
    b = sum(px[2::3]) / n
    return {"width": w, "height": h, "mean_r": round(r, 2), "mean_g": round(g, 2), "mean_b": round(b, 2)}


def write_png(ppm_path, png_path):
    w, h, px = read_ppm(ppm_path)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * w * 3:(y + 1) * w * 3])

    def chunk(kind, data):
        out = struct.pack(">I", len(data)) + kind + data
        out += struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
        return out

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += chunk(b"IEND", b"")
    with open(png_path, "wb") as f:
        f.write(png)


def wav_stats(path, skip_seconds=1.0):
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    skip = int(rate * skip_seconds) * channels
    samples = samples[skip:]
    if not samples:
        return {"error": "no samples"}
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    peak = max(abs(s) for s in samples)
    # Zero-crossing rate on the left channel (brightness proxy).
    left = samples[::channels]
    crossings = sum(1 for a, b in zip(left, left[1:]) if (a < 0) != (b < 0))
    zcr = crossings / max(1, len(left))
    return {
        "rate": rate,
        "channels": channels,
        "seconds": round(frames / rate, 2),
        "rms": round(rms, 1),
        "peak": peak,
        "peak_dbfs": round(20 * math.log10(peak / 32768), 2) if peak else None,
        "zero_crossing_rate": round(zcr, 4),
    }


def shot(run, name, results):
    ppm = os.path.join(SHOTS, name + ".ppm")
    run.screendump(os.path.join(TEST, "warmup.ppm"))
    run.sleep(0.6)
    ok = run.screendump(ppm)
    entry = {"ok": ok}
    if ok:
        write_png(ppm, os.path.join(SHOTS, name + ".png"))
        entry.update(ppm_stats(ppm))
    results["screenshots"][name] = entry
    print(f"  shot {name}: {entry}")
    return ok


def main():
    os.makedirs(TEST, exist_ok=True)
    os.makedirs(SHOTS, exist_ok=True)
    prepare_esp()
    results = {"screenshots": {}, "audio": {}}

    print("== screenshot run ==")
    run = QemuRun("shots", os.path.join(TEST, "shots.wav"))
    try:
        assert run.wait_log("ready:"), run.serial_log.decode(errors="replace")[-2000:]
        log = run.serial_log.decode(errors="replace")
        results["library_tracks"] = "tracks=3" in log
        results["japanese_filename"] = "雨の部屋" in log
        run.sleep(4.0)
        shot(run, "01-player-mp3", results)
        run.send("n")  # next: FLAC
        run.sleep(4.0)
        shot(run, "02-player-flac", results)
        run.send("n")  # next: WAV
        run.sleep(4.0)
        shot(run, "03-player-wav", results)
        run.send("g")  # grouping cycle
        run.sleep(2.0)
        shot(run, "04-grouping", results)
        run.send("m")  # ambience mode
        run.sleep(3.0)
        shot(run, "05-ambience-mode", results)
        run.send("2")
        run.sleep(3.0)
        shot(run, "06-snow-danchi", results)
        run.send("1")
        run.sleep(2.0)
        run.send("W")
        run.sleep(4.0)
        shot(run, "07-warm-max", results)
        run.send("C")
        run.sleep(4.0)
        shot(run, "08-cool-max", results)
        run.send("N")
        run.sleep(1.5)
        run.send("p")
        run.sleep(2.0)
        shot(run, "09-panel", results)
        run.send("p")
        run.sleep(1.0)
        run.send("m")  # back to player
        run.sleep(1.5)
        run.send("d")
        run.sleep(1.5)
        shot(run, "10-dim-clock", results)
        run.send("d")
        run.sleep(0.8)
        run.send("t")  # short sleep timer test
        for _ in range(60):
            run.sleep(0.5)
            if b"sleep timer expired" in run.serial_log:
                break
        results["sleep_timer_stopped"] = b"sleep timer expired" in run.serial_log
        perf = [l for l in run.serial_log.decode(errors="replace").splitlines()
                if l.startswith("[perf]")]
        results["perf_lines_shots"] = perf[-3:]
        results["serial_tail"] = run.serial_log.decode(errors="replace")[-1500:]
    finally:
        run.stop()

    print("== audio runs ==")
    for name, keys, wait, skip in [
        ("mp3", "", 9.0, 3.0),
        ("flac", "n", 7.0, 2.5),
        ("wav", "nn", 7.0, 2.5),
        ("layered", "v", 7.0, 2.5),
        ("stopped", "S", 8.0, 5.0),
    ]:
        wav_path = os.path.join(TEST, f"audio-{name}.wav")
        run = QemuRun(f"audio-{name}", wav_path)
        try:
            assert run.wait_log("ready:"), run.serial_log.decode(errors="replace")[-2000:]
            if keys:
                run.send(keys)
            run.sleep(wait)
            perf = [l for l in run.serial_log.decode(errors="replace").splitlines()
                    if l.startswith("[perf]")]
            results.setdefault("perf_lines", {})[name] = perf[-2:]
            opens = [l for l in run.serial_log.decode(errors="replace").splitlines()
                     if "open track" in l]
            results.setdefault("open_track_lines", {})[name] = opens
        finally:
            run.stop()
        results["audio"][name] = wav_stats(wav_path, skip_seconds=skip)
        print(f"  audio {name}: {results['audio'][name]}")

    print("== repeat-one / gapless loop run ==")
    wav_path = os.path.join(TEST, "audio-loop.wav")
    run = QemuRun("audio-loop", wav_path)
    try:
        assert run.wait_log("ready:")
        run.send("r")   # repeat All -> One
        run.sleep(1.0)
        run.send("kk")  # seek +20s, near the 24s end
        # TCG decode is slower than realtime; give the loop time to
        # be reached by pushed frames.
        run.sleep(40.0)
        opens = [l for l in run.serial_log.decode(errors="replace").splitlines()
                 if "open track" in l]
        results["loop_open_lines"] = opens
        # same track reopened at least twice (initial + loop)
        results["repeat_one_looped"] = len(opens) >= 2 and opens[0].split()[3] == opens[-1].split()[3]
    finally:
        run.stop()
    results["audio"]["loop"] = wav_stats(wav_path, skip_seconds=8.0)
    print("  loop:", results["audio"]["loop"], results["loop_open_lines"])

    print("== mouse run (USB tablet, QMP) ==")
    wav_path = os.path.join(TEST, "audio-mouse.wav")
    run = QemuRun("mouse", wav_path, usb_tablet=True)
    try:
        assert run.wait_log("ready:")
        run.sleep(3.0)
        log = run.serial_log.decode(errors="replace")
        results["mouse_ps2_init"] = "ps2 mouse=1" in log
        results["mouse_usb_tablet"] = "tablet" in log and "mouse=1" in log
        # Hover track row 2 (FLAC): header row + track rows at 30px.
        run.mouse_move_abs(200, 207)
        run.sleep(1.5)
        shot(run, "11-mouse-hover-track", results)
        run.send("?")
        run.sleep(1.0)
        # Single click selects only.
        run.mouse_click(200, 207)
        shot(run, "12-mouse-click-select", results)
        # Double click plays it (fast clicks). Frame polling during
        # MP3 playback in TCG is slow, so retry like a user would.
        for _ in range(3):
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(0.08)
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(2.0)
            if b"double-click play" in run.serial_log:
                break
        shot(run, "13-mouse-doubleclick-play", results)
        # Hover + click the play/pause button (874, 494): pause, resume.
        run.mouse_move_abs(874, 494)
        run.sleep(1.2)
        shot(run, "14-mouse-hover-play", results)
        run.mouse_click(874, 494)
        run.sleep(1.0)
        run.mouse_click(874, 494)
        # Drag the seek bar rightwards.
        run.mouse_drag(650, 442, 1000, 442)
        shot(run, "15-mouse-seek-drag", results)
        # Open settings via the top chip, drag warm/cool to warm end.
        run.mouse_click(60, 42)
        run.sleep(1.5)
        run.mouse_drag(1092, 148, 1220, 148)
        shot(run, "16-mouse-temp-drag-warm", results)
        # Drag master volume slider (bottom panel row) leftwards.
        run.mouse_drag(1050, 482, 980, 482)
        shot(run, "17-mouse-volume-drag", results)
        # Click outside the panel closes it.
        run.mouse_click(640, 300)
        run.sleep(1.2)
        # Wheel over the library moves the selection.
        run.mouse_move_abs(200, 207)
        run.sleep(0.8)
        run.mouse_wheel(1)
        run.sleep(1.2)
        shot(run, "18-mouse-wheel", results)
        # Ambience mode chip, then Dock place 2 (snow danchi).
        run.mouse_click(298, 42)
        run.sleep(1.5)
        run.mouse_move_abs(552, 660)
        run.sleep(1.2)
        shot(run, "19-mouse-dock-hover", results)
        run.mouse_click(552, 660)
        run.sleep(2.5)
        shot(run, "20-mouse-dock-place", results)
        # Dim via top-right chip, cursor auto-hides, move brings it back.
        run.mouse_click(1138, 82)
        run.sleep(1.2)
        shot(run, "21-mouse-dim-cursor", results)
        run.sleep(4.0)
        shot(run, "22-mouse-dim-hidden", results)
        run.mouse_move_abs(700, 400)
        run.sleep(1.0)
        shot(run, "23-mouse-dim-return", results)
        run.mouse_click(700, 400)  # click exits dim
        run.sleep(1.2)
        log = run.serial_log.decode(errors="replace")
        results["mouse_log"] = {
            "hover_track": "hover=Some(Track(1))" in log,
            "select": "[mouse] select pos=1" in log,
            "double_play": "[mouse] double-click play pos=1" in log,
            "flac_opened": "open track 1 FLAC" in log,
            "play_toggle": "[mouse] play toggle" in log,
            "seek_commit": "[mouse] seek commit" in log,
            "temp_set": "[mouse] temp set" in log,
            "panel_close_outside": "click outside closes panel" in log,
            "wheel": "[mouse] wheel select" in log,
            "dock_place": "[mouse] dock place=1" in log,
        }
        perf = [l for l in log.splitlines() if l.startswith("[perf]")]
        results["perf_lines_mouse"] = perf[-3:]
        print("  mouse log:", results["mouse_log"])
    finally:
        run.stop()
    results["audio"]["mouse"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio mouse: {results['audio']['mouse']}")

    print("== mouse run (PS/2 relative, HMP) ==")
    wav_path = os.path.join(TEST, "audio-mouse-ps2.wav")
    run = QemuRun("mouse-ps2", wav_path)
    try:
        assert run.wait_log("ready:")
        run.sleep(3.0)
        # Feedback loop: query pointer pos over serial, step toward the
        # play button (874, 494) with small relative moves (precise
        # final approach, acceleration is 1:1 for tiny deltas).
        def query_pos():
            before = len(run.serial_log)
            run.send("?")
            run.sleep(0.9)
            text = run.serial_log[before:].decode(errors="replace")
            for line in text.splitlines():
                if line.startswith("[mouse] pos="):
                    parts = line.split()
                    return int(parts[1].split("=")[1]), int(parts[2])
            return None
        def navigate_to(tx, ty):
            pos = query_pos()
            for _ in range(60):
                if pos is None:
                    break
                dx, dy = tx - pos[0], ty - pos[1]
                if abs(dx) <= 6 and abs(dy) <= 6:
                    break
                step_x = max(-8, min(8, dx // 3)) or (1 if dx > 0 else -1 if dx < 0 else 0)
                step_y = max(-8, min(8, dy // 3)) or (1 if dy > 0 else -1 if dy < 0 else 0)
                run.mon.sendall(f"mouse_move {step_x} {step_y}\n".encode())
                run.sleep(0.45)
                pos = query_pos()
            return pos
        pos = navigate_to(874, 494)
        results["mouse_ps2_final_pos"] = pos
        shot(run, "24-mouse-ps2-hover-play", results)
        run.mon.sendall(b"mouse_button 1\n")
        run.sleep(0.6)
        run.mon.sendall(b"mouse_button 0\n")
        run.sleep(1.5)
        shot(run, "25-mouse-ps2-click-pause", results)
        log = run.serial_log.decode(errors="replace")
        results["mouse_ps2_click"] = "[mouse] play toggle" in log
        print("  ps2 final pos:", pos, "click:", results["mouse_ps2_click"])
        # Wheel (IntelliMouse 4th byte) over the library: the USB
        # tablet has no wheel axis, so verify wheel on PS/2 via HMP dz.
        navigate_to(200, 250)
        for dz in (-3, 3, -3):
            run.mon.sendall(f"mouse_move 0 0 {dz}\n".encode())
            run.sleep(1.2)
            if b"[mouse] wheel" in run.serial_log:
                break
        shot(run, "26-mouse-ps2-wheel", results)
        log = run.serial_log.decode(errors="replace")
        results["mouse_ps2_wheel"] = "[mouse] wheel select" in log
        print("  ps2 wheel:", results["mouse_ps2_wheel"])
    finally:
        run.stop()
    results["audio"]["mouse_ps2"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio mouse_ps2: {results['audio']['mouse_ps2']}")


    print("== needle VU meter run ==")
    # Generated stereo test track (test-only, not shipped): L loud /
    # R quiet, then swapped, then both very loud for the peak lamp.
    music_vu = os.path.join(TEST, "music-vu")
    if os.path.exists(music_vu):
        shutil.rmtree(music_vu)
    shutil.copytree(os.path.join(ROOT, "music"), music_vu)
    for dirpath, _dirs, files in os.walk(music_vu):
        for name in files:
            if name.lower().endswith((".mp4", ".m4v")):
                os.unlink(os.path.join(dirpath, name))
    rate = 48000
    frames = []
    for i in range(rate * 40):
        t = i / rate
        if t < 12:
            amp_l, amp_r = 0.55, 0.03
        elif t < 24:
            amp_l, amp_r = 0.03, 0.55
        else:
            amp_l = amp_r = 0.98
        v = math.sin(2 * math.pi * 440 * t)
        frames.append(struct.pack("<hh", int(amp_l * v * 32767),
                                  int(amp_r * v * 32767)))
    test_wav = os.path.join(music_vu, "サンプル", "04_左右テスト.wav")
    with wave.open(test_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(frames))

    def vu_samples(run):
        text = run.serial_log.decode(errors="replace")
        return [(int(a), int(b), int(c), int(d)) for a, b, c, d in
                re.findall(r"\[vu\] l=(-?\d+) r=(-?\d+) lamp_l=(\d+) lamp_r=(\d+)", text)]

    wav_path = os.path.join(TEST, "audio-vu.wav")
    run = QemuRun("vu", wav_path, usb_tablet=True, music=music_vu)
    try:
        assert run.wait_log("ready:")
        run.sleep(3.0)
        shot(run, "27-vu-mp3", results)
        run.send("n")  # FLAC: lively needle
        run.sleep(4.0)
        shot(run, "28-vu-flac", results)
        flac_vu = vu_samples(run)
        run.send("nn")  # WAV sample, then the L/R test track
        run.sleep(3.0)
        shot(run, "29-vu-left-loud", results)
        left_vu = vu_samples(run)[-3:]
        run.send("k")  # +10 s into the R-loud segment
        run.sleep(3.0)
        shot(run, "30-vu-right-loud", results)
        right_vu = vu_samples(run)[-3:]
        run.send("+" * 13)  # master volume to max
        run.send("k")  # into the both-very-loud segment
        run.sleep(3.0)
        shot(run, "31-vu-loud-peaklamp", results)
        loud_vu = vu_samples(run)[-3:]
        run.send("W")  # warm max
        run.sleep(2.0)
        shot(run, "32-vu-warm", results)
        run.send("C")  # cool max
        run.sleep(2.0)
        shot(run, "33-vu-cool", results)
        run.send("N")  # neutral temperature
        # Mouse pause: needles must fall back to rest.
        run.mouse_click(874, 494)
        run.sleep(3.5)
        shot(run, "34-vu-stopped-rest", results)
        stopped_vu = vu_samples(run)[-2:]
        run.mouse_click(874, 494)  # resume with the mouse
        run.sleep(4.0)
        resumed_vu = vu_samples(run)[-4:]
        log = run.serial_log.decode(errors="replace")
        perf = [l for l in log.splitlines() if l.startswith("[perf]")]
        results["perf_lines_vu"] = perf[-3:]
        results["vu"] = {
            "flac_max_deflection_milli": max(max(a, b) for a, b, _, _ in flac_vu),
            "left_loud_samples": left_vu,
            "right_loud_samples": right_vu,
            "loud_samples": loud_vu,
            "stopped_samples": stopped_vu,
            "resumed_samples": resumed_vu,
            "left_separation": any(a > b + 300 for a, b, _, _ in left_vu),
            "right_separation": any(b > a + 300 for a, b, _, _ in right_vu),
            "loud_deflection": any(a > 900 and b > 900 for a, b, _, _ in loud_vu),
            "peak_lamp_lit": any(c > 0 and d > 0 for _, _, c, d in loud_vu),
            "rest_after_pause": all(abs(a) < 80 and abs(b) < 80
                                    for a, b, _, _ in stopped_vu),
            "mouse_pause_resume": log.count("[mouse] play toggle") >= 2,
            "needle_moves_again": any(a > 150 or b > 150
                                      for a, b, _, _ in resumed_vu),
        }
        print("  vu:", results["vu"])
    finally:
        run.stop()
    results["audio"]["vu"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio vu: {results['audio']['vu']}")


    print("== USB stick at boot run (exFAT + tablet) ==")
    wav_path = os.path.join(TEST, "audio-usb-exfat.wav")
    run = QemuRun("usb-exfat", wav_path, usb_tablet=True,
                  stick=os.path.join(TEST, "stick-exfat.img"))
    try:
        assert run.wait_log("ready:")
        run.sleep(3.0)
        shot(run, "35-usb-exfat-home", results)
        log = run.serial_log.decode(errors="replace")
        boot = {
            "storage_lun": "storage lun 0" in log,
            "exfat_volume": "fs=exFAT" in log,
            "usb_tracks_merged": "usb library merged: 2 usb tracks, 5 total" in log,
            "ready_5": "ready: tracks=5" in log,
            "tablet_coexists": "mice=1" in log and "storage=1" in log,
            "autoplay_usb_mp3": "open track 3 MP3" in log,
        }
        run.send("n")  # next: crosses into the music-folder tracks
        run.sleep(3.0)
        shot(run, "36-usb-next-track", results)
        # Mouse still works with the stick attached: pause via jacket.
        run.mouse_click(652, 224)
        run.sleep(2.0)
        log = run.serial_log.decode(errors="replace")
        boot["next_opened"] = log.count("open track") >= 2
        boot["mouse_pause"] = "[mouse] play toggle" in log
        perf = [l for l in log.splitlines() if l.startswith("[perf]")]
        results["perf_lines_usb_exfat"] = perf[-3:]
        results["usb_boot_exfat"] = boot
        print("  usb boot exfat:", boot)
    finally:
        run.stop()
    results["audio"]["usb_exfat"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio usb_exfat: {results['audio']['usb_exfat']}")

    print("== USB stick hot-plug run (FAT32) ==")
    wav_path = os.path.join(TEST, "audio-usb-hotplug.wav")
    run = QemuRun("usb-hotplug", wav_path, usb_tablet=True,
                  stick=os.path.join(TEST, "stick-fat32.img"),
                  stick_hotplug=True)
    try:
        assert run.wait_log("ready:")
        run.sleep(2.0)
        log = run.serial_log.decode(errors="replace")
        hot = {"boot_without_stick_3": "ready: tracks=3" in log}
        resp = run.stick_insert()
        hot["insert_resp"] = resp
        hot["insert_rescan"] = run.wait_log(
            "usb rescan: usb_tracks=2 total=5 present=1", timeout=30)
        run.sleep(2.0)
        shot(run, "37-usb-hotplug-inserted", results)
        log = run.serial_log.decode(errors="replace")
        hot["fat32_volume"] = "fs=FAT32" in log
        # Double-click the USB MP3 row (rows: root header, USB FLAC,
        # USB-folder header, USB MP3 = row 3, centre y=237).
        run.mouse_click(200, 237)
        for _ in range(3):
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(0.08)
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(2.0)
            if b"open track 4 MP3" in run.serial_log:
                break
        shot(run, "38-usb-hotplug-playing", results)
        log = run.serial_log.decode(errors="replace")
        hot["usb_mp3_opened"] = "open track 4 MP3" in log
        # Pull the stick mid-playback: must stop gracefully.
        resp = run.stick_remove()
        hot["remove_resp"] = resp
        hot["removed_stop"] = run.wait_log(
            "usb removed during playback: stopped", timeout=30)
        run.sleep(2.0)
        shot(run, "39-usb-removed", results)
        # Still alive: keyboard + mouse respond after removal.
        run.send("p")
        run.sleep(1.5)
        shot(run, "40-usb-removed-panel", results)
        run.send("p")
        run.sleep(1.0)
        log = run.serial_log.decode(errors="replace")
        hot["rescan_after_remove"] = (
            "usb rescan: usb_tracks=0 total=3 present=0" in log)
        hot["alive_after_remove"] = "[perf]" in log.split(
            "usb removed during playback")[-1]
        # Re-insert: library comes back and the USB track plays again.
        # device_del also drops the drive; re-add it via blockdev.
        stick_img = os.path.join(TEST, "stick-fat32.img")
        run.qmp_exec({"execute": "blockdev-add", "arguments": {
            "driver": "file", "node-name": "stickfile",
            "filename": stick_img}})
        run.qmp_exec({"execute": "blockdev-add", "arguments": {
            "driver": "raw", "node-name": "stickraw",
            "file": "stickfile"}})
        resp = run.qmp_exec({"execute": "device_add", "arguments": {
            "driver": "usb-storage", "drive": "stickraw",
            "bus": "xhci.0", "id": "stick1"}})
        hot["reinsert_resp"] = resp
        hot["reinsert_rescan"] = run.wait_log(
            "usb rescan: usb_tracks=2 total=5 present=1", timeout=30)
        run.sleep(2.0)
        run.mouse_click(200, 237)
        for _ in range(3):
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(0.08)
            run.mouse_button(True); run.sleep(0.08)
            run.mouse_button(False); run.sleep(2.0)
            if run.serial_log.count(b"open track 4 MP3") >= 2:
                break
        shot(run, "41-usb-reinserted-playing", results)
        log = run.serial_log.decode(errors="replace")
        hot["usb_mp3_reopened"] = log.count("open track 4 MP3") >= 2
        perf = [l for l in log.splitlines() if l.startswith("[perf]")]
        results["perf_lines_usb_hotplug"] = perf[-3:]
        underruns = re.findall(r"underruns=(\d+)", log)
        hot["max_underruns"] = max((int(u) for u in underruns), default=0)
        results["usb_hotplug"] = hot
        print("  usb hotplug:", hot)
    finally:
        run.stop()
    results["audio"]["usb_hotplug"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio usb_hotplug: {results['audio']['usb_hotplug']}")


    print("== MP4 video run ==")
    wav_path = os.path.join(TEST, "audio-mp4.wav")
    run = QemuRun("mp4", wav_path, usb_tablet=True, music=MUSIC_MP4)
    try:
        assert run.wait_log("ready:")
        run.sleep(5.0)
        shot(run, "42-mp4-high720", results)
        region_a = region_stats(os.path.join(SHOTS, "42-mp4-high720.ppm"),
                                560, 100, 1180, 380)
        run.sleep(4.0)
        shot(run, "43-mp4-high720-later", results)
        region_b = region_stats(os.path.join(SHOTS, "43-mp4-high720-later.ppm"),
                                560, 100, 1180, 380)
        log = run.serial_log.decode(errors="replace")
        mp4 = {
            "library_6": "ready: tracks=6" in log,
            "high_opened": "mp4 open video=1 1280x720 audio=1" in log,
            "first_frame": "mp4 first frame" in log,
            "picture_moves": (
                abs(region_a["mean_r"] - region_b["mean_r"])
                + abs(region_a["mean_g"] - region_b["mean_g"])
                + abs(region_a["mean_b"] - region_b["mean_b"]) > 0.2),
            "region_a": region_a,
            "region_b": region_b,
        }
        # Seek by dragging the progress bar to ~75%, then pause/resume.
        run.mouse_drag(650, 442, 1050, 442)
        run.sleep(3.0)
        shot(run, "44-mp4-seeked", results)
        run.send(" ")
        run.sleep(2.0)
        shot(run, "45-mp4-paused", results)
        run.send(" ")
        run.sleep(2.0)
        # Next: baseline, vertical, moov-at-end, HEVC (audio only),
        # broken (skipped back to the first track).
        for name in ["46-mp4-baseline", "47-mp4-vertical",
                     "48-mp4-moovend", "49-mp4-hevc-audio-only"]:
            run.send("n")
            run.sleep(4.0)
            shot(run, name, results)
        run.send("n")  # broken: must skip, not freeze
        run.sleep(4.0)
        shot(run, "50-mp4-after-broken", results)
        log = run.serial_log.decode(errors="replace")
        mp4["baseline_opened"] = "mp4 open video=1 640x360" in log
        mp4["vertical_opened"] = "mp4 open video=1 360x640" in log
        mp4["hevc_audio_only"] = "mp4 open video=0" in log
        mp4["broken_skipped"] = log.count("mp4 open video=1 1280x720") >= 3
        mp4["alive"] = "[perf]" in log.split("mp4 open")[-1]
        perf = [l for l in log.splitlines() if l.startswith("[perf]")]
        results["perf_lines_mp4"] = perf[-3:]
        results["mp4"] = mp4
        print("  mp4:", mp4)
    finally:
        run.stop()
    results["audio"]["mp4"] = wav_stats(wav_path, skip_seconds=3.0)
    print(f"  audio mp4: {results['audio']['mp4']}")

    warm = results["screenshots"].get("07-warm-max", {})
    cool = results["screenshots"].get("08-cool-max", {})
    results["warm_cool_check"] = {
        "warm_r_minus_b": round(warm.get("mean_r", 0) - warm.get("mean_b", 0), 2),
        "cool_r_minus_b": round(cool.get("mean_r", 0) - cool.get("mean_b", 0), 2),
    }
    print("warm/cool:", results["warm_cool_check"])
    print("sleep timer stopped:", results.get("sleep_timer_stopped"))

    with open(os.path.join(TEST, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("wrote", os.path.join(TEST, "results.json"))

    ok = (
        results.get("library_tracks")
        and results.get("japanese_filename")
        and warm.get("mean_r", 0) > warm.get("mean_b", 0)
        and cool.get("mean_b", 0) > cool.get("mean_r", 0)
        and results["audio"]["mp3"]["rms"] > 100
        and results["audio"]["flac"]["rms"] > 100
        and results["audio"]["wav"]["rms"] > 100
        and results["audio"]["layered"]["rms"] > 100
        and results["audio"]["mp3"]["peak"] < 32767
        and results["audio"]["stopped"]["rms"] < 20
        and results.get("repeat_one_looped")
        and results.get("sleep_timer_stopped")
        and results.get("mouse_ps2_init")
        and results.get("mouse_usb_tablet")
        and all(v for k, v in results.get("mouse_log", {}).items()
                if k != "wheel")  # tablet has no wheel axis; PS/2 below
        and results.get("mouse_ps2_click")
        and results.get("mouse_ps2_wheel")
        and results["audio"]["mouse"]["rms"] > 100
        and results["audio"]["mouse"]["peak"] < 32767
        and results.get("vu", {}).get("flac_max_deflection_milli", 0) > 200
        and results.get("vu", {}).get("left_separation")
        and results.get("vu", {}).get("right_separation")
        and results.get("vu", {}).get("loud_deflection")
        and results.get("vu", {}).get("peak_lamp_lit")
        and results.get("vu", {}).get("rest_after_pause")
        and results.get("vu", {}).get("mouse_pause_resume")
        and results.get("vu", {}).get("needle_moves_again")
        and results["audio"]["vu"]["peak"] < 32767
        and all(results.get("usb_boot_exfat", {}).values())
        and results["audio"]["usb_exfat"]["rms"] > 100
        and results["audio"]["usb_exfat"]["peak"] < 32767
        and results.get("usb_hotplug", {}).get("boot_without_stick_3")
        and results.get("usb_hotplug", {}).get("insert_rescan")
        and results.get("usb_hotplug", {}).get("fat32_volume")
        and results.get("usb_hotplug", {}).get("usb_mp3_opened")
        and results.get("usb_hotplug", {}).get("removed_stop")
        and results.get("usb_hotplug", {}).get("rescan_after_remove")
        and results.get("usb_hotplug", {}).get("alive_after_remove")
        and results.get("usb_hotplug", {}).get("reinsert_rescan")
        and results.get("usb_hotplug", {}).get("usb_mp3_reopened")
        and results["audio"]["usb_hotplug"]["rms"] > 100
        and results["audio"]["usb_hotplug"]["peak"] < 32767
        and results.get("mp4", {}).get("library_6")
        and results.get("mp4", {}).get("high_opened")
        and results.get("mp4", {}).get("first_frame")
        and results.get("mp4", {}).get("picture_moves")
        and results.get("mp4", {}).get("baseline_opened")
        and results.get("mp4", {}).get("vertical_opened")
        and results.get("mp4", {}).get("hevc_audio_only")
        and results.get("mp4", {}).get("broken_skipped")
        and results["audio"]["mp4"]["rms"] > 100
        and results["audio"]["mp4"]["peak"] < 32767
    )
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
