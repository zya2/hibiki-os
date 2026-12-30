# FLAC test fixtures

Generated 2026-12-27 with ffmpeg (native FLAC encoder) from synthetic
WAV files made with a small Python script (sines / noise / chirp).
The 8192-byte PADDING metadata block ffmpeg adds was stripped with a
Python script (last-block flag moved to the new final block); each
file was then re-decoded with ffmpeg to confirm it stayed valid.
Expected sample checksums in `src/flac.rs` tests are FNV-1a hashes of
ffmpeg's decode of these files in the native integer sample domain.

| file | contents |
|---|---|
| stereo44.flac | 44.1 kHz stereo 16-bit, L 441 Hz amp 0.5 / R 882 Hz amp 0.25, 0.25 s, compression level 12, TITLE/ARTIST/ALBUM tags |
| stereo44_l0.flac | same signal, compression level 0 |
| mono.flac | 44.1 kHz mono 16-bit, 367.5 Hz amp 0.6, 0.25 s, level 12 |
| stereo24.flac | 48 kHz stereo 24-bit, L 480 Hz amp 0.4 / R 960 Hz amp 0.2, 0.125 s, level 12 |
| stereo96.flac | 96 kHz stereo 16-bit, L 960 Hz / R 1920 Hz amp 0.5, 0.125 s, level 12 |
| withcover.flac | 44.1 kHz mono 16-bit 441 Hz, 0.2 s, attached PNG picture, TITLE tag |
| silence.flac | 44.1 kHz stereo silence, 0.1 s (constant subframes) |
| noise.flac | 44.1 kHz stereo white noise (seed 42), 0.05 s, level 0 |
| wasted.flac | 44.1 kHz stereo sine quantised to 8-bit steps shifted <<8, 0.25 s (wasted bits) |
| chirp.flac | 44.1 kHz stereo chirp + noise, 0.1 s, level 8 |
