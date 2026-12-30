//! Procedural ambience synthesis (host-testable, no_std, no samples).
//!
//! Layers, all generated sample-by-sample so the sound loops seamlessly
//! forever with no loop point:
//! - rain: decorrelated filtered noise with slow random swells
//! - wind: band-shaped noise with a slow LFO and random walk
//! - pad:  a slowly breathing chord (frequencies glide between places,
//!         which is what makes place changes crossfade in the audio too)
//!         plus an occasional distant chime note from the same chord
//! - room: brown-ish low noise and a faint mains hum (the "room tone")
//!
//! The "wall" control low-passes the pad/chime and feeds a small
//! Schroeder-style reverb (4 combs + 2 allpasses), giving the
//! through-the-wall / empty-mall feeling. A soft limiter keeps peaks
//! safely below clipping however the layers are stacked.

pub const SAMPLE_RATE: u32 = 48_000;

/// Target parameters. The synth smooths every gain per-sample toward these
/// targets, so UI changes and place changes never click or jump.
#[derive(Clone, Copy)]
pub struct Params {
    pub rain: f32,
    pub wind: f32,
    pub pad: f32,
    pub room: f32,
    /// 0 = in the same room, 1 = far through a wall.
    pub wall: f32,
    pub master: f32,
    /// 0 = stopped (ramped), 1 = playing. Ambience layers only.
    pub play: f32,
    /// Pad chord frequencies in Hz.
    pub chord: [f32; 4],
    /// File (music) layer gain 0..1.
    pub file: f32,
    /// 0 = file layer paused/stopped (ramped, ring frozen), 1 = playing.
    pub file_play: f32,
}

impl Params {
    pub const fn silent() -> Self {
        Self {
            rain: 0.0,
            wind: 0.0,
            pad: 0.0,
            room: 0.0,
            wall: 0.4,
            master: 0.35,
            play: 1.0,
            chord: [110.0, 164.81, 220.0, 261.63],
            file: 0.8,
            file_play: 0.0,
        }
    }
}

fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Sine of a phase in cycles, via a polynomial on [-0.5, 0.5].
/// Accurate enough for pads/chimes (error well below audibility here).
fn sin_cycles(phase: f32) -> f32 {
    let mut x = phase - (phase as i32) as f32;
    if x > 0.5 {
        x -= 1.0;
    }
    // sin(2*pi*x) with a minimax-ish polynomial in x.
    let x2 = x * x;
    x * (6.283_185_5 + x2 * (-41.341_702 + x2 * (81.605_25 + x2 * -59.0)))
}

struct Rng(u32);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    /// White noise in -1..1.
    fn noise(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 8_388_608.0) - 1.0
    }
    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

const COMB_SIZES: [usize; 4] = [1116, 1188, 1277, 1356];
const ALLPASS_SIZES: [usize; 2] = [556, 441];

pub struct Synth {
    target: Params,
    // Smoothed gains.
    rain: f32,
    wind: f32,
    pad: f32,
    room: f32,
    wall: f32,
    master: f32,
    play: f32,
    // Rain filter state (L/R decorrelated).
    rng_l: Rng,
    rng_r: Rng,
    rain_lp_l: f32,
    rain_lp_r: f32,
    rain_slow_l: f32,
    rain_slow_r: f32,
    rain_swell: f32,
    rain_swell_target: f32,
    // Wind.
    wind_lp_fast: f32,
    wind_lp_slow: f32,
    wind_phase: f32,
    wind_walk: f32,
    wind_walk_target: f32,
    // Pad oscillators.
    pad_phase: [f32; 4],
    pad_freq: [f32; 4],
    pad_lfo_phase: f32,
    // Chime.
    chime_phase: f32,
    chime_freq: f32,
    chime_env: f32,
    chime_pan: f32,
    samples_to_chime: u32,
    // Room.
    room_lp: f32,
    hum_phase: f32,
    // Wall low-pass state for pad+chime.
    wall_lp_l: f32,
    wall_lp_r: f32,
    // Reverb.
    combs: [[f32; 1400]; 4],
    comb_idx: [usize; 4],
    comb_lp: [f32; 4],
    allpasses: [[f32; 600]; 2],
    allpass_idx: [usize; 2],
    // Slow-modulation timer.
    slow_counter: u32,
    rng_mod: Rng,
    // Precomputed tables: per-sample polynomial/division was too heavy
    // under emulation and caused audio refill stalls.
    sine_table: [f32; 2048],
    limit_table: [f32; 1024],
    breathe: [f32; 4],
    wind_env: f32,
    mod_counter: u32,
    // File (music) layer: decoded PCM ring, 3 seconds at 48 kHz.
    file_ring: [f32; FILE_RING_FRAMES * 2],
    file_read: usize,
    file_write: usize,
    file_count: usize,
    file_gain: f32,
    file_play_gain: f32,
    pub file_underruns: u64,
    // Meters (peak with decay) and spectrum tap of the mixed output.
    meter_l: f32,
    meter_r: f32,
    // True output level accumulators for the needle VU meters:
    // sum of squares + sample peak since the last take_levels() call.
    // Accumulated after master volume and the limiter, i.e. exactly
    // what leaves the machine.
    lvl_sq_l: f64,
    lvl_sq_r: f64,
    lvl_peak_l: f32,
    lvl_peak_r: f32,
    lvl_count: u32,
    tap: [f32; 1024],
    tap_pos: usize,
    // Departure melody / time-signal synth.
    melody: [(f32, u32); 16],
    melody_len: usize,
    melody_idx: usize,
    melody_left: u32,
    melody_phase: f32,
    melody_env: f32,
}

pub const FILE_RING_FRAMES: usize = 48_000 * 3;

impl Synth {
    /// Initialize in place (the struct holds a 3-second PCM ring, far
    /// too large to build on the kernel stack).
    ///
    /// # Safety
    /// `slot` must point to writable memory of `size_of::<Self>()`.
    pub unsafe fn init_at(slot: *mut Self, seed: u32) {
        core::ptr::write_bytes(slot as *mut u8, 0, core::mem::size_of::<Self>());
        let s = &mut *slot;
        let seed = if seed == 0 { 0x1234_5678 } else { seed };
        s.target = Params::silent();
        s.wall = 0.4;
        s.master = 0.35;
        s.rng_l = Rng(seed ^ 0x9e37_79b9);
        s.rng_r = Rng(seed ^ 0x85eb_ca6b);
        s.rng_mod = Rng(seed ^ 0xc2b2_ae35);
        s.rain_swell = 0.8;
        s.rain_swell_target = 0.8;
        s.wind_walk = 0.6;
        s.wind_walk_target = 0.6;
        s.wind_env = 0.6;
        s.pad_phase = [0.0, 0.31, 0.57, 0.83];
        s.pad_freq = [110.0, 164.81, 220.0, 261.63];
        s.chime_freq = 440.0;
        s.samples_to_chime = SAMPLE_RATE * 3;
        s.breathe = [0.8; 4];
        s.file_gain = 0.8;
        s.build_tables();
    }

    pub fn new(seed: u32) -> Self {
        let s = if seed == 0 { 0x1234_5678 } else { seed };
        let mut synth = Self {
            target: Params::silent(),
            rain: 0.0,
            wind: 0.0,
            pad: 0.0,
            room: 0.0,
            wall: 0.4,
            master: 0.35,
            play: 0.0,
            rng_l: Rng(s ^ 0x9e37_79b9),
            rng_r: Rng(s ^ 0x85eb_ca6b),
            rain_lp_l: 0.0,
            rain_lp_r: 0.0,
            rain_slow_l: 0.0,
            rain_slow_r: 0.0,
            rain_swell: 0.8,
            rain_swell_target: 0.8,
            wind_lp_fast: 0.0,
            wind_lp_slow: 0.0,
            wind_phase: 0.0,
            wind_walk: 0.6,
            wind_walk_target: 0.6,
            pad_phase: [0.0, 0.31, 0.57, 0.83],
            pad_freq: [110.0, 164.81, 220.0, 261.63],
            pad_lfo_phase: 0.0,
            chime_phase: 0.0,
            chime_freq: 440.0,
            chime_env: 0.0,
            chime_pan: 0.0,
            samples_to_chime: SAMPLE_RATE * 3,
            room_lp: 0.0,
            hum_phase: 0.0,
            wall_lp_l: 0.0,
            wall_lp_r: 0.0,
            combs: [[0.0; 1400]; 4],
            comb_idx: [0; 4],
            comb_lp: [0.0; 4],
            allpasses: [[0.0; 600]; 2],
            allpass_idx: [0; 2],
            slow_counter: 0,
            rng_mod: Rng(s ^ 0xc2b2_ae35),
            sine_table: [0.0; 2048],
            limit_table: [0.0; 1024],
            breathe: [0.8; 4],
            wind_env: 0.6,
            mod_counter: 0,
            file_ring: [0.0; FILE_RING_FRAMES * 2],
            file_read: 0,
            file_write: 0,
            file_count: 0,
            file_gain: 0.8,
            file_play_gain: 0.0,
            file_underruns: 0,
            meter_l: 0.0,
            meter_r: 0.0,
            lvl_sq_l: 0.0,
            lvl_sq_r: 0.0,
            lvl_peak_l: 0.0,
            lvl_peak_r: 0.0,
            lvl_count: 0,
            tap: [0.0; 1024],
            tap_pos: 0,
            melody: [(0.0, 0); 16],
            melody_len: 0,
            melody_idx: 0,
            melody_left: 0,
            melody_phase: 0.0,
            melody_env: 0.0,
        };
        synth.build_tables();
        synth
    }

    fn build_tables(&mut self) {
        for i in 0..2048 {
            self.sine_table[i] = sin_cycles(i as f32 / 2048.0);
        }
        for i in 0..1024 {
            let x = i as f32 / 256.0 - 2.0;
            self.limit_table[i] = soft_limit(x);
        }
    }

    #[inline]
    fn sin_t(&self, phase: f32) -> f32 {
        let idx = ((phase - (phase as i32) as f32) * 2048.0) as usize & 2047;
        self.sine_table[idx]
    }

    #[inline]
    fn limit_t(&self, x: f32) -> f32 {
        let idx = ((x + 2.0) * 256.0) as i32;
        self.limit_table[idx.clamp(0, 1023) as usize]
    }

    pub fn set_target(&mut self, params: Params) {
        self.target = params;
    }

    /// Push decoded stereo f32 frames into the file ring.
    /// Returns frames accepted.
    pub fn push_file(&mut self, frames: &[f32]) -> usize {
        let want = frames.len() / 2;
        let space = FILE_RING_FRAMES - self.file_count;
        let n = want.min(space);
        for i in 0..n {
            self.file_ring[self.file_write * 2] = frames[i * 2];
            self.file_ring[self.file_write * 2 + 1] = frames[i * 2 + 1];
            self.file_write = (self.file_write + 1) % FILE_RING_FRAMES;
        }
        self.file_count += n;
        n
    }

    pub fn file_buffered_frames(&self) -> usize {
        self.file_count
    }

    pub fn clear_file(&mut self) {
        self.file_read = 0;
        self.file_write = 0;
        self.file_count = 0;
    }

    /// Current peak meter values (0..1), decaying in render.
    pub fn meters(&self) -> (f32, f32) {
        (self.meter_l, self.meter_r)
    }

    /// Take the true output levels since the last call and reset the
    /// accumulators: (rms_l, rms_r, peak_l, peak_r), measured after
    /// master volume and the limiter. Feeds the needle VU meters.
    /// If nothing was rendered since the last call, all zeros.
    pub fn take_levels(&mut self) -> (f32, f32, f32, f32) {
        let (rms_l, rms_r) = if self.lvl_count > 0 {
            let n = self.lvl_count as f64;
            (
                sqrt_f64(self.lvl_sq_l / n) as f32,
                sqrt_f64(self.lvl_sq_r / n) as f32,
            )
        } else {
            (0.0, 0.0)
        };
        let out = (rms_l, rms_r, self.lvl_peak_l, self.lvl_peak_r);
        self.lvl_sq_l = 0.0;
        self.lvl_sq_r = 0.0;
        self.lvl_peak_l = 0.0;
        self.lvl_peak_r = 0.0;
        self.lvl_count = 0;
        out
    }

    /// Copy the last 1024 mono output samples (oldest first) for FFT.
    pub fn copy_tap(&self, out: &mut [f32; 1024]) {
        for i in 0..1024 {
            out[i] = self.tap[(self.tap_pos + i) % 1024];
        }
    }

    /// Play a short synthesized melody: (frequency Hz, duration ms).
    pub fn play_melody(&mut self, notes: &[(f32, u32)]) {
        self.melody_len = notes.len().min(16);
        for i in 0..self.melody_len {
            self.melody[i] = notes[i];
        }
        self.melody_idx = 0;
        self.melody_left = if self.melody_len > 0 {
            self.melody[0].1 * (SAMPLE_RATE / 1000)
        } else {
            0
        };
        self.melody_env = 0.0;
    }

    /// Station departure-melody style chime (original phrase).
    pub fn play_departure_melody(&mut self) {
        // E5 G5 A5 G5 E5 D5 E5 (gentle, original)
        self.play_melody(&[
            (659.25, 220),
            (783.99, 220),
            (880.0, 330),
            (783.99, 220),
            (659.25, 220),
            (587.33, 220),
            (659.25, 550),
        ]);
    }

    /// Time signal: three short pips and one long tone.
    pub fn play_time_signal(&mut self) {
        self.play_melody(&[(440.0, 120), (0.0, 880), (440.0, 120), (0.0, 880), (440.0, 120), (0.0, 880), (880.0, 900)]);
    }

    fn reverb(&mut self, input: f32) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..4 {
            let size = COMB_SIZES[i];
            let idx = self.comb_idx[i];
            let out = self.combs[i][idx];
            // Damped feedback: the tail darkens as it decays.
            self.comb_lp[i] += 0.28 * (out - self.comb_lp[i]);
            self.combs[i][idx] = input + self.comb_lp[i] * 0.78;
            self.comb_idx[i] = if idx + 1 >= size { 0 } else { idx + 1 };
            sum += out;
        }
        let mut v = sum * 0.25;
        for i in 0..2 {
            let size = ALLPASS_SIZES[i];
            let idx = self.allpass_idx[i];
            let buf = self.allpasses[i][idx];
            let out = buf - v * 0.5;
            self.allpasses[i][idx] = v + buf * 0.5;
            self.allpass_idx[i] = if idx + 1 >= size { 0 } else { idx + 1 };
            v = out;
        }
        v
    }

    /// Render interleaved stereo i16 frames into `out` (len must be even).
    pub fn render(&mut self, out: &mut [i16]) {
        let frames = out.len() / 2;
        // Per-sample gain smoothing coefficients (~30 ms for layers,
        // ~8 ms for play so stop/start feels immediate but click-free).
        const G: f32 = 0.0007;
        const GP: f32 = 0.0026;
        for frame in 0..frames {
            self.rain += G * (self.target.rain - self.rain);
            self.wind += G * (self.target.wind - self.wind);
            self.pad += G * (self.target.pad - self.pad);
            self.room += G * (self.target.room - self.room);
            self.wall += G * (self.target.wall - self.wall);
            self.master += G * (self.target.master - self.master);
            self.play += GP * (self.target.play - self.play);
            self.file_gain += G * (self.target.file - self.file_gain);
            self.file_play_gain += GP * (self.target.file_play - self.file_play_gain);

            // Block-rate modulation (every 64 samples): LFOs are slow, so
            // evaluating them per-sample only wastes the frame budget.
            self.mod_counter += 1;
            if self.mod_counter >= 64 {
                self.mod_counter = 0;
                self.wind_env =
                    (0.55 + 0.45 * self.sin_t(self.wind_phase)) * self.wind_walk;
                for i in 0..4 {
                    self.breathe[i] =
                        0.72 + 0.28 * self.sin_t(self.pad_lfo_phase + i as f32 * 0.23);
                }
            }
            // Slow random modulation targets, refreshed ~4x per second.
            self.slow_counter += 1;
            if self.slow_counter >= SAMPLE_RATE / 4 {
                self.slow_counter = 0;
                self.rain_swell_target = 0.55 + 0.65 * self.rng_mod.unit();
                self.wind_walk_target = 0.25 + 0.95 * self.rng_mod.unit();
            }
            self.rain_swell += 0.00002 * (self.rain_swell_target - self.rain_swell);
            self.wind_walk += 0.00002 * (self.wind_walk_target - self.wind_walk);

            // Ambience layers are skipped entirely while faded out
            // (music-only playback must not pay for rain/pad/reverb).
            let ambience_active = self.play > 0.0005 || self.target.play > 0.0;
            let (amb_l, amb_r) = if ambience_active {
            // --- rain: bright-ish filtered noise, stereo decorrelated ---
            let nl = self.rng_l.noise();
            let nr = self.rng_r.noise();
            self.rain_lp_l += 0.32 * (nl - self.rain_lp_l);
            self.rain_lp_r += 0.32 * (nr - self.rain_lp_r);
            self.rain_slow_l += 0.015 * (nl - self.rain_slow_l);
            self.rain_slow_r += 0.015 * (nr - self.rain_slow_r);
            let rain_l = (self.rain_lp_l - self.rain_slow_l * 0.7) * 1.15;
            let rain_r = (self.rain_lp_r - self.rain_slow_r * 0.7) * 1.15;

            // --- wind: slow band of noise, breathing ---
            let nw = self.rng_l.noise();
            self.wind_lp_fast += 0.045 * (nw - self.wind_lp_fast);
            self.wind_lp_slow += 0.004 * (nw - self.wind_lp_slow);
            self.wind_phase += 0.07 * (1.0 / SAMPLE_RATE as f32);
            if self.wind_phase >= 1.0 {
                self.wind_phase -= 1.0;
            }
            let wind = (self.wind_lp_fast - self.wind_lp_slow) * 3.2 * self.wind_env;

            // --- pad chord: frequencies glide toward the place's chord ---
            self.pad_lfo_phase += 0.05 * (1.0 / SAMPLE_RATE as f32);
            if self.pad_lfo_phase >= 1.0 {
                self.pad_lfo_phase -= 1.0;
            }
            let mut pad_l = 0.0f32;
            let mut pad_r = 0.0f32;
            for i in 0..4 {
                self.pad_freq[i] += 0.00004 * (self.target.chord[i] - self.pad_freq[i]);
                self.pad_phase[i] += self.pad_freq[i] * (1.0 / SAMPLE_RATE as f32);
                if self.pad_phase[i] >= 1.0 {
                    self.pad_phase[i] -= 1.0;
                }
                let breathe = self.breathe[i];
                let tone = self.sin_t(self.pad_phase[i])
                    + 0.28 * self.sin_t(self.pad_phase[i] * 2.0);
                let amp = tone * breathe * 0.16;
                // Gentle stereo spread per voice.
                let pan = [-0.35f32, 0.3, -0.12, 0.18][i];
                pad_l += amp * (1.0 - pan.max(0.0) * 0.6);
                pad_r += amp * (1.0 + pan.min(0.0) * 0.6);
            }

            // --- occasional distant chime from the chord ---
            if self.samples_to_chime > 0 {
                self.samples_to_chime -= 1;
            } else {
                let pick = (self.rng_mod.next_u32() % 4) as usize;
                self.chime_freq = self.target.chord[pick] * 4.0;
                self.chime_env = 1.0;
                self.chime_pan = if self.rng_mod.next_u32() & 1 == 0 {
                    -0.4
                } else {
                    0.4
                };
                self.samples_to_chime =
                    SAMPLE_RATE * (5 + self.rng_mod.next_u32() % 7);
            }
            let mut chime_l = 0.0f32;
            let mut chime_r = 0.0f32;
            if self.chime_env > 0.0005 {
                self.chime_phase += self.chime_freq * (1.0 / SAMPLE_RATE as f32);
                if self.chime_phase >= 1.0 {
                    self.chime_phase -= 1.0;
                }
                self.chime_env *= 0.999_955; // ~4.6 s decay
                let tone = self.sin_t(self.chime_phase)
                    + 0.35 * self.sin_t(self.chime_phase * 2.0);
                let amp = tone * self.chime_env * 0.10;
                chime_l = amp * (1.0 - self.chime_pan.max(0.0) * 0.7);
                chime_r = amp * (1.0 + self.chime_pan.min(0.0) * 0.7);
            }

            // --- room tone: brown-ish noise + faint hum ---
            let nroom = self.rng_r.noise();
            self.room_lp += 0.006 * (nroom - self.room_lp);
            self.hum_phase += 60.0 * (1.0 / SAMPLE_RATE as f32);
            if self.hum_phase >= 1.0 {
                self.hum_phase -= 1.0;
            }
            let room = self.room_lp * 2.4 + self.sin_t(self.hum_phase) * 0.012;

            // --- wall: pad+chime get muffled and reverberant ---
            let wall = clamp(self.wall, 0.0, 1.0);
            let lp_coeff = 0.55 - 0.50 * wall; // 0.55 open .. 0.05 through wall
            let dry_l = pad_l + chime_l;
            let dry_r = pad_r + chime_r;
            self.wall_lp_l += lp_coeff * (dry_l - self.wall_lp_l);
            self.wall_lp_r += lp_coeff * (dry_r - self.wall_lp_r);
            let muffled_l = dry_l * (1.0 - wall) + self.wall_lp_l * wall;
            let muffled_r = dry_r * (1.0 - wall) + self.wall_lp_r * wall;
            let verb = self.reverb((muffled_l + muffled_r) * 0.5);
            let verb_gain = 0.12 + 0.85 * wall;
            let music_l = muffled_l + verb * verb_gain;
            let music_r = muffled_r + verb * verb_gain * 0.92;

            (
                rain_l * self.rain * self.rain_swell
                    + wind * self.wind
                    + music_l * self.pad
                    + room * self.room,
                rain_r * self.rain * self.rain_swell
                    + wind * self.wind * 0.94
                    + music_r * self.pad
                    + room * self.room,
            )
            } else {
                (0.0, 0.0)
            };

            // --- file (music) layer from the PCM ring ---
            let (mut file_l, mut file_r) = (0.0f32, 0.0f32);
            if self.target.file_play > 0.0 {
                if self.file_count > 0 {
                    file_l = self.file_ring[self.file_read * 2];
                    file_r = self.file_ring[self.file_read * 2 + 1];
                    self.file_read += 1;
                    if self.file_read >= FILE_RING_FRAMES {
                        self.file_read = 0;
                    }
                    self.file_count -= 1;
                } else if self.file_play_gain > 0.5 {
                    self.file_underruns += 1;
                }
            }
            let file_gain = self.file_gain * self.file_play_gain;

            // --- departure melody / time signal ---
            let mut melody = 0.0f32;
            if self.melody_idx < self.melody_len {
                let (freq, _) = self.melody[self.melody_idx];
                if freq > 0.0 {
                    self.melody_phase += freq * (1.0 / SAMPLE_RATE as f32);
                    if self.melody_phase >= 1.0 {
                        self.melody_phase -= 1.0;
                    }
                    self.melody_env += 0.002 * (1.0 - self.melody_env);
                    melody = (self.sin_t(self.melody_phase)
                        + 0.3 * self.sin_t(self.melody_phase * 2.0))
                        * self.melody_env
                        * 0.22;
                } else {
                    self.melody_env *= 0.999;
                }
                if self.melody_left > 0 {
                    self.melody_left -= 1;
                }
                if self.melody_left == 0 {
                    self.melody_idx += 1;
                    self.melody_env = 0.0;
                    if self.melody_idx < self.melody_len {
                        self.melody_left = self.melody[self.melody_idx].1 * (SAMPLE_RATE / 1000);
                    }
                }
            }

            let mut left = amb_l * self.play + file_l * file_gain + melody;
            let mut right = amb_r * self.play + file_r * file_gain + melody;

            // Master + soft limiter (never hard-clips).
            let gain = self.master * 1.6;
            left = self.limit_t(left * gain);
            right = self.limit_t(right * gain);

            // meters + spectrum tap (actual output)
            let al = if left < 0.0 { -left } else { left };
            let ar = if right < 0.0 { -right } else { right };
            self.meter_l = (self.meter_l * 0.99995).max(al);
            self.meter_r = (self.meter_r * 0.99995).max(ar);
            self.lvl_sq_l += (left * left) as f64;
            self.lvl_sq_r += (right * right) as f64;
            if al > self.lvl_peak_l {
                self.lvl_peak_l = al;
            }
            if ar > self.lvl_peak_r {
                self.lvl_peak_r = ar;
            }
            self.lvl_count += 1;
            self.tap[self.tap_pos] = (left + right) * 0.5;
            self.tap_pos = (self.tap_pos + 1) & 1023;

            out[frame * 2] = (left * 32767.0) as i16;
            out[frame * 2 + 1] = (right * 32767.0) as i16;
        }
    }
}

/// Square root for f64 via Newton iteration (no libm in no_std).
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = if x > 1.0 { x } else { 1.0 };
    for _ in 0..24 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Soft limiter: linear near zero, asymptotically approaches +/-0.89.
pub fn soft_limit(x: f32) -> f32 {
    let x = clamp(x, -4.0, 4.0);
    0.89 * (x * (27.0 + x * x) / (27.0 + 9.0 * x * x))
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    fn render_seconds(params: Params, seconds: usize) -> Vec<i16> {
        let mut synth = std::boxed::Box::<Synth>::new_uninit();
        unsafe { Synth::init_at(synth.as_mut_ptr(), 42) };
        let mut synth = unsafe { synth.assume_init() };
        synth.set_target(params);
        let mut buf = vec![0i16; SAMPLE_RATE as usize * 2 * seconds];
        // Render in chunks like the kernel does.
        for chunk in buf.chunks_mut(4096) {
            synth.render(chunk);
        }
        buf
    }

    fn stats(buf: &[i16]) -> (f64, i32) {
        // Skip the first 0.5 s (gain ramp-up).
        let skip = SAMPLE_RATE as usize;
        let slice = &buf[skip.min(buf.len())..];
        let mut sum_sq = 0f64;
        let mut peak = 0i32;
        for &s in slice {
            sum_sq += (s as f64) * (s as f64);
            peak = peak.max((s as i32).abs());
        }
        ((sum_sq / slice.len() as f64).sqrt(), peak)
    }

    #[test]
    fn rain_only_is_audible_and_not_clipping() {
        let mut p = Params::silent();
        p.rain = 0.8;
        p.master = 0.5;
        let (rms, peak) = stats(&render_seconds(p, 2));
        assert!(rms > 300.0, "rain RMS too low: {rms}");
        assert!(peak < 29_500, "rain peak too high: {peak}");
    }

    #[test]
    fn pad_only_differs_from_rain_only() {
        let mut rain = Params::silent();
        rain.rain = 0.8;
        rain.master = 0.5;
        let mut pad = Params::silent();
        pad.pad = 0.9;
        pad.master = 0.5;
        let (rain_rms, _) = stats(&render_seconds(rain, 2));
        let (pad_rms, pad_peak) = stats(&render_seconds(pad, 2));
        assert!(pad_rms > 200.0, "pad RMS too low: {pad_rms}");
        assert!(pad_peak < 29_500);
        // Different layers must measurably differ.
        assert!((rain_rms - pad_rms).abs() > 100.0, "{rain_rms} vs {pad_rms}");
    }

    #[test]
    fn everything_maxed_still_limited() {
        let mut p = Params::silent();
        p.rain = 1.0;
        p.wind = 1.0;
        p.pad = 1.0;
        p.room = 1.0;
        p.wall = 1.0;
        p.master = 1.0;
        let (_, peak) = stats(&render_seconds(p, 2));
        assert!(peak <= 29_200, "limiter failed, peak {peak}");
    }

    #[test]
    fn take_levels_reports_stereo_rms_and_peak_then_resets() {
        // File layer only: L constant 0.5, R silent. After the gain
        // ramps settle, take_levels must show L >> R, and a second
        // call with nothing rendered in between must be all zero.
        let mut synth = std::boxed::Box::<Synth>::new_uninit();
        unsafe { Synth::init_at(synth.as_mut_ptr(), 7) };
        let mut synth = unsafe { synth.assume_init() };
        let mut p = Params::silent();
        p.play = 0.0;
        p.file = 1.0;
        p.file_play = 1.0;
        p.master = 0.5;
        synth.set_target(p);
        let frames: Vec<f32> = (0..48_000).flat_map(|_| [0.5f32, 0.0]).collect();
        assert_eq!(synth.push_file(&frames), 48_000);
        let mut buf = vec![0i16; 48_000 * 2];
        for chunk in buf.chunks_mut(4096) {
            synth.render(chunk);
        }
        let (rms_l, rms_r, peak_l, peak_r) = synth.take_levels();
        // 0.5 * file 1.0 * master gain (0.5*1.6=0.8) through the soft
        // limiter, averaged over the gain ramp-up: clearly audible L.
        assert!(rms_l > 0.15 && rms_l < 0.45, "rms_l {rms_l}");
        assert!(peak_l > 0.3 && peak_l < 0.89, "peak_l {peak_l}");
        assert!(rms_r < 0.001 && peak_r < 0.001, "R must be silent: {rms_r} {peak_r}");
        let again = synth.take_levels();
        assert_eq!(again, (0.0, 0.0, 0.0, 0.0), "accumulators reset");
    }

    #[test]
    fn stopped_is_silent() {
        let mut p = Params::silent();
        p.rain = 1.0;
        p.pad = 1.0;
        p.play = 0.0;
        p.master = 1.0;
        let (rms, peak) = stats(&render_seconds(p, 2));
        assert!(rms < 1.0 && peak < 4, "rms {rms} peak {peak}");
    }
}
