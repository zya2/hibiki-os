//! Jacket-image decoder: JPEG and PNG, written from the format
//! specifications (ITU T.81 baseline JPEG, PNG / zlib / DEFLATE RFCs
//! 2083, 1950, 1951).  No external crates, `core` only, no allocator.
//!
//! Supported:
//! - PNG colour types 0 (grey), 2 (RGB), 3 (palette), 4 (grey+alpha),
//!   6 (RGBA); bit depths 1/2/4/8/16 as the spec allows per type
//!   (16-bit samples keep the high byte, sub-byte grey is scaled to
//!   0..=255).  All five row filters, Adam7 interlace, zlib streams
//!   with stored / fixed-Huffman / dynamic-Huffman DEFLATE blocks.
//!   Chunk CRCs and the zlib Adler-32 are verified.
//! - JPEG baseline (SOF0, and SOF1 with 8-bit samples): Huffman entropy
//!   coding, restart markers, 1-component greyscale and 3-component
//!   YCbCr (or RGB when component ids / Adobe APP14 say so), any
//!   sampling factors with H,V in 1..=4 and at most 10 blocks per MCU
//!   (covers 4:4:4, 4:2:2, 4:2:0, 4:1:1, 4:4:0, ...).  Subsampled
//!   chroma is bilinearly upsampled within the MCU.
//!
//! Not supported (returns `None`, never a half-broken picture):
//! - Progressive JPEG (SOF2 and friends), arithmetic coding, 12-bit
//!   samples, 4-component CMYK/YCCK, non-interleaved multi-scan files.
//! - PNG with a preset zlib dictionary; tRNS transparency is ignored
//!   (alpha from colour types 4/6 is composited over black).
//! - Images wider/taller than 8192 px, over 16,777,216 px total, or
//!   PNGs whose raw row exceeds 32 KiB (e.g. RGBA16 wider than 4096).
//!   A 4000x4000 jacket is inside the limits and is downscaled while
//!   decoding, row band by row band; the full-resolution picture is
//!   never materialised.
//!
//! Downscaling is a box average over the source pixels that map to
//! each output pixel (Adam7 PNGs and very wide outputs fall back to
//! nearest-neighbour sampling).  Images that already fit are returned
//! at native size; nothing is upscaled.
//!
//! Memory: fixed static work areas only (32 KiB DEFLATE window, two
//! 32 KiB PNG rows, 32 KiB of box-filter accumulators).  Because of
//! those, `decode_image` is **not reentrant / not thread-safe**; the
//! kernel calls it from one place.  (Host tests serialise internally.)

#[cfg(test)]
extern crate std;

const MAX_DIM: usize = 8192;
const MAX_PIXELS: usize = 16_777_216;
const MAX_ROW_BYTES: usize = 32_768;
/// Box-filter accumulator capacity, in output pixels.
const ACC_PIXELS: usize = 8192;

static mut ACC: [u32; ACC_PIXELS * 4] = [0; ACC_PIXELS * 4];
static mut WINDOW: [u8; 32_768] = [0; 32_768];
static mut ROW_CUR: [u8; MAX_ROW_BYTES] = [0; MAX_ROW_BYTES];
static mut ROW_PREV: [u8; MAX_ROW_BYTES] = [0; MAX_ROW_BYTES];
/// Source-x -> output-x maps (box: floor(x*out/src); nearest: ox+1 at
/// sample points, else 0), built once per decode to keep divisions
/// out of the per-pixel path.
static mut XMAP: [u16; MAX_DIM] = [0; MAX_DIM];
static mut YMAP: [u16; MAX_DIM] = [0; MAX_DIM];

/// `"JPEG"` or `"PNG"` if the signature matches, else `None`.
pub fn image_kind(data: &[u8]) -> Option<&'static str> {
    if data.len() >= 2 && data[0] == 0xFF && data[1] == 0xD8 {
        Some("JPEG")
    } else if data.len() >= 8 && data[..8] == PNG_SIGNATURE {
        Some("PNG")
    } else {
        None
    }
}

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Decode a JPEG or PNG into `out` (row-major `0x00RRGGBB`), shrunk
/// with aspect preserved to fit `max_w` x `max_h`.  Returns the actual
/// `(w, h)` written, or `None` on any format/limit failure.
/// `out` must hold at least `max_w * max_h` pixels.
pub fn decode_image(
    data: &[u8],
    out: &mut [u32],
    max_w: usize,
    max_h: usize,
) -> Option<(usize, usize)> {
    // Host tests run in parallel threads; the static work areas above
    // require serial access.  The kernel is single-threaded here.
    #[cfg(test)]
    let _serial = {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    };
    if max_w == 0 || max_h == 0 || out.len() < max_w.saturating_mul(max_h) {
        return None;
    }
    match image_kind(data)? {
        "PNG" => decode_png(data, out, max_w, max_h),
        _ => decode_jpeg(data, out, max_w, max_h),
    }
}

fn check_dims(w: usize, h: usize) -> Option<()> {
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || w.saturating_mul(h) > MAX_PIXELS {
        None
    } else {
        Some(())
    }
}

/// Output size: native if it fits, else scaled down to fit the box.
fn out_dims(src_w: usize, src_h: usize, max_w: usize, max_h: usize) -> (usize, usize) {
    if src_w <= max_w && src_h <= max_h {
        return (src_w, src_h);
    }
    // Width-limited iff max_w/src_w <= max_h/src_h.
    if (max_w as u64) * (src_h as u64) <= (max_h as u64) * (src_w as u64) {
        (max_w, core::cmp::max(1, src_h * max_w / src_w))
    } else {
        (core::cmp::max(1, src_w * max_h / src_h), max_h)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum SinkMode {
    Direct,
    Nearest,
    Box,
}

/// Receives source pixels in bands whose y coordinates span at most
/// `span` distinct output rows (1 for PNG rows, more for a JPEG MCU
/// row), and writes the downscaled picture into `out`.
struct Sink<'a> {
    out: &'a mut [u32],
    #[allow(dead_code)]
    src_w: usize,
    #[allow(dead_code)]
    src_h: usize,
    out_w: usize,
    out_h: usize,
    mode: SinkMode,
    /// Ring of accumulator rows: [r, g, b, count] per output pixel.
    acc: &'a mut [u32],
    acc_rows: usize,
    row_oy: [i64; 40],
    xmap: &'a [u16],
    ymap: &'a [u16],
}

impl<'a> Sink<'a> {
    fn new(
        out: &'a mut [u32],
        src_w: usize,
        src_h: usize,
        max_w: usize,
        max_h: usize,
        span: usize,
        allow_box: bool,
    ) -> Self {
        let (out_w, out_h) = out_dims(src_w, src_h, max_w, max_h);
        let rows = span + 1;
        let mode = if out_w == src_w && out_h == src_h {
            SinkMode::Direct
        } else if allow_box && rows <= 40 && rows * out_w <= ACC_PIXELS {
            SinkMode::Box
        } else {
            SinkMode::Nearest
        };
        let acc: &'a mut [u32] = if mode == SinkMode::Box {
            // SAFETY: single-threaded use, see module docs.
            let all = unsafe { &mut *core::ptr::addr_of_mut!(ACC) };
            &mut all[..rows * out_w * 4]
        } else {
            &mut []
        };
        for v in acc.iter_mut() {
            *v = 0;
        }
        // SAFETY: single-threaded use, see module docs.
        let (xmap, ymap): (&'a [u16], &'a [u16]) = match mode {
            SinkMode::Direct => (&[], &[]),
            SinkMode::Box => {
                let xm = unsafe { &mut *core::ptr::addr_of_mut!(XMAP) };
                for (x, m) in xm[..src_w].iter_mut().enumerate() {
                    *m = (x * out_w / src_w) as u16;
                }
                let ym = unsafe { &mut *core::ptr::addr_of_mut!(YMAP) };
                for (y, m) in ym[..src_h].iter_mut().enumerate() {
                    *m = (y * out_h / src_h) as u16;
                }
                (&xm[..src_w], &ym[..src_h])
            }
            SinkMode::Nearest => {
                let xm = unsafe { &mut *core::ptr::addr_of_mut!(XMAP) };
                for m in xm[..src_w].iter_mut() {
                    *m = 0;
                }
                for ox in 0..out_w {
                    xm[ox * src_w / out_w] = (ox + 1) as u16;
                }
                let ym = unsafe { &mut *core::ptr::addr_of_mut!(YMAP) };
                for m in ym[..src_h].iter_mut() {
                    *m = 0;
                }
                for oy in 0..out_h {
                    ym[oy * src_h / out_h] = (oy + 1) as u16;
                }
                (&xm[..src_w], &ym[..src_h])
            }
        };
        Sink {
            out,
            src_w,
            src_h,
            out_w,
            out_h,
            mode,
            acc,
            acc_rows: rows,
            row_oy: [-1; 40],
            xmap,
            ymap,
        }
    }

    #[inline]
    fn put(&mut self, x: usize, y: usize, rgb: u32) {
        match self.mode {
            SinkMode::Direct => {
                self.out[y * self.out_w + x] = rgb;
            }
            SinkMode::Nearest => {
                let (xm, ym) = (self.xmap[x], self.ymap[y]);
                if xm != 0 && ym != 0 {
                    self.out[(ym as usize - 1) * self.out_w + (xm as usize - 1)] = rgb;
                }
            }
            SinkMode::Box => {
                let ox = self.xmap[x] as usize;
                let oy = self.ymap[y] as usize;
                let slot = oy % self.acc_rows;
                if self.row_oy[slot] != oy as i64 {
                    if self.row_oy[slot] >= 0 {
                        self.flush_row(slot, self.row_oy[slot] as usize);
                    }
                    let base = slot * self.out_w * 4;
                    for v in &mut self.acc[base..base + self.out_w * 4] {
                        *v = 0;
                    }
                    self.row_oy[slot] = oy as i64;
                }
                let i = (slot * self.out_w + ox) * 4;
                // Rescale before the sums can overflow on absurd
                // downscale ratios (count is capped near 2^20).
                if self.acc[i + 3] >= 1 << 20 {
                    for k in 0..4 {
                        self.acc[i + k] >>= 1;
                    }
                }
                self.acc[i] += (rgb >> 16) & 0xFF;
                self.acc[i + 1] += (rgb >> 8) & 0xFF;
                self.acc[i + 2] += rgb & 0xFF;
                self.acc[i + 3] += 1;
            }
        }
    }

    fn flush_row(&mut self, slot: usize, oy: usize) {
        for ox in 0..self.out_w {
            let i = (slot * self.out_w + ox) * 4;
            let count = self.acc[i + 3];
            self.out[oy * self.out_w + ox] = if count == 0 {
                0
            } else {
                ((self.acc[i] / count) << 16)
                    | ((self.acc[i + 1] / count) << 8)
                    | (self.acc[i + 2] / count)
            };
        }
    }

    fn finish(mut self) -> (usize, usize) {
        if self.mode == SinkMode::Box {
            for slot in 0..self.acc_rows {
                if self.row_oy[slot] >= 0 {
                    let oy = self.row_oy[slot] as usize;
                    self.flush_row(slot, oy);
                }
            }
        }
        (self.out_w, self.out_h)
    }
}

#[inline]
fn pack(r: u32, g: u32, b: u32) -> u32 {
    (r << 16) | (g << 8) | b
}

/// Composite an RGB triple with alpha over black.
#[inline]
fn blend_black(r: u32, g: u32, b: u32, a: u32) -> u32 {
    if a == 255 {
        pack(r, g, b)
    } else {
        pack(r * a / 255, g * a / 255, b * a / 255)
    }
}

// ============================== PNG ==============================

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

fn be32(data: &[u8]) -> u32 {
    ((data[0] as u32) << 24) | ((data[1] as u32) << 16) | ((data[2] as u32) << 8) | data[3] as u32
}

struct PngInfo {
    w: usize,
    h: usize,
    depth: usize,
    colour: u8,
    interlace: u8,
    palette: [[u8; 3]; 256],
    palette_len: usize,
    first_idat: usize, // offset of the first IDAT chunk header
}

fn png_channels(colour: u8) -> Option<usize> {
    match colour {
        0 | 3 => Some(1),
        2 => Some(3),
        4 => Some(2),
        6 => Some(4),
        _ => None,
    }
}

fn parse_png(data: &[u8]) -> Option<PngInfo> {
    let mut info = PngInfo {
        w: 0,
        h: 0,
        depth: 0,
        colour: 0,
        interlace: 0,
        palette: [[0; 3]; 256],
        palette_len: 0,
        first_idat: usize::MAX,
    };
    let mut seen_ihdr = false;
    let mut pos = 8usize;
    loop {
        if pos + 8 > data.len() {
            return None;
        }
        let len = be32(&data[pos..]) as usize;
        let tag = &data[pos + 4..pos + 8];
        let body = pos + 8;
        let end = body.checked_add(len)?;
        if end + 4 > data.len() {
            return None;
        }
        if crc32(&data[pos + 4..end]) != be32(&data[end..]) {
            return None;
        }
        match tag {
            b"IHDR" => {
                if seen_ihdr || len != 13 || pos != 8 {
                    return None;
                }
                seen_ihdr = true;
                info.w = be32(&data[body..]) as usize;
                info.h = be32(&data[body + 4..]) as usize;
                info.depth = data[body + 8] as usize;
                info.colour = data[body + 9];
                info.interlace = data[body + 12];
                if data[body + 10] != 0 || data[body + 11] != 0 || info.interlace > 1 {
                    return None;
                }
                check_dims(info.w, info.h)?;
                let depth_ok = match info.colour {
                    0 => matches!(info.depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(info.depth, 8 | 16),
                    3 => matches!(info.depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !depth_ok {
                    return None;
                }
            }
            b"PLTE" => {
                if len % 3 != 0 || len > 768 {
                    return None;
                }
                info.palette_len = len / 3;
                for i in 0..info.palette_len {
                    info.palette[i] = [
                        data[body + i * 3],
                        data[body + i * 3 + 1],
                        data[body + i * 3 + 2],
                    ];
                }
            }
            b"IDAT" => {
                if info.first_idat == usize::MAX {
                    info.first_idat = pos;
                }
            }
            b"IEND" => break,
            _ => {}
        }
        pos = end + 4;
    }
    if !seen_ihdr || info.first_idat == usize::MAX {
        return None;
    }
    if info.colour == 3 && info.palette_len == 0 {
        return None;
    }
    // Raw row size limit (see module docs).
    let bits_per_pixel = png_channels(info.colour)? * info.depth;
    if (info.w * bits_per_pixel + 7) / 8 > MAX_ROW_BYTES {
        return None;
    }
    Some(info)
}

/// Adam7 pass origins/steps; pass 0 of a non-interlaced image is the
/// whole picture.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

fn pass_dims(info: &PngInfo, pass: usize) -> (usize, usize, usize, usize, usize, usize) {
    // (x0, y0, dx, dy, pass_w, pass_h)
    if info.interlace == 0 {
        return (0, 0, 1, 1, info.w, info.h);
    }
    let (x0, y0, dx, dy) = ADAM7[pass];
    let pw = if info.w > x0 {
        (info.w - x0 + dx - 1) / dx
    } else {
        0
    };
    let ph = if info.h > y0 {
        (info.h - y0 + dy - 1) / dy
    } else {
        0
    };
    (x0, y0, dx, dy, pw, ph)
}

fn pass_count(info: &PngInfo) -> usize {
    if info.interlace == 0 {
        1
    } else {
        7
    }
}

/// Reassembles filtered rows from the inflated byte stream, unfilters
/// them, and feeds pixels to the sink.
struct PngRows<'a> {
    info: &'a PngInfo,
    sink: Sink<'a>,
    cur: &'a mut [u8],
    prev: &'a mut [u8],
    pass: usize,
    x0: usize,
    y0: usize,
    dx: usize,
    dy: usize,
    pass_w: usize,
    pass_h: usize,
    row_bytes: usize,
    y_in_pass: usize,
    row_pos: usize, // 0 = filter byte next, else 1..=row_bytes
    filter: u8,
    done: bool,
    failed: bool,
}

impl<'a> PngRows<'a> {
    fn new(info: &'a PngInfo, sink: Sink<'a>) -> Self {
        // SAFETY: single-threaded use, see module docs.
        let cur = unsafe { &mut *core::ptr::addr_of_mut!(ROW_CUR) };
        let prev = unsafe { &mut *core::ptr::addr_of_mut!(ROW_PREV) };
        let mut rows = PngRows {
            info,
            sink,
            cur,
            prev,
            pass: 0,
            x0: 0,
            y0: 0,
            dx: 1,
            dy: 1,
            pass_w: 0,
            pass_h: 0,
            row_bytes: 0,
            y_in_pass: 0,
            row_pos: 0,
            filter: 0,
            done: false,
            failed: false,
        };
        rows.start_pass(0);
        rows
    }

    fn start_pass(&mut self, mut pass: usize) {
        loop {
            if pass >= pass_count(self.info) {
                self.done = true;
                return;
            }
            let (x0, y0, dx, dy, pw, ph) = pass_dims(self.info, pass);
            if pw == 0 || ph == 0 {
                pass += 1;
                continue;
            }
            self.pass = pass;
            self.x0 = x0;
            self.y0 = y0;
            self.dx = dx;
            self.dy = dy;
            self.pass_w = pw;
            self.pass_h = ph;
            let bits_per_pixel = png_channels(self.info.colour).unwrap() * self.info.depth;
            self.row_bytes = (pw * bits_per_pixel + 7) / 8;
            self.y_in_pass = 0;
            self.row_pos = 0;
            for v in self.prev[..self.row_bytes].iter_mut() {
                *v = 0;
            }
            return;
        }
    }

    /// One inflated byte.  Returns false on excess/invalid data.
    #[inline]
    fn feed(&mut self, byte: u8) -> bool {
        if self.done || self.failed {
            return false;
        }
        if self.row_pos == 0 {
            if byte > 4 {
                self.failed = true;
                return false;
            }
            self.filter = byte;
            self.row_pos = 1;
            return true;
        }
        self.cur[self.row_pos - 1] = byte;
        self.row_pos += 1;
        if self.row_pos - 1 < self.row_bytes {
            return true;
        }
        // Full row: unfilter in place, then convert pixels.
        let bpp = core::cmp::max(
            1,
            png_channels(self.info.colour).unwrap() * self.info.depth / 8,
        );
        for i in 0..self.row_bytes {
            let a = if i >= bpp { self.cur[i - bpp] } else { 0 };
            let b = self.prev[i];
            let c = if i >= bpp { self.prev[i - bpp] } else { 0 };
            let pred = match self.filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                _ => {
                    let p = a as i32 + b as i32 - c as i32;
                    let (pa, pb, pc) = (
                        (p - a as i32).abs(),
                        (p - b as i32).abs(),
                        (p - c as i32).abs(),
                    );
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
            };
            self.cur[i] = self.cur[i].wrapping_add(pred);
        }
        let y = self.y0 + self.y_in_pass * self.dy;
        // Fast paths for the common 8-bit layouts; the generic path
        // below handles 16-bit and sub-byte depths.
        match (self.info.colour, self.info.depth) {
            (2, 8) => {
                for px in 0..self.pass_w {
                    let i = px * 3;
                    let rgb = pack(
                        self.cur[i] as u32,
                        self.cur[i + 1] as u32,
                        self.cur[i + 2] as u32,
                    );
                    self.sink.put(self.x0 + px * self.dx, y, rgb);
                }
            }
            (6, 8) => {
                for px in 0..self.pass_w {
                    let i = px * 4;
                    let rgb = blend_black(
                        self.cur[i] as u32,
                        self.cur[i + 1] as u32,
                        self.cur[i + 2] as u32,
                        self.cur[i + 3] as u32,
                    );
                    self.sink.put(self.x0 + px * self.dx, y, rgb);
                }
            }
            (0, 8) => {
                for px in 0..self.pass_w {
                    let v = self.cur[px] as u32;
                    self.sink.put(self.x0 + px * self.dx, y, pack(v, v, v));
                }
            }
            _ => {
                for px in 0..self.pass_w {
                    match self.pixel(px) {
                        Some(rgb) => self.sink.put(self.x0 + px * self.dx, y, rgb),
                        None => {
                            self.failed = true;
                            return false;
                        }
                    }
                }
            }
        }
        core::mem::swap(&mut self.cur, &mut self.prev);
        self.y_in_pass += 1;
        self.row_pos = 0;
        if self.y_in_pass >= self.pass_h {
            let next = self.pass + 1;
            self.start_pass(next);
        }
        true
    }

    /// Raw sample (already reduced to 8 bits for depth 16; sub-byte
    /// depths return the unscaled value).
    fn sample(&self, px: usize, channel: usize) -> u32 {
        let channels = png_channels(self.info.colour).unwrap();
        match self.info.depth {
            8 => self.cur[px * channels + channel] as u32,
            16 => self.cur[(px * channels + channel) * 2] as u32,
            depth => {
                let bit = px * depth;
                let byte = self.cur[bit / 8] as u32;
                let shift = 8 - depth - (bit % 8);
                (byte >> shift) & ((1u32 << depth) - 1)
            }
        }
    }

    fn grey8(&self, px: usize) -> u32 {
        let v = self.sample(px, 0);
        match self.info.depth {
            1 => v * 255,
            2 => v * 85,
            4 => v * 17,
            _ => v,
        }
    }

    fn pixel(&self, px: usize) -> Option<u32> {
        match self.info.colour {
            0 => {
                let v = self.grey8(px);
                Some(pack(v, v, v))
            }
            2 => Some(pack(
                self.sample(px, 0),
                self.sample(px, 1),
                self.sample(px, 2),
            )),
            3 => {
                let idx = self.sample(px, 0) as usize;
                if idx >= self.info.palette_len {
                    None
                } else {
                    let p = self.info.palette[idx];
                    Some(pack(p[0] as u32, p[1] as u32, p[2] as u32))
                }
            }
            4 => {
                let v = self.sample(px, 0);
                Some(blend_black(v, v, v, self.sample(px, 1)))
            }
            _ => Some(blend_black(
                self.sample(px, 0),
                self.sample(px, 1),
                self.sample(px, 2),
                self.sample(px, 3),
            )),
        }
    }
}

/// Byte source walking the IDAT chunks of a PNG file.
struct IdatReader<'a> {
    data: &'a [u8],
    next_chunk: usize,
    cur: usize,
    cur_end: usize,
}

impl<'a> IdatReader<'a> {
    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        loop {
            if self.cur < self.cur_end {
                let b = self.data[self.cur];
                self.cur += 1;
                return Some(b);
            }
            if self.next_chunk + 8 > self.data.len() {
                return None;
            }
            let len = be32(&self.data[self.next_chunk..]) as usize;
            let tag = &self.data[self.next_chunk + 4..self.next_chunk + 8];
            let body = self.next_chunk + 8;
            let end = body.checked_add(len)?;
            if end + 4 > self.data.len() {
                return None;
            }
            self.next_chunk = end + 4;
            if tag == b"IDAT" {
                self.cur = body;
                self.cur_end = end;
            } else if tag == b"IEND" {
                return None;
            }
        }
    }
}

// ------------------------- DEFLATE (RFC 1951) -------------------------

struct DeflateHuff {
    counts: [u16; 16],
    symbols: [u16; 288],
    mincode: [i32; 16],
    valptr: [usize; 16],
    /// 9-bit lookahead table: (symbol << 4) | length, or -1.
    table: [i32; 512],
}

impl DeflateHuff {
    fn build(lengths: &[u8]) -> Option<DeflateHuff> {
        let mut h = DeflateHuff {
            counts: [0; 16],
            symbols: [0; 288],
            mincode: [0; 16],
            valptr: [0; 16],
            table: [-1; 512],
        };
        for &l in lengths {
            if l > 15 {
                return None;
            }
            h.counts[l as usize] += 1;
        }
        if h.counts[0] as usize == lengths.len() {
            // No codes at all: legal only if never used (distance code).
            return Some(h);
        }
        // Over-subscription check.
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= h.counts[len] as i32;
            if left < 0 {
                return None;
            }
        }
        // Canonical codes, symbols sorted by (length, symbol).
        let mut offs = [0usize; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + h.counts[len] as usize;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                h.symbols[offs[l as usize]] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        let mut code: i32 = 0;
        let mut idx = 0usize;
        for len in 1..16 {
            h.mincode[len] = code;
            h.valptr[len] = idx;
            idx += h.counts[len] as usize;
            code = (code + h.counts[len] as i32) << 1;
        }
        // Fill the lookahead table for codes of length <= 9.  DEFLATE
        // packs Huffman codes MSB-first into an LSB-first bit stream,
        // so the table index holds the code bit-reversed.
        let mut next_code = [0i32; 16];
        for len in 1..16 {
            next_code[len] = h.mincode[len];
        }
        // Re-derive each symbol's code in symbol order.
        let mut codes = [0i32; 288];
        for len in 1..16 {
            for (sym, &l) in lengths.iter().enumerate() {
                if l as usize == len {
                    codes[sym] = next_code[len];
                    next_code[len] += 1;
                }
            }
        }
        for (sym, &l) in lengths.iter().enumerate() {
            let len = l as usize;
            if len == 0 || len > 9 {
                continue;
            }
            let rev = (codes[sym] as u32).reverse_bits() >> (32 - len);
            let entry = ((sym as i32) << 4) | len as i32;
            for i in 0..512usize {
                if (i as u32) & ((1u32 << len) - 1) == rev {
                    h.table[i] = entry;
                }
            }
        }
        Some(h)
    }
}

struct Inflater<'a> {
    reader: IdatReader<'a>,
    bitbuf: u32,
    bitcnt: u32,
    window: &'a mut [u8],
    wpos: usize,
    total: u64,
    adler_a: u32,
    adler_b: u32,
    adler_run: usize,
}

impl<'a> Inflater<'a> {
    #[inline]
    fn bits(&mut self, n: u32) -> Option<u32> {
        while self.bitcnt < n {
            let b = self.reader.next_byte()?;
            self.bitbuf |= (b as u32) << self.bitcnt;
            self.bitcnt += 8;
        }
        let v = if n == 0 {
            0
        } else {
            self.bitbuf & ((1u32 << n) - 1)
        };
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Some(v)
    }

    #[inline]
    fn decode(&mut self, h: &DeflateHuff) -> Option<u16> {
        while self.bitcnt < 9 {
            match self.reader.next_byte() {
                Some(b) => {
                    self.bitbuf |= (b as u32) << self.bitcnt;
                    self.bitcnt += 8;
                }
                None => break,
            }
        }
        let entry = h.table[(self.bitbuf & 0x1FF) as usize];
        if entry >= 0 {
            let len = (entry & 0xF) as u32;
            if len <= self.bitcnt {
                self.bitbuf >>= len;
                self.bitcnt -= len;
                return Some((entry >> 4) as u16);
            }
        }
        // Slow path: codes longer than 9 bits, or end-of-stream bits.
        let mut code: i32 = 0;
        for len in 1..16usize {
            code = (code << 1) | self.bits(1)? as i32;
            let count = h.counts[len] as i32;
            if count > 0 && code - h.mincode[len] < count {
                return Some(h.symbols[h.valptr[len] + (code - h.mincode[len]) as usize]);
            }
        }
        None
    }

    #[inline]
    fn emit<F: FnMut(u8) -> bool>(&mut self, byte: u8, sink: &mut F) -> Option<()> {
        self.window[self.wpos] = byte;
        self.wpos = (self.wpos + 1) & 0x7FFF;
        self.total += 1;
        self.adler_a += byte as u32;
        self.adler_b += self.adler_a;
        self.adler_run += 1;
        if self.adler_run >= 5552 {
            self.adler_a %= 65521;
            self.adler_b %= 65521;
            self.adler_run = 0;
        }
        if sink(byte) {
            Some(())
        } else {
            None
        }
    }

    fn aligned_byte(&mut self) -> Option<u8> {
        if self.bitcnt >= 8 {
            let b = self.bitbuf as u8;
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            Some(b)
        } else {
            self.reader.next_byte()
        }
    }

    fn run<F: FnMut(u8) -> bool>(&mut self, sink: &mut F) -> Option<()> {
        // zlib header (RFC 1950).
        let cmf = self.reader.next_byte()? as u32;
        let flg = self.reader.next_byte()? as u32;
        if cmf & 0x0F != 8 || (cmf << 8 | flg) % 31 != 0 || flg & 0x20 != 0 {
            return None; // not deflate, bad check, or preset dictionary
        }
        loop {
            let bfinal = self.bits(1)?;
            let btype = self.bits(2)?;
            match btype {
                0 => {
                    // Stored: skip to byte boundary, LEN/NLEN, raw bytes.
                    let drop = self.bitcnt % 8;
                    self.bitbuf >>= drop;
                    self.bitcnt -= drop;
                    let len =
                        self.aligned_byte()? as usize | ((self.aligned_byte()? as usize) << 8);
                    let nlen =
                        self.aligned_byte()? as usize | ((self.aligned_byte()? as usize) << 8);
                    if len != (!nlen & 0xFFFF) {
                        return None;
                    }
                    for _ in 0..len {
                        let b = self.aligned_byte()?;
                        self.emit(b, sink)?;
                    }
                }
                1 | 2 => {
                    let (lit, dist) = if btype == 1 {
                        let mut lit_len = [0u8; 288];
                        for (i, l) in lit_len.iter_mut().enumerate() {
                            *l = match i {
                                0..=143 => 8,
                                144..=255 => 9,
                                256..=279 => 7,
                                _ => 8,
                            };
                        }
                        (
                            DeflateHuff::build(&lit_len)?,
                            DeflateHuff::build(&[5u8; 30])?,
                        )
                    } else {
                        self.dynamic_tables()?
                    };
                    self.compressed_block(&lit, &dist, sink)?;
                }
                _ => return None,
            }
            if bfinal == 1 {
                break;
            }
        }
        // Adler-32 of the uncompressed data, byte-aligned, big-endian.
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
        let mut stored = 0u32;
        for _ in 0..4 {
            stored = (stored << 8) | self.aligned_byte()? as u32;
        }
        self.adler_a %= 65521;
        self.adler_b %= 65521;
        if stored != (self.adler_b << 16) | self.adler_a {
            return None;
        }
        Some(())
    }

    fn dynamic_tables(&mut self) -> Option<(DeflateHuff, DeflateHuff)> {
        let hlit = self.bits(5)? as usize + 257;
        let hdist = self.bits(5)? as usize + 1;
        let hclen = self.bits(4)? as usize + 4;
        if hlit > 288 || hdist > 32 {
            return None;
        }
        const ORDER: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];
        let mut clen = [0u8; 19];
        for i in 0..hclen {
            clen[ORDER[i]] = self.bits(3)? as u8;
        }
        let clen_huff = DeflateHuff::build(&clen)?;
        let mut lengths = [0u8; 320];
        let total = hlit + hdist;
        let mut i = 0usize;
        while i < total {
            let sym = self.decode(&clen_huff)?;
            match sym {
                0..=15 => {
                    lengths[i] = sym as u8;
                    i += 1;
                }
                16 => {
                    if i == 0 {
                        return None;
                    }
                    let prev = lengths[i - 1];
                    let repeat = self.bits(2)? as usize + 3;
                    if i + repeat > total {
                        return None;
                    }
                    for _ in 0..repeat {
                        lengths[i] = prev;
                        i += 1;
                    }
                }
                17 => {
                    let repeat = self.bits(3)? as usize + 3;
                    if i + repeat > total {
                        return None;
                    }
                    i += repeat;
                }
                18 => {
                    let repeat = self.bits(7)? as usize + 11;
                    if i + repeat > total {
                        return None;
                    }
                    i += repeat;
                }
                _ => return None,
            }
        }
        if lengths[256] == 0 {
            return None; // end-of-block code must exist
        }
        let lit = DeflateHuff::build(&lengths[..hlit])?;
        let dist = DeflateHuff::build(&lengths[hlit..total])?;
        Some((lit, dist))
    }

    fn compressed_block<F: FnMut(u8) -> bool>(
        &mut self,
        lit: &DeflateHuff,
        dist: &DeflateHuff,
        sink: &mut F,
    ) -> Option<()> {
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        loop {
            let sym = self.decode(lit)?;
            match sym {
                0..=255 => self.emit(sym as u8, sink)?,
                256 => return Some(()),
                257..=285 => {
                    let li = (sym - 257) as usize;
                    let length = LEN_BASE[li] + self.bits(LEN_EXTRA[li])? as usize;
                    let dsym = self.decode(dist)? as usize;
                    if dsym > 29 {
                        return None;
                    }
                    let distance = DIST_BASE[dsym] + self.bits(DIST_EXTRA[dsym])? as usize;
                    if distance > 32768 || distance as u64 > self.total {
                        return None;
                    }
                    for _ in 0..length {
                        let b = self.window[(self.wpos + 32768 - distance) & 0x7FFF];
                        self.emit(b, sink)?;
                    }
                }
                _ => return None,
            }
        }
    }
}

fn decode_png(data: &[u8], out: &mut [u32], max_w: usize, max_h: usize) -> Option<(usize, usize)> {
    let info = parse_png(data)?;
    let sink = Sink::new(out, info.w, info.h, max_w, max_h, 1, info.interlace == 0);
    let mut rows = PngRows::new(&info, sink);
    // SAFETY: single-threaded use, see module docs.
    let window = unsafe { &mut *core::ptr::addr_of_mut!(WINDOW) };
    let mut inflater = Inflater {
        reader: IdatReader {
            data,
            next_chunk: info.first_idat,
            cur: 0,
            cur_end: 0,
        },
        bitbuf: 0,
        bitcnt: 0,
        window,
        wpos: 0,
        total: 0,
        adler_a: 1,
        adler_b: 0,
        adler_run: 0,
    };
    inflater.run(&mut |b| rows.feed(b))?;
    if !rows.done || rows.failed {
        return None;
    }
    Some(rows.sink.finish())
}

// ============================== JPEG ==============================

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// IDCT basis: A[k][n] = (C_k / 2) * cos((2n+1) k pi / 16) for n in
/// 0..4, C_0 = 1/sqrt(2), else 1.  Applying the 1-D transform along
/// rows then columns gives the 2-D inverse DCT of T.81 Annex A.
/// Outputs 4..8 follow by even/odd symmetry of the cosine.
const IDCT_A: [[f32; 4]; 8] = [
    [0.353553391, 0.353553391, 0.353553391, 0.353553391],
    [0.490392640, 0.415734806, 0.277785117, 0.097545161],
    [0.461939766, 0.191341716, -0.191341716, -0.461939766],
    [0.415734806, -0.097545161, -0.490392640, -0.277785117],
    [0.353553391, -0.353553391, -0.353553391, 0.353553391],
    [0.277785117, -0.490392640, 0.097545161, 0.415734806],
    [0.191341716, -0.461939766, 0.461939766, -0.191341716],
    [0.097545161, -0.277785117, 0.415734806, -0.490392640],
];

fn idct1d(input: &[f32; 8]) -> [f32; 8] {
    let mut out = [0f32; 8];
    for n in 0..4 {
        let even = IDCT_A[0][n] * input[0]
            + IDCT_A[2][n] * input[2]
            + IDCT_A[4][n] * input[4]
            + IDCT_A[6][n] * input[6];
        let odd = IDCT_A[1][n] * input[1]
            + IDCT_A[3][n] * input[3]
            + IDCT_A[5][n] * input[5]
            + IDCT_A[7][n] * input[7];
        out[n] = even + odd;
        out[7 - n] = even - odd;
    }
    out
}

#[derive(Clone, Copy)]
struct JpegHuff {
    symbols: [u8; 256],
    nsym: usize,
    mincode: [i32; 16],
    maxcode: [i32; 16],
    valptr: [usize; 16],
    /// 9-bit lookahead: (symbol << 4) | length, or -1.
    table: [i32; 512],
}

impl JpegHuff {
    fn build(counts: [u8; 16], symbols: &[u8]) -> Option<JpegHuff> {
        let nsym: usize = counts.iter().map(|&c| c as usize).sum();
        if nsym == 0 || nsym > 256 || symbols.len() < nsym {
            return None;
        }
        // Over-subscription check.
        let mut left: i32 = 1;
        for len in 0..16 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return None;
            }
        }
        let mut h = JpegHuff {
            symbols: [0; 256],
            nsym,
            mincode: [0; 16],
            maxcode: [-1; 16],
            valptr: [0; 16],
            table: [-1; 512],
        };
        h.symbols[..nsym].copy_from_slice(&symbols[..nsym]);
        let mut code: i32 = 0;
        let mut idx = 0usize;
        for len in 0..16 {
            if counts[len] > 0 {
                h.valptr[len] = idx;
                h.mincode[len] = code;
                idx += counts[len] as usize;
                code += counts[len] as i32;
                h.maxcode[len] = code - 1;
            }
            code <<= 1;
        }
        // Fill the lookahead table (codes are MSB-first here).
        let mut idx = 0usize;
        for len in 1..=9usize {
            let mut code = h.mincode[len - 1];
            for _ in 0..counts[len - 1] {
                let entry = ((h.symbols[idx] as i32) << 4) | len as i32;
                let base = (code as usize) << (9 - len);
                for i in base..base + (1usize << (9 - len)) {
                    h.table[i] = entry;
                }
                code += 1;
                idx += 1;
            }
        }
        Some(h)
    }
}

/// Entropy bit reader: MSB-first, 0xFF00 unstuffing, stops at markers.
struct JpegBits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    nbits: u32,
    marker: Option<u8>,
}

impl<'a> JpegBits<'a> {
    fn fill(&mut self) {
        while self.nbits <= 24 && self.marker.is_none() {
            if self.pos >= self.data.len() {
                break;
            }
            let b = self.data[self.pos];
            if b != 0xFF {
                self.acc = (self.acc << 8) | b as u32;
                self.nbits += 8;
                self.pos += 1;
            } else if self.pos + 1 >= self.data.len() {
                self.pos += 1;
                break;
            } else {
                let next = self.data[self.pos + 1];
                match next {
                    0x00 => {
                        self.acc = (self.acc << 8) | 0xFF;
                        self.nbits += 8;
                        self.pos += 2;
                    }
                    0xFF => {
                        self.pos += 1; // fill byte
                    }
                    m => {
                        self.marker = Some(m);
                        self.pos += 2;
                    }
                }
            }
        }
    }

    fn get(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        self.fill();
        if self.nbits < n {
            return None;
        }
        let shift = self.nbits - n;
        let v = (self.acc >> shift) & ((1u32 << n) - 1);
        self.nbits = shift;
        self.acc &= if shift == 0 { 0 } else { (1u32 << shift) - 1 };
        Some(v)
    }

    #[inline]
    fn decode(&mut self, h: &JpegHuff) -> Option<u8> {
        self.fill();
        if self.nbits == 0 {
            return None;
        }
        if self.nbits >= 9 {
            let entry = h.table[((self.acc >> (self.nbits - 9)) & 0x1FF) as usize];
            if entry >= 0 {
                self.get((entry & 0xF) as u32)?;
                return Some((entry >> 4) as u8);
            }
        }
        for len in 1..=16u32 {
            if len > self.nbits {
                return None;
            }
            if h.maxcode[(len - 1) as usize] < 0 {
                continue;
            }
            let code = ((self.acc >> (self.nbits - len)) & ((1u32 << len) - 1)) as i32;
            if code <= h.maxcode[(len - 1) as usize] {
                let idx =
                    h.valptr[(len - 1) as usize] + (code - h.mincode[(len - 1) as usize]) as usize;
                if idx >= h.nsym {
                    return None;
                }
                self.get(len)?;
                return Some(h.symbols[idx]);
            }
        }
        None
    }

    /// Receive-and-extend (T.81 F.12): s-bit magnitude category.
    fn receive_extend(&mut self, s: u32) -> Option<i32> {
        if s == 0 {
            return Some(0);
        }
        if s > 15 {
            return None;
        }
        let v = self.get(s)? as i32;
        if v < (1 << (s - 1)) {
            Some(v - ((1 << s) - 1))
        } else {
            Some(v)
        }
    }

    fn restart(&mut self) -> Option<()> {
        self.fill();
        // Only padding bits of the last entropy byte may remain.
        if self.nbits >= 8 {
            return None;
        }
        match self.marker {
            Some(m @ 0xD0..=0xD7) => {
                let _ = m;
                self.marker = None;
                self.acc = 0;
                self.nbits = 0;
                Some(())
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct JpegComp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    td: usize,
    ta: usize,
    dc_pred: i32,
}

fn decode_jpeg(data: &[u8], out: &mut [u32], max_w: usize, max_h: usize) -> Option<(usize, usize)> {
    let mut quant = [[0u16; 64]; 4];
    let mut quant_ok = [false; 4];
    let mut dc_tables: [Option<JpegHuff>; 4] = [None; 4];
    let mut ac_tables: [Option<JpegHuff>; 4] = [None; 4];
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut frame: Option<(usize, usize, [JpegComp; 3], usize)> = None; // w,h,comps,ncomp

    let mut pos = 2usize; // past SOI
    loop {
        // Find a marker: 0xFF, skipping fill 0xFF bytes, then non-zero.
        if pos >= data.len() || data[pos] != 0xFF {
            return None;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            return None;
        }
        let marker = data[pos];
        pos += 1;
        match marker {
            0xD9 => return None, // EOI before any scan
            0x01 | 0xD0..=0xD8 => continue,
            _ => {}
        }
        if pos + 2 > data.len() {
            return None;
        }
        let seg_len = ((data[pos] as usize) << 8) | data[pos + 1] as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            return None;
        }
        let seg = &data[pos + 2..pos + seg_len];
        match marker {
            0xDB => {
                // DQT, possibly several tables.
                let mut i = 0;
                while i < seg.len() {
                    let pq = seg[i] >> 4;
                    let tq = (seg[i] & 0x0F) as usize;
                    i += 1;
                    if tq > 3 {
                        return None;
                    }
                    match pq {
                        0 => {
                            if i + 64 > seg.len() {
                                return None;
                            }
                            for k in 0..64 {
                                quant[tq][k] = seg[i + k] as u16;
                            }
                            i += 64;
                        }
                        1 => {
                            if i + 128 > seg.len() {
                                return None;
                            }
                            for k in 0..64 {
                                quant[tq][k] =
                                    ((seg[i + 2 * k] as u16) << 8) | seg[i + 2 * k + 1] as u16;
                            }
                            i += 128;
                        }
                        _ => return None,
                    }
                    quant_ok[tq] = true;
                }
            }
            0xC4 => {
                // DHT, possibly several tables.
                let mut i = 0;
                while i < seg.len() {
                    let class = seg[i] >> 4;
                    let id = (seg[i] & 0x0F) as usize;
                    i += 1;
                    if id > 3 || class > 1 || i + 16 > seg.len() {
                        return None;
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let nsym: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + nsym > seg.len() {
                        return None;
                    }
                    let table = JpegHuff::build(counts, &seg[i..i + nsym])?;
                    i += nsym;
                    if class == 0 {
                        dc_tables[id] = Some(table);
                    } else {
                        ac_tables[id] = Some(table);
                    }
                }
            }
            0xDD => {
                if seg.len() != 2 {
                    return None;
                }
                restart_interval = ((seg[0] as usize) << 8) | seg[1] as usize;
            }
            0xC0 | 0xC1 => {
                // Baseline / extended sequential Huffman frame.
                if seg.len() < 6 || seg[0] != 8 {
                    return None; // only 8-bit samples
                }
                let h = ((seg[1] as usize) << 8) | seg[2] as usize;
                let w = ((seg[3] as usize) << 8) | seg[4] as usize;
                let ncomp = seg[5] as usize;
                check_dims(w, h)?;
                if ncomp != 1 && ncomp != 3 {
                    return None; // CMYK/YCCK not supported
                }
                if seg.len() < 6 + 3 * ncomp {
                    return None;
                }
                let mut comps = [JpegComp {
                    id: 0,
                    h: 1,
                    v: 1,
                    tq: 0,
                    td: 0,
                    ta: 0,
                    dc_pred: 0,
                }; 3];
                let mut blocks = 0usize;
                for i in 0..ncomp {
                    let hv = seg[6 + 3 * i + 1];
                    comps[i].id = seg[6 + 3 * i];
                    comps[i].h = (hv >> 4) as usize;
                    comps[i].v = (hv & 0x0F) as usize;
                    comps[i].tq = seg[6 + 3 * i + 2] as usize;
                    if comps[i].h == 0 || comps[i].h > 4 || comps[i].v == 0 || comps[i].v > 4 {
                        return None;
                    }
                    if comps[i].tq > 3 {
                        return None;
                    }
                    blocks += comps[i].h * comps[i].v;
                }
                if blocks > 10 {
                    return None; // T.81 MCU block limit
                }
                frame = Some((w, h, comps, ncomp));
            }
            0xC2..=0xCF => {
                // Progressive (SOF2), lossless, arithmetic, DAC, ...
                // (0xC4 DHT and 0xCC handled: C4 above, CC lands here.)
                return None;
            }
            0xEE => {
                // Adobe APP14: transform byte says YCbCr (1) vs RGB (0).
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDA => {
                // SOS: one interleaved scan covering the whole frame.
                let (w, h, mut comps, ncomp) = frame?;
                if seg.is_empty() || seg[0] as usize != ncomp || seg.len() < 1 + 2 * ncomp + 3 {
                    return None; // non-interleaved scans not supported
                }
                for i in 0..ncomp {
                    let id = seg[1 + 2 * i];
                    let tt = seg[1 + 2 * i + 1];
                    let comp = comps[..ncomp].iter_mut().find(|c| c.id == id)?;
                    comp.td = (tt >> 4) as usize;
                    comp.ta = (tt & 0x0F) as usize;
                    if comp.td > 3 || comp.ta > 3 {
                        return None;
                    }
                }
                let scan_start = pos + seg_len;
                return jpeg_scan(
                    data,
                    scan_start,
                    w,
                    h,
                    &mut comps,
                    ncomp,
                    &quant,
                    &quant_ok,
                    &dc_tables,
                    &ac_tables,
                    restart_interval,
                    adobe_transform,
                    out,
                    max_w,
                    max_h,
                );
            }
            _ => {} // APPn, COM, DNL, ... skipped
        }
        pos += seg_len;
    }
}

#[allow(clippy::too_many_arguments)]
fn jpeg_scan(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    comps: &mut [JpegComp; 3],
    ncomp: usize,
    quant: &[[u16; 64]; 4],
    quant_ok: &[bool; 4],
    dc_tables: &[Option<JpegHuff>; 4],
    ac_tables: &[Option<JpegHuff>; 4],
    restart_interval: usize,
    adobe_transform: Option<u8>,
    out: &mut [u32],
    max_w: usize,
    max_h: usize,
) -> Option<(usize, usize)> {
    for comp in &comps[..ncomp] {
        if !quant_ok[comp.tq] || dc_tables[comp.td].is_none() || ac_tables[comp.ta].is_none() {
            return None;
        }
    }
    let rgb_mode = ncomp == 3
        && (adobe_transform == Some(0)
            || (comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B'));
    if adobe_transform == Some(2) {
        return None; // YCCK
    }

    let hmax = comps[..ncomp].iter().map(|c| c.h).max().unwrap();
    let vmax = comps[..ncomp].iter().map(|c| c.v).max().unwrap();
    let mcu_w = hmax * 8;
    let mcu_h = vmax * 8;
    let mcus_x = (w + mcu_w - 1) / mcu_w;
    let mcus_y = (h + mcu_h - 1) / mcu_h;

    let (_, out_h) = out_dims(w, h, max_w, max_h);
    let span = (mcu_h - 1) * out_h / h + 2;
    let mut sink = Sink::new(out, w, h, max_w, max_h, span, true);

    // Per-component sample maps for one MCU: for each full-res offset,
    // the two neighbouring component samples and the blend factor
    // (bilinear chroma upsampling; luma is normally full-res).
    // map[comp][offset] = (index0, index1, frac)
    let mut xmap = [[(0usize, 0usize, 0f32); 32]; 3];
    let mut ymap = [[(0usize, 0usize, 0f32); 32]; 3];
    for (ci, comp) in comps[..ncomp].iter().enumerate() {
        let pw = comp.h * 8;
        let ph = comp.v * 8;
        for lx in 0..mcu_w {
            let fx = (lx as f32 + 0.5) * comp.h as f32 / hmax as f32 - 0.5;
            let x0 = (fx + 1.0) as i32 - 1; // floor, fx >= -0.5
            let frac = fx - x0 as f32;
            let clamp = |v: i32| v.clamp(0, pw as i32 - 1) as usize;
            xmap[ci][lx] = (clamp(x0), clamp(x0 + 1), frac);
        }
        for ly in 0..mcu_h {
            let fy = (ly as f32 + 0.5) * comp.v as f32 / vmax as f32 - 0.5;
            let y0 = (fy + 1.0) as i32 - 1;
            let frac = fy - y0 as f32;
            let clamp = |v: i32| v.clamp(0, ph as i32 - 1) as usize;
            ymap[ci][ly] = (clamp(y0), clamp(y0 + 1), frac);
        }
    }

    let mut bits = JpegBits {
        data,
        pos: scan_start,
        acc: 0,
        nbits: 0,
        marker: None,
    };
    // Decoded component planes for the current MCU (max 32x32 each).
    let mut planes = [[0u8; 1024]; 3];
    let mut mcu_index = 0usize;

    for mcu_y in 0..mcus_y {
        for mcu_x in 0..mcus_x {
            if restart_interval > 0 && mcu_index > 0 && mcu_index % restart_interval == 0 {
                bits.restart()?;
                for comp in comps[..ncomp].iter_mut() {
                    comp.dc_pred = 0;
                }
            }
            mcu_index += 1;

            for ci in 0..ncomp {
                let (ch, cv, tq, td, ta) = {
                    let c = &comps[ci];
                    (c.h, c.v, c.tq, c.td, c.ta)
                };
                let pw = ch * 8;
                for by in 0..cv {
                    for bx in 0..ch {
                        let mut coef = [0f32; 64];
                        let dc = dc_tables[td].as_ref().unwrap();
                        let ac = ac_tables[ta].as_ref().unwrap();
                        let s = bits.decode(dc)? as u32;
                        comps[ci].dc_pred =
                            comps[ci].dc_pred.saturating_add(bits.receive_extend(s)?);
                        coef[0] = ((comps[ci].dc_pred as i64 * quant[tq][0] as i64)
                            .clamp(-1 << 20, 1 << 20)) as f32;
                        let mut k = 1usize;
                        let mut any_ac = false;
                        while k < 64 {
                            let rs = bits.decode(ac)?;
                            let (run, size) = ((rs >> 4) as usize, (rs & 0x0F) as u32);
                            if size == 0 {
                                if run == 15 {
                                    k += 16; // ZRL
                                } else {
                                    break; // EOB
                                }
                            } else {
                                k += run;
                                if k >= 64 {
                                    return None;
                                }
                                let v = bits.receive_extend(size)?;
                                any_ac = true;
                                coef[ZIGZAG[k]] = (v * quant[tq][k] as i32) as f32;
                                k += 1;
                            }
                        }
                        if !any_ac {
                            // DC-only block: constant output.
                            let v = (coef[0] * 0.125 + 128.5).clamp(0.0, 255.0) as u8;
                            for y in 0..8 {
                                for x in 0..8 {
                                    planes[ci][(by * 8 + y) * pw + bx * 8 + x] = v;
                                }
                            }
                            continue;
                        }
                        // IDCT: rows, then columns, +128 level shift.
                        let mut tmp = [0f32; 64];
                        for y in 0..8 {
                            let mut row = [0f32; 8];
                            row.copy_from_slice(&coef[y * 8..y * 8 + 8]);
                            if row.iter().any(|&v| v != 0.0) {
                                let r = idct1d(&row);
                                tmp[y * 8..y * 8 + 8].copy_from_slice(&r);
                            }
                        }
                        for x in 0..8 {
                            let mut col = [0f32; 8];
                            for y in 0..8 {
                                col[y] = tmp[y * 8 + x];
                            }
                            let c = if col.iter().any(|&v| v != 0.0) {
                                idct1d(&col)
                            } else {
                                [0.0; 8]
                            };
                            for y in 0..8 {
                                let v = c[y] + 128.5;
                                planes[ci][(by * 8 + y) * pw + bx * 8 + x] =
                                    v.clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            }

            // Emit this MCU's pixels (clipped at the picture edge).
            for ly in 0..mcu_h {
                let y = mcu_y * mcu_h + ly;
                if y >= h {
                    break;
                }
                for lx in 0..mcu_w {
                    let x = mcu_x * mcu_w + lx;
                    if x >= w {
                        break;
                    }
                    let mut v = [0i32; 3];
                    for ci in 0..ncomp {
                        let pw = comps[ci].h * 8;
                        if comps[ci].h == hmax && comps[ci].v == vmax {
                            v[ci] = planes[ci][ly * pw + lx] as i32;
                            continue;
                        }
                        let (x0, x1, fx) = xmap[ci][lx];
                        let (y0, y1, fy) = ymap[ci][ly];
                        let p = &planes[ci];
                        let top = p[y0 * pw + x0] as f32 * (1.0 - fx) + p[y0 * pw + x1] as f32 * fx;
                        let bottom =
                            p[y1 * pw + x0] as f32 * (1.0 - fx) + p[y1 * pw + x1] as f32 * fx;
                        v[ci] = (top * (1.0 - fy) + bottom * fy + 0.5) as i32;
                    }
                    let rgb = if ncomp == 1 {
                        let g = v[0].clamp(0, 255) as u32;
                        pack(g, g, g)
                    } else if rgb_mode {
                        pack(
                            v[0].clamp(0, 255) as u32,
                            v[1].clamp(0, 255) as u32,
                            v[2].clamp(0, 255) as u32,
                        )
                    } else {
                        // JFIF YCbCr -> RGB, fixed point.
                        let (yy, cb, cr) = (v[0], v[1] - 128, v[2] - 128);
                        let r = yy + ((91881 * cr + 32768) >> 16);
                        let g = yy - ((22554 * cb + 46802 * cr + 32768) >> 16);
                        let b = yy + ((116130 * cb + 32768) >> 16);
                        pack(
                            r.clamp(0, 255) as u32,
                            g.clamp(0, 255) as u32,
                            b.clamp(0, 255) as u32,
                        )
                    };
                    sink.put(x, y, rgb);
                }
            }
        }
    }
    Some(sink.finish())
}

// ============================== tests ==============================

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    const W: usize = 48;
    const H: usize = 32;

    /// Same pattern as tests/fixtures/generate.py.
    fn pattern(x: usize, y: usize) -> (u32, u32, u32) {
        let r = core::cmp::min(255, x * 4 + ((x >> 3) & 1) * 40) as u32;
        let g = core::cmp::min(255, y * 6 + ((y >> 3) & 1) * 40) as u32;
        let b = core::cmp::min(255, (x + y) * 2 + (((x >> 3) + (y >> 3)) & 1) * 60) as u32;
        (r, g, b)
    }

    fn decode(data: &[u8], max_w: usize, max_h: usize) -> Option<(Vec<u32>, usize, usize)> {
        let mut out = vec![0u32; max_w * max_h];
        let (w, h) = decode_image(data, &mut out, max_w, max_h)?;
        out.truncate(w * h);
        Some((out, w, h))
    }

    /// (mean absolute error per channel, max absolute error)
    fn stats<F: Fn(usize, usize) -> (u32, u32, u32)>(
        out: &[u32],
        w: usize,
        h: usize,
        expected: F,
    ) -> (f64, u32) {
        let mut sum = 0u64;
        let mut max = 0u32;
        for y in 0..h {
            for x in 0..w {
                let px = out[y * w + x];
                let got = ((px >> 16) & 0xFF, (px >> 8) & 0xFF, px & 0xFF);
                let exp = expected(x, y);
                for (g, e) in [(got.0, exp.0), (got.1, exp.1), (got.2, exp.2)] {
                    let d = g.abs_diff(e);
                    sum += d as u64;
                    max = max.max(d);
                }
            }
        }
        (sum as f64 / (w * h * 3) as f64, max)
    }

    fn check(name: &str, s: (f64, u32), mean_limit: f64, max_limit: u32) {
        std::eprintln!("{name}: mean abs err {:.3}, max {}", s.0, s.1);
        assert!(s.0 <= mean_limit, "{name} mean {} > {mean_limit}", s.0);
        assert!(s.1 <= max_limit, "{name} max {} > {max_limit}", s.1);
    }

    fn check_png_exact(
        name: &str,
        data: &[u8],
        expected: impl Fn(usize, usize) -> (u32, u32, u32),
    ) {
        let (out, w, h) = decode(data, 256, 256).unwrap_or_else(|| panic!("{name} failed"));
        assert_eq!((w, h), (W, H), "{name} dims");
        check(name, stats(&out, w, h, expected), 0.0, 0);
    }

    #[test]
    fn kind_and_garbage() {
        assert_eq!(
            image_kind(include_bytes!("../tests/fixtures/grad_rgb.png")),
            Some("PNG")
        );
        assert_eq!(
            image_kind(include_bytes!("../tests/fixtures/grad_420.jpg")),
            Some("JPEG")
        );
        assert_eq!(image_kind(b""), None);
        assert_eq!(image_kind(b"not an image at all"), None);
        assert!(decode(b"not an image at all", 64, 64).is_none());
        assert!(decode(include_bytes!("../tests/fixtures/grad_rgb.png"), 0, 64).is_none());
    }

    #[test]
    fn png_rgb_filters_and_deflate_variants() {
        // All five filters (ffmpeg -pred), stored blocks, fixed-Huffman
        // blocks, dynamic-Huffman (grad_rgb), and Adam7 interlace with
        // cycling filters: all must reproduce the pattern exactly.
        for (name, data) in [
            (
                "filter_none",
                &include_bytes!("../tests/fixtures/filter_none.png")[..],
            ),
            (
                "filter_sub",
                &include_bytes!("../tests/fixtures/filter_sub.png")[..],
            ),
            (
                "filter_up",
                &include_bytes!("../tests/fixtures/filter_up.png")[..],
            ),
            (
                "filter_avg",
                &include_bytes!("../tests/fixtures/filter_avg.png")[..],
            ),
            (
                "filter_paeth",
                &include_bytes!("../tests/fixtures/filter_paeth.png")[..],
            ),
            (
                "filter_mixed",
                &include_bytes!("../tests/fixtures/filter_mixed.png")[..],
            ),
            (
                "stored",
                &include_bytes!("../tests/fixtures/stored.png")[..],
            ),
            (
                "fixed_huffman",
                &include_bytes!("../tests/fixtures/fixed.png")[..],
            ),
            (
                "dynamic_huffman",
                &include_bytes!("../tests/fixtures/grad_rgb.png")[..],
            ),
            (
                "interlaced_adam7",
                &include_bytes!("../tests/fixtures/interlaced.png")[..],
            ),
        ] {
            check_png_exact(name, data, pattern);
        }
        let (out, w, h) = decode(include_bytes!("../tests/fixtures/odd.png"), 256, 256).unwrap();
        assert_eq!((w, h), (37, 23));
        check("odd_png", stats(&out, w, h, pattern), 0.0, 0);
    }

    #[test]
    fn png_colour_types_and_depths() {
        check_png_exact(
            "gray8",
            include_bytes!("../tests/fixtures/gray.png"),
            |x, y| {
                let v = pattern(x, y).0;
                (v, v, v)
            },
        );
        check_png_exact(
            "gray16_high_byte",
            include_bytes!("../tests/fixtures/gray16.png"),
            |x, y| {
                let v = pattern(x, y).2;
                (v, v, v)
            },
        );
        check_png_exact(
            "rgb48_high_byte",
            include_bytes!("../tests/fixtures/rgb48.png"),
            pattern,
        );
        check_png_exact(
            "rgba_blend_black",
            include_bytes!("../tests/fixtures/rgba.png"),
            |x, y| {
                let (r, g, b) = pattern(x, y);
                let a = 128 + 2 * x as u32;
                (r * a / 255, g * a / 255, b * a / 255)
            },
        );
        check_png_exact(
            "grey_alpha_blend",
            include_bytes!("../tests/fixtures/ya.png"),
            |x, y| {
                let v = pattern(x, y).1 * (200 - x as u32) / 255;
                (v, v, v)
            },
        );
        check_png_exact(
            "palette8",
            include_bytes!("../tests/fixtures/pal8.png"),
            |x, y| {
                let i = ((x * 5 + y * 3) % 256) as u32;
                (i, 255 - i, (i * 3) % 256)
            },
        );
        check_png_exact(
            "grey1",
            include_bytes!("../tests/fixtures/mono1.png"),
            |x, y| {
                let v = (((x / 4 + y / 4) % 2) * 255) as u32;
                (v, v, v)
            },
        );
        check_png_exact(
            "grey2",
            include_bytes!("../tests/fixtures/gray2.png"),
            |x, y| {
                let v = (((x / 6 + y / 6) % 4) * 85) as u32;
                (v, v, v)
            },
        );
        check_png_exact(
            "grey4",
            include_bytes!("../tests/fixtures/gray4.png"),
            |x, y| {
                let v = (((x / 3 + y) % 16) * 17) as u32;
                (v, v, v)
            },
        );
        check_png_exact(
            "palette4",
            include_bytes!("../tests/fixtures/pal4.png"),
            |x, y| {
                let i = ((x / 4 + y / 2) % 16) as u32;
                (i * 16, 255 - i * 16, i * 8)
            },
        );
        check_png_exact(
            "palette2",
            include_bytes!("../tests/fixtures/pal2.png"),
            |x, y| match (x / 8 + y / 8) % 4 {
                0 => (0, 0, 0),
                1 => (255, 0, 0),
                2 => (0, 255, 0),
                _ => (0, 0, 255),
            },
        );
    }

    fn check_jpeg_vs_ffmpeg(
        name: &str,
        jpg: &[u8],
        reference: &[u8],
        w: usize,
        h: usize,
        mean_limit: f64,
        max_limit: u32,
    ) {
        let (out, dw, dh) = decode(jpg, 256, 256).unwrap_or_else(|| panic!("{name} failed"));
        assert_eq!((dw, dh), (w, h), "{name} dims");
        let s = stats(&out, w, h, |x, y| {
            let i = (y * w + x) * 3;
            (
                reference[i] as u32,
                reference[i + 1] as u32,
                reference[i + 2] as u32,
            )
        });
        // Independent-decoder agreement.  4:4:4/grey agree to IDCT
        // rounding; subsampled chroma differs more because ffmpeg's
        // YUV->RGB conversion uses a different chroma phase than the
        // centred siting JPEG specifies, especially at the pattern's
        // sharp colour edges.  The mean is the real guard here: a
        // one-sample chroma shift would push it well past these.
        check(name, s, mean_limit, max_limit);
    }

    #[test]
    fn jpeg_subsamplings() {
        check_jpeg_vs_ffmpeg(
            "jpeg_444",
            include_bytes!("../tests/fixtures/grad_444.jpg"),
            include_bytes!("../tests/fixtures/grad_444.rgb"),
            W,
            H,
            0.05,
            3,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_422",
            include_bytes!("../tests/fixtures/grad_422.jpg"),
            include_bytes!("../tests/fixtures/grad_422.rgb"),
            W,
            H,
            2.5,
            24,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_420",
            include_bytes!("../tests/fixtures/grad_420.jpg"),
            include_bytes!("../tests/fixtures/grad_420.rgb"),
            W,
            H,
            4.0,
            28,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_411",
            include_bytes!("../tests/fixtures/grad_411.jpg"),
            include_bytes!("../tests/fixtures/grad_411.rgb"),
            W,
            H,
            4.0,
            40,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_grey",
            include_bytes!("../tests/fixtures/grad_gray.jpg"),
            include_bytes!("../tests/fixtures/grad_gray.rgb"),
            W,
            H,
            0.5,
            4,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_restart_markers",
            include_bytes!("../tests/fixtures/restart.jpg"),
            include_bytes!("../tests/fixtures/restart.rgb"),
            W,
            H,
            4.0,
            28,
        );
        check_jpeg_vs_ffmpeg(
            "jpeg_odd_37x23",
            include_bytes!("../tests/fixtures/odd.jpg"),
            include_bytes!("../tests/fixtures/odd.rgb"),
            37,
            23,
            4.5,
            64,
        );
    }

    #[test]
    fn jpeg_progressive_rejected() {
        assert!(decode(
            include_bytes!("../tests/fixtures/progressive.jpg"),
            256,
            256
        )
        .is_none());
    }

    #[test]
    fn aspect_and_no_upscale() {
        let png = include_bytes!("../tests/fixtures/grad_rgb.png");
        assert_eq!(
            decode(png, 256, 256).map(|(_, w, h)| (w, h)),
            Some((48, 32))
        );
        assert_eq!(decode(png, 16, 16).map(|(_, w, h)| (w, h)), Some((16, 10)));
        assert_eq!(decode(png, 100, 10).map(|(_, w, h)| (w, h)), Some((15, 10)));
        assert_eq!(decode(png, 10, 100).map(|(_, w, h)| (w, h)), Some((10, 6)));
        assert_eq!(decode(png, 1, 1).map(|(_, w, h)| (w, h)), Some((1, 1)));
        let jpg = include_bytes!("../tests/fixtures/grad_420.jpg");
        assert_eq!(decode(jpg, 16, 16).map(|(_, w, h)| (w, h)), Some((16, 10)));
    }

    /// Box-average expectation for the 320x240 pattern at 64x48.
    fn big_box_expected(x: usize, y: usize) -> (u32, u32, u32) {
        let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
        for sy in y * 5..y * 5 + 5 {
            for sx in x * 5..x * 5 + 5 {
                let p = pattern(sx, sy);
                r += p.0;
                g += p.1;
                b += p.2;
            }
        }
        (r / 25, g / 25, b / 25)
    }

    #[test]
    fn downscale_box_average() {
        let (out, w, h) = decode(include_bytes!("../tests/fixtures/big.png"), 64, 64).unwrap();
        assert_eq!((w, h), (64, 48));
        check(
            "big_png_to_64",
            stats(&out, w, h, big_box_expected),
            0.01,
            1,
        );

        let (out, w, h) = decode(include_bytes!("../tests/fixtures/big.jpg"), 64, 64).unwrap();
        assert_eq!((w, h), (64, 48));
        check(
            "big_jpeg_to_64",
            stats(&out, w, h, big_box_expected),
            6.0,
            48,
        );

        // Interlaced PNG downscale uses nearest sampling: pixels must
        // still be exact pattern samples.
        let (out, w, h) =
            decode(include_bytes!("../tests/fixtures/interlaced.png"), 16, 16).unwrap();
        assert_eq!((w, h), (16, 10));
        check(
            "interlaced_downscale_nearest",
            stats(&out, w, h, |x, y| pattern(x * W / w, y * H / h)),
            0.0,
            0,
        );
    }

    #[test]
    fn corrupt_and_truncated_rejected() {
        let png = include_bytes!("../tests/fixtures/grad_rgb.png");
        assert!(decode(&png[..png.len() / 2], 64, 64).is_none());
        let mut bad_crc = png.to_vec();
        let n = bad_crc.len();
        bad_crc[n - 20] ^= 0xFF; // inside IDAT: CRC must catch it
        assert!(decode(&bad_crc, 64, 64).is_none());

        let jpg = include_bytes!("../tests/fixtures/grad_420.jpg");
        assert!(decode(&jpg[..jpg.len() / 2], 64, 64).is_none());
        assert!(decode(&jpg[..10], 64, 64).is_none());

        // Oversized IHDR (width 8193) with a repaired CRC.
        let mut huge = png.to_vec();
        huge[16..20].copy_from_slice(&8193u32.to_be_bytes());
        let crc = crc32(&huge[12..29]);
        huge[29..33].copy_from_slice(&crc.to_be_bytes());
        assert!(decode(&huge, 64, 64).is_none());
    }
}
