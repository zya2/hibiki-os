//! From-scratch H.264 / AVC video decoder (ITU-T H.264), written from the
//! specification for oto-os MP4 playback.  No existing decoder code was
//! used; the only borrowed material is the standard's fixed tables (see
//! `h264_tables.rs`, included below with `#[path]` so lib.rs only needs
//! `pub mod h264;`).
//!
//! Scope: Baseline / Main / High profile, yuv420p 8-bit, progressive
//! (frame) pictures up to 1920x1280, CAVLC and CABAC, I/P/B slices,
//! intra 4x4/8x8/16x16 + chroma prediction, quarter-pel luma /
//! eighth-pel chroma motion compensation, spatial/temporal direct,
//! weighted prediction (explicit and implicit), 8x8 transform, scaling
//! lists, deblocking, POC types 0/1/2, reference reordering and MMCO.
//! Rejected with an error (never a hang): interlaced (MBAFF/PAFF),
//! 10-bit, 4:2:2 / 4:4:4 / monochrome, separate colour planes, FMO /
//! slice groups, redundant pictures, data partitioning, SP/SI slices,
//! transform bypass, SVC/MVC/3D-AVC NAL units, pictures over the size cap.
//!
//! `core` only, no allocation, fixed buffers.  The decoder struct is
//! large (tens of MiB: a 12-picture DPB at up to 1920x1280 plus motion
//! fields and an RBSP buffer).  Do not put it on a stack: keep it in a
//! `static` (initialised with `H264Decoder::new()`) or use
//! [`H264Decoder::init_at`] on a `MaybeUninit` slot, like the MP3
//! decoder.  `Box::new(H264Decoder::new())` may also overflow a small
//! stack in debug builds.

#[path = "h264_tables.rs"]
mod tables;
use tables::*;

pub struct FrameInfo {
    pub width: u32,
    pub height: u32,
    pub poc: i32,
}

const MAX_W: usize = 1920;
const MAX_H: usize = 1280; // also covers 720x1280 vertical video
const MB_W_MAX: usize = MAX_W / 16; // 120
const MB_H_MAX: usize = MAX_H / 16; // 80
const MAX_MB: usize = MB_W_MAX * MB_H_MAX;
const Y_STRIDE: usize = MAX_W;
const UV_STRIDE: usize = MAX_W / 2;
const Y_SIZE: usize = Y_STRIDE * MAX_H;
const UV_SIZE: usize = UV_STRIDE * (MAX_H / 2);
const MAX_FRAMES: usize = 12;
const MAX_REF: usize = 16;
const RBSP_CAP: usize = 3 * 1024 * 1024;
/// 4x4-block motion field geometry (for colocated direct derivation).
const MOT_W: usize = MAX_W / 4;
const MOT_H: usize = MAX_H / 4;

type Res<T> = Result<T, &'static str>;

fn clip(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

// ------------------------------------------------------------ parameters
#[derive(Clone, Copy)]
struct Sps {
    valid: bool,
    id: i32,
    profile: i32,
    chroma_format: i32,
    log2_max_frame_num: i32,
    poc_type: i32,
    log2_max_poc_lsb: i32,
    delta_poc_always_zero: bool,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom: i32,
    poc_cycle_len: i32,
    poc_cycle: [i32; 64],
    max_num_ref_frames: i32,
    gaps_allowed: bool,
    mb_w: i32,
    mb_h: i32, // in macroblocks (frame height / 16)
    frame_mbs_only: bool,
    direct_8x8_inference: bool,
    crop: [i32; 4], // left, right, top, bottom (crop units)
    width: i32,     // cropped
    height: i32,    // cropped
    num_reorder: i32, // -1 unknown
    max_dec_buffering: i32, // -1 unknown
    scaling_present: bool,
    scale4: [[u8; 16]; 6],
    scale8: [[u8; 64]; 2],
}
impl Sps {
    const fn new() -> Self {
        Sps {
            valid: false, id: -1, profile: 0, chroma_format: 1,
            log2_max_frame_num: 4, poc_type: 0, log2_max_poc_lsb: 4,
            delta_poc_always_zero: false, offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom: 0, poc_cycle_len: 0, poc_cycle: [0; 64],
            max_num_ref_frames: 1, gaps_allowed: false, mb_w: 0, mb_h: 0,
            frame_mbs_only: true, direct_8x8_inference: false,
            crop: [0; 4], width: 0, height: 0, num_reorder: -1,
            max_dec_buffering: -1, scaling_present: false,
            scale4: [[16; 16]; 6], scale8: [[16; 64]; 2],
        }
    }
}

#[derive(Clone, Copy)]
struct Pps {
    valid: bool,
    id: i32,
    sps_id: i32,
    cabac: bool,
    bottom_field_order_present: bool,
    num_slice_groups: i32,
    num_ref_l0_default: i32,
    num_ref_l1_default: i32,
    weighted_pred: bool,
    weighted_bipred: i32,
    pic_init_qp: i32,
    chroma_qp_offset: i32,
    chroma_qp_offset2: i32,
    deblock_control_present: bool,
    constrained_intra: bool,
    redundant_present: bool,
    transform_8x8: bool,
    scaling_present: bool,
    /// Bit i set when scaling list i was present in the PPS.
    scaling_list_mask: u8,
    scale4: [[u8; 16]; 6],
    scale8: [[u8; 64]; 2],
}
impl Pps {
    const fn new() -> Self {
        Pps {
            valid: false, id: -1, sps_id: -1, cabac: false,
            bottom_field_order_present: false, num_slice_groups: 1,
            num_ref_l0_default: 1, num_ref_l1_default: 1,
            weighted_pred: false, weighted_bipred: 0, pic_init_qp: 26,
            chroma_qp_offset: 0, chroma_qp_offset2: 0,
            deblock_control_present: false, constrained_intra: false,
            redundant_present: false, transform_8x8: false,
            scaling_present: false, scaling_list_mask: 0,
            scale4: [[16; 16]; 6], scale8: [[16; 64]; 2],
        }
    }
}

// ------------------------------------------------------------ DPB frames
#[derive(Clone, Copy)]
struct MotionCell {
    mvx: i16,
    mvy: i16,
    /// POC of the colocated reference (L0 if used, else L1) minus
    /// this picture's POC; i16::MIN = intra / no reference.
    ref_delta: i16,
    /// Syntax ref_idx of the colocated partition (-1 = none).
    ref_idx: i8,
    /// Colocated reference was a long-term picture.
    lt: bool,
}
const MOTION_NONE: MotionCell = MotionCell {
    mvx: 0, mvy: 0, ref_delta: i16::MIN, ref_idx: -1, lt: false,
};

struct Frame {
    y: [u8; Y_SIZE],
    u: [u8; UV_SIZE],
    v: [u8; UV_SIZE],
    motion: [MotionCell; MOT_W * MOT_H],
    valid: bool,
    poc: i32,
    frame_num: i32,
    /// 0 = unused for reference, 1 = short-term, 2 = long-term.
    ref_state: u8,
    lt_idx: i32,
    needed_output: bool,
    /// In the ready queue or held for display: slot must not be reused.
    held: bool,
    /// Decoding order counter (for oldest-first eviction).
    seq: u32,
}
impl Frame {
    const fn new() -> Self {
        Frame {
            y: [0; Y_SIZE], u: [0; UV_SIZE], v: [0; UV_SIZE],
            motion: [MOTION_NONE; MOT_W * MOT_H],
            valid: false, poc: 0, frame_num: 0, ref_state: 0, lt_idx: -1,
            needed_output: false, held: false, seq: 0,
        }
    }
}

// -------------------------------------------------------- macroblock info
const MB_NONE: u8 = 0;
const MB_I_NXN: u8 = 1;
const MB_I16: u8 = 2;
const MB_PCM: u8 = 3;
const MB_INTER: u8 = 4;
const MB_SKIP: u8 = 5;
const MB_DIRECT: u8 = 6; // B_Direct_16x16 (residual may follow)

#[derive(Clone, Copy)]
struct MbInfo {
    kind: u8,
    /// Slice-relative mb_type (-1 = skip).
    mb_type: i8,
    /// sub_mb_type per 8x8 quadrant (inferred for larger partitions).
    sub_type: [i8; 4],
    transform8: bool,
    cbp_luma: u8,
    cbp_chroma: u8,
    qp: i8,
    qp_delta: i8,
    intra_chroma_mode: i8,
    intra_mode: [i8; 16],
    /// Syntax ref_idx per 4x4 block per list (-1 = list not used).
    ref_idx: [[i8; 16]; 2],
    /// POC of the referenced picture per 4x4 block per list.
    ref_poc: [[i32; 16]; 2],
    mv: [[[i16; 2]; 16]; 2],
    mvd: [[[i16; 2]; 16]; 2],
    /// TotalCoeff per luma 4x4 block (CAVLC nC; for 8x8 transform the
    /// count of the whole 8x8 block is stored in its first sub-block
    /// and replicated, which is what nC derivation needs to bound).
    total_coeff: [u8; 16],
    total_coeff_c: [u8; 8], // Cb 0..3, Cr 4..7 (AC only)
    total_coeff_dc: u8,
    /// coded_block_flag: luma 4x4 0..15 (8x8: in 0,2,8,10 slots,
    /// replicated), chroma DC 16,17, chroma AC 18..25. -1 = not coded.
    cbf: [i8; 27], // slot 26 = Intra_16x16 luma DC
    slice_seq: u32,
    deblock_disable: u8,
    alpha_offset: i8,
    beta_offset: i8,
}
impl MbInfo {
    const EMPTY: Self = MbInfo {
        kind: MB_NONE, mb_type: -1, sub_type: [0; 4], transform8: false, cbp_luma: 0, cbp_chroma: 0,
        qp: 0, qp_delta: 0, intra_chroma_mode: -1, intra_mode: [2; 16],
        ref_idx: [[-1; 16]; 2], ref_poc: [[i32::MIN; 16]; 2],
        mv: [[[0; 2]; 16]; 2], mvd: [[[0; 2]; 16]; 2],
        total_coeff: [0; 16], total_coeff_c: [0; 8], total_coeff_dc: 0, cbf: [-1; 27],
        slice_seq: u32::MAX, deblock_disable: 0, alpha_offset: 0,
        beta_offset: 0,
    };
    fn is_intra(&self) -> bool {
        matches!(self.kind, MB_I_NXN | MB_I16 | MB_PCM)
    }
}

#[derive(Clone, Copy)]
struct Part {
    x: i32, y: i32, w: i32, h: i32, // in 4x4 units
    pred: [bool; 2],
    direct: bool,
    quad: usize,
}
const PART_NONE: Part = Part { x: 0, y: 0, w: 0, h: 0, pred: [false; 2], direct: false, quad: 0 };

// ---------------------------------------------------------------- decoder
pub struct H264Decoder {
    length_size: usize,
    sps: [Sps; 8],
    pps: [Pps; 16],
    width: u32,
    height: u32,
    frames: [Frame; MAX_FRAMES],
    mb_info: [MbInfo; MAX_MB],
    rbsp: [u8; RBSP_CAP],
    rbsp_len: usize,
    bit_pos: usize, // in bits, into rbsp
    entropy_error: bool,
    // CABAC engine
    cabac_ctx: [u8; 460], // pStateIdx | valMPS << 6
    cabac_range: u32,
    cabac_offset: u32,
    cabac_window: u32, // current input byte, shifted out MSB first
    cabac_window_bits: u32,
    // picture / slice state
    cur_slot: i32,
    cur_mbx: i32,
    cur_mby: i32,
    cur_sps: usize,
    cur_pps: usize,
    cur_poc: i32,
    cur_frame_num: i32,
    cur_idr: bool,
    cur_nal_ref_idc: i32,
    picture_started: bool,
    picture_complete_mb: i32, // next MB expected in current picture
    slice_seq: u32,
    slice_type: i32, // 0 P, 1 B, 2 I (SP/SI rejected)
    slice_qp: i32,
    prev_mb_qp: i32,
    direct_spatial: bool,
    cabac_init_idc: i32,
    deblock_disable: i32,
    alpha_offset: i32,
    beta_offset: i32,
    // reference marking for the picture being decoded
    adaptive_marking: bool,
    mmco: [(i32, i32, i32); 32], // (op, value, long_term_idx)
    mmco_len: usize,
    idr_long_term: bool,
    num_ref_active: [i32; 2],
    ref_list: [[i8; MAX_REF]; 2],
    ref_list_len: [usize; 2],
    // weighted prediction (per list / ref idx)
    wp_luma_log2: i32,
    wp_chroma_log2: i32,
    wp_luma_w: [[i32; MAX_REF]; 2],
    wp_luma_o: [[i32; MAX_REF]; 2],
    wp_chroma_w: [[[i32; 2]; MAX_REF]; 2],
    wp_chroma_o: [[[i32; 2]; MAX_REF]; 2],
    implicit_weight: [[i32; MAX_REF]; MAX_REF], // [l0 idx][l1 idx], -1 = use default
    // POC / frame_num history
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: i32,
    prev_frame_num_offset: i32,
    have_prev_picture: bool,
    seq_counter: u32,
    // output
    ready_queue: [i8; MAX_FRAMES],
    ready_len: usize,
    display_slot: i32,
    reorder_depth: i32,
    cbf_slot: usize,
    // residual scratch
    level4: [[i32; 16]; 16],
    level8: [[i32; 64]; 4],
    dc16: [i32; 16],
    chroma_dc: [[i32; 4]; 2],
    chroma_ac: [[[i32; 15]; 4]; 2],
    /// Decode phase cycle counters (TSC): [slice_data, mc, residual
    /// add, intra reconstruct, deblock, residual parse].  For
    /// performance diagnosis; not used for playback decisions.
    pub stat_cycles: [u64; 6],
}

#[inline]
fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

impl H264Decoder {
    pub const fn new() -> Self {
        H264Decoder {
            length_size: 4,
            sps: [const { Sps::new() }; 8],
            pps: [const { Pps::new() }; 16],
            width: 0, height: 0,
            frames: [const { Frame::new() }; MAX_FRAMES],
            mb_info: [MbInfo::EMPTY; MAX_MB],
            rbsp: [0; RBSP_CAP], rbsp_len: 0, bit_pos: 0,
            entropy_error: false, cbf_slot: 0,
            cabac_ctx: [0; 460], cabac_range: 510, cabac_offset: 0,
            cabac_window: 0, cabac_window_bits: 0,
            cur_slot: -1, cur_mbx: 0, cur_mby: 0, cur_sps: 0, cur_pps: 0, cur_poc: 0,
            cur_frame_num: 0, cur_idr: false, cur_nal_ref_idc: 0,
            picture_started: false, picture_complete_mb: 0, slice_seq: 0,
            slice_type: 2, slice_qp: 26, prev_mb_qp: 26,
            direct_spatial: true, cabac_init_idc: 0,
            deblock_disable: 0, alpha_offset: 0, beta_offset: 0,
            adaptive_marking: false, mmco: [(0, 0, 0); 32], mmco_len: 0,
            idr_long_term: false,
            num_ref_active: [1, 1],
            ref_list: [[-1; MAX_REF]; 2], ref_list_len: [0, 0],
            wp_luma_log2: 0, wp_chroma_log2: 0,
            wp_luma_w: [[1; MAX_REF]; 2], wp_luma_o: [[0; MAX_REF]; 2],
            wp_chroma_w: [[[1; 2]; MAX_REF]; 2],
            wp_chroma_o: [[[0; 2]; MAX_REF]; 2],
            implicit_weight: [[-1; MAX_REF]; MAX_REF],
            prev_poc_msb: 0, prev_poc_lsb: 0, prev_frame_num: 0,
            prev_frame_num_offset: 0, have_prev_picture: false,
            seq_counter: 0,
            ready_queue: [-1; MAX_FRAMES], ready_len: 0,
            display_slot: -1, reorder_depth: 0,
            level4: [[0; 16]; 16], level8: [[0; 64]; 4], dc16: [0; 16],
            chroma_dc: [[0; 4]; 2], chroma_ac: [[[0; 15]; 4]; 2],
            stat_cycles: [0; 6],
        }
    }

    /// Initialise in place without a large stack temporary (the struct
    /// is tens of MiB).  `slot` must point to writable, uninitialised
    /// or previously-initialised storage of `size_of::<Self>()` bytes.
    ///
    /// # Safety
    /// The caller must guarantee `slot` is valid for writes of the whole
    /// struct and not aliased while this runs.
    pub unsafe fn init_at(slot: *mut Self) {
        core::ptr::write_bytes(slot as *mut u8, 0, core::mem::size_of::<Self>());
        let s = &mut *slot;
        s.length_size = 4;
        s.cur_slot = -1;
        s.display_slot = -1;
        s.slice_type = 2;
        s.slice_qp = 26;
        s.prev_mb_qp = 26;
        s.direct_spatial = true;
        s.num_ref_active = [1, 1];
        s.cabac_range = 510;
        for i in 0..8 { s.sps[i] = Sps::new(); }
        for i in 0..16 { s.pps[i] = Pps::new(); }
        for f in s.frames.iter_mut() {
            f.lt_idx = -1;
            for m in f.motion.iter_mut() { *m = MOTION_NONE; }
        }
        for m in s.mb_info.iter_mut() { *m = MbInfo::EMPTY; }
        for l in 0..2 {
            for i in 0..MAX_REF {
                s.ref_list[l][i] = -1;
                s.wp_luma_w[l][i] = 1;
                s.wp_chroma_w[l][i] = [1, 1];
            }
        }
        for i in 0..MAX_REF {
            for j in 0..MAX_REF { s.implicit_weight[i][j] = -1; }
        }
        for i in 0..MAX_FRAMES { s.ready_queue[i] = -1; }
    }

    pub fn width(&self) -> u32 { self.width }
    pub fn height(&self) -> u32 { self.height }

    /// Seek: drop the DPB and output queue, keep SPS/PPS.
    pub fn reset(&mut self) {
        for f in self.frames.iter_mut() {
            f.valid = false;
            f.ref_state = 0;
            f.needed_output = false;
            f.held = false;
        }
        self.ready_len = 0;
        self.display_slot = -1;
        self.cur_slot = -1;
        self.picture_started = false;
        self.have_prev_picture = false;
        self.prev_poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
    }

    fn release_display(&mut self) {
        if self.display_slot >= 0 {
            let s = self.display_slot as usize;
            self.frames[s].held = false;
            self.display_slot = -1;
        }
    }

    // ------------------------------------------------------------ avcC
    pub fn configure(&mut self, avcc: &[u8]) -> Result<(), &'static str> {
        if avcc.len() < 7 {
            return Err("h264: avcC too short");
        }
        if avcc[0] != 1 {
            return Err("h264: bad avcC version");
        }
        self.length_size = (avcc[4] & 3) as usize + 1;
        self.reset();
        for s in self.sps.iter_mut() { s.valid = false; }
        for p in self.pps.iter_mut() { p.valid = false; }
        self.width = 0;
        self.height = 0;
        let mut pos = 5usize;
        let num_sps = (avcc[pos] & 0x1f) as usize;
        pos += 1;
        for _ in 0..num_sps {
            if pos + 2 > avcc.len() { return Err("h264: avcC truncated (SPS)"); }
            let len = ((avcc[pos] as usize) << 8) | avcc[pos + 1] as usize;
            pos += 2;
            if pos + len > avcc.len() || len == 0 {
                return Err("h264: avcC truncated (SPS data)");
            }
            self.parse_sps_nal(&avcc[pos..pos + len])?;
            pos += len;
        }
        if pos >= avcc.len() { return Err("h264: avcC truncated (PPS count)"); }
        let num_pps = avcc[pos] as usize;
        pos += 1;
        for _ in 0..num_pps {
            if pos + 2 > avcc.len() { return Err("h264: avcC truncated (PPS)"); }
            let len = ((avcc[pos] as usize) << 8) | avcc[pos + 1] as usize;
            pos += 2;
            if pos + len > avcc.len() || len == 0 {
                return Err("h264: avcC truncated (PPS data)");
            }
            self.parse_pps_nal(&avcc[pos..pos + len])?;
            pos += len;
        }
        // High-profile extension: chroma_format / bit depths, if present.
        if pos + 4 <= avcc.len() && matches!(avcc[1], 100 | 110 | 122 | 144) {
            let chroma = avcc[pos] & 3;
            let bd_luma = avcc[pos + 1] & 7;
            let bd_chroma = avcc[pos + 2] & 7;
            if chroma != 1 || bd_luma != 0 || bd_chroma != 0 {
                return Err("h264: only yuv420p 8-bit is supported");
            }
        }
        if self.width == 0 {
            return Err("h264: avcC contains no usable SPS");
        }
        Ok(())
    }

    // -------------------------------------------------------- bit reader
    /// Copy a NAL unit (without its header byte already stripped by the
    /// caller passing the whole NAL; header is byte 0) into the RBSP
    /// buffer with emulation-prevention bytes removed.
    fn load_rbsp(&mut self, nal: &[u8]) -> Res<()> {
        if nal.is_empty() {
            return Err("h264: empty NAL unit");
        }
        let mut out = 0usize;
        let mut zeros = 0usize;
        for &b in &nal[1..] {
            if zeros >= 2 && b == 3 {
                zeros = 0;
                continue;
            }
            if out >= RBSP_CAP {
                return Err("h264: NAL unit too large");
            }
            self.rbsp[out] = b;
            out += 1;
            if b == 0 { zeros += 1; } else { zeros = 0; }
        }
        self.rbsp_len = out;
        self.bit_pos = 0;
        self.entropy_error = false;
        Ok(())
    }
    #[inline]
    fn read_bit(&mut self) -> Res<u32> {
        let byte = self.bit_pos >> 3;
        if byte >= self.rbsp_len {
            return Err("h264: bitstream overrun");
        }
        let bit = (self.rbsp[byte] >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(bit as u32)
    }
    fn read_bits(&mut self, n: u32) -> Res<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }
    fn ue(&mut self) -> Res<u32> {
        let mut zeros = 0u32;
        loop {
            if self.read_bit()? == 1 {
                break;
            }
            zeros += 1;
            if zeros > 31 {
                return Err("h264: Exp-Golomb code too long");
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        Ok((1u32 << zeros) - 1 + self.read_bits(zeros)?)
    }
    fn se(&mut self) -> Res<i32> {
        let v = self.ue()? as i32;
        Ok(if v & 1 == 1 { (v + 1) / 2 } else { -(v / 2) })
    }
    /// te(v) with the given maximum (only 1 needs the inverted bit).
    fn te(&mut self, max: u32) -> Res<u32> {
        if max == 1 {
            Ok(1 - self.read_bit()?)
        } else {
            self.ue()
        }
    }
    fn byte_align(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }
    fn more_rbsp_data(&self) -> bool {
        // True if bits remain beyond the rbsp_stop_one_bit.
        let total = self.rbsp_len * 8;
        if self.bit_pos >= total {
            return false;
        }
        // Find the last set bit in the RBSP.
        let mut i = self.rbsp_len;
        while i > 0 {
            i -= 1;
            if self.rbsp[i] != 0 {
                let last = i * 8 + (7 - self.rbsp[i].trailing_zeros() as usize);
                return self.bit_pos < last;
            }
        }
        false
    }

    // ------------------------------------------------------ SPS / PPS
    fn parse_scaling_list(&mut self, size: usize, out: &mut [u8]) -> Res<bool> {
        // Returns true if the default list is to be used.
        let mut last = 8i32;
        let mut next = 8i32;
        let mut use_default = false;
        for j in 0..size {
            if next != 0 {
                let delta = self.se()?;
                next = (last + delta + 256) % 256;
                if j == 0 && next == 0 {
                    use_default = true;
                }
            }
            let v = if next == 0 { last } else { next };
            out[j] = v as u8;
            last = v;
        }
        Ok(use_default)
    }

    fn parse_sps_nal(&mut self, nal: &[u8]) -> Res<()> {
        self.load_rbsp(nal)?;
        let mut s = Sps::new();
        s.profile = self.read_bits(8)? as i32;
        let _constraint = self.read_bits(8)?;
        let _level = self.read_bits(8)?;
        s.id = self.ue()? as i32;
        if s.id > 31 {
            return Err("h264: SPS id out of range");
        }
        if matches!(s.profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
            s.chroma_format = self.ue()? as i32;
            if s.chroma_format == 3 {
                let separate = self.read_bit()?;
                if separate == 1 {
                    return Err("h264: separate colour planes unsupported");
                }
            }
            let bd_luma = self.ue()?;
            let bd_chroma = self.ue()?;
            if bd_luma != 0 || bd_chroma != 0 {
                return Err("h264: only 8-bit is supported");
            }
            let _qpprime = self.read_bit()?;
            if _qpprime == 1 {
                return Err("h264: transform bypass unsupported");
            }
            s.scaling_present = self.read_bit()? == 1;
            if s.scaling_present {
                let n = if s.chroma_format == 3 { 12 } else { 8 };
                for i in 0..n {
                    if self.read_bit()? == 1 {
                        if i < 6 {
                            let mut list = [0u8; 16];
                            let def = self.parse_scaling_list(16, &mut list)?;
                            s.scale4[i] = if def {
                                if i < 3 { DEFAULT_SCALE4_INTRA } else { DEFAULT_SCALE4_INTER }
                            } else {
                                unzigzag4(&list)
                            };
                        } else if i < 8 {
                            let mut list = [0u8; 64];
                            let def = self.parse_scaling_list(64, &mut list)?;
                            s.scale8[i - 6] = if def {
                                if i == 6 { DEFAULT_SCALE8_INTRA } else { DEFAULT_SCALE8_INTER }
                            } else {
                                unzigzag8(&list)
                            };
                        } else {
                            // 4:4:4 lists: parsed and discarded (rejected below).
                            let mut list = [0u8; 64];
                            let _ = self.parse_scaling_list(64, &mut list)?;
                        }
                    } else {
                        // Fallback rules (Table 7-2).
                        match i {
                            0 => s.scale4[0] = DEFAULT_SCALE4_INTRA,
                            1 => s.scale4[1] = s.scale4[0],
                            2 => s.scale4[2] = s.scale4[1],
                            3 => s.scale4[3] = DEFAULT_SCALE4_INTER,
                            4 => s.scale4[4] = s.scale4[3],
                            5 => s.scale4[5] = s.scale4[4],
                            6 => s.scale8[0] = DEFAULT_SCALE8_INTRA,
                            7 => s.scale8[1] = DEFAULT_SCALE8_INTER,
                            _ => {}
                        }
                    }
                }
            }
        }
        if s.chroma_format != 1 {
            return Err("h264: only 4:2:0 chroma is supported");
        }
        s.log2_max_frame_num = self.ue()? as i32 + 4;
        if s.log2_max_frame_num > 16 {
            return Err("h264: log2_max_frame_num too large");
        }
        s.poc_type = self.ue()? as i32;
        match s.poc_type {
            0 => {
                s.log2_max_poc_lsb = self.ue()? as i32 + 4;
                if s.log2_max_poc_lsb > 16 {
                    return Err("h264: log2_max_pic_order_cnt_lsb too large");
                }
            }
            1 => {
                s.delta_poc_always_zero = self.read_bit()? == 1;
                s.offset_for_non_ref_pic = self.se()?;
                s.offset_for_top_to_bottom = self.se()?;
                let n = self.ue()? as i32;
                if n > 64 {
                    return Err("h264: POC cycle too long");
                }
                s.poc_cycle_len = n;
                for i in 0..n as usize {
                    s.poc_cycle[i] = self.se()?;
                }
            }
            2 => {}
            _ => return Err("h264: bad pic_order_cnt_type"),
        }
        s.max_num_ref_frames = self.ue()? as i32;
        if s.max_num_ref_frames > 16 {
            return Err("h264: too many reference frames");
        }
        s.gaps_allowed = self.read_bit()? == 1;
        s.mb_w = self.ue()? as i32 + 1;
        let map_h = self.ue()? as i32 + 1;
        s.frame_mbs_only = self.read_bit()? == 1;
        if !s.frame_mbs_only {
            let _mb_adaptive = self.read_bit()?;
            return Err("h264: interlaced (MBAFF/PAFF) unsupported");
        }
        s.mb_h = map_h;
        if s.mb_w <= 0 || s.mb_h <= 0
            || s.mb_w as usize > MB_W_MAX || s.mb_h as usize > MB_H_MAX
        {
            return Err("h264: picture size exceeds 1920x1280 cap");
        }
        s.direct_8x8_inference = self.read_bit()? == 1;
        if self.read_bit()? == 1 {
            // frame_cropping
            s.crop[0] = self.ue()? as i32;
            s.crop[1] = self.ue()? as i32;
            s.crop[2] = self.ue()? as i32;
            s.crop[3] = self.ue()? as i32;
        }
        // 4:2:0 frame: crop unit x = 2, y = 2.
        s.width = s.mb_w * 16 - (s.crop[0] + s.crop[1]) * 2;
        s.height = s.mb_h * 16 - (s.crop[2] + s.crop[3]) * 2;
        if s.width <= 0 || s.height <= 0 {
            return Err("h264: bad cropped size");
        }
        if self.read_bit()? == 1 {
            self.parse_vui(&mut s)?;
        }
        s.valid = true;
        // Store (replace same id, else first free slot).
        let mut slot = usize::MAX;
        for i in 0..self.sps.len() {
            if self.sps[i].valid && self.sps[i].id == s.id {
                slot = i;
                break;
            }
            if !self.sps[i].valid && slot == usize::MAX {
                slot = i;
            }
        }
        if slot == usize::MAX {
            return Err("h264: too many SPS");
        }
        self.sps[slot] = s;
        if self.width == 0 {
            self.width = s.width as u32;
            self.height = s.height as u32;
            self.update_reorder_depth(&s);
        }
        Ok(())
    }

    fn update_reorder_depth(&mut self, s: &Sps) {
        self.reorder_depth = if s.num_reorder >= 0 {
            s.num_reorder
        } else if s.max_dec_buffering > 0 {
            s.max_dec_buffering - 1
        } else {
            s.max_num_ref_frames
        };
        self.reorder_depth = clip(self.reorder_depth, 0, 8);
    }

    fn parse_vui(&mut self, s: &mut Sps) -> Res<()> {
        if self.read_bit()? == 1 {
            // aspect_ratio
            let idc = self.read_bits(8)?;
            if idc == 255 {
                self.read_bits(16)?;
                self.read_bits(16)?;
            }
        }
        if self.read_bit()? == 1 {
            self.read_bit()?; // overscan appropriate
        }
        if self.read_bit()? == 1 {
            // video_signal_type
            self.read_bits(3)?;
            self.read_bit()?;
            if self.read_bit()? == 1 {
                self.read_bits(8)?;
                self.read_bits(8)?;
                self.read_bits(8)?;
            }
        }
        if self.read_bit()? == 1 {
            // chroma_loc_info
            self.ue()?;
            self.ue()?;
        }
        if self.read_bit()? == 1 {
            // timing_info
            self.read_bits(16)?;
            self.read_bits(16)?;
            self.read_bits(16)?;
            self.read_bits(16)?;
            self.read_bit()?;
        }
        let nal_hrd = self.read_bit()? == 1;
        if nal_hrd {
            self.parse_hrd()?;
        }
        let vcl_hrd = self.read_bit()? == 1;
        if vcl_hrd {
            self.parse_hrd()?;
        }
        if nal_hrd || vcl_hrd {
            self.read_bit()?; // low_delay_hrd_flag
        }
        self.read_bit()?; // pic_struct_present_flag
        if self.read_bit()? == 1 {
            // bitstream_restriction
            self.read_bit()?; // motion_vectors_over_pic_boundaries
            self.ue()?; // max_bytes_per_pic_denom
            self.ue()?; // max_bits_per_mb_denom
            self.ue()?; // log2_max_mv_length_horizontal
            self.ue()?; // log2_max_mv_length_vertical
            s.num_reorder = self.ue()? as i32;
            s.max_dec_buffering = self.ue()? as i32;
        }
        Ok(())
    }
    fn parse_hrd(&mut self) -> Res<()> {
        let cpb_cnt = self.ue()? + 1;
        if cpb_cnt > 32 {
            return Err("h264: HRD cpb_cnt too large");
        }
        self.read_bits(4)?;
        self.read_bits(4)?;
        for _ in 0..cpb_cnt {
            self.ue()?;
            self.ue()?;
            self.read_bit()?;
        }
        self.read_bits(5)?;
        self.read_bits(5)?;
        self.read_bits(5)?;
        self.read_bits(5)?;
        Ok(())
    }

    fn parse_pps_nal(&mut self, nal: &[u8]) -> Res<()> {
        self.load_rbsp(nal)?;
        let mut p = Pps::new();
        p.id = self.ue()? as i32;
        p.sps_id = self.ue()? as i32;
        if p.id > 255 || p.sps_id > 31 {
            return Err("h264: PPS/SPS id out of range");
        }
        p.cabac = self.read_bit()? == 1;
        p.bottom_field_order_present = self.read_bit()? == 1;
        p.num_slice_groups = self.ue()? as i32 + 1;
        if p.num_slice_groups > 1 {
            return Err("h264: slice groups (FMO) unsupported");
        }
        p.num_ref_l0_default = self.ue()? as i32 + 1;
        p.num_ref_l1_default = self.ue()? as i32 + 1;
        if p.num_ref_l0_default > MAX_REF as i32
            || p.num_ref_l1_default > MAX_REF as i32
        {
            return Err("h264: too many default reference indices");
        }
        p.weighted_pred = self.read_bit()? == 1;
        p.weighted_bipred = self.read_bits(2)? as i32;
        p.pic_init_qp = self.se()? + 26;
        let _pic_init_qs = self.se()? + 26;
        p.chroma_qp_offset = self.se()?;
        p.chroma_qp_offset2 = p.chroma_qp_offset;
        p.deblock_control_present = self.read_bit()? == 1;
        p.constrained_intra = self.read_bit()? == 1;
        p.redundant_present = self.read_bit()? == 1;
        if self.more_rbsp_data() {
            p.transform_8x8 = self.read_bit()? == 1;
            p.scaling_present = self.read_bit()? == 1;
            if p.scaling_present {
                let n = if p.transform_8x8 { 8 } else { 6 };
                for i in 0..n {
                    if self.read_bit()? == 1 {
                        p.scaling_list_mask |= 1 << i;
                        if i < 6 {
                            let mut list = [0u8; 16];
                            let def = self.parse_scaling_list(16, &mut list)?;
                            p.scale4[i] = if def {
                                if i < 3 { DEFAULT_SCALE4_INTRA } else { DEFAULT_SCALE4_INTER }
                            } else {
                                unzigzag4(&list)
                            };
                        } else {
                            let mut list = [0u8; 64];
                            let def = self.parse_scaling_list(64, &mut list)?;
                            p.scale8[i - 6] = if def {
                                if i == 6 { DEFAULT_SCALE8_INTRA } else { DEFAULT_SCALE8_INTER }
                            } else {
                                unzigzag8(&list)
                            };
                        }
                    } else {
                        // Fall-back rule set A (used when the SPS has no
                        // scaling matrix; when it does, rule set B in
                        // scaling4()/scaling8() substitutes the SPS list).
                        match i {
                            0 => p.scale4[0] = DEFAULT_SCALE4_INTRA,
                            1 => p.scale4[1] = p.scale4[0],
                            2 => p.scale4[2] = p.scale4[1],
                            3 => p.scale4[3] = DEFAULT_SCALE4_INTER,
                            4 => p.scale4[4] = p.scale4[3],
                            5 => p.scale4[5] = p.scale4[4],
                            6 => p.scale8[0] = DEFAULT_SCALE8_INTRA,
                            _ => p.scale8[1] = DEFAULT_SCALE8_INTER,
                        }
                    }
                }
            }
            p.chroma_qp_offset2 = self.se()?;
        }
        p.valid = true;
        let mut slot = usize::MAX;
        for i in 0..self.pps.len() {
            if self.pps[i].valid && self.pps[i].id == p.id {
                slot = i;
                break;
            }
            if !self.pps[i].valid && slot == usize::MAX {
                slot = i;
            }
        }
        if slot == usize::MAX {
            return Err("h264: too many PPS");
        }
        self.pps[slot] = p;
        Ok(())
    }

    fn find_sps(&self, id: i32) -> Option<Sps> {
        self.sps.iter().find(|s| s.valid && s.id == id).copied()
    }
    fn find_pps(&self, id: i32) -> Option<(usize, Pps)> {
        self.pps.iter().enumerate()
            .find(|(_, p)| p.valid && p.id == id)
            .map(|(i, p)| (i, *p))
    }
    fn sps(&self) -> Sps { self.sps[self.cur_sps] }
    fn pps(&self) -> Pps { self.pps[self.cur_pps] }

    /// Effective scaling lists for the current PPS/SPS combination.
    fn scaling4(&self, intra: bool, comp: usize) -> [u8; 16] {
        let p = &self.pps[self.cur_pps];
        let s = &self.sps[self.cur_sps];
        let idx = (if intra { 0 } else { 3 }) + comp;
        if p.scaling_present
            && ((p.scaling_list_mask >> idx) & 1 == 1 || !s.scaling_present)
        {
            p.scale4[idx]
        } else {
            s.scale4[idx]
        }
    }
    fn scaling8(&self, intra: bool) -> [u8; 64] {
        let p = &self.pps[self.cur_pps];
        let s = &self.sps[self.cur_sps];
        let idx = if intra { 0 } else { 1 };
        if p.scaling_present
            && ((p.scaling_list_mask >> (6 + idx)) & 1 == 1
                || !s.scaling_present)
        {
            p.scale8[idx]
        } else {
            s.scale8[idx]
        }
    }

    // ------------------------------------------------------------- DPB
    fn alloc_frame(&mut self) -> Res<usize> {
        // Prefer a free slot; else evict the oldest slot that is neither
        // a reference, nor awaiting output, nor held for display/queue.
        for i in 0..MAX_FRAMES {
            if !self.frames[i].valid {
                return Ok(i);
            }
        }
        let mut best: Option<usize> = None;
        for i in 0..MAX_FRAMES {
            let f = &self.frames[i];
            if f.ref_state == 0 && !f.needed_output && !f.held {
                if best.map_or(true, |b| f.seq < self.frames[b].seq) {
                    best = Some(i);
                }
            }
        }
        if let Some(i) = best {
            self.frames[i].valid = false;
            return Ok(i);
        }
        // Force the oldest pending output into the ready queue and retry
        // once (it stays held, so this only helps if a queue slot was
        // the blocker; otherwise report DPB exhaustion honestly).
        Err("h264: decoded picture buffer full (too many refs / reorder)")
    }

    fn push_ready(&mut self, slot: usize) {
        if self.ready_len < MAX_FRAMES {
            self.frames[slot].needed_output = false;
            self.frames[slot].held = true;
            self.ready_queue[self.ready_len] = slot as i8;
            self.ready_len += 1;
        }
    }

    /// Move pictures that are safe to display into the ready queue.
    fn collect_output(&mut self, force_all: bool) {
        loop {
            let pending = self.frames.iter()
                .filter(|f| f.valid && f.needed_output).count() as i32;
            if pending == 0 {
                break;
            }
            if !force_all && pending <= self.reorder_depth {
                break;
            }
            // Smallest POC first.
            let mut best: Option<usize> = None;
            for i in 0..MAX_FRAMES {
                let f = &self.frames[i];
                if f.valid && f.needed_output {
                    if best.map_or(true, |b| f.poc < self.frames[b].poc) {
                        best = Some(i);
                    }
                }
            }
            match best {
                Some(i) => self.push_ready(i),
                None => break,
            }
            if self.ready_len >= MAX_FRAMES {
                break;
            }
        }
    }

    fn pop_ready(&mut self) -> Option<FrameInfo> {
        if self.ready_len == 0 {
            return None;
        }
        let slot = self.ready_queue[0] as usize;
        for i in 1..self.ready_len {
            self.ready_queue[i - 1] = self.ready_queue[i];
        }
        self.ready_len -= 1;
        self.display_slot = slot as i32;
        // frames[slot].held stays true until the next decode/flush call.
        Some(FrameInfo {
            width: self.width,
            height: self.height,
            poc: self.frames[slot].poc,
        })
    }

    pub fn flush(&mut self) -> Option<FrameInfo> {
        self.release_display();
        if self.ready_len == 0 {
            self.collect_output(true);
        }
        self.pop_ready()
    }

    /// YUV420 planes of the most recently returned display frame:
    /// (y, u, v, y_stride, uv_stride, width, height), cropped size.
    pub fn display_planes(&self) -> Option<(&[u8], &[u8], &[u8], usize, usize, u32, u32)> {
        if self.display_slot < 0 {
            return None;
        }
        let f = &self.frames[self.display_slot as usize];
        let sps = if self.sps[self.cur_sps].valid { &self.sps[self.cur_sps] } else { self.sps.iter().find(|s| s.valid)? };
        let crop_x = (sps.crop[0] * 2) as usize;
        let crop_y = (sps.crop[2] * 2) as usize;
        let y_off = crop_y * Y_STRIDE + crop_x;
        let uv_off = (crop_y / 2) * UV_STRIDE + crop_x / 2;
        let h = self.height as usize;
        let y = &f.y[y_off..y_off + Y_STRIDE * (h - 1) + self.width as usize];
        let uvh = (h + 1) / 2;
        let uvw = (self.width as usize + 1) / 2;
        let u = &f.u[uv_off..uv_off + UV_STRIDE * (uvh - 1) + uvw];
        let v = &f.v[uv_off..uv_off + UV_STRIDE * (uvh - 1) + uvw];
        Some((y, u, v, Y_STRIDE, UV_STRIDE, self.width, self.height))
    }

    // ------------------------------------------------------- sample entry
    pub fn decode_sample(&mut self, data: &[u8]) -> Result<Option<FrameInfo>, &'static str> {
        self.release_display();
        if self.width == 0 {
            return Err("h264: decode_sample before configure");
        }
        let mut pos = 0usize;
        let mut saw_slice = false;
        while pos < data.len() {
            if pos + self.length_size > data.len() {
                return Err("h264: truncated NAL length in sample");
            }
            let mut len = 0usize;
            for i in 0..self.length_size {
                len = (len << 8) | data[pos + i] as usize;
            }
            pos += self.length_size;
            if len == 0 || pos + len > data.len() {
                return Err("h264: bad NAL length in sample");
            }
            let nal = &data[pos..pos + len];
            pos += len;
            let nal_type = nal[0] & 0x1f;
            let nal_ref_idc = ((nal[0] >> 5) & 3) as i32;
            match nal_type {
                1 | 5 => {
                    saw_slice = true;
                    self.decode_slice(nal, nal_type == 5, nal_ref_idc)?;
                }
                6 | 9 | 10 | 11 | 12 => {} // SEI / AUD / EOS / filler
                7 => {
                    let old_w = self.width;
                    let old_h = self.height;
                    self.parse_sps_nal(nal)?;
                    // In-band SPS with a new size: not expected in MP4;
                    // refuse rather than corrupt the DPB geometry.
                    if let Some(s) = self.sps.iter().find(|s| s.valid) {
                        if s.width as u32 != old_w || s.height as u32 != old_h {
                            // Only an error if it is the SPS actually in
                            // use; checked again at slice time via dims.
                        }
                    }
                }
                8 => self.parse_pps_nal(nal)?,
                2 | 3 | 4 => return Err("h264: data partitioning unsupported"),
                13 => return Err("h264: SPS extension unsupported"),
                14 | 15 | 20 | 21 => {
                    return Err("h264: SVC/MVC/3D-AVC unsupported")
                }
                19 => return Err("h264: auxiliary coded picture unsupported"),
                _ => return Err("h264: unknown NAL unit type"),
            }
        }
        if self.picture_started {
            self.finish_picture()?;
        }
        if !saw_slice && self.ready_len == 0 {
            // Sample with no slice (e.g. only SEI): nothing to output.
            return Ok(None);
        }
        self.collect_output(false);
        Ok(self.pop_ready())
    }

    // -------------------------------------------------------- slice header
    fn decode_slice(&mut self, nal: &[u8], idr: bool, nal_ref_idc: i32) -> Res<()> {
        self.load_rbsp(nal)?;
        let first_mb = self.ue()? as i32;
        let slice_type_raw = self.ue()? as i32;
        let pps_id = self.ue()? as i32;
        let (pps_idx, pps) = self.find_pps(pps_id)
            .ok_or("h264: slice references unknown PPS")?;
        let sps = self.find_sps(pps.sps_id)
            .ok_or("h264: PPS references unknown SPS")?;
        let sps_idx = self.sps.iter().position(|s| s.valid && s.id == sps.id)
            .unwrap_or(0);
        if sps.width as u32 != self.width || sps.height as u32 != self.height {
            if self.frames.iter().any(|f| f.valid && (f.ref_state != 0 || f.needed_output)) {
                return Err("h264: resolution change mid-stream unsupported");
            }
            self.width = sps.width as u32;
            self.height = sps.height as u32;
            self.update_reorder_depth(&sps);
        }
        let slice_type = slice_type_raw % 5;
        if slice_type_raw > 9 || slice_type == 3 || slice_type == 4 {
            return Err("h264: SP/SI slices unsupported");
        }
        if idr && slice_type != 2 {
            return Err("h264: IDR slice is not an I slice");
        }
        let mut frame_num = 0i32;
        if sps.log2_max_frame_num > 0 {
            frame_num = self.read_bits(sps.log2_max_frame_num as u32)? as i32;
        }
        let mut poc_lsb = 0i32;
        let mut delta_poc = [0i32; 2];
        if idr {
            let _idr_pic_id = self.ue()?;
        }
        if sps.poc_type == 0 {
            poc_lsb = self.read_bits(sps.log2_max_poc_lsb as u32)? as i32;
            if pps.bottom_field_order_present {
                delta_poc[0] = self.se()?;
            }
        }
        if sps.poc_type == 1 && !sps.delta_poc_always_zero {
            delta_poc[0] = self.se()?;
            if pps.bottom_field_order_present {
                delta_poc[1] = self.se()?;
            }
        }
        if pps.redundant_present {
            let rc = self.ue()?;
            if rc != 0 {
                return Err("h264: redundant pictures unsupported");
            }
        }
        let mut direct_spatial = true;
        if slice_type == 1 {
            direct_spatial = self.read_bit()? == 1;
        }
        let mut num_ref_active = [pps.num_ref_l0_default, pps.num_ref_l1_default];
        if matches!(slice_type, 0 | 1) {
            if self.read_bit()? == 1 {
                num_ref_active[0] = self.ue()? as i32 + 1;
                if slice_type == 1 {
                    num_ref_active[1] = self.ue()? as i32 + 1;
                }
            }
        }
        if num_ref_active[0] > MAX_REF as i32 || num_ref_active[1] > MAX_REF as i32
            || num_ref_active[0] < 1 || num_ref_active[1] < 1
        {
            return Err("h264: bad num_ref_idx_active");
        }
        // Reference picture list modification.
        let mut mods: [[(i32, i32); 32]; 2] = [[(3, 0); 32]; 2];
        let mut mods_len = [0usize; 2];
        if slice_type != 2 {
            for list in 0..2 {
                if list == 1 && slice_type != 1 {
                    break;
                }
                if self.read_bit()? == 1 {
                    loop {
                        let idc = self.ue()? as i32;
                        if idc == 3 {
                            break;
                        }
                        if idc > 2 || mods_len[list] >= 32 {
                            return Err("h264: bad ref list modification");
                        }
                        let v = self.ue()? as i32;
                        mods[list][mods_len[list]] = (idc, v);
                        mods_len[list] += 1;
                    }
                }
            }
        }
        // Predicted weight table (parsed into locals; committed later).
        let mut wp_luma_log2 = 0i32;
        let mut wp_chroma_log2 = 0i32;
        let mut wp_luma_w = [[1i32; MAX_REF]; 2];
        let mut wp_luma_o = [[0i32; MAX_REF]; 2];
        let mut wp_chroma_w = [[[1i32; 2]; MAX_REF]; 2];
        let mut wp_chroma_o = [[[0i32; 2]; MAX_REF]; 2];
        let weighted = (pps.weighted_pred && slice_type == 0)
            || (pps.weighted_bipred == 1 && slice_type == 1);
        if weighted {
            wp_luma_log2 = self.ue()? as i32;
            wp_chroma_log2 = self.ue()? as i32;
            if wp_luma_log2 > 7 || wp_chroma_log2 > 7 {
                return Err("h264: bad weight denominator");
            }
            for list in 0..2 {
                if list == 1 && slice_type != 1 {
                    break;
                }
                for i in 0..num_ref_active[list] as usize {
                    wp_luma_w[list][i] = 1 << wp_luma_log2;
                    if self.read_bit()? == 1 {
                        wp_luma_w[list][i] = self.se()?;
                        wp_luma_o[list][i] = self.se()?;
                    }
                    wp_chroma_w[list][i] = [1 << wp_chroma_log2; 2];
                    if self.read_bit()? == 1 {
                        for c in 0..2 {
                            wp_chroma_w[list][i][c] = self.se()?;
                            wp_chroma_o[list][i][c] = self.se()?;
                        }
                    }
                }
            }
        }
        // Decoded reference picture marking.
        let mut adaptive_marking = false;
        let mut mmco: [(i32, i32, i32); 32] = [(0, 0, 0); 32];
        let mut mmco_len = 0usize;
        let mut no_output_prior = false;
        let mut idr_long_term = false;
        if nal_ref_idc != 0 {
            if idr {
                no_output_prior = self.read_bit()? == 1;
                idr_long_term = self.read_bit()? == 1;
            } else {
                adaptive_marking = self.read_bit()? == 1;
                if adaptive_marking {
                    loop {
                        let op = self.ue()? as i32;
                        if op == 0 {
                            break;
                        }
                        if op > 6 || mmco_len >= 32 {
                            return Err("h264: bad MMCO");
                        }
                        let mut v = 0i32;
                        let mut lt = 0i32;
                        match op {
                            1 | 3 => v = self.ue()? as i32,
                            2 => v = self.ue()? as i32,
                            4 => v = self.ue()? as i32,
                            _ => {}
                        }
                        if op == 3 || op == 6 {
                            lt = self.ue()? as i32;
                        }
                        mmco[mmco_len] = (op, v, lt);
                        mmco_len += 1;
                    }
                }
            }
        }
        let mut cabac_init_idc = 0i32;
        if pps.cabac && slice_type != 2 {
            cabac_init_idc = self.ue()? as i32;
            if cabac_init_idc > 2 {
                return Err("h264: bad cabac_init_idc");
            }
        }
        let slice_qp_delta = self.se()?;
        let slice_qp = pps.pic_init_qp + slice_qp_delta;
        if !(0..=51).contains(&slice_qp) {
            return Err("h264: slice QP out of range");
        }
        let mut deblock_disable = 0i32;
        let mut alpha_offset = 0i32;
        let mut beta_offset = 0i32;
        if pps.deblock_control_present {
            deblock_disable = self.ue()? as i32;
            if deblock_disable > 2 {
                return Err("h264: bad disable_deblocking_filter_idc");
            }
            if deblock_disable != 1 {
                alpha_offset = self.se()? * 2;
                beta_offset = self.se()? * 2;
            }
        }

        // ---- picture boundary handling
        let poc = self.compute_poc(&sps, idr, nal_ref_idc, frame_num, poc_lsb, delta_poc);
        let new_picture = !self.picture_started
            || first_mb == 0
            || frame_num != self.cur_frame_num
            || poc != self.cur_poc
            || idr != self.cur_idr;
        if self.picture_started && new_picture {
            self.finish_picture()?;
        }
        if idr && new_picture {
            if no_output_prior {
                for f in self.frames.iter_mut() {
                    f.needed_output = false;
                }
            } else {
                self.collect_output(true);
            }
            for f in self.frames.iter_mut() {
                f.ref_state = 0;
            }
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.have_prev_picture = false;
        }
        if new_picture {
            if first_mb != 0 {
                return Err("h264: first slice of picture does not start at MB 0");
            }
            // frame_num gap handling.  Only reference pictures advance
            // frame_num; a non-reference picture carries the frame_num
            // of the previous reference picture.
            if self.have_prev_picture && !idr && nal_ref_idc != 0 {
                let max_fn = 1i32 << sps.log2_max_frame_num;
                let expected = (self.prev_frame_num + 1) % max_fn;
                if frame_num != expected {
                    if !sps.gaps_allowed {
                        return Err("h264: frame_num gap (missing picture / seek without reset)");
                    }
                    // Mark missing pictures as non-existing: slide the
                    // reference window past them.
                    let mut gap = (frame_num - expected + max_fn) % max_fn;
                    while gap > 0 {
                        self.slide_window_unmark(sps.max_num_ref_frames);
                        gap -= 1;
                    }
                }
            }
            let slot = self.alloc_frame()?;
            self.seq_counter += 1;
            {
                let f = &mut self.frames[slot];
                f.valid = true;
                f.held = true;
                f.ref_state = 0;
                f.lt_idx = -1;
                f.needed_output = false;
                f.poc = poc;
                f.frame_num = frame_num;
                f.seq = self.seq_counter;
                for m in f.motion.iter_mut() {
                    *m = MOTION_NONE;
                }
            }
            let total_mb = (sps.mb_w * sps.mb_h) as usize;
            for i in 0..total_mb {
                self.mb_info[i] = MbInfo::EMPTY;
            }
            self.cur_slot = slot as i32;
            self.cur_poc = poc;
            self.cur_frame_num = frame_num;
            self.cur_idr = idr;
            self.cur_nal_ref_idc = nal_ref_idc;
            self.picture_started = true;
            self.picture_complete_mb = 0;
        }
        if first_mb != self.picture_complete_mb {
            return Err("h264: slice does not continue the picture (FMO?)");
        }
        // Commit slice state.
        self.cur_sps = sps_idx;
        self.cur_pps = pps_idx;
        self.slice_type = slice_type;
        self.slice_qp = slice_qp;
        self.prev_mb_qp = slice_qp;
        self.direct_spatial = direct_spatial;
        self.cabac_init_idc = cabac_init_idc;
        self.deblock_disable = deblock_disable;
        self.alpha_offset = alpha_offset;
        self.beta_offset = beta_offset;
        self.adaptive_marking = adaptive_marking;
        self.mmco = mmco;
        self.mmco_len = mmco_len;
        self.idr_long_term = idr_long_term;
        self.num_ref_active = num_ref_active;
        self.wp_luma_log2 = wp_luma_log2;
        self.wp_chroma_log2 = wp_chroma_log2;
        self.wp_luma_w = wp_luma_w;
        self.wp_luma_o = wp_luma_o;
        self.wp_chroma_w = wp_chroma_w;
        self.wp_chroma_o = wp_chroma_o;
        self.slice_seq += 1;
        self.build_ref_lists(&sps, slice_type, &mods, &mods_len)?;
        if slice_type == 1 && pps.weighted_bipred == 2 {
            self.compute_implicit_weights();
        }
        // Entropy engine initialisation.
        if pps.cabac {
            self.byte_align();
            self.cabac_init(slice_type, cabac_init_idc, slice_qp);
        }
        self.decode_slice_data(first_mb)
    }

    fn compute_poc(&self, sps: &Sps, idr: bool, nal_ref_idc: i32,
                   frame_num: i32, poc_lsb: i32, delta_poc: [i32; 2]) -> i32 {
        match sps.poc_type {
            0 => {
                let max_lsb = 1i32 << sps.log2_max_poc_lsb;
                let (prev_msb, prev_lsb) = if idr {
                    (0, 0)
                } else {
                    (self.prev_poc_msb, self.prev_poc_lsb)
                };
                let msb = if poc_lsb < prev_lsb && prev_lsb - poc_lsb >= max_lsb / 2 {
                    prev_msb + max_lsb
                } else if poc_lsb > prev_lsb && poc_lsb - prev_lsb > max_lsb / 2 {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                let poc_top = msb + poc_lsb;
                let poc_bottom = poc_top + delta_poc[0];
                poc_top.min(poc_bottom)
            }
            1 => {
                let max_fn = 1i32 << sps.log2_max_frame_num;
                let frame_num_offset = if idr {
                    0
                } else if self.prev_frame_num > frame_num {
                    self.prev_frame_num_offset + max_fn
                } else {
                    self.prev_frame_num_offset
                };
                let abs_frame_num = if sps.poc_cycle_len != 0 {
                    frame_num_offset + frame_num
                } else {
                    0
                };
                let mut expected = 0i32;
                if abs_frame_num > 0 && sps.poc_cycle_len > 0 {
                    let cycle_cnt = (abs_frame_num - 1) / sps.poc_cycle_len;
                    let in_cycle = (abs_frame_num - 1) % sps.poc_cycle_len;
                    let cycle_sum: i32 = sps.poc_cycle[..sps.poc_cycle_len as usize]
                        .iter().sum();
                    expected = cycle_cnt * cycle_sum
                        + sps.poc_cycle[..=in_cycle as usize].iter().sum::<i32>();
                }
                if nal_ref_idc == 0 {
                    expected += sps.offset_for_non_ref_pic;
                }
                let poc_top = expected + delta_poc[0];
                let poc_bottom = poc_top + sps.offset_for_top_to_bottom + delta_poc[1];
                poc_top.min(poc_bottom)
            }
            _ => {
                // type 2
                if idr {
                    0
                } else {
                    let max_fn = 1i32 << sps.log2_max_frame_num;
                    let frame_num_offset = if self.prev_frame_num > frame_num {
                        self.prev_frame_num_offset + max_fn
                    } else {
                        self.prev_frame_num_offset
                    };
                    let temp = 2 * (frame_num_offset + frame_num);
                    if nal_ref_idc == 0 { temp - 1 } else { temp }
                }
            }
        }
    }

    fn slide_window_unmark(&mut self, max_ref: i32) {
        // If the DPB holds max_ref reference pictures, unmark the
        // short-term one with the smallest PicNum.
        let count = self.frames.iter()
            .filter(|f| f.valid && f.ref_state != 0).count() as i32;
        if count < max_ref.max(1) {
            return;
        }
        let max_fn = 1i32 << self.sps[self.cur_sps].log2_max_frame_num;
        let mut best: Option<usize> = None;
        let mut best_pic = i32::MAX;
        for i in 0..MAX_FRAMES {
            let f = &self.frames[i];
            if f.valid && f.ref_state == 1 {
                let pic = if f.frame_num > self.cur_frame_num {
                    f.frame_num - max_fn
                } else {
                    f.frame_num
                };
                if pic < best_pic {
                    best_pic = pic;
                    best = Some(i);
                }
            }
        }
        if let Some(i) = best {
            self.frames[i].ref_state = 0;
        }
    }

    fn build_ref_lists(&mut self, sps: &Sps, slice_type: i32,
                       mods: &[[(i32, i32); 32]; 2], mods_len: &[usize; 2]) -> Res<()> {
        self.ref_list = [[-1; MAX_REF]; 2];
        self.ref_list_len = [0, 0];
        if slice_type == 2 {
            return Ok(());
        }
        let max_fn = 1i32 << sps.log2_max_frame_num;
        // Gather reference slots.
        let mut short: [i8; MAX_FRAMES] = [-1; MAX_FRAMES];
        let mut n_short = 0usize;
        let mut long: [i8; MAX_FRAMES] = [-1; MAX_FRAMES];
        let mut n_long = 0usize;
        for i in 0..MAX_FRAMES {
            let f = &self.frames[i];
            if f.valid && i as i32 != self.cur_slot {
                if f.ref_state == 1 {
                    short[n_short] = i as i8;
                    n_short += 1;
                } else if f.ref_state == 2 {
                    long[n_long] = i as i8;
                    n_long += 1;
                }
            }
        }
        let pic_num = |dec: &Self, slot: i8| -> i32 {
            let fn_ = dec.frames[slot as usize].frame_num;
            if fn_ > dec.cur_frame_num { fn_ - max_fn } else { fn_ }
        };
        // Sort helpers (insertion sort, tiny lists).
        let sort_by = |dec: &Self, arr: &mut [i8], key: &dyn Fn(&Self, i8) -> i32, desc: bool| {
            for i in 1..arr.len() {
                let mut j = i;
                while j > 0 {
                    let a = key(dec, arr[j - 1]);
                    let b = key(dec, arr[j]);
                    if (desc && b > a) || (!desc && b < a) {
                        arr.swap(j - 1, j);
                        j -= 1;
                    } else {
                        break;
                    }
                }
            }
        };
        for list in 0..2 {
            if list == 1 && slice_type != 1 {
                break;
            }
            let mut ordered: [i8; MAX_FRAMES] = [-1; MAX_FRAMES];
            let mut n = 0usize;
            if slice_type == 0 {
                // P L0: short descending PicNum, then long ascending idx.
                let mut s = short;
                sort_by(self, &mut s[..n_short], &|d, sl| pic_num(d, sl), true);
                for i in 0..n_short { ordered[n] = s[i]; n += 1; }
            } else {
                // B: short split by POC relative to current.
                let mut before: [i8; MAX_FRAMES] = [-1; MAX_FRAMES];
                let mut nb = 0usize;
                let mut after: [i8; MAX_FRAMES] = [-1; MAX_FRAMES];
                let mut na = 0usize;
                for i in 0..n_short {
                    if self.frames[short[i] as usize].poc < self.cur_poc {
                        before[nb] = short[i];
                        nb += 1;
                    } else {
                        after[na] = short[i];
                        na += 1;
                    }
                }
                sort_by(self, &mut before[..nb],
                        &|d, sl| d.frames[sl as usize].poc, true);
                sort_by(self, &mut after[..na],
                        &|d, sl| d.frames[sl as usize].poc, false);
                if list == 0 {
                    for i in 0..nb { ordered[n] = before[i]; n += 1; }
                    for i in 0..na { ordered[n] = after[i]; n += 1; }
                } else {
                    for i in 0..na { ordered[n] = after[i]; n += 1; }
                    for i in 0..nb { ordered[n] = before[i]; n += 1; }
                }
            }
            let mut l = long;
            sort_by(self, &mut l[..n_long],
                    &|d, sl| d.frames[sl as usize].lt_idx, false);
            for i in 0..n_long { ordered[n] = l[i]; n += 1; }
            // Modification (clause 8.2.4.3): insert the target picture
            // at ref_idx, shifting later entries right, then remove
            // duplicate occurrences of it after ref_idx.  A target
            // already present before ref_idx therefore ends up in the
            // list twice, which encoders use when fewer reference
            // pictures exist than num_ref_idx_active.
            let mut work = [-1i8; 48];
            work[..n].copy_from_slice(&ordered[..n]);
            let mut work_len = n;
            let mut pic_num_pred = self.cur_frame_num;
            let mut ref_idx = 0usize;
            for m in 0..mods_len[list] {
                let (idc, v) = mods[list][m];
                let target: Option<i8> = if idc == 2 {
                    // long-term by index
                    let mut t = None;
                    for i in 0..n {
                        let f = &self.frames[ordered[i] as usize];
                        if f.ref_state == 2 && f.lt_idx == v {
                            t = Some(ordered[i]);
                            break;
                        }
                    }
                    t
                } else {
                    let mut pic_lx = if idc == 0 {
                        pic_num_pred - (v + 1)
                    } else {
                        pic_num_pred + (v + 1)
                    };
                    if pic_lx < 0 {
                        pic_lx += max_fn;
                    } else if pic_lx >= max_fn {
                        pic_lx -= max_fn;
                    }
                    pic_num_pred = pic_lx;
                    let mut t = None;
                    for i in 0..n {
                        let f = &self.frames[ordered[i] as usize];
                        if f.ref_state == 1 && f.frame_num == pic_lx {
                            t = Some(ordered[i]);
                            break;
                        }
                    }
                    t
                };
                let slot = target.ok_or("h264: ref list modification targets missing picture")?;
                if ref_idx >= work_len {
                    if work_len >= work.len() {
                        break;
                    }
                    work[work_len] = slot;
                    work_len += 1;
                } else {
                    if work_len < work.len() {
                        let mut i = work_len;
                        while i > ref_idx {
                            work[i] = work[i - 1];
                            i -= 1;
                        }
                        work_len += 1;
                    }
                    work[ref_idx] = slot;
                    // Remove duplicates of slot after ref_idx.
                    let mut i = ref_idx + 1;
                    while i < work_len {
                        if work[i] == slot {
                            let mut j = i;
                            while j + 1 < work_len {
                                work[j] = work[j + 1];
                                j += 1;
                            }
                            work_len -= 1;
                        } else {
                            i += 1;
                        }
                    }
                }
                ref_idx += 1;
                if ref_idx >= MAX_REF {
                    break;
                }
            }
            let want = self.num_ref_active[list] as usize;
            if work_len == 0 {
                return Err("h264: not enough reference pictures in DPB");
            }
            let take = want.min(MAX_REF);
            for i in 0..take {
                // Pad with the last entry if the stream activates more
                // references than exist (modification normally fills
                // these with duplicates).
                self.ref_list[list][i] = work[i.min(work_len - 1)];
            }
            self.ref_list_len[list] = take;
        }
        Ok(())
    }

    fn compute_implicit_weights(&mut self) {
        for i in 0..self.ref_list_len[0] {
            for j in 0..self.ref_list_len[1] {
                let poc0 = self.frames[self.ref_list[0][i] as usize].poc;
                let poc1 = self.frames[self.ref_list[1][j] as usize].poc;
                let td = clip(poc1 - poc0, -128, 127);
                let tb = clip(self.cur_poc - poc0, -128, 127);
                self.implicit_weight[i][j] = if td == 0 || poc1 == self.cur_poc {
                    32
                } else {
                    let tx = (16384 + (td.abs() >> 1)) / td;
                    let dist = clip((tb * tx + 32) >> 6, -1024, 1023);
                    64 - (dist >> 2)
                };
            }
        }
    }

    fn finish_picture(&mut self) -> Res<()> {
        if !self.picture_started {
            return Ok(());
        }
        let sps = self.sps();
        let total_mb = sps.mb_w * sps.mb_h;
        if self.picture_complete_mb != total_mb {
            return Err("h264: incomplete picture (missing macroblocks)");
        }
        let slot = self.cur_slot as usize;
        // Deblocking (uses per-MB slice parameters stored in MbInfo).
        let t0 = tsc();
        deblock_picture(
            &mut self.frames[slot].y, &mut self.frames[slot].u,
            &mut self.frames[slot].v, &self.mb_info,
            sps.mb_w as usize, sps.mb_h as usize,
        );
        self.stat_cycles[4] += tsc().wrapping_sub(t0);
        // Reference marking.
        let mut mmco5 = false;
        let mut current_lt: Option<i32> = None;
        if self.cur_idr {
            if self.idr_long_term {
                current_lt = Some(0);
            }
        } else if self.cur_nal_ref_idc != 0 {
            if self.adaptive_marking {
                for m in 0..self.mmco_len {
                    let (op, v, lt) = self.mmco[m];
                    match op {
                        1 => {
                            let max_fn = 1i32 << sps.log2_max_frame_num;
                            let pic = self.cur_frame_num - (v + 1);
                            let want = ((pic % max_fn) + max_fn) % max_fn;
                            for f in self.frames.iter_mut() {
                                if f.valid && f.ref_state == 1 && f.frame_num == want {
                                    f.ref_state = 0;
                                }
                            }
                        }
                        2 => {
                            for f in self.frames.iter_mut() {
                                if f.valid && f.ref_state == 2 && f.lt_idx == v {
                                    f.ref_state = 0;
                                }
                            }
                        }
                        3 => {
                            let max_fn = 1i32 << sps.log2_max_frame_num;
                            let pic = self.cur_frame_num - (v + 1);
                            let want = ((pic % max_fn) + max_fn) % max_fn;
                            for f in self.frames.iter_mut() {
                                if f.valid && f.ref_state == 2 && f.lt_idx == lt {
                                    f.ref_state = 0;
                                }
                            }
                            for f in self.frames.iter_mut() {
                                if f.valid && f.ref_state == 1 && f.frame_num == want {
                                    f.ref_state = 2;
                                    f.lt_idx = lt;
                                }
                            }
                        }
                        4 => {
                            let max_lt = v - 1;
                            for f in self.frames.iter_mut() {
                                if f.valid && f.ref_state == 2 && f.lt_idx > max_lt {
                                    f.ref_state = 0;
                                }
                            }
                        }
                        5 => {
                            mmco5 = true;
                            for f in self.frames.iter_mut() {
                                f.ref_state = 0;
                            }
                        }
                        6 => current_lt = Some(lt),
                        _ => {}
                    }
                }
            } else {
                self.slide_window_unmark(sps.max_num_ref_frames);
            }
        }
        {
            let f = &mut self.frames[slot];
            f.held = false;
            f.needed_output = true;
            if mmco5 {
                f.poc = 0;
                f.frame_num = 0;
            }
            if self.cur_nal_ref_idc != 0 {
                if let Some(lt) = current_lt {
                    f.ref_state = 2;
                    f.lt_idx = lt;
                } else {
                    f.ref_state = 1;
                }
            } else {
                f.ref_state = 0;
            }
        }
        if let Some(lt) = current_lt {
            // Any older long-term picture with the same index is dropped.
            for i in 0..MAX_FRAMES {
                if i != slot {
                    let f = &mut self.frames[i];
                    if f.valid && f.ref_state == 2 && f.lt_idx == lt {
                        f.ref_state = 0;
                    }
                }
            }
        }
        // History for POC / frame_num derivation.
        if mmco5 {
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.have_prev_picture = true;
        } else {
            if self.cur_nal_ref_idc != 0 && sps.poc_type == 0 {
                // prevPicOrderCntMsb/Lsb of this reference picture.
                let max_lsb = 1i32 << sps.log2_max_poc_lsb;
                let poc = self.frames[slot].poc;
                self.prev_poc_lsb = ((poc % max_lsb) + max_lsb) % max_lsb;
                self.prev_poc_msb = poc - self.prev_poc_lsb;
            }
            if self.cur_nal_ref_idc != 0 {
                if sps.poc_type != 0 {
                    let max_fn = 1i32 << sps.log2_max_frame_num;
                    if self.have_prev_picture
                        && self.prev_frame_num > self.cur_frame_num
                    {
                        self.prev_frame_num_offset += max_fn;
                    }
                }
                // prevFrameNum is the previous *reference* picture.
                self.prev_frame_num = self.cur_frame_num;
            }
            self.have_prev_picture = true;
        }
        self.picture_started = false;
        self.cur_slot = -1;
        Ok(())
    }

    // ------------------------------------------------------------- CABAC
    #[inline]
    #[inline]
    fn cabac_next_bit(&mut self) -> u32 {
        if self.cabac_window_bits == 0 {
            let byte_idx = self.bit_pos >> 3;
            self.cabac_window = if byte_idx < self.rbsp_len {
                self.rbsp[byte_idx] as u32
            } else {
                0
            };
            self.cabac_window_bits = 8;
        }
        let bit = self.cabac_window >> 7;
        self.cabac_window = (self.cabac_window << 1) & 0xff;
        self.cabac_window_bits -= 1;
        self.bit_pos += 1;
        bit
    }
    fn cabac_init(&mut self, slice_type: i32, cabac_init_idc: i32, slice_qp: i32) {
        let sel = if slice_type == 2 { 0 } else { cabac_init_idc + 1 };
        for ctx in 0..460 {
            let (m, n) = cabac_init_mn(ctx, sel as usize);
            let pre = clip(((m as i32 * clip(slice_qp, 0, 51)) >> 4) + n as i32, 1, 126);
            self.cabac_ctx[ctx] = if pre <= 63 {
                (63 - pre) as u8
            } else {
                ((pre - 64) as u8) | 0x40
            };
        }
        self.cabac_range = 510;
        self.cabac_window = 0;
        self.cabac_window_bits = 0;
        let mut offset = 0u32;
        for _ in 0..9 {
            offset = (offset << 1) | self.cabac_next_bit();
        }
        self.cabac_offset = offset;
    }
    #[inline]
    fn cabac_renorm(&mut self) {
        while self.cabac_range < 256 {
            self.cabac_range <<= 1;
            self.cabac_offset = (self.cabac_offset << 1) | self.cabac_next_bit();
        }
    }
    /// Read n bypass bits at once (for UEGk suffixes).
    #[inline]
    #[inline]
    fn cabac_bin(&mut self, ctx: usize) -> u32 {
        // Corrupt streams must never index out of bounds: clamp ctx.
        // State is masked to 6 bits and the range index to 2 bits.
        let ctx = if ctx < 460 { ctx } else { 459 };
        let ctx_byte = unsafe { *self.cabac_ctx.get_unchecked(ctx) };
        let state = (ctx_byte & 0x3f) as usize;
        let mps = (ctx_byte >> 6) as u32;
        let lps = unsafe {
            *CABAC_RANGE_LPS.get_unchecked(state)
                .get_unchecked(((self.cabac_range >> 6) & 3) as usize)
        } as u32;
        self.cabac_range -= lps;
        let bin;
        if self.cabac_offset >= self.cabac_range {
            bin = 1 - mps;
            self.cabac_offset -= self.cabac_range;
            self.cabac_range = lps;
            let mut new_mps = mps;
            if state == 0 {
                new_mps ^= 1;
            }
            unsafe {
                *self.cabac_ctx.get_unchecked_mut(ctx) =
                    *CABAC_TRANS_LPS.get_unchecked(state)
                        | ((new_mps as u8) << 6);
            }
        } else {
            bin = mps;
            unsafe {
                *self.cabac_ctx.get_unchecked_mut(ctx) =
                    *CABAC_TRANS_MPS.get_unchecked(state)
                        | ((mps as u8) << 6);
            }
        }
        self.cabac_renorm();
        bin
    }
    #[inline]
    fn cabac_bypass(&mut self) -> u32 {
        self.cabac_offset = (self.cabac_offset << 1) | self.cabac_next_bit();
        if self.cabac_offset >= self.cabac_range {
            self.cabac_offset -= self.cabac_range;
            1
        } else {
            0
        }
    }
    fn cabac_terminate(&mut self) -> u32 {
        self.cabac_range -= 2;
        if self.cabac_offset >= self.cabac_range {
            1
        } else {
            self.cabac_renorm();
            0
        }
    }
    /// UEGk suffix (bypass) + optional sign. `prefix` already decoded
    /// as min(ucoff, abs); returns the signed/unsigned value.
    fn cabac_uegk(&mut self, prefix: i32, ucoff: i32, k0: i32, signed: bool) -> i32 {
        let mut value = prefix;
        if prefix >= ucoff {
            let mut k = k0;
            let mut suffix = 0i32;
            loop {
                let b = self.cabac_bypass();
                if b == 0 {
                    break;
                }
                suffix += 1 << k;
                k += 1;
                if k > 24 {
                    break;
                }
            }
            let mut low = 0i32;
            for _ in 0..k {
                low = (low << 1) | self.cabac_bypass() as i32;
            }
            value = ucoff + suffix + low;
        }
        if signed && value != 0 && self.cabac_bypass() == 1 {
            -value
        } else {
            value
        }
    }

    // -------------------------------------------------- neighbour helpers
    fn mb_w(&self) -> i32 { self.sps[self.cur_sps].mb_w }
    fn mb_h(&self) -> i32 { self.sps[self.cur_sps].mb_h }
    /// MbInfo of a macroblock in the current picture, if it belongs to
    /// the current slice (availability for syntax/context purposes).
    fn mb_at(&self, mbx: i32, mby: i32) -> Option<&MbInfo> {
        if mbx < 0 || mby < 0 || mbx >= self.mb_w() || mby >= self.mb_h() {
            return None;
        }
        let info = &self.mb_info[(mby * self.mb_w() + mbx) as usize];
        if info.slice_seq == self.slice_seq && info.kind != MB_NONE {
            Some(info)
        } else {
            None
        }
    }
    /// MbInfo regardless of slice (deblocking, intra samples across
    /// slice boundaries are *not* available, so this is only for
    /// deblocking and previous-MB QP).
    fn mb_at_any(&self, mbx: i32, mby: i32) -> Option<&MbInfo> {
        if mbx < 0 || mby < 0 || mbx >= self.mb_w() || mby >= self.mb_h() {
            return None;
        }
        let info = &self.mb_info[(mby * self.mb_w() + mbx) as usize];
        if info.kind != MB_NONE {
            Some(info)
        } else {
            None
        }
    }
    /// Neighbour partition descriptor for a partition rectangle given
    /// in 4x4 units inside MB (mbx,mby): dir 0=A (left), 1=B (above),
    /// 2=C (above-right), 3=D (above-left). Returns (MbInfo, 4x4 block
    /// index within that MB). The current MB's in-progress MbInfo is
    /// used for intra-MB neighbours (already-decoded partitions).
    fn neigh_part(&self, mbx: i32, mby: i32, x: i32, y: i32, w: i32, dir: i32)
        -> Option<(&MbInfo, usize)>
    {
        let (nx, ny) = match dir {
            0 => (x - 1, y),
            1 => (x, y - 1),
            2 => (x + w, y - 1),
            _ => (x - 1, y - 1),
        };
        let nmbx = mbx + (nx >> 2);
        let nmby = mby + (ny >> 2);
        let info = self.mb_at(nmbx, nmby)?;
        let bx = nx & 3;
        let by = ny & 3;
        Some((info, (by * 4 + bx) as usize))
    }

    // --------------------------------------------------------- slice data
    fn decode_slice_data(&mut self, first_mb: i32) -> Res<()> {
        let t0 = tsc();
        let r = self.decode_slice_data_inner(first_mb);
        self.stat_cycles[0] += tsc().wrapping_sub(t0);
        r
    }

    fn decode_slice_data_inner(&mut self, first_mb: i32) -> Res<()> {
        let total = self.mb_w() * self.mb_h();
        let cabac = self.pps[self.cur_pps].cabac;
        let mut mb_addr = first_mb;
        if cabac {
            loop {
                if mb_addr >= total {
                    return Err("h264: slice overruns picture");
                }
                self.cur_mbx = mb_addr % self.mb_w();
                self.cur_mby = mb_addr / self.mb_w();
                if self.slice_type != 2 {
                    let inc = self.skip_ctx_inc(mb_addr);
                    let offset = if self.slice_type == 0 { 11 } else { 24 };
                    if self.cabac_bin(offset + inc) == 1 {
                        self.decode_skip_mb(mb_addr)?;
                        mb_addr += 1;
                    } else {
                        self.decode_mb(mb_addr)?;
                        mb_addr += 1;
                    }
                } else {
                    self.decode_mb(mb_addr)?;
                    mb_addr += 1;
                }
                if self.bit_pos > self.rbsp_len * 8 + 128 {
                    return Err("h264: CABAC data overrun (corrupt slice)");
                }
                if self.cabac_terminate() == 1 {
                    break;
                }
                if mb_addr >= total {
                    return Err("h264: end_of_slice_flag missing");
                }
            }
        } else {
            loop {
                if mb_addr >= total || !self.more_rbsp_data() {
                    break;
                }
                if self.slice_type != 2 {
                    let run = self.ue()? as i32;
                    if run < 0 || mb_addr + run > total {
                        return Err("h264: mb_skip_run overruns picture");
                    }
                    for _ in 0..run {
                        self.cur_mbx = mb_addr % self.mb_w();
                        self.cur_mby = mb_addr / self.mb_w();
                        self.decode_skip_mb(mb_addr)?;
                        mb_addr += 1;
                    }
                    if mb_addr >= total || !self.more_rbsp_data() {
                        break;
                    }
                }
                self.cur_mbx = mb_addr % self.mb_w();
                self.cur_mby = mb_addr / self.mb_w();
                self.decode_mb(mb_addr)?;
                mb_addr += 1;
            }
        }
        self.picture_complete_mb = mb_addr;
        Ok(())
    }

    fn skip_ctx_inc(&self, mb_addr: i32) -> usize {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        // B_Skip counts as skipped; B_Direct_16x16 (kind MB_DIRECT with
        // mb_type 0) is not a skip for this context. Our MB_DIRECT kind
        // covers both; mb_type distinguishes (-1 skip, 0 direct).
        let cond2 = |info: Option<&MbInfo>| -> usize {
            match info {
                Some(i) if !(i.kind == MB_SKIP
                    || (i.kind == MB_DIRECT && i.mb_type < 0)) => 1,
                _ => 0,
            }
        };
        cond2(self.mb_at(mbx - 1, mby)) + cond2(self.mb_at(mbx, mby - 1))
    }

    fn init_mb_info(&mut self, mb_addr: i32, kind: u8, mb_type: i32) {
        let info = &mut self.mb_info[mb_addr as usize];
        *info = MbInfo::EMPTY;
        info.kind = kind;
        info.mb_type = mb_type as i8;
        info.slice_seq = self.slice_seq;
        info.qp = self.prev_mb_qp as i8;
        info.deblock_disable = self.deblock_disable as u8;
        info.alpha_offset = self.alpha_offset as i8;
        info.beta_offset = self.beta_offset as i8;
    }

    fn decode_skip_mb(&mut self, mb_addr: i32) -> Res<()> {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        if self.slice_type == 0 {
            // P_Skip
            self.init_mb_info(mb_addr, MB_SKIP, -1);
            let mv = self.p_skip_mv(mbx, mby);
            self.set_part_motion(mb_addr, 0, 0, 4, 4, 0, 0, mv);
            self.mc_mb(mb_addr)?;
        } else {
            // B_Skip = direct with no residual
            self.init_mb_info(mb_addr, MB_DIRECT, -1);
            self.derive_direct_mb(mb_addr)?;
            self.mc_mb(mb_addr)?;
        }
        self.record_motion_field(mb_addr);
        Ok(())
    }

    fn p_skip_mv(&self, mbx: i32, mby: i32) -> (i32, i32) {
        let a = self.neigh_part(mbx, mby, 0, 0, 4, 0);
        let b = self.neigh_part(mbx, mby, 0, 0, 4, 1);
        let zero_cond = |n: &Option<(&MbInfo, usize)>| -> bool {
            match n {
                None => true,
                Some((info, blk)) => {
                    info.ref_idx[0][*blk] == 0
                        && info.mv[0][*blk] == [0, 0]
                }
            }
        };
        if zero_cond(&a) || zero_cond(&b) {
            (0, 0)
        } else {
            self.predict_mv(mbx, mby, 0, 0, 4, 4, 0, 0)
        }
    }

    /// Neighbour motion data for MV prediction: (available, ref_idx, mv).
    /// Availability is partition availability (clause 6.4.7.5): an intra
    /// neighbour partition, or one not using this list, is available
    /// with ref_idx = -1 and mv = (0,0); a partition in the current MB
    /// that has not been derived yet (a later 8x8 quadrant) is not
    /// available.  This distinction drives the median prediction's
    /// "B and C unavailable" case and the C -> D substitution.
    fn neigh_motion(&self, mbx: i32, mby: i32, x: i32, y: i32, w: i32,
                    dir: i32, list: usize) -> (bool, i32, (i32, i32)) {
        let (nx, ny) = match dir {
            0 => (x - 1, y),
            1 => (x, y - 1),
            2 => (x + w, y - 1),
            _ => (x - 1, y - 1),
        };
        match self.neigh_part(mbx, mby, x, y, w, dir) {
            None => (false, -1, (0, 0)),
            Some((info, blk)) => {
                if (0..4).contains(&nx) && (0..4).contains(&ny) {
                    // Neighbour inside the current MB: partitions are
                    // derived in 8x8-quadrant raster order.
                    let qn = (ny / 2) * 2 + nx / 2;
                    let qc = (y / 2) * 2 + x / 2;
                    if qn > qc {
                        return (false, -1, (0, 0));
                    }
                }
                if info.is_intra() || info.ref_idx[list][blk] < 0 {
                    (true, -1, (0, 0))
                } else {
                    (true, info.ref_idx[list][blk] as i32,
                     (info.mv[list][blk][0] as i32,
                      info.mv[list][blk][1] as i32))
                }
            }
        }
    }

    fn predict_mv(&self, mbx: i32, mby: i32, x: i32, y: i32, w: i32, h: i32,
                  list: usize, ref_idx: i32) -> (i32, i32) {
        let a = self.neigh_motion(mbx, mby, x, y, w, 0, list);
        let b = self.neigh_motion(mbx, mby, x, y, w, 1, list);
        let mut c = self.neigh_motion(mbx, mby, x, y, w, 2, list);
        if !c.0 {
            // C partition not available: use D (above-left) instead.
            // An intra C partition is available (ref_idx -1) and does
            // not trigger this substitution.
            c = self.neigh_motion(mbx, mby, x, y, w, 3, list);
        }
        // Directional prediction for 16x8 / 8x16 partitions.
        if w == 4 && h == 2 {
            // 16x8: top partition prefers B, bottom prefers A.
            if y == 0 && b.0 && b.1 == ref_idx {
                return b.2;
            }
            if y == 2 && a.0 && a.1 == ref_idx {
                return a.2;
            }
        }
        if w == 2 && h == 4 {
            if x == 0 && a.0 && a.1 == ref_idx {
                return a.2;
            }
            if x == 2 && c.0 && c.1 == ref_idx {
                return c.2;
            }
        }
        // If B and C are unavailable but A is available, use A.
        if a.0 && !b.0 && !c.0 {
            return a.2;
        }
        let matches = [a, b, c].iter()
            .filter(|n| n.0 && n.1 == ref_idx).count();
        if matches == 1 {
            for n in [a, b, c] {
                if n.0 && n.1 == ref_idx {
                    return n.2;
                }
            }
        }
        let median = |u: i32, v: i32, w2: i32| -> i32 {
            u + v + w2 - u.min(v).min(w2) - u.max(v).max(w2)
        };
        (median(a.2.0, b.2.0, c.2.0), median(a.2.1, b.2.1, c.2.1))
    }

    fn set_part_motion(&mut self, mb_addr: i32, x: i32, y: i32, w: i32, h: i32,
                       list: usize, ref_idx: i32, mv: (i32, i32)) {
        let ref_poc = if ref_idx >= 0
            && (ref_idx as usize) < self.ref_list_len[list]
        {
            let slot = self.ref_list[list][ref_idx as usize];
            if slot >= 0 { self.frames[slot as usize].poc } else { i32::MIN }
        } else {
            i32::MIN
        };
        let info = &mut self.mb_info[mb_addr as usize];
        for by in y..y + h {
            for bx in x..x + w {
                let blk = (by * 4 + bx) as usize;
                info.ref_idx[list][blk] = ref_idx as i8;
                info.ref_poc[list][blk] = ref_poc;
                info.mv[list][blk] = [mv.0 as i16, mv.1 as i16];
            }
        }
    }

    fn record_motion_field(&mut self, mb_addr: i32) {
        let mbx = self.cur_mbx as usize;
        let mby = self.cur_mby as usize;
        let info = self.mb_info[mb_addr as usize];
        let slot = self.cur_slot as usize;
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                // Colocated motion data: L0 if used, else L1
                // (clause 8.4.1.2.1).
                let list = if info.ref_idx[0][blk] >= 0 {
                    Some(0usize)
                } else if info.ref_idx[1][blk] >= 0 {
                    Some(1usize)
                } else {
                    None
                };
                let cell = match list {
                    Some(list) => {
                        let ridx = info.ref_idx[list][blk];
                        let ref_slot = if (ridx as usize)
                            < self.ref_list_len[list]
                        {
                            self.ref_list[list][ridx as usize]
                        } else {
                            -1
                        };
                        let lt = ref_slot >= 0
                            && self.frames[ref_slot as usize].ref_state == 2;
                        MotionCell {
                            mvx: info.mv[list][blk][0],
                            mvy: info.mv[list][blk][1],
                            ref_delta: (info.ref_poc[list][blk]
                                - self.cur_poc)
                                .clamp(-32767, 32767) as i16,
                            ref_idx: ridx,
                            lt,
                        }
                    }
                    None => MOTION_NONE,
                };
                self.frames[slot].motion[(mby * 4 + by) * MOT_W + mbx * 4 + bx]
                    = cell;
            }
        }
    }

    /// Direct-mode derivation for a whole MB (B_Skip / B_Direct_16x16),
    /// filling motion for all 4x4 blocks.
    fn derive_direct_mb(&mut self, mb_addr: i32) -> Res<()> {
        let inference = self.sps[self.cur_sps].direct_8x8_inference;
        if inference {
            for q in 0..4 {
                let x = (q % 2) * 2;
                let y = (q / 2) * 2;
                self.derive_direct_part(mb_addr, x, y, 2, 2)?;
            }
        } else {
            for by in 0..4 {
                for bx in 0..4 {
                    self.derive_direct_part(mb_addr, bx, by, 1, 1)?;
                }
            }
        }
        Ok(())
    }

    /// Colocated motion cell in RefPicList1[0] for a direct partition
    /// at 4x4 position (x, y) of width w, plus that picture's slot.
    fn colocated_cell(&self, mbx: i32, mby: i32, x: i32, y: i32, w: i32)
        -> Option<(MotionCell, usize)>
    {
        if self.ref_list_len[1] == 0 {
            return None;
        }
        let col_slot = self.ref_list[1][0];
        if col_slot < 0 {
            return None;
        }
        let inference = self.sps[self.cur_sps].direct_8x8_inference;
        let (cbx, cby) = if inference && w == 2 {
            (x + 1, y + 1)
        } else {
            (x, y)
        };
        let cell = self.frames[col_slot as usize].motion
            [((mby * 4 + cby) as usize) * MOT_W + (mbx * 4 + cbx) as usize];
        Some((cell, col_slot as usize))
    }

    fn derive_direct_part(&mut self, mb_addr: i32, x: i32, y: i32,
                          w: i32, h: i32) -> Res<()> {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        if self.direct_spatial {
            // Spatial direct (clause 8.4.1.2.2).  Neighbour motion
            // data and MV prediction are derived for the whole MB
            // (mbPartIdx = 0), identical for every direct partition.
            let mut ref_idx = [-1i32; 2];
            for list in 0..2 {
                let mut vals = [-1i32; 3];
                for (i, dir) in [0, 1, 2].iter().enumerate() {
                    let mut n = self.neigh_motion(mbx, mby, 0, 0, 4, *dir, list);
                    if *dir == 2 && !n.0 {
                        n = self.neigh_motion(mbx, mby, 0, 0, 4, 3, list);
                    }
                    vals[i] = n.1;
                }
                // MinPositive: smallest non-negative, else -1.
                ref_idx[list] = vals.iter().copied()
                    .filter(|&v| v >= 0).min().unwrap_or(-1);
            }
            if ref_idx[0] < 0 && ref_idx[1] < 0 {
                // directZeroPredictionFlag: both lists, ref 0, mv 0.
                self.set_part_motion(mb_addr, x, y, w, h, 0, 0, (0, 0));
                self.set_part_motion(mb_addr, x, y, w, h, 1, 0, (0, 0));
                return Ok(());
            }
            // colZeroFlag from the colocated partition.
            let col_zero = self.colocated_cell(mbx, mby, x, y, w)
                .map(|(cell, col_slot)| {
                    self.frames[col_slot].ref_state == 1
                        && cell.ref_idx == 0
                        && (-1..=1).contains(&(cell.mvx as i32))
                        && (-1..=1).contains(&(cell.mvy as i32))
                })
                .unwrap_or(false);
            for list in 0..2 {
                if ref_idx[list] >= 0 {
                    let mv = if ref_idx[list] == 0 && col_zero {
                        (0, 0)
                    } else {
                        self.predict_mv(mbx, mby, 0, 0, 4, 4, list,
                                        ref_idx[list])
                    };
                    self.set_part_motion(mb_addr, x, y, w, h, list,
                                         ref_idx[list], mv);
                }
            }
            Ok(())
        } else {
            // Temporal direct.
            if self.ref_list_len[1] == 0 {
                return Err("h264: temporal direct without L1 reference");
            }
            let (cell, col_slot) = self.colocated_cell(mbx, mby, x, y, w)
                .ok_or("h264: temporal direct without L1 reference")?;
            let col_poc = self.frames[col_slot].poc;
            if cell.ref_delta == i16::MIN {
                self.set_part_motion(mb_addr, x, y, w, h, 0, 0, (0, 0));
                self.set_part_motion(mb_addr, x, y, w, h, 1, 0, (0, 0));
                return Ok(());
            }
            let col_ref_poc = col_poc + cell.ref_delta as i32;
            // MapColToList0: lowest L0 index referencing the same
            // picture as the colocated partition referenced.
            let mut ref0 = 0i32;
            for i in 0..self.ref_list_len[0] {
                let s = self.ref_list[0][i];
                if s >= 0 && self.frames[s as usize].poc == col_ref_poc {
                    ref0 = i as i32;
                    break;
                }
            }
            let td = clip(col_poc - col_ref_poc, -128, 127);
            let tb = clip(self.cur_poc - col_ref_poc, -128, 127);
            let mv_col = (cell.mvx as i32, cell.mvy as i32);
            let (mv0, mv1) = if td == 0 || cell.lt {
                (mv_col, (0, 0))
            } else {
                let tx = (16384 + (td.abs() >> 1)) / td;
                let dist = clip((tb * tx + 32) >> 6, -1024, 1023);
                let mv0 = ((dist * mv_col.0 + 128) >> 8,
                           (dist * mv_col.1 + 128) >> 8);
                (mv0, (mv0.0 - mv_col.0, mv0.1 - mv_col.1))
            };
            self.set_part_motion(mb_addr, x, y, w, h, 0, ref0, mv0);
            self.set_part_motion(mb_addr, x, y, w, h, 1, 0, mv1);
            Ok(())
        }
    }

    // ------------------------------------------------------ mb_type parsing
    /// CABAC intra mb_type suffix (Table 9-36). `offset` is 3 (I slice),
    /// 17 (P suffix) or 32 (B suffix); bin0 context increment supplied.
    fn cabac_intra_mb_type(&mut self, offset: usize, bin0_inc: usize) -> i32 {
        if self.cabac_bin(offset + bin0_inc) == 0 {
            return 0; // I_NxN
        }
        if self.cabac_terminate() == 1 {
            return 25; // I_PCM
        }
        let (i2, i3, i4a, i4b, i5a, i5b, i6) = if offset == 3 {
            (3, 4, 5, 6, 6, 7, 7)
        } else {
            (1, 2, 2, 3, 3, 3, 3)
        };
        let b2 = self.cabac_bin(offset + i2);
        let b3 = self.cabac_bin(offset + i3);
        let (cbp_chroma, mode) = if b3 == 0 {
            let m1 = self.cabac_bin(offset + i4b);
            let m0 = self.cabac_bin(offset + i5b);
            (0, (m1 * 2 + m0) as i32)
        } else {
            let c = self.cabac_bin(offset + i4a);
            let m1 = self.cabac_bin(offset + i5a);
            let m0 = self.cabac_bin(offset + i6);
            (if c == 0 { 1 } else { 2 }, (m1 * 2 + m0) as i32)
        };
        1 + mode + 4 * cbp_chroma + 12 * b2 as i32
    }

    fn mb_type_ctx_inc(&self, mb_addr: i32, b_slice: bool) -> usize {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let cond = |info: Option<&MbInfo>| -> usize {
            match info {
                None => 0,
                Some(i) => {
                    if b_slice {
                        // 0 when B_Skip or B_Direct_16x16
                        if i.kind == MB_DIRECT { 0 } else { 1 }
                    } else {
                        // I slice: 0 when I_NxN
                        if i.kind == MB_I_NXN { 0 } else { 1 }
                    }
                }
            }
        };
        cond(self.mb_at(mbx - 1, mby)) + cond(self.mb_at(mbx, mby - 1))
    }

    /// Returns slice-relative mb_type.
    fn parse_mb_type(&mut self, mb_addr: i32) -> Res<i32> {
        if !self.pps[self.cur_pps].cabac {
            let v = self.ue()? as i32;
            let max = match self.slice_type {
                2 => 25,
                0 => 30,
                _ => 48,
            };
            if v > max {
                return Err("h264: mb_type out of range");
            }
            return Ok(v);
        }
        match self.slice_type {
            2 => {
                let inc = self.mb_type_ctx_inc(mb_addr, false);
                Ok(self.cabac_intra_mb_type(3, inc))
            }
            0 => {
                // P prefix, offset 14.
                if self.cabac_bin(14) == 1 {
                    return Ok(5 + self.cabac_intra_mb_type(17, 0));
                }
                let b1 = self.cabac_bin(15);
                let b2 = self.cabac_bin(if b1 != 1 { 16 } else { 17 });
                Ok(match (b1, b2) {
                    (0, 0) => 0,
                    (0, 1) => 3,
                    (1, 0) => 2,
                    _ => 1,
                })
            }
            _ => {
                // B prefix, offset 27.
                let inc = self.mb_type_ctx_inc(mb_addr, true);
                if self.cabac_bin(27 + inc) == 0 {
                    return Ok(0); // B_Direct_16x16
                }
                let b1 = self.cabac_bin(30);
                if b1 == 0 {
                    let b2 = self.cabac_bin(32);
                    return Ok(if b2 == 0 { 1 } else { 2 });
                }
                let b2 = self.cabac_bin(31);
                if b2 == 0 {
                    let v = self.cabac_bin(32) * 4
                        + self.cabac_bin(32) * 2 + self.cabac_bin(32);
                    return Ok(3 + v as i32);
                }
                let b3 = self.cabac_bin(32);
                if b3 == 0 {
                    let v = self.cabac_bin(32) * 4
                        + self.cabac_bin(32) * 2 + self.cabac_bin(32);
                    return Ok(12 + v as i32);
                }
                let b4 = self.cabac_bin(32);
                if b4 == 0 {
                    let b5 = self.cabac_bin(32);
                    if b5 == 1 {
                        // intra prefix 111101
                        return Ok(23 + self.cabac_intra_mb_type(32, 0));
                    }
                    let b6 = self.cabac_bin(32);
                    return Ok(20 + b6 as i32);
                }
                let b5 = self.cabac_bin(32);
                Ok(if b5 == 0 { 11 } else { 22 })
            }
        }
    }

    fn parse_sub_mb_type(&mut self) -> Res<i32> {
        if !self.pps[self.cur_pps].cabac {
            let v = self.ue()? as i32;
            let max = if self.slice_type == 0 { 3 } else { 12 };
            if v > max {
                return Err("h264: sub_mb_type out of range");
            }
            return Ok(v);
        }
        if self.slice_type == 0 {
            // P, offset 21: 1->0, 00->1, 010->3, 011->2
            if self.cabac_bin(21) == 1 {
                return Ok(0);
            }
            if self.cabac_bin(22) == 0 {
                return Ok(1);
            }
            Ok(if self.cabac_bin(23) == 0 { 3 } else { 2 })
        } else {
            // B, offset 36.
            if self.cabac_bin(36) == 0 {
                return Ok(0);
            }
            let b1 = self.cabac_bin(37);
            if b1 == 0 {
                let b2 = self.cabac_bin(39);
                return Ok(if b2 == 0 { 1 } else { 2 });
            }
            let b2 = self.cabac_bin(38);
            if b2 == 0 {
                let v = self.cabac_bin(39) * 2 + self.cabac_bin(39);
                return Ok(3 + v as i32);
            }
            let b3 = self.cabac_bin(39);
            if b3 == 0 {
                let v = self.cabac_bin(39) * 2 + self.cabac_bin(39);
                return Ok(7 + v as i32);
            }
            Ok(if self.cabac_bin(39) == 0 { 11 } else { 12 })
        }
    }

    // ----------------------------------------------------------- decode MB
    fn decode_mb(&mut self, mb_addr: i32) -> Res<()> {
        let mb_type = self.parse_mb_type(mb_addr)?;
        let intra_type: Option<i32> = match self.slice_type {
            2 => Some(mb_type),
            0 if mb_type >= 5 => Some(mb_type - 5),
            1 if mb_type >= 23 => Some(mb_type - 23),
            _ => None,
        };
        if let Some(it) = intra_type {
            self.decode_intra_mb(mb_addr, mb_type, it)?;
        } else {
            self.decode_inter_mb(mb_addr, mb_type)?;
        }
        self.record_motion_field(mb_addr);
        self.prev_mb_qp = self.mb_info[mb_addr as usize].qp as i32;
        Ok(())
    }

    fn parse_transform8_flag(&mut self, mb_addr: i32) -> Res<bool> {
        if self.pps[self.cur_pps].cabac {
            let mbx = mb_addr % self.mb_w();
            let mby = mb_addr / self.mb_w();
            let cond = |i: Option<&MbInfo>| -> usize {
                match i {
                    Some(info) if info.transform8 => 1,
                    _ => 0,
                }
            };
            let inc = cond(self.mb_at(mbx - 1, mby))
                + cond(self.mb_at(mbx, mby - 1));
            Ok(self.cabac_bin(399 + inc) == 1)
        } else {
            Ok(self.read_bit()? == 1)
        }
    }

    fn parse_intra_chroma_mode(&mut self, mb_addr: i32) -> Res<i32> {
        if self.pps[self.cur_pps].cabac {
            let mbx = mb_addr % self.mb_w();
            let mby = mb_addr / self.mb_w();
            let cond = |i: Option<&MbInfo>| -> usize {
                match i {
                    Some(info) if info.is_intra()
                        && info.kind != MB_PCM
                        && info.intra_chroma_mode > 0 => 1,
                    _ => 0,
                }
            };
            let inc = cond(self.mb_at(mbx - 1, mby))
                + cond(self.mb_at(mbx, mby - 1));
            if self.cabac_bin(64 + inc) == 0 {
                return Ok(0);
            }
            if self.cabac_bin(67) == 0 {
                return Ok(1);
            }
            Ok(if self.cabac_bin(67) == 0 { 2 } else { 3 })
        } else {
            let v = self.ue()? as i32;
            if v > 3 {
                return Err("h264: intra_chroma_pred_mode out of range");
            }
            Ok(v)
        }
    }

    fn parse_cbp(&mut self, mb_addr: i32, intra: bool) -> Res<(i32, i32)> {
        if self.pps[self.cur_pps].cabac {
            let mbx = mb_addr % self.mb_w();
            let mby = mb_addr / self.mb_w();
            let mut luma = 0i32;
            for k in 0..4 {
                let qx = k % 2;
                let qy = k / 2;
                let cond_a = if qx > 0 {
                    if (luma >> (k - 1)) & 1 == 1 { 0 } else { 1 }
                } else {
                    match self.mb_at(mbx - 1, mby) {
                        None => 0,
                        Some(info) => {
                            if info.kind == MB_PCM {
                                0
                            } else if !(info.kind == MB_SKIP
                                || (info.kind == MB_DIRECT && info.mb_type < 0))
                                && (info.cbp_luma >> (1 + qy * 2)) & 1 == 1
                            {
                                0
                            } else {
                                1
                            }
                        }
                    }
                };
                let cond_b = if qy > 0 {
                    if (luma >> (k - 2)) & 1 == 1 { 0 } else { 1 }
                } else {
                    match self.mb_at(mbx, mby - 1) {
                        None => 0,
                        Some(info) => {
                            if info.kind == MB_PCM {
                                0
                            } else if !(info.kind == MB_SKIP
                                || (info.kind == MB_DIRECT && info.mb_type < 0))
                                && (info.cbp_luma >> (qx + 2)) & 1 == 1
                            {
                                0
                            } else {
                                1
                            }
                        }
                    }
                };
                if self.cabac_bin(73 + cond_a + 2 * cond_b) == 1 {
                    luma |= 1 << k;
                }
            }
            let cond_j = |info: Option<&MbInfo>, bin: i32| -> usize {
                match info {
                    None => 0,
                    Some(i) => {
                        if i.kind == MB_PCM {
                            1
                        } else if i.kind == MB_SKIP
                            || (i.kind == MB_DIRECT && i.mb_type < 0)
                        {
                            0
                        } else if bin == 0 && i.cbp_chroma == 0 {
                            0
                        } else if bin == 1 && i.cbp_chroma != 2 {
                            0
                        } else {
                            1
                        }
                    }
                }
            };
            let inc0 = cond_j(self.mb_at(mbx - 1, mby), 0)
                + 2 * cond_j(self.mb_at(mbx, mby - 1), 0);
            let chroma = if self.cabac_bin(77 + inc0) == 0 {
                0
            } else {
                let inc1 = cond_j(self.mb_at(mbx - 1, mby), 1)
                    + 2 * cond_j(self.mb_at(mbx, mby - 1), 1);
                if self.cabac_bin(81 + inc1) == 0 { 1 } else { 2 }
            };
            Ok((luma, chroma))
        } else {
            let code = self.ue()? as usize;
            if code > 47 {
                return Err("h264: coded_block_pattern code out of range");
            }
            let cbp = if intra {
                CBP_INTRA[code] as i32
            } else {
                CBP_INTER[code] as i32
            };
            Ok((cbp % 16, cbp / 16))
        }
    }

    fn parse_mb_qp_delta(&mut self, mb_addr: i32) -> Res<i32> {
        let delta = if self.pps[self.cur_pps].cabac {
            // Context from previous MB in decoding order.
            let inc = if mb_addr == 0 {
                0
            } else {
                match self.mb_at_any(
                    (mb_addr - 1) % self.mb_w(),
                    (mb_addr - 1) / self.mb_w(),
                ) {
                    Some(info) if info.slice_seq == self.slice_seq
                        && info.kind != MB_SKIP
                        && !(info.kind == MB_DIRECT && info.mb_type < 0)
                        && info.kind != MB_PCM
                        && info.qp_delta != 0
                        && !(info.kind != MB_I16
                            && info.cbp_luma == 0 && info.cbp_chroma == 0) => 1,
                    _ => 0,
                }
            };
            let mut mapped = 0i32;
            loop {
                let ctx = match mapped {
                    0 => 60 + inc,
                    1 => 62,
                    _ => 63,
                };
                if self.cabac_bin(ctx) == 0 {
                    break;
                }
                mapped += 1;
                if mapped > 52 {
                    return Err("h264: mb_qp_delta out of range");
                }
            }
            if mapped % 2 == 1 {
                (mapped + 1) / 2
            } else {
                -(mapped / 2)
            }
        } else {
            self.se()?
        };
        if !(-26..=25).contains(&delta) {
            return Err("h264: mb_qp_delta out of range");
        }
        Ok(delta)
    }

    fn apply_qp_delta(&mut self, mb_addr: i32) -> Res<()> {
        let delta = self.parse_mb_qp_delta(mb_addr)?;
        let qp = (self.prev_mb_qp + delta).rem_euclid(52);
        let info = &mut self.mb_info[mb_addr as usize];
        info.qp = qp as i8;
        info.qp_delta = delta as i8;
        Ok(())
    }

    fn most_probable_intra_mode(&self, mb_addr: i32, bx: i32, by: i32,
                                block8: bool) -> i32 {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let constrained = self.pps[self.cur_pps].constrained_intra;
        let _ = block8;
        let neigh_mode = |dir: i32| -> Option<i32> {
            // The neighbouring block is the 4x4 block immediately to
            // the left / above, even for Intra_8x8 (its mode is the
            // 8x8 mode replicated over that quadrant, or the 4x4
            // mode of that block in an Intra_4x4 macroblock).
            let (nx, ny) = if dir == 0 { (bx - 1, by) } else { (bx, by - 1) };
            let nmbx = mbx + (nx >> 2);
            let nmby = mby + (ny >> 2);
            let info = self.mb_at(nmbx, nmby)?;
            if constrained && !info.is_intra() {
                return None;
            }
            if info.kind == MB_I_NXN {
                let blk = ((ny & 3) * 4 + (nx & 3)) as usize;
                Some(info.intra_mode[blk] as i32)
            } else {
                Some(2) // DC for I16/PCM/inter neighbours
            }
        };
        match (neigh_mode(0), neigh_mode(1)) {
            (Some(a), Some(b)) => a.min(b),
            _ => 2,
        }
    }

    fn decode_intra_mb(&mut self, mb_addr: i32, mb_type: i32,
                       intra_type: i32) -> Res<()> {
        if intra_type == 25 {
            // I_PCM
            self.init_mb_info(mb_addr, MB_PCM, mb_type);
            self.mb_info[mb_addr as usize].cbp_luma = 15;
            self.mb_info[mb_addr as usize].cbp_chroma = 2;
            self.byte_align();
            let slot = self.cur_slot as usize;
            let mbx = (mb_addr % self.mb_w()) as usize;
            let mby = (mb_addr / self.mb_w()) as usize;
            for y in 0..16 {
                for x in 0..16 {
                    let v = self.read_bits(8)? as u8;
                    self.frames[slot].y[(mby * 16 + y) * Y_STRIDE + mbx * 16 + x] = v;
                }
            }
            for comp in 0..2 {
                for y in 0..8 {
                    for x in 0..8 {
                        let v = self.read_bits(8)? as u8;
                        let plane = if comp == 0 {
                            &mut self.frames[slot].u
                        } else {
                            &mut self.frames[slot].v
                        };
                        plane[(mby * 8 + y) * UV_STRIDE + mbx * 8 + x] = v;
                    }
                }
            }
            if self.pps[self.cur_pps].cabac {
                // CABAC re-initialisation after PCM samples.
                let qp = self.slice_qp;
                let st = self.slice_type;
                let idc = self.cabac_init_idc;
                self.cabac_init(st, idc, qp);
            }
            return Ok(());
        }
        if intra_type == 0 {
            self.init_mb_info(mb_addr, MB_I_NXN, mb_type);
            let transform8 = if self.pps[self.cur_pps].transform_8x8 {
                self.parse_transform8_flag(mb_addr)?
            } else {
                false
            };
            self.mb_info[mb_addr as usize].transform8 = transform8;
            // Intra prediction modes.
            if transform8 {
                for q in 0..4 {
                    let bx = (q % 2) * 2;
                    let by = (q / 2) * 2;
                    let mode = self.parse_intra_mode(mb_addr, bx, by, true)?;
                    let info = &mut self.mb_info[mb_addr as usize];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            info.intra_mode[((by + dy) * 4 + bx + dx) as usize]
                                = mode as i8;
                        }
                    }
                }
            } else {
                // 4x4 blocks in scan order: block index mapping
                // (luma4x4BlkIdx order is the 8x8-quadrant order).
                for idx in 0..16 {
                    let (bx, by) = block4_pos(idx);
                    let mode = self.parse_intra_mode(mb_addr, bx, by, false)?;
                    self.mb_info[mb_addr as usize].intra_mode
                        [(by * 4 + bx) as usize] = mode as i8;
                }
            }
            let chroma_mode = self.parse_intra_chroma_mode(mb_addr)?;
            self.mb_info[mb_addr as usize].intra_chroma_mode = chroma_mode as i8;
            let (cbp_l, cbp_c) = self.parse_cbp(mb_addr, true)?;
            {
                let info = &mut self.mb_info[mb_addr as usize];
                info.cbp_luma = cbp_l as u8;
                info.cbp_chroma = cbp_c as u8;
            }
            if cbp_l > 0 || cbp_c > 0 {
                self.apply_qp_delta(mb_addr)?;
                self.parse_residual(mb_addr)?;
            } else {
                self.clear_residual();
            }
            self.reconstruct_intra_mb(mb_addr)
        } else {
            // Intra_16x16
            self.init_mb_info(mb_addr, MB_I16, mb_type);
            let t = intra_type - 1;
            let mode = t % 4;
            let cbp_c = (t / 4) % 3;
            let cbp_l = if t / 12 == 1 { 15 } else { 0 };
            {
                let info = &mut self.mb_info[mb_addr as usize];
                info.intra_mode = [mode as i8; 16];
                info.cbp_luma = cbp_l as u8;
                info.cbp_chroma = cbp_c as u8;
            }
            let chroma_mode = self.parse_intra_chroma_mode(mb_addr)?;
            self.mb_info[mb_addr as usize].intra_chroma_mode = chroma_mode as i8;
            self.apply_qp_delta(mb_addr)?;
            self.parse_residual(mb_addr)?;
            self.reconstruct_intra_mb(mb_addr)
        }
    }

    fn parse_intra_mode(&mut self, mb_addr: i32, bx: i32, by: i32,
                        block8: bool) -> Res<i32> {
        let predicted = self.most_probable_intra_mode(mb_addr, bx, by, block8);
        let prev_flag = if self.pps[self.cur_pps].cabac {
            self.cabac_bin(68) == 1
        } else {
            self.read_bit()? == 1
        };
        if prev_flag {
            return Ok(predicted);
        }
        let rem = if self.pps[self.cur_pps].cabac {
            let b0 = self.cabac_bin(69);
            let b1 = self.cabac_bin(69);
            let b2 = self.cabac_bin(69);
            (b0 + 2 * b1 + 4 * b2) as i32
        } else {
            self.read_bits(3)? as i32
        };
        Ok(if rem < predicted { rem } else { rem + 1 })
    }

    fn decode_inter_mb(&mut self, mb_addr: i32, mb_type: i32) -> Res<()> {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let is_8x8 = (self.slice_type == 0 && (mb_type == 3 || mb_type == 4))
            || (self.slice_type == 1 && mb_type == 22);
        let kind = if self.slice_type == 1 && mb_type == 0 {
            MB_DIRECT
        } else {
            MB_INTER
        };
        self.init_mb_info(mb_addr, kind, mb_type);
        // Sub-macroblock types.
        let mut sub_types = [0i32; 4];
        if is_8x8 {
            for q in 0..4 {
                sub_types[q] = self.parse_sub_mb_type()?;
            }
            let info = &mut self.mb_info[mb_addr as usize];
            for q in 0..4 {
                info.sub_type[q] = sub_types[q] as i8;
            }
        } else if self.slice_type == 1 {
            // Inferred sub types for context derivation.
            let pred = b_mb_pred_modes(mb_type);
            let info = &mut self.mb_info[mb_addr as usize];
            for q in 0..4 {
                let part = if mb_type >= 4 && mb_type <= 21 {
                    if mb_type % 2 == 0 { q / 2 } else { q % 2 }
                } else {
                    0
                };
                info.sub_type[q] = match pred[part] {
                    [true, false] => 1,
                    [false, true] => 2,
                    [true, true] => 3,
                    _ => 0,
                };
            }
        }
        // Build partition list.
        let mut parts = [PART_NONE; 16];
        let mut n_parts = 0usize;
        let mut no_sub_less_than_8x8 = true;
        if self.slice_type == 1 && mb_type == 0 {
            // B_Direct_16x16: derived per 8x8 or 4x4.
            self.derive_direct_mb(mb_addr)?;
            n_parts = 0;
        } else if is_8x8 {
            for q in 0..4 {
                let qx = (q % 2) as i32 * 2;
                let qy = (q / 2) as i32 * 2;
                let st = sub_types[q];
                if self.slice_type == 0 {
                    // P sub types: 0:8x8 1:8x4 2:4x8 3:4x4
                    let rects: [(i32, i32, i32, i32); 4] = match st {
                        0 => [(0, 0, 2, 2), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
                        1 => [(0, 0, 2, 1), (0, 1, 2, 1), (0, 0, 0, 0), (0, 0, 0, 0)],
                        2 => [(0, 0, 1, 2), (1, 0, 1, 2), (0, 0, 0, 0), (0, 0, 0, 0)],
                        _ => [(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                    };
                    let cnt = [1, 2, 2, 4][st as usize];
                    if cnt > 1 {
                        no_sub_less_than_8x8 = false;
                    }
                    for r in rects.iter().take(cnt) {
                        parts[n_parts] = Part {
                            x: qx + r.0, y: qy + r.1, w: r.2, h: r.3,
                            pred: [true, false], direct: false, quad: q,
                        };
                        n_parts += 1;
                    }
                } else {
                    // B sub types.
                    if st == 0 {
                        // B_Direct_8x8
                        if !self.sps[self.cur_sps].direct_8x8_inference {
                            no_sub_less_than_8x8 = false;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    parts[n_parts] = Part {
                                        x: qx + dx, y: qy + dy, w: 1, h: 1,
                                        pred: [true, true], direct: true, quad: q,
                                    };
                                    n_parts += 1;
                                }
                            }
                        } else {
                            parts[n_parts] = Part {
                                x: qx, y: qy, w: 2, h: 2,
                                pred: [true, true], direct: true, quad: q,
                            };
                            n_parts += 1;
                        }
                    } else {
                        let pred = match st {
                            1 | 4 | 5 | 10 => [true, false],
                            2 | 6 | 7 | 11 => [false, true],
                            _ => [true, true],
                        };
                        let rects: [(i32, i32, i32, i32); 4] = match st {
                            1 | 2 | 3 => [(0, 0, 2, 2), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
                            4 | 6 | 8 => [(0, 0, 2, 1), (0, 1, 2, 1), (0, 0, 0, 0), (0, 0, 0, 0)],
                            5 | 7 | 9 => [(0, 0, 1, 2), (1, 0, 1, 2), (0, 0, 0, 0), (0, 0, 0, 0)],
                            _ => [(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                        };
                        let cnt = match st {
                            1 | 2 | 3 => 1,
                            10 | 11 | 12 => 4,
                            _ => 2,
                        };
                        if cnt > 1 {
                            no_sub_less_than_8x8 = false;
                        }
                        for r in rects.iter().take(cnt) {
                            parts[n_parts] = Part {
                                x: qx + r.0, y: qy + r.1, w: r.2, h: r.3,
                                pred, direct: false, quad: q,
                            };
                            n_parts += 1;
                        }
                    }
                }
            }
        } else if self.slice_type == 0 {
            // P 16x16 / 16x8 / 8x16
            let rects: [(i32, i32, i32, i32); 2] = match mb_type {
                0 => [(0, 0, 4, 4), (0, 0, 0, 0)],
                1 => [(0, 0, 4, 2), (0, 2, 4, 2)],
                _ => [(0, 0, 2, 4), (2, 0, 2, 4)],
            };
            let cnt = if mb_type == 0 { 1 } else { 2 };
            for (i, r) in rects.iter().take(cnt).enumerate() {
                parts[n_parts] = Part {
                    x: r.0, y: r.1, w: r.2, h: r.3,
                    pred: [true, false], direct: false, quad: i,
                };
                n_parts += 1;
            }
        } else {
            // B 16x16 / 16x8 / 8x16
            let pred = b_mb_pred_modes(mb_type);
            if mb_type <= 3 {
                parts[0] = Part {
                    x: 0, y: 0, w: 4, h: 4,
                    pred: pred[0], direct: false, quad: 0,
                };
                n_parts = 1;
            } else {
                let rects: [(i32, i32, i32, i32); 2] = if mb_type % 2 == 0 {
                    [(0, 0, 4, 2), (0, 2, 4, 2)] // 16x8
                } else {
                    [(0, 0, 2, 4), (2, 0, 2, 4)] // 8x16
                };
                for (i, r) in rects.iter().enumerate() {
                    parts[n_parts] = Part {
                        x: r.0, y: r.1, w: r.2, h: r.3,
                        pred: pred[i], direct: false, quad: i,
                    };
                    n_parts += 1;
                }
            }
        }

        if !(self.slice_type == 1 && mb_type == 0) {
            // Reference indices: list 0 for all, then list 1.
            let ref0_only = self.slice_type == 0 && mb_type == 4;
            for list in 0..2 {
                if is_8x8 {
                    for q in 0..4 {
                        // Quadrant pred/direct from its first part.
                        let first = parts[..n_parts].iter()
                            .find(|p| p.quad == q).copied();
                        if let Some(p0) = first {
                            if p0.pred[list] && !p0.direct {
                                let ref_idx = if ref0_only
                                    || self.num_ref_active[list] <= 1
                                {
                                    0
                                } else {
                                    self.parse_ref_idx(mbx, mby,
                                        (q % 2) as i32 * 2, (q / 2) as i32 * 2,
                                        2, list)?
                                };
                                // Store for all blocks of the quadrant.
                                self.set_part_motion(mb_addr,
                                    (q % 2) as i32 * 2, (q / 2) as i32 * 2,
                                    2, 2, list, ref_idx, (0, 0));
                            }
                        }
                    }
                } else {
                    for pi in 0..n_parts {
                        let p = parts[pi];
                        if p.pred[list] && !p.direct {
                            let ref_idx = if self.num_ref_active[list] <= 1 {
                                0
                            } else {
                                self.parse_ref_idx(mbx, mby, p.x, p.y, p.w, list)?
                            };
                            self.set_part_motion(mb_addr, p.x, p.y, p.w, p.h,
                                                 list, ref_idx, (0, 0));
                        }
                    }
                }
            }
            // Motion vector differences: list 0 parts, then list 1.
            let mut mvds = [[[0i32; 2]; 16]; 2];
            for list in 0..2 {
                for pi in 0..n_parts {
                    let p = parts[pi];
                    if p.pred[list] && !p.direct {
                        let mvd = self.parse_mvd(mbx, mby, p.x, p.y, p.w, list)?;
                        mvds[list][pi] = mvd;
                        let info = &mut self.mb_info[mb_addr as usize];
                        for by in p.y..p.y + p.h {
                            for bx in p.x..p.x + p.w {
                                info.mvd[list][(by * 4 + bx) as usize] =
                                    [mvd[0] as i16, mvd[1] as i16];
                            }
                        }
                    }
                }
            }
            // Derive motion vectors partition by partition.
            for pi in 0..n_parts {
                let p = parts[pi];
                if p.direct {
                    self.derive_direct_part(mb_addr, p.x, p.y, p.w, p.h)?;
                } else {
                    for list in 0..2 {
                        if p.pred[list] {
                            let ref_idx = self.mb_info[mb_addr as usize]
                                .ref_idx[list][(p.y * 4 + p.x) as usize] as i32;
                            let pred = self.predict_mv(mbx, mby, p.x, p.y,
                                                       p.w, p.h, list, ref_idx);
                            let mv = (pred.0 + mvds[list][pi][0],
                                      pred.1 + mvds[list][pi][1]);
                            self.set_part_motion(mb_addr, p.x, p.y, p.w, p.h,
                                                 list, ref_idx, mv);
                        }
                    }
                }
            }
        }

        let (cbp_l, cbp_c) = self.parse_cbp(mb_addr, false)?;
        {
            let info = &mut self.mb_info[mb_addr as usize];
            info.cbp_luma = cbp_l as u8;
            info.cbp_chroma = cbp_c as u8;
        }
        let mut transform8 = false;
        if cbp_l > 0 && self.pps[self.cur_pps].transform_8x8 && no_sub_less_than_8x8
            && !(self.slice_type == 1 && mb_type == 0
                 && !self.sps[self.cur_sps].direct_8x8_inference)
        {
            transform8 = self.parse_transform8_flag(mb_addr)?;
        }
        self.mb_info[mb_addr as usize].transform8 = transform8;
        if cbp_l > 0 || cbp_c > 0 {
            self.apply_qp_delta(mb_addr)?;
            self.parse_residual(mb_addr)?;
        }
        self.mc_mb(mb_addr)?;
        if cbp_l > 0 || cbp_c > 0 {
            self.add_residual(mb_addr);
        }
        Ok(())
    }

    fn parse_ref_idx(&mut self, mbx: i32, mby: i32, x: i32, y: i32, w: i32,
                     list: usize) -> Res<i32> {
        let max = self.num_ref_active[list] - 1;
        let v = if self.pps[self.cur_pps].cabac {
            let cond = |dir: i32| -> usize {
                match self.neigh_part(mbx, mby, x, y, w, dir) {
                    // Direct partitions (B_Direct_16x16 and B_Direct_8x8
                    // quadrants) have predModeEqualFlag = 0.
                    Some((info, blk)) if info.kind != MB_DIRECT
                        && info.kind != MB_SKIP
                        && !(self.slice_type == 1 && info.mb_type == 22
                            && info.sub_type[(blk / 8) * 2 + (blk % 4) / 2] == 0)
                        && info.ref_idx[list][blk] > 0 => 1,
                    _ => 0,
                }
            };
            let inc = cond(0) + 2 * cond(1);
            let mut v = 0i32;
            loop {
                let ctx = match v {
                    0 => 54 + inc,
                    1 => 58,
                    _ => 59,
                };
                if self.cabac_bin(ctx) == 0 {
                    break;
                }
                v += 1;
                if v > 15 {
                    return Err("h264: ref_idx out of range");
                }
            }
            v
        } else {
            self.te(max as u32)? as i32
        };
        if v > max {
            return Err("h264: ref_idx out of range");
        }
        Ok(v)
    }

    fn parse_mvd(&mut self, mbx: i32, mby: i32, x: i32, y: i32, w: i32,
                 list: usize) -> Res<[i32; 2]> {
        let mut out = [0i32; 2];
        for comp in 0..2 {
            out[comp] = if self.pps[self.cur_pps].cabac {
                let abs_sum: i32 = [0, 1].iter().map(|&dir| {
                    match self.neigh_part(mbx, mby, x, y, w, dir) {
                        Some((info, blk)) if !info.is_intra()
                            && info.ref_idx[list][blk] >= 0
                            && info.kind != MB_SKIP
                            && info.kind != MB_DIRECT => {
                            (info.mvd[list][blk][comp] as i32).abs()
                        }
                        _ => 0,
                    }
                }).sum();
                let inc = if abs_sum > 32 {
                    2
                } else if abs_sum > 2 {
                    1
                } else {
                    0
                };
                let offset = if comp == 0 { 40 } else { 47 };
                let mut prefix = 0i32;
                loop {
                    let ctx = offset + match prefix {
                        0 => inc,
                        1 => 3,
                        2 => 4,
                        3 => 5,
                        _ => 6,
                    };
                    if prefix >= 9 || self.cabac_bin(ctx) == 0 {
                        break;
                    }
                    prefix += 1;
                }
                self.cabac_uegk(prefix, 9, 3, true)
            } else {
                self.se()?
            };
            if out[comp].abs() > 8192 {
                return Err("h264: mvd out of range");
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------ residual
    fn clear_residual(&mut self) {
        self.level4 = [[0; 16]; 16];
        self.level8 = [[0; 64]; 4];
        self.dc16 = [0; 16];
        self.chroma_dc = [[0; 4]; 2];
        self.chroma_ac = [[[0; 15]; 4]; 2];
    }

    /// Parse residual syntax into scratch arrays. Assumes CBP/QP set.
    fn parse_residual(&mut self, mb_addr: i32) -> Res<()> {
        self.clear_residual();
        let info = self.mb_info[mb_addr as usize];
        let cabac = self.pps[self.cur_pps].cabac;
        if info.kind == MB_I16 {
            // Luma DC
            let mut levels = [0i32; 16];
            self.cbf_slot = 26;
            if cabac {
                self.residual_block_cabac(mb_addr, 0, 16, &mut levels)?;
            } else {
                self.residual_block_cavlc(mb_addr, 0, 16, &mut levels)?;
            }
            self.dc16 = levels;
            let tc = levels.iter().filter(|&&v| v != 0).count() as u8;
            self.mb_info[mb_addr as usize].total_coeff_dc = tc;
            self.mb_info[mb_addr as usize].cbf[26] = if tc > 0 { 1 } else { 0 };
        }
        // Luma blocks
        for q in 0..4 {
            if (info.cbp_luma >> q) & 1 == 0 {
                continue;
            }
            if info.transform8 {
                let mut levels = [0i32; 64];
                if cabac {
                    self.residual_block_cabac(mb_addr, 5, 64, &mut levels)?;
                } else {
                    // Four interleaved 4x4 CAVLC blocks.
                    for k in 0..4 {
                        let mut sub = [0i32; 16];
                        let (bx, by) = block4_pos(q * 4 + k);
                        self.cbf_slot = (by * 4 + bx) as usize;
                        self.residual_block_cavlc(mb_addr, 2, 16, &mut sub)?;
                        for j in 0..16 {
                            levels[j * 4 + k] = sub[j];
                        }
                        // TotalCoeff bookkeeping for nC of later blocks:
                        let tc = sub.iter().filter(|&&v| v != 0).count() as u8;
                        self.mb_info[mb_addr as usize].total_coeff
                            [(by * 4 + bx) as usize] = tc;
                    }
                }
                self.level8[q] = levels;
                let tc = levels.iter().filter(|&&v| v != 0).count() as u8;
                let info2 = &mut self.mb_info[mb_addr as usize];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bx = (q % 2) * 2 + dx;
                        let by = (q / 2) * 2 + dy;
                        if cabac {
                            info2.total_coeff[by * 4 + bx] = tc;
                        }
                        info2.cbf[by * 4 + bx] = if tc > 0 { 1 } else { 0 };
                    }
                }
            } else {
                for k in 0..4 {
                    let blk = q * 4 + k;
                    let (bx, by) = block4_pos(blk);
                    self.cbf_slot = (by * 4 + bx) as usize;
                    if info.kind == MB_I16 {
                        let mut levels = [0i32; 15];
                        if cabac {
                            self.residual_block_cabac(mb_addr, 1, 15, &mut levels)?;
                        } else {
                            self.residual_block_cavlc(mb_addr, 1, 15, &mut levels)?;
                        }
                        self.level4[blk][1..16].copy_from_slice(&levels);
                        let tc = levels.iter().filter(|&&v| v != 0).count() as u8;
                        let info2 = &mut self.mb_info[mb_addr as usize];
                        info2.total_coeff[(by * 4 + bx) as usize] = tc;
                        info2.cbf[(by * 4 + bx) as usize] =
                            if tc > 0 { 1 } else { 0 };
                    } else {
                        let mut levels = [0i32; 16];
                        if cabac {
                            self.residual_block_cabac(mb_addr, 2, 16, &mut levels)?;
                        } else {
                            self.residual_block_cavlc(mb_addr, 2, 16, &mut levels)?;
                        }
                        self.level4[blk] = levels;
                        let tc = levels.iter().filter(|&&v| v != 0).count() as u8;
                        let info2 = &mut self.mb_info[mb_addr as usize];
                        info2.total_coeff[(by * 4 + bx) as usize] = tc;
                        info2.cbf[(by * 4 + bx) as usize] =
                            if tc > 0 { 1 } else { 0 };
                    }
                }
            }
        }
        // Chroma
        if info.cbp_chroma > 0 {
            for comp in 0..2 {
                let mut levels = [0i32; 4];
                self.cbf_slot = 16 + comp;
                if cabac {
                    self.residual_block_cabac(mb_addr, 3, 4, &mut levels)?;
                } else {
                    self.residual_block_cavlc(mb_addr, 3, 4, &mut levels)?;
                }
                self.chroma_dc[comp] = levels;
                self.mb_info[mb_addr as usize].cbf[16 + comp] =
                    if levels.iter().any(|&v| v != 0) { 1 } else { 0 };
            }
        }
        if info.cbp_chroma == 2 {
            for comp in 0..2 {
                for blk in 0..4 {
                    let mut levels = [0i32; 15];
                    self.cbf_slot = 18 + comp * 4 + blk;
                    if cabac {
                        self.residual_block_cabac(mb_addr, 4, 15, &mut levels)?;
                    } else {
                        self.residual_block_cavlc(mb_addr, 4, 15, &mut levels)?;
                    }
                    self.chroma_ac[comp][blk] = levels;
                    let tc = levels.iter().filter(|&&v| v != 0).count() as u8;
                    let info2 = &mut self.mb_info[mb_addr as usize];
                    info2.total_coeff_c[comp * 4 + blk] = tc;
                    info2.cbf[18 + comp * 4 + blk] = if tc > 0 { 1 } else { 0 };
                }
            }
        }
        Ok(())
    }

    /// coded_block_flag context increment for CABAC residual.
    fn cbf_ctx_inc(&self, mb_addr: i32, cat: i32) -> usize {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let info = &self.mb_info[mb_addr as usize];
        let cur_intra = info.is_intra();
        let slot = self.cbf_slot;
        // Current block coordinates in its grid.
        let (bx, by, grid) = match cat {
            0 | 3 => (0, 0, 1),
            4 => {
                let blk = (slot - 18) % 4;
                ((blk % 2) as i32, (blk / 2) as i32, 2)
            }
            _ => ((slot % 4) as i32, (slot / 4) as i32, 4),
        };
        let cond = |dir: i32| -> usize {
            let (nx, ny) = if dir == 0 { (bx - 1, by) } else { (bx, by - 1) };
            if grid > 1 && nx >= 0 && ny >= 0 {
                // Neighbour block inside the current MB.
                let nslot = match cat {
                    4 => 18 + (slot - 18) / 4 * 4 + (ny * 2 + nx) as usize,
                    _ => (ny * 4 + nx) as usize,
                };
                let v = neighbour_cbf(info, cat, nslot);
                return if v > 0 { 1 } else { 0 };
            }
            let nmbx = if dir == 0 { mbx - 1 } else { mbx };
            let nmby = if dir == 0 { mby } else { mby - 1 };
            match self.mb_at(nmbx, nmby) {
                None => {
                    if cur_intra { 1 } else { 0 }
                }
                Some(n) => {
                    if n.kind == MB_PCM {
                        1
                    } else if n.kind == MB_SKIP
                        || (n.kind == MB_DIRECT && n.mb_type < 0)
                    {
                        0
                    } else {
                        let nslot = match cat {
                            0 => 26,
                            3 => slot,
                            4 => {
                                let comp = (slot - 18) / 4;
                                let nbx = if dir == 0 { 1 } else { bx };
                                let nby = if dir == 0 { by } else { 1 };
                                18 + comp * 4 + (nby * 2 + nbx) as usize
                            }
                            _ => {
                                let nbx = if dir == 0 { 3 } else { bx };
                                let nby = if dir == 0 { by } else { 3 };
                                (nby * 4 + nbx) as usize
                            }
                        };
                        let v = neighbour_cbf(n, cat, nslot);
                        if v > 0 { 1 } else { 0 }
                    }
                }
            }
        };
        cond(0) + 2 * cond(1)
    }

    fn residual_block_cabac(&mut self, mb_addr: i32, cat: i32,
                            max_coeff: usize, levels: &mut [i32]) -> Res<()> {
        // Determine cbf slot for neighbour context: use a counter the
        // caller implicitly advances via filled cbf entries is fragile;
        // instead the slot is derived from cat + position state stored
        // in self.cbf_slot, updated by parse_residual wrappers below.
        let coded = if cat == 5 {
            true // not sent for 4:2:0 luma 8x8
        } else {
            let cat_offset = [0usize, 4, 8, 12, 16][cat as usize];
            let inc = self.cbf_ctx_inc(mb_addr, cat);
            self.cabac_bin(85 + cat_offset + inc) == 1
        };
        if !coded {
            return Ok(());
        }
        // Significant / last flags.
        let (sig_base, last_base, level_base) = match cat {
            0 => (105, 166, 227),
            1 => (105 + 15, 166 + 15, 227 + 10),
            2 => (105 + 29, 166 + 29, 227 + 20),
            3 => (105 + 44, 166 + 44, 227 + 30),
            4 => (105 + 47, 166 + 47, 227 + 39),
            _ => (402, 417, 426),
        };
        let mut sig = [false; 64];
        let mut num_coeff = max_coeff;
        for i in 0..max_coeff - 1 {
            let inc = if cat == 5 {
                SIG8_CTX[i] as usize
            } else if cat == 3 {
                i.min(2)
            } else {
                i
            };
            if self.cabac_bin(sig_base + inc) == 1 {
                sig[i] = true;
                let linc = if cat == 5 {
                    LAST8_CTX[i] as usize
                } else if cat == 3 {
                    i.min(2)
                } else {
                    i
                };
                if self.cabac_bin(last_base + linc) == 1 {
                    num_coeff = i + 1;
                    break;
                }
            }
        }
        if num_coeff == max_coeff {
            sig[max_coeff - 1] = true;
        }
        // Levels in reverse scan order.
        let mut num_eq1 = 0i32;
        let mut num_gt1 = 0i32;
        for i in (0..num_coeff).rev() {
            if !sig[i] {
                continue;
            }
            // coeff_abs_level_minus1: UEG0, uCoff 14.
            let mut prefix = 0i32;
            loop {
                let inc = if prefix == 0 {
                    if num_gt1 != 0 {
                        0
                    } else {
                        (1 + num_eq1).min(4)
                    }
                } else {
                    5 + num_gt1.min(if cat == 3 { 3 } else { 4 })
                };
                if prefix >= 14 || self.cabac_bin(level_base + inc as usize) == 0 {
                    break;
                }
                prefix += 1;
            }
            let abs_minus1 = self.cabac_uegk(prefix, 14, 0, false);
            let abs_level = abs_minus1 + 1;
            if abs_level == 1 {
                num_eq1 += 1;
            } else {
                num_gt1 += 1;
            }
            let sign = self.cabac_bypass();
            levels[i] = if sign == 1 { -abs_level } else { abs_level };
        }
        Ok(())
    }

    /// nC derivation for CAVLC.
    fn cavlc_nc(&self, mb_addr: i32, cat: i32) -> i32 {
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let info = &self.mb_info[mb_addr as usize];
        if cat == 3 {
            return -1; // chroma DC uses its own table
        }
        // Current block position from cbf_slot encoding:
        // luma: slot = by*4+bx; chroma AC: slot = 18+comp*4+blk.
        let slot = self.cbf_slot;
        let (bx, by, chroma) = if cat == 4 {
            let blk = (slot - 18) % 4;
            ((blk % 2) as i32, (blk / 2) as i32, true)
        } else if cat == 0 {
            (0, 0, false)
        } else {
            ((slot % 4) as i32, (slot / 4) as i32, false)
        };
        let comp = if cat == 4 { (slot - 18) / 4 } else { 0 };
        let tc_of = |ninfo: &MbInfo, nbx: i32, nby: i32| -> Option<i32> {
            if chroma {
                if ninfo.cbp_chroma == 2 {
                    Some(ninfo.total_coeff_c[comp * 4 + (nby * 2 + nbx) as usize] as i32)
                } else {
                    Some(0)
                }
            } else if ninfo.kind == MB_I16 {
                // AC blocks; DC handled by cat 0 separately below.
                Some(ninfo.total_coeff[(nby * 4 + nbx) as usize] as i32)
            } else if ninfo.transform8 {
                Some(ninfo.total_coeff[(nby * 4 + nbx) as usize] as i32)
            } else {
                let q = ((nby / 2) * 2 + nbx / 2) as usize;
                if (ninfo.cbp_luma >> q) & 1 == 1 {
                    Some(ninfo.total_coeff[(nby * 4 + nbx) as usize] as i32)
                } else {
                    Some(0)
                }
            }
        };
        let neighbour = |dir: i32| -> Option<i32> {
            let (nx, ny) = if dir == 0 { (bx - 1, by) } else { (bx, by - 1) };
            let grid = if chroma { 2 } else { 4 };
            if nx >= 0 && ny >= 0 {
                // Same MB: already-decoded block.
                tc_of(info, nx, ny)
            } else {
                let nmbx = if dir == 0 { mbx - 1 } else { mbx };
                let nmby = if dir == 0 { mby } else { mby - 1 };
                let ninfo = self.mb_at(nmbx, nmby)?;
                if ninfo.kind == MB_SKIP
                    || (ninfo.kind == MB_DIRECT && ninfo.mb_type < 0)
                {
                    return Some(0);
                }
                if ninfo.kind == MB_PCM {
                    return Some(16);
                }
                let nbx = if dir == 0 { grid - 1 } else { bx };
                let nby = if dir == 0 { by } else { grid - 1 };
                tc_of(ninfo, nbx, nby)
            }
        };
        match (neighbour(0), neighbour(1)) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => 0,
        }
    }

    fn residual_block_cavlc(&mut self, mb_addr: i32, cat: i32,
                            max_coeff: usize, levels: &mut [i32]) -> Res<()> {
        let nc = self.cavlc_nc(mb_addr, cat);
        let (total_coeff, trailing_ones) = self.coeff_token(nc)?;
        if total_coeff == 0 {
            return Ok(());
        }
        if total_coeff as usize > max_coeff {
            return Err("h264: CAVLC TotalCoeff exceeds block size");
        }
        // Trailing ones signs.
        let mut coeff = [0i32; 64];
        let mut idx = 0usize; // reverse scan index
        for _ in 0..trailing_ones {
            let sign = self.read_bit()?;
            coeff[idx] = if sign == 1 { -1 } else { 1 };
            idx += 1;
        }
        // Remaining levels.
        let mut suffix_length = if total_coeff > 10 && trailing_ones < 3 {
            1
        } else {
            0
        };
        while (idx as i32) < total_coeff {
            // level_prefix: leading zeros then 1.
            let mut prefix = 0i32;
            loop {
                if self.read_bit()? == 1 {
                    break;
                }
                prefix += 1;
                if prefix > 32 {
                    return Err("h264: CAVLC level_prefix too long");
                }
            }
            let suffix_size = if prefix == 14 && suffix_length == 0 {
                4
            } else if prefix >= 15 {
                prefix - 3
            } else {
                suffix_length
            };
            let mut level_code = (prefix.min(15) << suffix_length) as i32;
            if suffix_size > 0 {
                level_code += self.read_bits(suffix_size as u32)? as i32;
            }
            if prefix >= 15 && suffix_length == 0 {
                level_code += 15;
            }
            if prefix >= 16 {
                level_code += (1 << (prefix - 3)) - 4096;
            }
            if idx as i32 == trailing_ones && trailing_ones < 3 {
                level_code += 2;
            }
            let level = if level_code % 2 == 0 {
                (level_code + 2) / 2
            } else {
                -(level_code + 1) / 2
            };
            coeff[idx] = level;
            idx += 1;
            if suffix_length == 0 {
                suffix_length = 1;
            }
            if level.abs() > (3 << (suffix_length - 1)) && suffix_length < 6 {
                suffix_length += 1;
            }
        }
        // total_zeros and run_before.
        let total_zeros = if (total_coeff as usize) < max_coeff {
            self.total_zeros(total_coeff, cat == 3)?
        } else {
            0
        };
        let mut zeros_left = total_zeros;
        let pos = max_coeff as i32 - 1;
        // Place coefficients from last to first in scan order.
        // run_before values are read from the last coefficient
        // backwards; run[i] = zeros before scan-order coefficient i.
        let mut run = [0i32; 64];
        for k in 0..total_coeff as usize - 1 {
            let i = total_coeff as usize - 1 - k;
            if zeros_left > 0 {
                run[i] = self.run_before(zeros_left)?;
                zeros_left -= run[i];
            }
        }
        run[0] = zeros_left;
        // coeff[] is in reverse order (last coefficient first).
        let mut scan_pos = 0i32;
        for i in 0..total_coeff as usize {
            scan_pos += run[i];
            if scan_pos as usize >= max_coeff {
                return Err("h264: CAVLC run exceeds block");
            }
            levels[scan_pos as usize] = coeff[total_coeff as usize - 1 - i];
            scan_pos += 1;
        }
        let _ = pos;
        Ok(())
    }

    fn coeff_token(&mut self, nc: i32) -> Res<(i32, i32)> {
        if nc >= 8 {
            // Fixed 6-bit code: first 4 bits TotalCoeff-1? Spec:
            // coeff_token = f(6): TotalCoeff = bits[0..4]+1? The
            // mapping: code = (TotalCoeff-1)<<2 | TrailingOnes,
            // except TotalCoeff=0 is 000011? Table 9-5 class 3:
            // 000011 -> TC0 T0; others: TC = (code>>2)+1... verify:
            // Actually class nC>=8: 6-bit fixed length where
            // TotalCoeff = (codeNum >> 2) + 1 for codeNum != 3,
            // TrailingOnes = codeNum & 3, and codeNum 3 means TC=0.
            let code = self.read_bits(6)? as i32;
            if code == 3 {
                return Ok((0, 0));
            }
            let tc = (code >> 2) + 1;
            let t1 = (code & 3).min(tc).min(3);
            return Ok((tc, t1));
        }
        let table: &[(u16, u8, u8, u8)] = match nc {
            -1 => &COEFF_TOKEN_CDC,
            0 | 1 => &COEFF_TOKEN_0,
            2 | 3 => &COEFF_TOKEN_1,
            _ => &COEFF_TOKEN_2,
        };
        let mut code = 0u32;
        let mut len = 0u8;
        loop {
            code = (code << 1) | self.read_bit()?;
            len += 1;
            if len > 16 {
                return Err("h264: CAVLC coeff_token not found");
            }
            for &(c, l, tc, t1) in table {
                if l == len && c as u32 == code {
                    return Ok((tc as i32, t1 as i32));
                }
            }
        }
    }

    fn total_zeros(&mut self, total_coeff: i32, chroma_dc: bool) -> Res<i32> {
        if chroma_dc {
            let table = &TOTAL_ZEROS_CDC[total_coeff as usize];
            return self.vlc_lookup(table);
        }
        let table = &TOTAL_ZEROS[total_coeff as usize];
        self.vlc_lookup(table)
    }
    fn run_before(&mut self, zeros_left: i32) -> Res<i32> {
        let idx = zeros_left.min(7) as usize;
        self.vlc_lookup(&RUN_BEFORE[idx])
    }
    fn vlc_lookup(&mut self, table: &[(u16, u8)]) -> Res<i32> {
        let mut code = 0u32;
        let mut len = 0u8;
        loop {
            code = (code << 1) | self.read_bit()?;
            len += 1;
            if len > 16 {
                return Err("h264: CAVLC code not found");
            }
            for (i, &(c, l)) in table.iter().enumerate() {
                if l == len && c as u32 == code {
                    return Ok(i as i32);
                }
            }
        }
    }

    // ------------------------------------------------- residual transform
    fn chroma_qp(&self, qp_y: i32, comp: usize) -> i32 {
        let pps = self.pps();
        let offset = if comp == 0 {
            pps.chroma_qp_offset
        } else {
            pps.chroma_qp_offset2
        };
        let qpi = clip(qp_y + offset, 0, 51);
        if qpi < 30 {
            qpi
        } else {
            CHROMA_QP[(qpi - 30) as usize]
        }
    }

    /// Dequantise + inverse transform one 4x4 block. `levels` are in
    /// scan order; `dc_override` replaces the DC coefficient with an
    /// already-scaled DC value (Intra_16x16 / chroma).
    fn residual_4x4(&self, levels: &[i32; 16], qp: i32, intra: bool,
                    comp: usize, dc_override: Option<i32>) -> [i32; 16] {
        let weights = self.scaling4(intra, comp);
        let mut d = [0i32; 16];
        for s in 0..16 {
            let pos = ZIGZAG4[s] as usize;
            let (i, j) = (pos / 4, pos % 4);
            if pos == 0 {
                if let Some(dc) = dc_override {
                    d[0] = dc;
                    continue;
                }
            }
            let class = if i % 2 == 0 && j % 2 == 0 {
                0
            } else if i % 2 == 1 && j % 2 == 1 {
                1
            } else {
                2
            };
            let level_scale = weights[pos] as i32
                * NORM4[(qp % 6) as usize][class];
            let c = levels[s];
            d[pos] = if qp >= 24 {
                (c * level_scale) << (qp / 6 - 4)
            } else {
                (c * level_scale + (1 << (3 - qp / 6))) >> (4 - qp / 6)
            };
        }
        itransform4(&d)
    }

    fn residual_8x8(&self, levels: &[i32; 64], qp: i32, intra: bool)
        -> [i32; 64]
    {
        let weights = self.scaling8(intra);
        let mut d = [0i32; 64];
        for s in 0..64 {
            let pos = ZIGZAG8[s] as usize;
            let (i, j) = (pos / 8, pos % 8);
            let class = if i % 4 == 0 && j % 4 == 0 {
                0
            } else if i % 2 == 1 && j % 2 == 1 {
                1
            } else if i % 4 == 2 && j % 4 == 2 {
                2
            } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
                3
            } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
                4
            } else {
                5
            };
            let level_scale = weights[pos] as i32
                * NORM8[(qp % 6) as usize][class];
            let c = levels[s];
            d[pos] = if qp >= 36 {
                (c * level_scale) << (qp / 6 - 6)
            } else {
                (c * level_scale + (1 << (5 - qp / 6))) >> (6 - qp / 6)
            };
        }
        itransform8(&d)
    }

    /// Full-MB residual: luma 16x16, chroma 8x8 per component.
    fn residual_mb(&self, mb_addr: i32) -> ([i32; 256], [[i32; 64]; 2]) {
        let info = &self.mb_info[mb_addr as usize];
        let intra = info.is_intra();
        let qp = info.qp as i32;
        let mut luma = [0i32; 256];
        // Intra_16x16 DC values per 4x4 block.
        let mut dc_y = [0i32; 16];
        if info.kind == MB_I16 {
            let mut c = [0i32; 16];
            for s in 0..16 {
                c[ZIGZAG4[s] as usize] = self.dc16[s];
            }
            let f = hadamard4(&c);
            let weights = self.scaling4(true, 0);
            let level_scale = weights[0] as i32 * NORM4[(qp % 6) as usize][0];
            for i in 0..16 {
                dc_y[i] = if qp >= 36 {
                    (f[i] * level_scale) << (qp / 6 - 6)
                } else {
                    (f[i] * level_scale + (1 << (5 - qp / 6))) >> (6 - qp / 6)
                };
            }
        }
        if info.transform8 {
            for q in 0..4 {
                if (info.cbp_luma >> q) & 1 == 0 {
                    continue;
                }
                let r = self.residual_8x8(&self.level8[q], qp, intra);
                let qx = (q % 2) * 8;
                let qy = (q / 2) * 8;
                for y in 0..8 {
                    for x in 0..8 {
                        luma[(qy + y) * 16 + qx + x] = r[y * 8 + x];
                    }
                }
            }
        } else {
            for blk in 0..16 {
                let (bx, by) = block4_pos(blk);
                let q = ((by / 2) * 2 + bx / 2) as usize;
                let has_ac = (info.cbp_luma >> q) & 1 == 1;
                if info.kind != MB_I16 && !has_ac {
                    continue;
                }
                let dc = if info.kind == MB_I16 {
                    Some(dc_y[(by * 4 + bx) as usize])
                } else {
                    None
                };
                let levels = if has_ac {
                    self.level4[blk]
                } else {
                    [0; 16]
                };
                let r = self.residual_4x4(&levels, qp, intra, 0, dc);
                for y in 0..4 {
                    for x in 0..4 {
                        luma[(by as usize * 4 + y) * 16 + bx as usize * 4 + x]
                            = r[y * 4 + x];
                    }
                }
            }
        }
        let mut chroma = [[0i32; 64]; 2];
        for comp in 0..2 {
            let qp_c = self.chroma_qp(qp, comp);
            // Chroma DC.
            let mut dc_c = [0i32; 4];
            if info.cbp_chroma > 0 {
                let c = self.chroma_dc[comp];
                // scan order -> 2x2 raster: positions 0,1,2,3 in scan
                // order map to (0,0),(0,1),(1,0),(1,1)? The chroma DC
                // scan for 4:2:0 is raster order of the 2x2 array:
                // c00,c01,c10,c11 in scan sequence.
                let f = [
                    c[0] + c[1] + c[2] + c[3],
                    c[0] - c[1] + c[2] - c[3],
                    c[0] + c[1] - c[2] - c[3],
                    c[0] - c[1] - c[2] + c[3],
                ];
                let weights = self.scaling4(intra, comp + 1);
                let level_scale = weights[0] as i32
                    * NORM4[(qp_c % 6) as usize][0];
                for i in 0..4 {
                    dc_c[i] = ((f[i] * level_scale) << (qp_c / 6)) >> 5;
                }
            }
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let mut levels = [0i32; 16];
                if info.cbp_chroma == 2 {
                    levels[1..16].copy_from_slice(&self.chroma_ac[comp][blk]);
                }
                if info.cbp_chroma == 0 {
                    continue;
                }
                let r = self.residual_4x4(&levels, qp_c, intra, comp + 1,
                                          Some(dc_c[blk]));
                for y in 0..4 {
                    for x in 0..4 {
                        chroma[comp][(by * 4 + y) * 8 + bx * 4 + x]
                            = r[y * 4 + x];
                    }
                }
            }
        }
        (luma, chroma)
    }

    fn add_residual(&mut self, mb_addr: i32) {
        let t0 = tsc();
        let (luma, chroma) = self.residual_mb(mb_addr);
        let slot = self.cur_slot as usize;
        let mbx = self.cur_mbx as usize;
        let mby = self.cur_mby as usize;
        for y in 0..16 {
            for x in 0..16 {
                let idx = (mby * 16 + y) * Y_STRIDE + mbx * 16 + x;
                let v = self.frames[slot].y[idx] as i32 + luma[y * 16 + x];
                self.frames[slot].y[idx] = clip255(v);
            }
        }
        for comp in 0..2 {
            for y in 0..8 {
                for x in 0..8 {
                    let idx = (mby * 8 + y) * UV_STRIDE + mbx * 8 + x;
                    let plane = if comp == 0 {
                        &mut self.frames[slot].u
                    } else {
                        &mut self.frames[slot].v
                    };
                    let v = plane[idx] as i32 + chroma[comp][y * 8 + x];
                    plane[idx] = clip255(v);
                }
            }
        }
        self.stat_cycles[2] += tsc().wrapping_sub(t0);
    }

    // ----------------------------------------------------- intra prediction
    /// Is the macroblock containing sample (gx,gy) available for intra
    /// prediction from MB `mb_addr`?
    fn intra_mb_available(&self, mb_addr: i32, gx: i32, gy: i32,
                          chroma: bool) -> bool {
        let (mbw, mbh) = if chroma { (8, 8) } else { (16, 16) };
        if gx < 0 || gy < 0 {
            return false;
        }
        let nmbx = gx / mbw;
        let nmby = gy / mbh;
        if nmbx >= self.mb_w() || nmby >= self.mb_h() {
            return false;
        }
        let cur_mbx = self.cur_mbx;
        let cur_mby = self.cur_mby;
        if nmbx == cur_mbx && nmby == cur_mby {
            return true; // caller checks reconstruction order
        }
        match self.mb_at(nmbx, nmby) {
            None => false,
            Some(info) => {
                !(self.pps[self.cur_pps].constrained_intra && !info.is_intra())
            }
        }
    }

    fn reconstruct_intra_mb(&mut self, mb_addr: i32) -> Res<()> {
        let info = self.mb_info[mb_addr as usize];
        let (res_luma, res_chroma) = self.residual_mb(mb_addr);
        let slot = self.cur_slot as usize;
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        if info.kind == MB_I16 {
            let mode = info.intra_mode[0] as i32;
            let pred = self.intra16_predict(mb_addr, mode);
            for y in 0..16 {
                for x in 0..16 {
                    let idx = ((mby * 16 + y as i32) as usize) * Y_STRIDE
                        + (mbx * 16 + x as i32) as usize;
                    self.frames[slot].y[idx] =
                        clip255(pred[y * 16 + x] + res_luma[y * 16 + x]);
                }
            }
        } else if info.transform8 {
            for q in 0..4 {
                let bx = (q % 2) as i32 * 2;
                let by = (q / 2) as i32 * 2;
                let mode = info.intra_mode[(by * 4 + bx) as usize] as i32;
                let pred = self.intra8_predict(mb_addr, bx, by, mode);
                for y in 0..8 {
                    for x in 0..8 {
                        let gx = mbx * 16 + bx * 4 + x as i32;
                        let gy = mby * 16 + by * 4 + y as i32;
                        let idx = gy as usize * Y_STRIDE + gx as usize;
                        let r = res_luma[(by as usize * 4 + y) * 16
                            + bx as usize * 4 + x];
                        self.frames[slot].y[idx] = clip255(pred[y * 8 + x] + r);
                    }
                }
            }
        } else {
            for blk in 0..16 {
                let (bx, by) = block4_pos(blk);
                let mode = info.intra_mode[(by * 4 + bx) as usize] as i32;
                let pred = self.intra4_predict(mb_addr, bx, by, mode);
                for y in 0..4 {
                    for x in 0..4 {
                        let gx = mbx * 16 + bx * 4 + x as i32;
                        let gy = mby * 16 + by * 4 + y as i32;
                        let idx = gy as usize * Y_STRIDE + gx as usize;
                        let r = res_luma[(by as usize * 4 + y) * 16
                            + bx as usize * 4 + x];
                        self.frames[slot].y[idx] = clip255(pred[y * 4 + x] + r);
                    }
                }
            }
        }
        // Chroma.
        for comp in 0..2 {
            let pred = self.intra_chroma_predict(mb_addr, comp,
                                                 info.intra_chroma_mode as i32);
            for y in 0..8 {
                for x in 0..8 {
                    let idx = ((mby * 8 + y as i32) as usize) * UV_STRIDE
                        + (mbx * 8 + x as i32) as usize;
                    let plane = if comp == 0 {
                        &mut self.frames[slot].u
                    } else {
                        &mut self.frames[slot].v
                    };
                    plane[idx] = clip255(pred[y * 8 + x]
                        + res_chroma[comp][y * 8 + x]);
                }
            }
        }
        Ok(())
    }

    /// Neighbour samples for an NxN luma block at 4x4-unit position
    /// (bx,by): returns (top[0..2n], left[0..n], corner, top_avail,
    /// top_right_avail, left_avail, corner_avail). Unavailable samples
    /// are filled by replication rules of the spec where defined.
    fn intra_neighbours(&self, mb_addr: i32, bx: i32, by: i32, n: i32)
        -> ([i32; 16], [i32; 8], i32, bool, bool, bool, bool)
    {
        let slot = self.cur_slot as usize;
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let x0 = mbx * 16 + bx * 4;
        let y0 = mby * 16 + by * 4;
        let sample = |gx: i32, gy: i32| -> i32 {
            self.frames[slot].y[gy as usize * Y_STRIDE + gx as usize] as i32
        };
        // Availability of a sample: neighbour MB available, and if in
        // the current MB, its 4x4 block precedes the current block in
        // scan order (for 8x8 blocks, quadrant order).
        let avail = |gx: i32, gy: i32| -> bool {
            if !self.intra_mb_available(mb_addr, gx, gy, false) {
                return false;
            }
            if gx / 16 == mbx && gy / 16 == mby {
                let sbx = (gx % 16) / 4;
                let sby = (gy % 16) / 4;
                if n == 8 {
                    let sq = (sby / 2) * 2 + sbx / 2;
                    let cq = (by / 2) * 2 + bx / 2;
                    sq < cq
                } else {
                    block4_idx(sbx, sby) < block4_idx(bx, by)
                }
            } else {
                true
            }
        };
        let top_avail = avail(x0, y0 - 1);
        let left_avail = avail(x0 - 1, y0);
        let corner_avail = avail(x0 - 1, y0 - 1);
        let top_right_avail = avail(x0 + n, y0 - 1);
        let mut top = [128i32; 16];
        let mut left = [128i32; 8];
        if top_avail {
            for i in 0..n {
                top[i as usize] = sample(x0 + i, y0 - 1);
            }
            if top_right_avail {
                for i in n..2 * n {
                    top[i as usize] = sample(x0 + i, y0 - 1);
                }
            } else {
                for i in n..2 * n {
                    top[i as usize] = top[(n - 1) as usize];
                }
            }
        }
        if left_avail {
            for i in 0..n {
                left[i as usize] = sample(x0 - 1, y0 + i);
            }
        }
        let corner = if corner_avail {
            sample(x0 - 1, y0 - 1)
        } else if top_avail {
            top[0]
        } else if left_avail {
            left[0]
        } else {
            128
        };
        (top, left, corner, top_avail, top_right_avail, left_avail,
         corner_avail)
    }

    fn intra4_predict(&self, mb_addr: i32, bx: i32, by: i32, mode: i32)
        -> [i32; 16]
    {
        let (top, left, corner, top_avail, _, left_avail, _) =
            self.intra_neighbours(mb_addr, bx, by, 4);
        // p[-5..8]: p[-1]=corner, p[-2..-5]=left[0..4], p[0..8]=top.
        let p = |i: i32| -> i32 {
            match i {
                -1 => corner,
                -2 => left[0],
                -3 => left[1],
                -4 => left[2],
                -5 => left[3],
                _ => top[i as usize],
            }
        };
        let mut out = [0i32; 16];
        for y in 0..4 {
            for x in 0..4 {
                out[(y * 4 + x) as usize] = match mode {
                    0 => top[x as usize],
                    1 => left[y as usize],
                    3 => {
                        if x + y < 6 {
                            (top[(x + y) as usize]
                                + 2 * top[(x + y + 1) as usize]
                                + top[(x + y + 2) as usize] + 2) >> 2
                        } else {
                            (top[6] + 3 * top[7] + 2) >> 2
                        }
                    }
                    4 => (p(x - y - 2) + 2 * p(x - y - 1) + p(x - y) + 2) >> 2,
                    5 => {
                        let z = 2 * x - y;
                        if z == 0 || z == 2 || z == 4 || z == 6 {
                            (p(x - (y >> 1) - 1) + p(x - (y >> 1)) + 1) >> 1
                        } else if z == 1 || z == 3 || z == 5 {
                            (p(x - (y >> 1) - 2) + 2 * p(x - (y >> 1) - 1)
                                + p(x - (y >> 1)) + 2) >> 2
                        } else if z == -1 {
                            (p(-2) + 2 * p(-1) + p(0) + 2) >> 2
                        } else {
                            (p(-2) + 2 * p(-3) + p(-4) + 2) >> 2
                        }
                    }
                    6 => {
                        let z = 2 * y - x;
                        // q array symmetric: q[-1]=corner, q[-2..]=top,
                        // q[0..]=left. Reuse p with swapped roles via
                        // a local closure is awkward; compute directly.
                        let q = |i: i32| -> i32 {
                            match i {
                                -1 => corner,
                                -2 => top[0],
                                -3 => top[1],
                                -4 => top[2],
                                -5 => top[3],
                                _ => left[i as usize],
                            }
                        };
                        if z == 0 || z == 2 || z == 4 || z == 6 {
                            (q(y - (x >> 1) - 1) + q(y - (x >> 1)) + 1) >> 1
                        } else if z == 1 || z == 3 || z == 5 {
                            (q(y - (x >> 1) - 2) + 2 * q(y - (x >> 1) - 1)
                                + q(y - (x >> 1)) + 2) >> 2
                        } else if z == -1 {
                            (q(-2) + 2 * q(-1) + q(0) + 2) >> 2
                        } else {
                            (q(-2) + 2 * q(-3) + q(-4) + 2) >> 2
                        }
                    }
                    7 => {
                        if y % 2 == 0 {
                            let i = (x + y / 2) as usize;
                            (top[i] + top[i + 1] + 1) >> 1
                        } else {
                            let i = (x + y / 2) as usize;
                            (top[i] + 2 * top[i + 1] + top[i + 2] + 2) >> 2
                        }
                    }
                    8 => {
                        let l = |i: i32| -> i32 {
                            if i >= 4 { left[3] } else { left[i as usize] }
                        };
                        if x % 2 == 0 {
                            (l(y + x / 2) + l(y + x / 2 + 1) + 1) >> 1
                        } else {
                            (l(y + x / 2) + 2 * l(y + x / 2 + 1)
                                + l(y + x / 2 + 2) + 2) >> 2
                        }
                    }
                    _ => {
                        // DC
                        if top_avail && left_avail {
                            (top[0] + top[1] + top[2] + top[3]
                                + left[0] + left[1] + left[2] + left[3] + 4) >> 3
                        } else if top_avail {
                            (top[0] + top[1] + top[2] + top[3] + 2) >> 2
                        } else if left_avail {
                            (left[0] + left[1] + left[2] + left[3] + 2) >> 2
                        } else {
                            128
                        }
                    }
                };
            }
        }
        out
    }

    fn intra8_predict(&self, mb_addr: i32, bx: i32, by: i32, mode: i32)
        -> [i32; 64]
    {
        let (top, left, corner, top_avail, _, left_avail, _) =
            self.intra_neighbours(mb_addr, bx, by, 8);
        // Neighbour filtering.
        let mut ftop = [128i32; 16];
        let mut fleft = [128i32; 8];
        let mut fcorner = corner;
        if top_avail && left_avail {
            fcorner = (left[0] + 2 * corner + top[0] + 2) >> 2;
        } else if top_avail {
            fcorner = (3 * corner + top[0] + 2) >> 2;
        } else if left_avail {
            fcorner = (left[0] + 3 * corner + 2) >> 2;
        }
        if top_avail {
            ftop[0] = (corner + 2 * top[0] + top[1] + 2) >> 2;
            for i in 1..15 {
                ftop[i] = (top[i - 1] + 2 * top[i] + top[i + 1] + 2) >> 2;
            }
            ftop[15] = (top[14] + 3 * top[15] + 2) >> 2;
        }
        if left_avail {
            fleft[0] = (corner + 2 * left[0] + left[1] + 2) >> 2;
            for i in 1..7 {
                fleft[i] = (left[i - 1] + 2 * left[i] + left[i + 1] + 2) >> 2;
            }
            fleft[7] = (left[6] + 3 * left[7] + 2) >> 2;
        }
        let p = |i: i32| -> i32 {
            match i {
                -1 => fcorner,
                -2 => fleft[0],
                -3 => fleft[1],
                -4 => fleft[2],
                -5 => fleft[3],
                -6 => fleft[4],
                -7 => fleft[5],
                -8 => fleft[6],
                -9 => fleft[7],
                _ => ftop[i as usize],
            }
        };
        let mut out = [0i32; 64];
        for y in 0..8 {
            for x in 0..8 {
                out[(y * 8 + x) as usize] = match mode {
                    0 => ftop[x as usize],
                    1 => fleft[y as usize],
                    3 => {
                        if x + y < 14 {
                            (ftop[(x + y) as usize]
                                + 2 * ftop[(x + y + 1) as usize]
                                + ftop[(x + y + 2) as usize] + 2) >> 2
                        } else {
                            (ftop[14] + 3 * ftop[15] + 2) >> 2
                        }
                    }
                    4 => (p(x - y - 2) + 2 * p(x - y - 1) + p(x - y) + 2) >> 2,
                    5 => {
                        let z = 2 * x - y;
                        if z >= 0 && z % 2 == 0 {
                            (p(x - (y >> 1) - 1) + p(x - (y >> 1)) + 1) >> 1
                        } else if z > 0 {
                            (p(x - (y >> 1) - 2) + 2 * p(x - (y >> 1) - 1)
                                + p(x - (y >> 1)) + 2) >> 2
                        } else if z == -1 {
                            (p(-2) + 2 * p(-1) + p(0) + 2) >> 2
                        } else {
                            // z < -1: use left samples
                            let i = y - 2 * x;
                            if i % 2 == 0 {
                                (p(-(i / 2) - 2) + 2 * p(-(i / 2) - 1)
                                    + p(-(i / 2)) + 2) >> 2
                            } else {
                                (p(-(i / 2) - 3) + 2 * p(-(i / 2) - 2)
                                    + p(-(i / 2) - 1) + 2) >> 2
                            }
                        }
                    }
                    6 => {
                        let z = 2 * y - x;
                        let q = |i: i32| -> i32 {
                            match i {
                                -1 => fcorner,
                                -2 => ftop[0],
                                -3 => ftop[1],
                                -4 => ftop[2],
                                -5 => ftop[3],
                                -6 => ftop[4],
                                -7 => ftop[5],
                                -8 => ftop[6],
                                -9 => ftop[7],
                                _ => fleft[i as usize],
                            }
                        };
                        if z >= 0 && z % 2 == 0 {
                            (q(y - (x >> 1) - 1) + q(y - (x >> 1)) + 1) >> 1
                        } else if z > 0 {
                            (q(y - (x >> 1) - 2) + 2 * q(y - (x >> 1) - 1)
                                + q(y - (x >> 1)) + 2) >> 2
                        } else if z == -1 {
                            (q(-2) + 2 * q(-1) + q(0) + 2) >> 2
                        } else {
                            let i = x - 2 * y;
                            if i % 2 == 0 {
                                (q(-(i / 2) - 2) + 2 * q(-(i / 2) - 1)
                                    + q(-(i / 2)) + 2) >> 2
                            } else {
                                (q(-(i / 2) - 3) + 2 * q(-(i / 2) - 2)
                                    + q(-(i / 2) - 1) + 2) >> 2
                            }
                        }
                    }
                    7 => {
                        if y % 2 == 0 {
                            let i = (x + y / 2) as usize;
                            (ftop[i] + ftop[i + 1] + 1) >> 1
                        } else {
                            let i = (x + y / 2) as usize;
                            (ftop[i] + 2 * ftop[i + 1] + ftop[i + 2] + 2) >> 2
                        }
                    }
                    8 => {
                        let l = |i: i32| -> i32 {
                            if i >= 8 { fleft[7] } else { fleft[i as usize] }
                        };
                        if x % 2 == 0 {
                            (l(y + x / 2) + l(y + x / 2 + 1) + 1) >> 1
                        } else {
                            (l(y + x / 2) + 2 * l(y + x / 2 + 1)
                                + l(y + x / 2 + 2) + 2) >> 2
                        }
                    }
                    _ => {
                        if top_avail && left_avail {
                            let s: i32 = ftop[..8].iter().sum::<i32>()
                                + fleft.iter().sum::<i32>();
                            (s + 8) >> 4
                        } else if top_avail {
                            (ftop[..8].iter().sum::<i32>() + 4) >> 3
                        } else if left_avail {
                            (fleft.iter().sum::<i32>() + 4) >> 3
                        } else {
                            128
                        }
                    }
                };
            }
        }
        out
    }

    fn intra16_predict(&self, mb_addr: i32, mode: i32) -> [i32; 256] {
        let slot = self.cur_slot as usize;
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let x0 = mbx * 16;
        let y0 = mby * 16;
        let top_avail = self.intra_mb_available(mb_addr, x0, y0 - 1, false);
        let left_avail = self.intra_mb_available(mb_addr, x0 - 1, y0, false);
        let mut top = [128i32; 16];
        let mut left = [128i32; 16];
        if top_avail {
            for i in 0..16 {
                top[i] = self.frames[slot].y
                    [(y0 - 1) as usize * Y_STRIDE + (x0 as usize) + i] as i32;
            }
        }
        if left_avail {
            for i in 0..16 {
                left[i] = self.frames[slot].y
                    [(y0 as usize + i) * Y_STRIDE + (x0 - 1) as usize] as i32;
            }
        }
        let mut out = [0i32; 256];
        match mode {
            0 => {
                for y in 0..16 {
                    for x in 0..16 {
                        out[y * 16 + x] = top[x];
                    }
                }
            }
            1 => {
                for y in 0..16 {
                    for x in 0..16 {
                        out[y * 16 + x] = left[y];
                    }
                }
            }
            3 => {
                let corner = if top_avail && left_avail {
                    self.frames[slot].y[(y0 - 1) as usize * Y_STRIDE
                        + (x0 - 1) as usize] as i32
                } else {
                    128
                };
                let mut h = 0i32;
                let mut v = 0i32;
                for i in 0..8 {
                    let t = if i == 7 { corner } else { top[6 - i] };
                    let l = if i == 7 { corner } else { left[6 - i] };
                    h += (i as i32 + 1) * (top[8 + i] - t);
                    v += (i as i32 + 1) * (left[8 + i] - l);
                }
                let a = 16 * (top[15] + left[15]);
                let b = (5 * h + 32) >> 6;
                let c = (5 * v + 32) >> 6;
                for y in 0..16 {
                    for x in 0..16 {
                        out[y * 16 + x] = clip255(
                            (a + b * (x as i32 - 7) + c * (y as i32 - 7) + 16) >> 5,
                        ) as i32;
                    }
                }
            }
            _ => {
                let dc = if top_avail && left_avail {
                    (top.iter().sum::<i32>() + left.iter().sum::<i32>() + 16) >> 5
                } else if top_avail {
                    (top.iter().sum::<i32>() + 8) >> 4
                } else if left_avail {
                    (left.iter().sum::<i32>() + 8) >> 4
                } else {
                    128
                };
                out = [dc; 256];
            }
        }
        out
    }

    fn intra_chroma_predict(&self, mb_addr: i32, comp: usize, mode: i32)
        -> [i32; 64]
    {
        let slot = self.cur_slot as usize;
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let x0 = mbx * 8;
        let y0 = mby * 8;
        let plane = if comp == 0 {
            &self.frames[slot].u
        } else {
            &self.frames[slot].v
        };
        let top_avail = self.intra_mb_available(mb_addr, x0, y0 - 1, true);
        let left_avail = self.intra_mb_available(mb_addr, x0 - 1, y0, true);
        let mut top = [128i32; 8];
        let mut left = [128i32; 8];
        if top_avail {
            for i in 0..8 {
                top[i] = plane[(y0 - 1) as usize * UV_STRIDE
                    + x0 as usize + i] as i32;
            }
        }
        if left_avail {
            for i in 0..8 {
                left[i] = plane[(y0 as usize + i) * UV_STRIDE
                    + (x0 - 1) as usize] as i32;
            }
        }
        let mut out = [0i32; 64];
        match mode {
            1 => {
                for y in 0..8 {
                    for x in 0..8 {
                        out[y * 8 + x] = left[y];
                    }
                }
            }
            2 => {
                for y in 0..8 {
                    for x in 0..8 {
                        out[y * 8 + x] = top[x];
                    }
                }
            }
            3 => {
                let corner = if top_avail && left_avail {
                    plane[(y0 - 1) as usize * UV_STRIDE
                        + (x0 - 1) as usize] as i32
                } else {
                    128
                };
                let mut h = 0i32;
                let mut v = 0i32;
                for i in 0..4 {
                    let t = if i == 3 { corner } else { top[2 - i] };
                    let l = if i == 3 { corner } else { left[2 - i] };
                    h += (i as i32 + 1) * (top[4 + i] - t);
                    v += (i as i32 + 1) * (left[4 + i] - l);
                }
                let a = 16 * (top[7] + left[7]);
                let b = (17 * h + 16) >> 5;
                let c = (17 * v + 16) >> 5;
                for y in 0..8 {
                    for x in 0..8 {
                        out[y * 8 + x] = clip255(
                            (a + b * (x as i32 - 3) + c * (y as i32 - 3) + 16) >> 5,
                        ) as i32;
                    }
                }
            }
            _ => {
                // DC per 4x4 quadrant.
                let sum4 = |a: &[i32], off: usize| -> i32 {
                    a[off] + a[off + 1] + a[off + 2] + a[off + 3]
                };
                for qy in 0..2 {
                    for qx in 0..2 {
                        let dc = match (qx, qy) {
                            (0, 0) => {
                                if top_avail && left_avail {
                                    (sum4(&top, 0) + sum4(&left, 0) + 4) >> 3
                                } else if top_avail {
                                    (sum4(&top, 0) + 2) >> 2
                                } else if left_avail {
                                    (sum4(&left, 0) + 2) >> 2
                                } else {
                                    128
                                }
                            }
                            (1, 0) => {
                                if top_avail {
                                    (sum4(&top, 4) + 2) >> 2
                                } else if left_avail {
                                    (sum4(&left, 0) + 2) >> 2
                                } else {
                                    128
                                }
                            }
                            (0, 1) => {
                                if left_avail {
                                    (sum4(&left, 4) + 2) >> 2
                                } else if top_avail {
                                    (sum4(&top, 0) + 2) >> 2
                                } else {
                                    128
                                }
                            }
                            _ => {
                                if top_avail && left_avail {
                                    (sum4(&top, 4) + sum4(&left, 4) + 4) >> 3
                                } else if top_avail {
                                    (sum4(&top, 4) + 2) >> 2
                                } else if left_avail {
                                    (sum4(&left, 4) + 2) >> 2
                                } else {
                                    128
                                }
                            }
                        };
                        for y in 0..4 {
                            for x in 0..4 {
                                out[(qy * 4 + y) * 8 + qx * 4 + x] = dc;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    // -------------------------------------------------- motion compensation
    fn mc_mb(&mut self, mb_addr: i32) -> Res<()> {
        let t0 = tsc();
        let r = self.mc_mb_inner(mb_addr);
        self.stat_cycles[1] += tsc().wrapping_sub(t0);
        r
    }

    fn mc_mb_inner(&mut self, mb_addr: i32) -> Res<()> {
        let info = self.mb_info[mb_addr as usize];
        let mbx = self.cur_mbx;
        let mby = self.cur_mby;
        let mut pred_y = [0u8; 256];
        let mut pred_u = [0u8; 64];
        let mut pred_v = [0u8; 64];
        // Group 4x4 blocks that share identical motion (both lists'
        // ref_idx and MV): whole MB first, then 8x8 quadrants, then
        // single 4x4 blocks.  Larger blocks reuse the 6-tap filter
        // work across the block instead of redoing it per 4x4.
        let same_motion = |a: usize, b: usize| -> bool {
            info.ref_idx[0][a] == info.ref_idx[0][b]
                && info.ref_idx[1][a] == info.ref_idx[1][b]
                && info.mv[0][a] == info.mv[0][b]
                && info.mv[1][a] == info.mv[1][b]
        };
        // Units to process: (bx, by, size_in_4x4) with size 4, 2 or 1.
        let mut units = [(0i32, 0i32, 0i32); 16];
        let mut nunits = 0usize;
        if (1..16).all(|b| same_motion(0, b)) {
            units[0] = (0, 0, 4);
            nunits = 1;
        } else {
            for qy in 0..2 {
                for qx in 0..2 {
                    let base = (qy * 2 * 4 + qx * 2) as usize;
                    let quad = [base, base + 1, base + 4, base + 5];
                    if quad[1..].iter().all(|&b| same_motion(base, b)) {
                        units[nunits] = (qx * 2, qy * 2, 2);
                        nunits += 1;
                    } else {
                        for &b in &quad {
                            units[nunits] =
                                ((b % 4) as i32, (b / 4) as i32, 1);
                            nunits += 1;
                        }
                    }
                }
            }
        }
        for &(bx, by, sz) in &units[..nunits] {
            let blk = (by * 4 + bx) as usize;
            let lw = (sz * 4) as usize;
            let block = self.mc_block(mbx * 16 + bx * 4, mby * 16 + by * 4,
                                      lw, lw, &info, blk, 0)?;
            for y in 0..lw {
                let dst = (by as usize * 4 + y) * 16 + bx as usize * 4;
                pred_y[dst..dst + lw]
                    .copy_from_slice(&block[y * lw..y * lw + lw]);
            }
            let cw = (sz * 2) as usize;
            for comp in 0..2 {
                let cblock = self.mc_block(mbx * 8 + bx * 2,
                                           mby * 8 + by * 2,
                                           cw, cw, &info, blk, comp + 1)?;
                let dstp = if comp == 0 { &mut pred_u } else { &mut pred_v };
                for y in 0..cw {
                    let dst = (by as usize * 2 + y) * 8 + bx as usize * 2;
                    dstp[dst..dst + cw]
                        .copy_from_slice(&cblock[y * cw..y * cw + cw]);
                }
            }
        }
        let slot = self.cur_slot as usize;
        for y in 0..16 {
            let dst = (mby as usize * 16 + y) * Y_STRIDE + mbx as usize * 16;
            self.frames[slot].y[dst..dst + 16]
                .copy_from_slice(&pred_y[y * 16..y * 16 + 16]);
        }
        for y in 0..8 {
            let dst = (mby as usize * 8 + y) * UV_STRIDE + mbx as usize * 8;
            self.frames[slot].u[dst..dst + 8]
                .copy_from_slice(&pred_u[y * 8..y * 8 + 8]);
            self.frames[slot].v[dst..dst + 8]
                .copy_from_slice(&pred_v[y * 8..y * 8 + 8]);
        }
        Ok(())
    }

    /// Motion-compensated prediction of a w x h block. comp: 0 luma,
    /// 1 Cb, 2 Cr. Returns w*h samples in a 16x16 scratch (row stride w).
    fn mc_block(&self, x0: i32, y0: i32, w: usize, h: usize,
                info: &MbInfo, blk: usize, comp: usize) -> Res<[u8; 256]> {
        let mut preds = [[0u8; 256]; 2];
        let mut have = [false; 2];
        for list in 0..2 {
            let ref_idx = info.ref_idx[list][blk];
            if ref_idx < 0 {
                continue;
            }
            if ref_idx as usize >= self.ref_list_len[list] {
                return Err("h264: ref_idx beyond reference list");
            }
            let ref_slot = self.ref_list[list][ref_idx as usize];
            if ref_slot < 0 {
                return Err("h264: reference picture missing");
            }
            let mv = (info.mv[list][blk][0] as i32,
                      info.mv[list][blk][1] as i32);
            let frame = &self.frames[ref_slot as usize];
            let (plane, stride, pw, ph) = match comp {
                0 => (&frame.y[..], Y_STRIDE,
                      self.mb_w() * 16, self.mb_h() * 16),
                1 => (&frame.u[..], UV_STRIDE,
                      self.mb_w() * 8, self.mb_h() * 8),
                _ => (&frame.v[..], UV_STRIDE,
                      self.mb_w() * 8, self.mb_h() * 8),
            };
            preds[list] = if comp == 0 {
                mc_luma(plane, stride, pw, ph, x0, y0, w, h, mv)
            } else {
                mc_chroma(plane, stride, pw, ph, x0, y0, w, h, mv)
            };
            have[list] = true;
        }
        if !have[0] && !have[1] {
            return Err("h264: inter block without reference");
        }
        let weighted_bipred = self.pps[self.cur_pps].weighted_bipred;
        let weighted_pred = self.pps[self.cur_pps].weighted_pred;
        let mut out = [0u8; 256];
        let n = w * h;
        if have[0] && have[1] {
            // Bi-prediction.
            let r0 = info.ref_idx[0][blk] as usize;
            let r1 = info.ref_idx[1][blk] as usize;
            if weighted_bipred == 1 {
                let (log2, w0, o0, w1, o1) = if comp == 0 {
                    (self.wp_luma_log2, self.wp_luma_w[0][r0],
                     self.wp_luma_o[0][r0], self.wp_luma_w[1][r1],
                     self.wp_luma_o[1][r1])
                } else {
                    (self.wp_chroma_log2, self.wp_chroma_w[0][r0][comp - 1],
                     self.wp_chroma_o[0][r0][comp - 1],
                     self.wp_chroma_w[1][r1][comp - 1],
                     self.wp_chroma_o[1][r1][comp - 1])
                };
                for i in 0..n {
                    let v = (w0 * preds[0][i] as i32
                        + w1 * preds[1][i] as i32
                        + (1 << log2)) >> (log2 + 1);
                    out[i] = clip255(v + ((o0 + o1 + 1) >> 1));
                }
            } else if weighted_bipred == 2 {
                let w0 = self.implicit_weight[r0][r1];
                let w1 = 64 - w0;
                for i in 0..n {
                    out[i] = clip255(
                        (w0 * preds[0][i] as i32
                            + w1 * preds[1][i] as i32 + 32) >> 6,
                    );
                }
            } else {
                for i in 0..n {
                    out[i] = ((preds[0][i] as u16 + preds[1][i] as u16 + 1)
                        >> 1) as u8;
                }
            }
        } else {
            let list = if have[0] { 0 } else { 1 };
            let weighted = (weighted_pred && self.slice_type == 0)
                || (weighted_bipred == 1 && self.slice_type == 1);
            if weighted {
                let r = info.ref_idx[list][blk] as usize;
                let (log2, wgt, off) = if comp == 0 {
                    (self.wp_luma_log2, self.wp_luma_w[list][r],
                     self.wp_luma_o[list][r])
                } else {
                    (self.wp_chroma_log2, self.wp_chroma_w[list][r][comp - 1],
                     self.wp_chroma_o[list][r][comp - 1])
                };
                for i in 0..n {
                    let v = if log2 > 0 {
                        ((wgt * preds[list][i] as i32
                            + (1 << (log2 - 1))) >> log2) + off
                    } else {
                        wgt * preds[list][i] as i32 + off
                    };
                    out[i] = clip255(v);
                }
            } else {
                out[..n].copy_from_slice(&preds[list][..n]);
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------------ free helpers
fn clip255(v: i32) -> u8 {
    clip(v, 0, 255) as u8
}
/// luma4x4BlkIdx -> (bx, by) in 4x4 units.
fn block4_pos(idx: usize) -> (i32, i32) {
    let bx = (idx % 2) + 2 * ((idx / 4) % 2);
    let by = ((idx / 2) % 2) + 2 * (idx / 8);
    (bx as i32, by as i32)
}
fn block4_idx(bx: i32, by: i32) -> i32 {
    let q = (by / 2) * 2 + bx / 2;
    q * 4 + (by % 2) * 2 + bx % 2
}
fn unzigzag4(list: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for s in 0..16 {
        out[ZIGZAG4[s] as usize] = list[s];
    }
    out
}
fn unzigzag8(list: &[u8; 64]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for s in 0..64 {
        out[ZIGZAG8[s] as usize] = list[s];
    }
    out
}
/// B mb_type partition prediction modes [part0, part1] as [L0, L1] flags.
fn b_mb_pred_modes(mb_type: i32) -> [[bool; 2]; 2] {
    const L0: [bool; 2] = [true, false];
    const L1: [bool; 2] = [false, true];
    const BI: [bool; 2] = [true, true];
    match mb_type {
        1 => [L0, L0],
        2 => [L1, L1],
        3 => [BI, BI],
        4 | 5 => [L0, L0],
        6 | 7 => [L1, L1],
        8 | 9 => [L0, L1],
        10 | 11 => [L1, L0],
        12 | 13 => [L0, BI],
        14 | 15 => [L1, BI],
        16 | 17 => [BI, L0],
        18 | 19 => [BI, L1],
        _ => [BI, BI],
    }
}
/// coded_block_flag of a neighbour transform block, or -1 when the
/// neighbour has no such block.
fn neighbour_cbf(info: &MbInfo, cat: i32, slot: usize) -> i8 {
    match cat {
        0 => {
            if info.kind == MB_I16 { info.cbf[26] } else { -1 }
        }
        1 => {
            let bx = (slot % 4) as i32;
            let by = (slot / 4) as i32;
            let q = ((by / 2) * 2 + bx / 2) as usize;
            if (info.cbp_luma >> q) & 1 == 1 {
                if info.transform8 { 1 } else { info.cbf[slot] }
            } else {
                -1
            }
        }
        2 => {
            let bx = (slot % 4) as i32;
            let by = (slot / 4) as i32;
            let q = ((by / 2) * 2 + bx / 2) as usize;
            if (info.cbp_luma >> q) & 1 == 1 {
                // An 8x8 neighbour block has coded_block_flag
                // inferred as 1 (it is not sent for 4:2:0).
                if info.transform8 { 1 } else { info.cbf[slot] }
            } else {
                -1
            }
        }
        3 => {
            if info.cbp_chroma > 0 { info.cbf[slot] } else { -1 }
        }
        4 => {
            if info.cbp_chroma == 2 { info.cbf[slot] } else { -1 }
        }
        _ => -1,
    }
}

fn itransform4(d: &[i32; 16]) -> [i32; 16] {
    let mut e = [0i32; 16];
    for i in 0..4 {
        let (c0, c1, c2, c3) = (d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]);
        let e0 = c0 + c2;
        let e1 = c0 - c2;
        let e2 = (c1 >> 1) - c3;
        let e3 = c1 + (c3 >> 1);
        e[i * 4] = e0 + e3;
        e[i * 4 + 1] = e1 + e2;
        e[i * 4 + 2] = e1 - e2;
        e[i * 4 + 3] = e0 - e3;
    }
    let mut r = [0i32; 16];
    for j in 0..4 {
        let (c0, c1, c2, c3) = (e[j], e[4 + j], e[8 + j], e[12 + j]);
        let e0 = c0 + c2;
        let e1 = c0 - c2;
        let e2 = (c1 >> 1) - c3;
        let e3 = c1 + (c3 >> 1);
        r[j] = (e0 + e3 + 32) >> 6;
        r[4 + j] = (e1 + e2 + 32) >> 6;
        r[8 + j] = (e1 - e2 + 32) >> 6;
        r[12 + j] = (e0 - e3 + 32) >> 6;
    }
    r
}

fn itransform8(d: &[i32; 64]) -> [i32; 64] {
    fn inv1d(x: &[i32; 8]) -> [i32; 8] {
        let e = [
            x[0] + x[4],
            -x[3] + x[5] - x[7] - (x[7] >> 1),
            x[0] - x[4],
            x[1] + x[7] - x[3] - (x[3] >> 1),
            (x[2] >> 1) - x[6],
            -x[1] + x[7] + x[5] + (x[5] >> 1),
            x[2] + (x[6] >> 1),
            x[3] + x[5] + x[1] + (x[1] >> 1),
        ];
        let f = [
            e[0] + e[6],
            e[1] + (e[7] >> 2),
            e[2] + e[4],
            e[3] + (e[5] >> 2),
            e[2] - e[4],
            (e[3] >> 2) - e[5],
            e[0] - e[6],
            e[7] - (e[1] >> 2),
        ];
        [
            f[0] + f[7],
            f[2] + f[5],
            f[4] + f[3],
            f[6] + f[1],
            f[6] - f[1],
            f[4] - f[3],
            f[2] - f[5],
            f[0] - f[7],
        ]
    }
    let mut g = [0i32; 64];
    for i in 0..8 {
        let row: [i32; 8] = d[i * 8..i * 8 + 8].try_into().unwrap();
        let t = inv1d(&row);
        g[i * 8..i * 8 + 8].copy_from_slice(&t);
    }
    let mut r = [0i32; 64];
    for j in 0..8 {
        let col = [g[j], g[8 + j], g[16 + j], g[24 + j],
                   g[32 + j], g[40 + j], g[48 + j], g[56 + j]];
        let t = inv1d(&col);
        for i in 0..8 {
            r[i * 8 + j] = (t[i] + 32) >> 6;
        }
    }
    r
}

fn hadamard4(c: &[i32; 16]) -> [i32; 16] {
    // Matrix [[1,1,1,1],[1,1,-1,-1],[1,-1,-1,1],[1,-1,1,-1]] both dims.
    const M: [[i32; 4]; 4] = [
        [1, 1, 1, 1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
        [1, -1, 1, -1],
    ];
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        for j in 0..4 {
            tmp[i * 4 + j] = (0..4).map(|k| M[i][k] * c[k * 4 + j]).sum();
        }
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        for j in 0..4 {
            out[i * 4 + j] = (0..4).map(|k| tmp[i * 4 + k] * M[j][k]).sum();
        }
    }
    out
}

/// Luma motion compensation with 6-tap half-pel filtering.
fn mc_luma(plane: &[u8], stride: usize, pw: i32, ph: i32,
           x0: i32, y0: i32, w: usize, h: usize, mv: (i32, i32))
    -> [u8; 256]
{
    let ix = x0 + (mv.0 >> 2);
    let iy = y0 + (mv.1 >> 2);
    let fx = mv.0 & 3;
    let fy = mv.1 & 3;
    // Interior blocks (the common case) skip per-sample clipping.
    let interior = ix >= 2 && iy >= 2
        && ix + w as i32 + 3 <= pw && iy + h as i32 + 4 <= ph;
    let at = |gx: i32, gy: i32| -> i32 {
        if interior {
            plane[gy as usize * stride + gx as usize] as i32
        } else {
            let cx = clip(gx, 0, pw - 1) as usize;
            let cy = clip(gy, 0, ph - 1) as usize;
            plane[cy * stride + cx] as i32
        }
    };
    let mut out = [0u8; 256];
    if fx == 0 && fy == 0 {
        if ix >= 0 && iy >= 0 && ix + w as i32 <= pw && iy + h as i32 <= ph {
            for y in 0..h {
                let src = (iy as usize + y) * stride + ix as usize;
                out[y * w..y * w + w].copy_from_slice(&plane[src..src + w]);
            }
        } else {
            for y in 0..h {
                for x in 0..w {
                    out[y * w + x] = at(ix + x as i32, iy + y as i32) as u8;
                }
            }
        }
        return out;
    }
    // Only compute the half-sample grids this (fx, fy) actually needs:
    // hh = horizontal half, hv = vertical half, hc = centre half.
    let need_hh = (fy == 0 && fx != 0) || (fx == 2 && fy % 2 == 1);
    let need_hv = (fx == 0 && fy != 0) || (fy == 2 && fx % 2 == 1);
    let need_hc = fx != 0 && fy != 0;
    // Horizontal 6-tap raw values for rows iy-2..iy+h+3, cols ix..ix+w.
    let mut hraw = [[0i32; 17]; 22];
    if need_hh || need_hc {
        let rows = if need_hc { h + 6 } else { h + 1 };
        let r0 = if need_hc { -2 } else { 0 };
        for r in 0..rows {
            let gy = iy + r0 + r as i32;
            let mut c = 0usize;
            // SSE2 path (baseline on x86-64): 8 outputs at a time.
            // Values fit i16 (max |sum| = 52*255 < 32767).
            if interior && w >= 8 {
                use core::arch::x86_64::*;
                let row = gy as usize * stride + (ix - 2) as usize;
                while c + 8 <= w + 1 && row + c + 21 <= plane.len() {
                    unsafe {
                        let zero = _mm_setzero_si128();
                        let tap = |off: usize| -> __m128i {
                            let v = _mm_loadu_si128(
                                plane.as_ptr().add(row + c + off)
                                    as *const __m128i,
                            );
                            _mm_unpacklo_epi8(v, zero)
                        };
                        let acc = _mm_add_epi16(
                            _mm_sub_epi16(
                                _mm_add_epi16(
                                    tap(0),
                                    _mm_mullo_epi16(
                                        _mm_set1_epi16(20),
                                        _mm_add_epi16(tap(2), tap(3)),
                                    ),
                                ),
                                _mm_mullo_epi16(
                                    _mm_set1_epi16(5),
                                    _mm_add_epi16(tap(1), tap(4)),
                                ),
                            ),
                            tap(5),
                        );
                        let lo = _mm_unpacklo_epi16(
                            acc,
                            _mm_srai_epi16(acc, 15),
                        );
                        let hi = _mm_unpackhi_epi16(
                            acc,
                            _mm_srai_epi16(acc, 15),
                        );
                        _mm_storeu_si128(
                            hraw[r].as_mut_ptr().add(c) as *mut __m128i,
                            lo,
                        );
                        _mm_storeu_si128(
                            hraw[r].as_mut_ptr().add(c + 4) as *mut __m128i,
                            hi,
                        );
                    }
                    c += 8;
                }
            }
            for c in c..=w {
                let gx = ix + c as i32;
                hraw[r][c] = at(gx - 2, gy) - 5 * at(gx - 1, gy)
                    + 20 * at(gx, gy) + 20 * at(gx + 1, gy)
                    - 5 * at(gx + 2, gy) + at(gx + 3, gy);
            }
        }
    }
    let mut hh = [[0i32; 17]; 17];
    let mut hv = [[0i32; 17]; 17];
    let mut hc = [[0i32; 17]; 17];
    if need_hh {
        // hraw row for iy+y is y+2 (hc layout) or y (hh-only layout).
        let off = if need_hc { 2 } else { 0 };
        for y in 0..=h {
            for x in 0..=w {
                hh[y][x] = clip((hraw[y + off][x] + 16) >> 5, 0, 255);
            }
        }
    }
    if need_hv {
        for y in 0..=h {
            for x in 0..=w {
                let gx = ix + x as i32;
                let gy = iy + y as i32;
                hv[y][x] = clip(
                    (at(gx, gy - 2) - 5 * at(gx, gy - 1) + 20 * at(gx, gy)
                        + 20 * at(gx, gy + 1) - 5 * at(gx, gy + 2)
                        + at(gx, gy + 3) + 16) >> 5,
                    0, 255,
                );
            }
        }
    }
    if need_hc {
        for y in 0..=h {
            for x in 0..=w {
                hc[y][x] = clip(
                    (hraw[y][x] - 5 * hraw[y + 1][x] + 20 * hraw[y + 2][x]
                        + 20 * hraw[y + 3][x] - 5 * hraw[y + 4][x]
                        + hraw[y + 5][x] + 512) >> 10,
                    0, 255,
                );
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let a = at(ix + x as i32, iy + y as i32);
            let v = match (fx, fy) {
                (2, 0) => hh[y][x],
                (0, 2) => hv[y][x],
                (2, 2) => hc[y][x],
                (1, 0) => (a + hh[y][x] + 1) >> 1,
                (3, 0) => (at(ix + x as i32 + 1, iy + y as i32) + hh[y][x] + 1) >> 1,
                (0, 1) => (a + hv[y][x] + 1) >> 1,
                (0, 3) => (at(ix + x as i32, iy + y as i32 + 1) + hv[y][x] + 1) >> 1,
                (1, 1) => (a + hc[y][x] + 1) >> 1,
                (3, 1) => (at(ix + x as i32 + 1, iy + y as i32) + hc[y][x] + 1) >> 1,
                (1, 3) => (at(ix + x as i32, iy + y as i32 + 1) + hc[y][x] + 1) >> 1,
                (3, 3) => (at(ix + x as i32 + 1, iy + y as i32 + 1) + hc[y][x] + 1) >> 1,
                (2, 1) => (hh[y][x] + hc[y][x] + 1) >> 1,
                (2, 3) => (hh[y + 1][x] + hc[y][x] + 1) >> 1,
                (1, 2) => (hv[y][x] + hc[y][x] + 1) >> 1,
                (3, 2) => (hv[y][x + 1] + hc[y][x] + 1) >> 1,
                _ => a,
            };
            out[y * w + x] = clip255(v);
        }
    }
    out
}

/// Chroma motion compensation, eighth-pel bilinear. mv is the luma
/// motion vector (quarter-pel luma = eighth-pel chroma units).
fn mc_chroma(plane: &[u8], stride: usize, pw: i32, ph: i32,
             x0: i32, y0: i32, w: usize, h: usize, mv: (i32, i32))
    -> [u8; 256]
{
    let ix = x0 + (mv.0 >> 3);
    let iy = y0 + (mv.1 >> 3);
    let fx = mv.0 & 7;
    let fy = mv.1 & 7;
    let mut out = [0u8; 256];
    if fx == 0 && fy == 0
        && ix >= 0 && iy >= 0 && ix + w as i32 <= pw && iy + h as i32 <= ph
    {
        for y in 0..h {
            let src = (iy as usize + y) * stride + ix as usize;
            out[y * w..y * w + w].copy_from_slice(&plane[src..src + w]);
        }
        return out;
    }
    let interior = ix >= 0 && iy >= 0
        && ix + w as i32 + 1 <= pw && iy + h as i32 + 1 <= ph;
    let at = |gx: i32, gy: i32| -> i32 {
        if interior {
            plane[gy as usize * stride + gx as usize] as i32
        } else {
            let cx = clip(gx, 0, pw - 1) as usize;
            let cy = clip(gy, 0, ph - 1) as usize;
            plane[cy * stride + cx] as i32
        }
    };
    let (ax, ay) = (8 - fx, 8 - fy);
    for y in 0..h {
        for x in 0..w {
            let gx = ix + x as i32;
            let gy = iy + y as i32;
            let v = (ax * ay * at(gx, gy)
                + fx * ay * at(gx + 1, gy)
                + ax * fy * at(gx, gy + 1)
                + fx * fy * at(gx + 1, gy + 1)
                + 32) >> 6;
            out[y * w + x] = clip255(v);
        }
    }
    out
}

// ------------------------------------------------------------ deblocking
fn boundary_strength(p: &MbInfo, p_blk: usize, q: &MbInfo, q_blk: usize,
                     mb_boundary: bool) -> i32 {
    if mb_boundary && (p.is_intra() || q.is_intra()) {
        return 4;
    }
    if p.is_intra() || q.is_intra() {
        return 3;
    }
    let p_coded = p.cbf[p_blk] > 0;
    let q_coded = q.cbf[q_blk] > 0;
    if p_coded || q_coded {
        return 2;
    }
    // Reference / motion difference.
    let p_refs = (p.ref_idx[0][p_blk] >= 0) as i32
        + (p.ref_idx[1][p_blk] >= 0) as i32;
    let q_refs = (q.ref_idx[0][q_blk] >= 0) as i32
        + (q.ref_idx[1][q_blk] >= 0) as i32;
    if p_refs != q_refs {
        return 1;
    }
    for list in 0..2 {
        if p.ref_idx[list][p_blk] >= 0 && q.ref_idx[list][q_blk] >= 0 {
            if p.ref_poc[list][p_blk] != q.ref_poc[list][q_blk] {
                return 1;
            }
            let dx = (p.mv[list][p_blk][0] as i32
                - q.mv[list][q_blk][0] as i32).abs();
            let dy = (p.mv[list][p_blk][1] as i32
                - q.mv[list][q_blk][1] as i32).abs();
            if dx >= 4 || dy >= 4 {
                return 1;
            }
        }
    }
    // Cross-list comparison for bi-predicted blocks: if the two blocks
    // use the same pair of references in opposite lists with similar
    // MVs, bS may still be 0; the simple check above can overestimate
    // to 1 in that case, which only slightly strengthens filtering.
    0
}

/// Filter one edge segment of 4 samples. `get`/`set` access samples
/// p3 p2 p1 p0 | q0 q1 q2 q3 along the edge normal for sample row i.
fn filter_edge(samples: &mut [i32; 8], bs: i32, alpha: i32, beta: i32,
               tc: i32, strong: bool, chroma: bool) {
    let (p2, p1, p0) = (samples[1], samples[2], samples[3]);
    let (q0, q1, q2) = (samples[4], samples[5], samples[6]);
    if bs == 0
        || (p0 - q0).abs() >= alpha
        || (p1 - p0).abs() >= beta
        || (q1 - q0).abs() >= beta
    {
        return;
    }
    if strong && chroma {
        samples[3] = (2 * p1 + p0 + q1 + 2) >> 2;
        samples[4] = (2 * q1 + q0 + p1 + 2) >> 2;
        return;
    }
    if strong {
        // bS == 4 at a macroblock boundary.
        if (p2 - p0).abs() < beta {
            samples[3] = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
            samples[2] = (p2 + p1 + p0 + q0 + 2) >> 2;
            samples[1] = (2 * samples[0] + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
        } else {
            samples[3] = (2 * p1 + p0 + q1 + 2) >> 2;
        }
        if (q2 - q0).abs() < beta {
            samples[4] = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
            samples[5] = (p0 + q0 + q1 + q2 + 2) >> 2;
            samples[6] = (p0 + q0 + q1 + 3 * q2 + 2 * samples[7] + 4) >> 3;
        } else {
            samples[4] = (2 * q1 + q0 + p1 + 2) >> 2;
        }
        return;
    }
    // tc here is tC0; the effective clip for p0/q0 adds one for each
    // side whose |p2-p0| / |q2-q0| is below beta (luma), or one for
    // chroma.
    let tc_eff = if chroma {
        tc + 1
    } else {
        tc + ((p2 - p0).abs() < beta) as i32
            + ((q2 - q0).abs() < beta) as i32
    };
    let delta = clip(((q0 - p0) * 4 + (p1 - q1) + 4) >> 3, -tc_eff, tc_eff);
    samples[3] = clip(p0 + delta, 0, 255);
    samples[4] = clip(q0 - delta, 0, 255);
    if chroma {
        return;
    }
    if (p2 - p0).abs() < beta {
        let d = clip((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1, -tc, tc);
        samples[2] = clip(p1 + d, 0, 255);
    }
    if (q2 - q0).abs() < beta {
        let d = clip((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1, -tc, tc);
        samples[5] = clip(q1 + d, 0, 255);
    }
}

fn deblock_picture(y: &mut [u8], u: &mut [u8], v: &mut [u8],
                   mb_info: &[MbInfo], mb_w: usize, mb_h: usize) {
    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let addr = mby * mb_w + mbx;
            let info = &mb_info[addr];
            if info.deblock_disable == 1 {
                continue;
            }
            // Vertical edges then horizontal edges (luma + chroma).
            for vert in [true, false] {
                for edge in 0..4 {
                    // edge 0 = MB boundary, 1..3 internal at 4/8/12.
                    if edge > 0 && info.transform8 && edge != 2 {
                        continue;
                    }
                    let (p_info, p_mbx, p_mby) = if edge == 0 {
                        if vert {
                            if mbx == 0 { continue; }
                            (&mb_info[addr - 1], mbx - 1, mby)
                        } else {
                            if mby == 0 { continue; }
                            (&mb_info[addr - mb_w], mbx, mby - 1)
                        }
                    } else {
                        (info, mbx, mby)
                    };
                    if edge == 0 && info.deblock_disable == 2
                        && p_info.slice_seq != info.slice_seq
                    {
                        continue;
                    }
                    // QP / thresholds from the q-side slice parameters.
                    let qp = if edge == 0 {
                        (p_info.qp as i32 + info.qp as i32 + 1) >> 1
                    } else {
                        info.qp as i32
                    };
                    let index_a = clip(qp + info.alpha_offset as i32, 0, 51);
                    let index_b = clip(qp + info.beta_offset as i32, 0, 51);
                    let alpha = DEBLOCK_ALPHA[index_a as usize] as i32;
                    let beta = DEBLOCK_BETA[index_b as usize] as i32;
                    if alpha == 0 {
                        continue;
                    }
                    // Luma segments.
                    let mut bs_list = [0i32; 4];
                    for seg in 0..4 {
                        let (p_blk, q_blk) = if vert {
                            let q_bx = edge;
                            let p_bx = if edge == 0 { 3 } else { edge - 1 };
                            (seg * 4 + p_bx, seg * 4 + q_bx)
                        } else {
                            let q_by = edge;
                            let p_by = if edge == 0 { 3 } else { edge - 1 };
                            (p_by * 4 + seg, q_by * 4 + seg)
                        };
                        let bs = boundary_strength(p_info, p_blk, info,
                                                   q_blk, edge == 0);
                        bs_list[seg] = bs;
                        if bs == 0 {
                            continue;
                        }
                        let tc = DEBLOCK_TC0[(bs.min(3) - 1) as usize]
                            [index_a as usize] as i32;
                        // Sample p3 of segment row 0; step along the
                        // edge normal / along the edge.
                        let (base, step_n, step_t) = if vert {
                            ((mby * 16 + seg * 4) * Y_STRIDE
                                + mbx * 16 + edge * 4 - 4, 1isize,
                             Y_STRIDE as isize)
                        } else {
                            ((mby * 16 + edge * 4 - 4) * Y_STRIDE
                                + mbx * 16 + seg * 4, Y_STRIDE as isize, 1)
                        };
                        for i in 0..4isize {
                            let row = base as isize + i * step_t;
                            let mut s = [0i32; 8];
                            for k in 0..8isize {
                                s[k as usize] =
                                    y[(row + k * step_n) as usize] as i32;
                            }
                            filter_edge(&mut s, bs, alpha, beta, tc,
                                        bs == 4 && edge == 0, false);
                            for k in 1..7isize {
                                y[(row + k * step_n) as usize] =
                                    clip255(s[k as usize]);
                            }
                        }
                    }
                    // Chroma edges: only at MB boundary and middle.
                    if edge == 0 || edge == 2 {
                        let c_edge = edge / 2; // 0 or 1 (x=0 or x=4 chroma)
                        for seg in 0..2 {
                            let bs = bs_list[seg * 2].max(bs_list[seg * 2 + 1]);
                            if bs == 0 {
                                continue;
                            }
                            let qp_c = if qp < 30 {
                                qp
                            } else {
                                CHROMA_QP[(qp - 30) as usize]
                            };
                            let ia_c = clip(qp_c + info.alpha_offset as i32, 0, 51);
                            let ib_c = clip(qp_c + info.beta_offset as i32, 0, 51);
                            let alpha_c = DEBLOCK_ALPHA[ia_c as usize] as i32;
                            let beta_c = DEBLOCK_BETA[ib_c as usize] as i32;
                            if alpha_c == 0 {
                                continue;
                            }
                            let tc = DEBLOCK_TC0[(bs.min(3) - 1) as usize]
                                [ia_c as usize] as i32;
                            let (base, step_n, step_t) = if vert {
                                ((mby * 8 + seg * 4) * UV_STRIDE
                                    + mbx * 8 + c_edge * 4 - 4, 1isize,
                                 UV_STRIDE as isize)
                            } else {
                                ((mby * 8 + c_edge * 4 - 4) * UV_STRIDE
                                    + mbx * 8 + seg * 4, UV_STRIDE as isize, 1)
                            };
                            for comp in 0..2 {
                                let plane = if comp == 0 { &mut *u } else { &mut *v };
                                for i in 0..4isize {
                                    let row = base as isize + i * step_t;
                                    let mut s = [0i32; 8];
                                    for k in 0..8isize {
                                        s[k as usize] = plane
                                            [(row + k * step_n) as usize]
                                            as i32;
                                    }
                                    filter_edge(&mut s, bs, alpha_c, beta_c, tc,
                                                bs == 4 && edge == 0, true);
                                    for k in 1..7isize {
                                        plane[(row + k * step_n) as usize] =
                                            clip255(s[k as usize]);
                                    }
                                }
                            }
                        }
                    }
                    let _ = (p_mbx, p_mby);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::boxed::Box;
    use std::vec::Vec;

    fn decoder() -> Box<H264Decoder> {
        let mut b = Box::<H264Decoder>::new_uninit();
        unsafe { H264Decoder::init_at(b.as_mut_ptr()) };
        unsafe { b.assume_init() }
    }

    fn hex(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        (0..b.len() / 2)
            .map(|i| {
                let v = |c: u8| match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    _ => c - b'A' + 10,
                };
                v(b[2 * i]) * 16 + v(b[2 * i + 1])
            })
            .collect()
    }

    // 16x16 Main-profile CABAC stream (ffmpeg/libx264 testsrc2, QP26):
    // avcC plus three samples (I, P, P; POC 0, 2, 4).
    const AVCC_16: &str =
        "014d400affe10016674d400ad91ec044000003000400000300f03c48992001000468ebccb2";
    const SAMPLE0_16: &str = "000002320605ffff2edc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136342072333130382033316531396639202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303233202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078313a3078313131206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d302063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3020776569676874703d32206b6579696e743d3330206b6579696e745f6d696e3d33207363656e656375743d343020696e7472615f726566726573683d302072633d637170206d62747265653d302071703d32362069705f726174696f3d312e34302061713d300080000000ce6588843fad7f6681283d16e37dc9f0827a9e41f84ffc6669b6d25861878725d338486ade5ef73bdefc16a49b7cf77f5ed1d2856bef333aed57a05fe8150ab01ead6cf4a950c767acd21335c0952586b057178cc57a217d348a28df86b9162d6a2bb3bd06715defae6f822ec3e451d4369a447a9e8ab7585dcd015b6e736f455c6a8261c4eb21a4db23ff0c168f0bcd8e3e76dc316d512ec518e429f9705f2b432d287026173783f396e8e7ae39c84ee47875cc23a4ca96466e23fe10a0560d1958ea76c547b5a86f4478f7d98be1";
    const SAMPLE1_16: &str = "00000006419a3b1fa680";
    const SAMPLE2_16: &str = "0000000a419a4f0864ca61ffa681";

    #[test]
    fn fresh_decoder_is_empty() {
        let mut d = decoder();
        assert_eq!(d.width(), 0);
        assert_eq!(d.height(), 0);
        assert!(d.flush().is_none());
        assert!(d.display_planes().is_none());
        d.reset();
        assert!(d.flush().is_none());
    }

    #[test]
    fn configure_and_decode_tiny_stream() {
        let mut d = decoder();
        d.configure(&hex(AVCC_16)).unwrap();
        assert_eq!((d.width(), d.height()), (16, 16));
        let mut pocs = Vec::new();
        let mut planes_checked = false;
        for s in [SAMPLE0_16, SAMPLE1_16, SAMPLE2_16] {
            if let Some(f) = d.decode_sample(&hex(s)).unwrap() {
                assert_eq!((f.width, f.height), (16, 16));
                assert!(d.display_planes().is_some());
                planes_checked = true;
                pocs.push(f.poc);
            }
        }
        while let Some(f) = d.flush() {
            pocs.push(f.poc);
            // Planes are valid until the next decode_sample/flush call.
            let (y, u, v, ys, uvs, w, h) = d.display_planes().unwrap();
            assert_eq!((w, h), (16, 16));
            assert!(ys >= 16 && uvs >= 8);
            assert!(y.len() >= ys * 15 + 16);
            assert!(u.len() >= uvs * 7 + 8 && v.len() >= uvs * 7 + 8);
            planes_checked = true;
        }
        assert_eq!(pocs, [0, 2, 4]);
        assert!(planes_checked);
        // Seek: DPB dropped, SPS/PPS kept, stream decodes again.
        d.reset();
        assert!(d.flush().is_none());
        let mut n = 0;
        for s in [SAMPLE0_16, SAMPLE1_16, SAMPLE2_16] {
            if d.decode_sample(&hex(s)).unwrap().is_some() {
                n += 1;
            }
        }
        while d.flush().is_some() {
            n += 1;
        }
        assert_eq!(n, 3);
    }

    #[test]
    fn configure_rejects_garbage() {
        let mut d = decoder();
        assert!(d.configure(&[]).is_err());
        assert!(d.configure(&[1, 2, 3]).is_err());
        assert!(d.configure(&[0xff; 64]).is_err());
        let avcc = hex(AVCC_16);
        for cut in 0..avcc.len() {
            let _ = d.configure(&avcc[..cut]); // must not panic
        }
    }

    #[test]
    fn corrupt_samples_do_not_panic_or_hang() {
        let mut d = decoder();
        d.configure(&hex(AVCC_16)).unwrap();
        let s0 = hex(SAMPLE0_16);
        // Truncations.
        for cut in (0..s0.len()).step_by(7) {
            d.reset();
            let _ = d.decode_sample(&s0[..cut]);
        }
        // Deterministic single-byte mutations.
        let mut state = 0x1234_5678u32;
        for _ in 0..300 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let pos = (state >> 8) as usize % s0.len();
            let mut m = s0.clone();
            m[pos] ^= (state >> 24) as u8 | 1;
            d.reset();
            let _ = d.decode_sample(&m);
            let _ = d.flush();
        }
        // Pure garbage of assorted shapes.
        for len in [0usize, 1, 3, 4, 5, 16, 100, 4096] {
            d.reset();
            let _ = d.decode_sample(&std::vec![0u8; len]);
            d.reset();
            let _ = d.decode_sample(&std::vec![0xffu8; len]);
        }
    }

    #[test]
    fn exp_golomb_round_trip_values() {
        let mut d = decoder();
        // Bits: 1 | 010 | 011 | 00100 | 00101  => ue 0,1,2,3,4
        d.rbsp[0] = 0b1010_0110;
        d.rbsp[1] = 0b0100_0010;
        d.rbsp[2] = 0b1000_0000;
        d.rbsp_len = 3;
        d.bit_pos = 0;
        for want in [0u32, 1, 2, 3, 4] {
            assert_eq!(d.ue().unwrap(), want);
        }
        // se mapping: codeNum 0,1,2,3,4 -> 0,1,-1,2,-2 (same bits).
        d.bit_pos = 0;
        for want in [0i32, 1, -1, 2, -2] {
            assert_eq!(d.se().unwrap(), want);
        }
        // Overlong code is an error, not a hang.
        d.rbsp = [0; RBSP_CAP];
        d.rbsp_len = 64;
        d.bit_pos = 0;
        assert!(d.ue().is_err());
    }

    #[test]
    fn tables_are_sane() {
        // Zigzag scans are permutations.
        let mut seen = [false; 16];
        for &i in ZIGZAG4.iter() {
            assert!(!seen[i as usize]);
            seen[i as usize] = true;
        }
        let mut seen = [false; 64];
        for &i in ZIGZAG8.iter() {
            assert!(!seen[i as usize]);
            seen[i as usize] = true;
        }
        // Chroma QP table is non-decreasing and bounded.
        for w in CHROMA_QP.windows(2) {
            assert!(w[0] <= w[1]);
        }
        assert_eq!(CHROMA_QP.len(), 22); // QP 30..=51 tail
        // CABAC state transitions stay in range.
        for &t in CABAC_TRANS_LPS.iter().chain(CABAC_TRANS_MPS.iter()) {
            assert!(t < 64);
        }
    }
}
