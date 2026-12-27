//! Pure-Rust ITU-T H.265 / HEVC Main and Main 10 4:2:0 decoder.
//!
//! Supports HEVC Main and Main 10 streams (including I/P/B slices, B-pyramid
//! POC reordering, WPP & tile entry points, SAO, AMP, weighted uni/bi-prediction,
//! sign data hiding, adaptive quantization `cu_qp_delta`, temporal MVP, scaling
//! lists, 35-mode intra prediction with strong smoothing, 4x4 DST + 4..32 DCT,
//! in-loop deblocking, PCM coding units, and conformance window cropping).

use super::dsp::{
    apply_sao_picture, deblock_picture, intra_predict_block, inverse_transform_2d, mc_chroma_pred,
    mc_luma_pred, write_bi_pred, write_uni_pred, CtuSaoParams, DeblockBlockInfo,
};
use super::syntax::{
    parse_pps, parse_slice_header, parse_sps, HevcPps, HevcSps, SliceHeader, SLICE_B, SLICE_I,
    SLICE_P,
};
use super::tables::{
    ctx, map_chroma_qp_420, CABAC_INIT_VALUES, DIAG_SCAN_2X2_X, DIAG_SCAN_2X2_Y, DIAG_SCAN_4X4_X,
    DIAG_SCAN_4X4_Y, DIAG_SCAN_8X8_X, DIAG_SCAN_8X8_Y, HEVC_CONTEXT_COUNT, HORIZ_SCAN_2X2_X,
    HORIZ_SCAN_2X2_Y, HORIZ_SCAN_4X4_X, HORIZ_SCAN_4X4_Y, LEVEL_SCALE, RANGE_TAB_LPS, SIG_CTX_MAP,
    TRANS_IDX_LPS, TRANS_IDX_MPS,
};
use super::SignalPicture;
use crate::hevc_av1::{
    parse_hvcc, parse_nal_header, remove_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};

type R<T> = Result<T, String>;

/// Eight-bit delivery picture after conformance cropping. Higher-depth sources are rounded.
#[derive(Clone)]
pub struct DecodedHevcFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

// ---------------------------------------------------------------------------
// CABAC Engine (ITU-T H.265 Clause 9.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CabacCtx {
    state: u8,
    mps: u8,
}

impl CabacCtx {
    fn from_init(init_val: u8, slice_qp_y: i32) -> Self {
        let qp = slice_qp_y.clamp(0, 51);
        let slope = i32::from(init_val >> 4) * 5 - 45;
        let offset = (i32::from(init_val & 15) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        if pre <= 63 {
            Self {
                state: (63 - pre) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre - 64) as u8,
                mps: 1,
            }
        }
    }
}

struct CabacDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bits_left: u8,
    range: u16,
    offset: u16,
    ctxs: [CabacCtx; HEVC_CONTEXT_COUNT],
}

impl<'a> CabacDecoder<'a> {
    fn new(data: &'a [u8], start_byte: usize, init_type: usize, slice_qp_y: i32) -> Self {
        let mut dec = Self {
            data,
            byte_pos: start_byte,
            bit_buf: 0,
            bits_left: 0,
            range: 510,
            offset: 0,
            ctxs: [CabacCtx { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT],
        };
        dec.init_contexts(init_type, slice_qp_y);
        dec.reinit_arithmetic(start_byte);
        dec
    }

    fn init_contexts(&mut self, init_type: usize, slice_qp_y: i32) {
        let table = &CABAC_INIT_VALUES[init_type.min(2)];
        for i in 0..HEVC_CONTEXT_COUNT {
            self.ctxs[i] = CabacCtx::from_init(table[i], slice_qp_y);
        }
    }

    fn reinit_arithmetic(&mut self, byte_pos: usize) {
        self.byte_pos = byte_pos.min(self.data.len());
        self.bit_buf = 0;
        self.bits_left = 0;
        self.range = 510;
        self.offset = 0;
        for _ in 0..9 {
            self.offset = (self.offset << 1) | self.read_bit();
        }
    }

    #[inline]
    fn read_bit(&mut self) -> u16 {
        if self.bits_left == 0 {
            let b = self.data.get(self.byte_pos).copied().unwrap_or(0);
            if self.byte_pos < self.data.len() {
                self.byte_pos += 1;
            }
            self.bit_buf = u32::from(b);
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        ((self.bit_buf >> self.bits_left) & 1) as u16
    }

    #[inline]
    fn decode_bin(&mut self, ctx_idx: usize) -> u8 {
        let q = usize::from((self.range >> 6) & 3);
        let c = &mut self.ctxs[ctx_idx];
        let r_lps = RANGE_TAB_LPS[usize::from(c.state)][q];
        self.range -= r_lps;
        let bin;
        if self.offset >= self.range {
            bin = 1 - c.mps;
            self.offset -= self.range;
            self.range = r_lps;
            if c.state == 0 {
                c.mps ^= 1;
            }
            c.state = TRANS_IDX_LPS[usize::from(c.state)];
        } else {
            bin = c.mps;
            c.state = TRANS_IDX_MPS[usize::from(c.state)];
        }
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | self.read_bit();
        }
        bin
    }

    #[inline]
    fn decode_bypass(&mut self) -> u8 {
        self.offset = (self.offset << 1) | self.read_bit();
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    #[inline]
    fn decode_bypass_bits(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.decode_bypass());
        }
        v
    }

    #[inline]
    fn decode_terminate(&mut self) -> u8 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.read_bit();
            }
            0
        }
    }

    /// Return the current RBSP byte index right after `decode_terminate() == 1` + alignment
    /// (used for PCM coding unit payloads and substream boundaries).
    fn pcm_aligned_byte_pos(&self) -> usize {
        // ITU-T H.265 §9.3.4.3.5: `reinit_arithmetic` prefetched 9 bits and each
        // renormalization consumed 1 bit (`total_bits_read = k + 9`). `EncodeFlush`
        // emits those 9 arithmetic bits plus 1 stop bit (`k + 10`) padded with
        // `pcm_alignment_zero_bit` to the next byte boundary.
        let total_bits_read = self.byte_pos * 8 - usize::from(self.bits_left);
        (total_bits_read + 1).div_ceil(8)
    }

    fn decode_tu_bypass(&mut self, max_val: usize) -> usize {
        let mut v = 0usize;
        while v < max_val && self.decode_bypass() != 0 {
            v += 1;
        }
        v
    }

    fn decode_eg0_bypass(&mut self, k: usize) -> u32 {
        let mut prefix = 0usize;
        while prefix < 24 && self.decode_bypass() != 0 {
            prefix += 1;
        }
        let suf_bits = prefix + k;
        let suf = self.decode_bypass_bits(suf_bits.min(24));
        (((1u32 << prefix) - 1) << k) + suf
    }

    fn decode_cu_qp_delta(&mut self) -> i32 {
        let mut prefix = 0i32;
        while prefix < 5 {
            let inc = if prefix == 0 { 0 } else { 1 };
            if self.decode_bin(ctx::CU_QP_DELTA + inc) == 0 {
                break;
            }
            prefix += 1;
        }
        let abs_val = if prefix >= 5 {
            5 + self.decode_eg0_bypass(0) as i32
        } else {
            prefix
        };
        if abs_val == 0 {
            0
        } else if self.decode_bypass() != 0 {
            -abs_val
        } else {
            abs_val
        }
    }
}

// ---------------------------------------------------------------------------
// Motion Field, DPB Picture & Partitioning Types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct MvField {
    pred_l0: bool,
    pred_l1: bool,
    ref_idx_l0: i8,
    ref_idx_l1: i8,
    lt_l0: bool,
    lt_l1: bool,
    poc_l0: i32,
    poc_l1: i32,
    mv_l0: [i16; 2],
    mv_l1: [i16; 2],
}

impl MvField {
    fn same_merge_cand(self, other: Self) -> bool {
        if self.pred_l0 != other.pred_l0 || self.pred_l1 != other.pred_l1 {
            return false;
        }
        if self.pred_l0 && (self.ref_idx_l0 != other.ref_idx_l0 || self.mv_l0 != other.mv_l0) {
            return false;
        }
        if self.pred_l1 && (self.ref_idx_l1 != other.ref_idx_l1 || self.mv_l1 != other.mv_l1) {
            return false;
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartMode {
    Part2Nx2N,
    Part2NxN,
    PartNx2N,
    PartNxN,
    Part2NxnU,
    Part2NxnD,
    PartnLx2N,
    PartnRx2N,
}

#[derive(Clone)]
struct DpbPicture {
    poc: i32,
    width: usize,
    height: usize,
    depth: u8,
    color: (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
    crop_left: usize,
    crop_right: usize,
    crop_top: usize,
    crop_bottom: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    /// 16x16-grid motion vectors for Temporal MVP.
    mv_16: Vec<MvField>,
    mv_w16: usize,
    is_ref: bool,
    is_long_term: bool,
    output_needed: bool,
}

impl DpbPicture {
    fn to_cropped_frame(&self) -> SignalPicture {
        let dw = self.width - self.crop_left - self.crop_right;
        let dh = self.height - self.crop_top - self.crop_bottom;
        let cw = self.width / 2;
        let dcw = dw / 2;
        let dch = dh / 2;
        if self.crop_left == 0
            && self.crop_right == 0
            && self.crop_top == 0
            && self.crop_bottom == 0
        {
            return SignalPicture {
                width: dw,
                height: dh,
                y: self.y.clone(),
                u: self.u.clone(),
                v: self.v.clone(),
                depth: self.depth,
                color: self.color,
            };
        }
        let mut y = Vec::with_capacity(dw * dh);
        for row in 0..dh {
            let sy = self.crop_top + row;
            let start = sy * self.width + self.crop_left;
            y.extend_from_slice(&self.y[start..start + dw]);
        }
        let mut u = Vec::with_capacity(dcw * dch);
        let mut v = Vec::with_capacity(dcw * dch);
        let cl = self.crop_left / 2;
        let ct = self.crop_top / 2;
        for row in 0..dch {
            let sy = ct + row;
            let start = sy * cw + cl;
            u.extend_from_slice(&self.u[start..start + dcw]);
            v.extend_from_slice(&self.v[start..start + dcw]);
        }
        SignalPicture {
            width: dw,
            height: dh,
            y,
            u,
            v,
            depth: self.depth,
            color: self.color,
        }
    }
}

// ---------------------------------------------------------------------------
// Active Picture State (during slice decoding)
// ---------------------------------------------------------------------------

struct ActivePicture {
    sps: HevcSps,
    pps: HevcPps,
    poc: i32,
    pic_output_flag: bool,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    // Per-CTB maps
    ctb_tile_id: Vec<u16>,
    ctb_slice_addr: Vec<u32>,
    ctb_ts_to_rs: Vec<usize>,
    ctb_rs_to_ts: Vec<usize>,
    sao_ctus: Vec<CtuSaoParams>,
    // Per-MinCb maps
    cb_depth: Vec<u8>,
    cb_skip: Vec<bool>,
    cb_qp_y: Vec<i8>,
    // Per-4x4 maps
    bw4: usize,
    bh4: usize,
    decoded_4x4: Vec<bool>,
    intra_mode_4x4: Vec<u8>,
    is_intra_4x4: Vec<bool>,
    mv_4x4: Vec<MvField>,
    deblock_info: Vec<DeblockBlockInfo>,
    ver_tu_edge: Vec<bool>,
    hor_tu_edge: Vec<bool>,
    ver_pu_edge: Vec<bool>,
    hor_pu_edge: Vec<bool>,
    bypass_lf_4x4: Vec<bool>,
    // QP prediction state
    prev_qp_y: i32,
    cur_qp_y: i32,
    qg_qp_delta_coded: bool,
    qg_x: usize,
    qg_y: usize,
    qg_pred_y: i32,
    // Active slice state
    cur_slice_addr: u32,
    cur_tile_id: u16,
    ref_list: [Vec<usize>; 2], // indices into DPB
    ref_poc: [Vec<i32>; 2],
    ref_is_lt: [Vec<bool>; 2],
}

impl ActivePicture {
    fn new(sps: HevcSps, pps: HevcPps, poc: i32, pic_output_flag: bool) -> Self {
        let ctb_cnt = sps.ctb_width * sps.ctb_height;
        let mut ctb_tile_id = vec![0u16; ctb_cnt];
        let mut ctb_ts_to_rs = Vec::with_capacity(ctb_cnt);
        let mut ctb_rs_to_ts = vec![0usize; ctb_cnt];

        let num_tcols = pps.tile_col_bd.len() - 1;
        let num_trows = pps.tile_row_bd.len() - 1;
        let mut tid = 0u16;
        for tr in 0..num_trows {
            let y0 = pps.tile_row_bd[tr];
            let y1 = pps.tile_row_bd[tr + 1];
            for tc in 0..num_tcols {
                let x0 = pps.tile_col_bd[tc];
                let x1 = pps.tile_col_bd[tc + 1];
                for cy in y0..y1 {
                    for cx in x0..x1 {
                        let rs = cy * sps.ctb_width + cx;
                        let ts = ctb_ts_to_rs.len();
                        ctb_tile_id[rs] = tid;
                        ctb_ts_to_rs.push(rs);
                        ctb_rs_to_ts[rs] = ts;
                    }
                }
                tid = tid.saturating_add(1);
            }
        }

        let min_cb_cnt = sps.min_cb_width * sps.min_cb_height;
        let bw4 = sps.width / 4;
        let bh4 = sps.height / 4;
        let cnt4 = bw4 * bh4;

        Self {
            y: vec![1u16 << (sps.bit_depth - 1); sps.width * sps.height],
            u: vec![1u16 << (sps.bit_depth - 1); (sps.width / 2) * (sps.height / 2)],
            v: vec![1u16 << (sps.bit_depth - 1); (sps.width / 2) * (sps.height / 2)],
            ctb_tile_id,
            ctb_slice_addr: vec![u32::MAX; ctb_cnt],
            ctb_ts_to_rs,
            ctb_rs_to_ts,
            sao_ctus: vec![CtuSaoParams::default(); ctb_cnt],
            cb_depth: vec![0u8; min_cb_cnt],
            cb_skip: vec![false; min_cb_cnt],
            cb_qp_y: vec![26i8; min_cb_cnt],
            bw4,
            bh4,
            decoded_4x4: vec![false; cnt4],
            intra_mode_4x4: vec![1u8; cnt4], // INTRA_DC default
            is_intra_4x4: vec![false; cnt4],
            mv_4x4: vec![MvField::default(); cnt4],
            deblock_info: vec![DeblockBlockInfo::default(); cnt4],
            ver_tu_edge: vec![false; cnt4],
            hor_tu_edge: vec![false; cnt4],
            ver_pu_edge: vec![false; cnt4],
            hor_pu_edge: vec![false; cnt4],
            bypass_lf_4x4: vec![false; cnt4],
            prev_qp_y: 26,
            cur_qp_y: 26,
            qg_qp_delta_coded: false,
            qg_x: usize::MAX,
            qg_y: usize::MAX,
            qg_pred_y: 26,
            cur_slice_addr: 0,
            cur_tile_id: 0,
            ref_list: [Vec::new(), Vec::new()],
            ref_poc: [Vec::new(), Vec::new()],
            ref_is_lt: [Vec::new(), Vec::new()],
            sps,
            pps,
            poc,
            pic_output_flag,
        }
    }

    #[inline]
    fn idx4(&self, x: usize, y: usize) -> usize {
        (y >> 2) * self.bw4 + (x >> 2)
    }

    #[inline]
    fn idx_cb(&self, x: usize, y: usize) -> usize {
        (y >> self.sps.log2_min_cb_size) * self.sps.min_cb_width + (x >> self.sps.log2_min_cb_size)
    }

    #[inline]
    fn ctb_rs(&self, x: usize, y: usize) -> usize {
        (y >> self.sps.log2_ctb_size) * self.sps.ctb_width + (x >> self.sps.log2_ctb_size)
    }

    #[inline]
    fn is_neighbor_avail(&self, nb_x: i32, nb_y: i32) -> bool {
        if nb_x < 0 || nb_y < 0 {
            return false;
        }
        let ux = nb_x as usize;
        let uy = nb_y as usize;
        if ux >= self.sps.width || uy >= self.sps.height {
            return false;
        }
        let rs = self.ctb_rs(ux, uy);
        if self.ctb_tile_id[rs] != self.cur_tile_id
            || self.ctb_slice_addr[rs] != self.cur_slice_addr
        {
            return false;
        }
        self.decoded_4x4[self.idx4(ux, uy)]
    }

    fn qpy_pred(&self, x_qg: usize, y_qg: usize) -> i32 {
        let ctb_mask = (1usize << self.sps.log2_ctb_size) - 1;
        let q_a = if (x_qg & ctb_mask) != 0
            && x_qg > 0
            && self.is_neighbor_avail(x_qg as i32 - 1, y_qg as i32)
        {
            i32::from(self.cb_qp_y[self.idx_cb(x_qg - 1, y_qg)])
        } else {
            self.prev_qp_y
        };
        let q_b = if (y_qg & ctb_mask) != 0
            && y_qg > 0
            && self.is_neighbor_avail(x_qg as i32, y_qg as i32 - 1)
        {
            i32::from(self.cb_qp_y[self.idx_cb(x_qg, y_qg - 1)])
        } else {
            self.prev_qp_y
        };
        let predicted = (q_a + q_b + 1) >> 1;
        predicted
    }

    fn set_cu_qp_map(&mut self, x0: usize, y0: usize, cb_size: usize, qp: i32) {
        let step = 1usize << self.sps.log2_min_cb_size;
        let offset = 6 * (i32::from(self.sps.bit_depth) - 8);
        let qp8 = qp.clamp(-offset, 51) as i8;
        let mut y = y0;
        while y < (y0 + cb_size).min(self.sps.height) {
            let mut x = x0;
            while x < (x0 + cb_size).min(self.sps.width) {
                let idx = self.idx_cb(x, y);
                self.cb_qp_y[idx] = qp8;
                x += step;
            }
            y += step;
        }
        let mut y4 = y0;
        while y4 < (y0 + cb_size).min(self.sps.height) {
            let mut x4 = x0;
            while x4 < (x0 + cb_size).min(self.sps.width) {
                let i4 = self.idx4(x4, y4);
                self.deblock_info[i4].qp_y = qp8;
                x4 += 4;
            }
            y4 += 4;
        }
    }

    fn finish_to_dpb(mut self) -> DpbPicture {
        deblock_picture(
            &self.sps,
            &self.pps,
            &mut self.y,
            &mut self.u,
            &mut self.v,
            &self.deblock_info,
            &self.ver_tu_edge,
            &self.hor_tu_edge,
            &self.ver_pu_edge,
            &self.hor_pu_edge,
        );
        apply_sao_picture(
            &self.sps,
            &mut self.y,
            &mut self.u,
            &mut self.v,
            &self.sao_ctus,
            &self.bypass_lf_4x4,
        );
        let mv_w16 = self.sps.width.div_ceil(16);
        let mv_h16 = self.sps.height.div_ceil(16);
        let mut mv_16 = vec![MvField::default(); mv_w16 * mv_h16];
        for y16 in 0..mv_h16 {
            let by = (y16 * 4).min(self.bh4 - 1);
            for x16 in 0..mv_w16 {
                let bx = (x16 * 4).min(self.bw4 - 1);
                mv_16[y16 * mv_w16 + x16] = self.mv_4x4[by * self.bw4 + bx];
            }
        }
        DpbPicture {
            depth: self.sps.bit_depth,
            color: self.sps.color,
            poc: self.poc,
            width: self.sps.width,
            height: self.sps.height,
            crop_left: self.sps.crop_left,
            crop_right: self.sps.crop_right,
            crop_top: self.sps.crop_top,
            crop_bottom: self.sps.crop_bottom,
            y: self.y,
            u: self.u,
            v: self.v,
            mv_16,
            mv_w16,
            is_ref: true,
            is_long_term: false,
            output_needed: self.pic_output_flag,
        }
    }
}

// ---------------------------------------------------------------------------
// HEVC Main Profile Decoder State Machine
// ---------------------------------------------------------------------------

pub(super) struct HevcMainDecoder {
    sps_map: Vec<Option<HevcSps>>,
    pps_map: Vec<Option<HevcPps>>,
    dpb: Vec<DpbPicture>,
    active: Option<ActivePicture>,
    prev_indep_hdr: Option<SliceHeader>,
    dep_slice_ctx: Option<[CabacCtx; HEVC_CONTEXT_COUNT]>,
    dep_wpp_ctx: Option<[CabacCtx; HEVC_CONTEXT_COUNT]>,
    dep_prev_qp_y: i32,
    prev_poc_lsb: u32,
    prev_poc_msb: i32,
    first_pic_seen: bool,
    no_rasl_output: bool,
    output_queue: Vec<SignalPicture>,
    pub(super) frame_rate: Option<(u32, u32)>,
}

impl HevcMainDecoder {
    pub(super) fn new() -> Self {
        Self {
            sps_map: vec![None; 16],
            pps_map: vec![None; 64],
            dpb: Vec::new(),
            active: None,
            prev_indep_hdr: None,
            dep_slice_ctx: None,
            dep_wpp_ctx: None,
            dep_prev_qp_y: 26,
            prev_poc_lsb: 0,
            prev_poc_msb: 0,
            first_pic_seen: false,
            no_rasl_output: true,
            output_queue: Vec::new(),
            frame_rate: None,
        }
    }

    pub(super) fn feed_nal(&mut self, nal: &[u8]) -> R<()> {
        if nal.len() < 2 {
            return Ok(());
        }
        let hdr = parse_nal_header(nal)?;
        if hdr.layer_id != 0 {
            return Ok(());
        }
        let nal_type = hdr.unit_type;
        match nal_type {
            VIDEO_PARAMETER_SET | 35..=40 => {
                // VPS / AUD / EOS / EOB / FD / SEI
                Ok(())
            }
            SEQUENCE_PARAMETER_SET => {
                let rbsp = remove_emulation_prevention(&nal[2..]);
                let sps = parse_sps(&rbsp)?;
                if let Some(fr) = sps.frame_rate {
                    self.frame_rate = Some(fr);
                }
                let id = sps.sps_id as usize;
                self.sps_map[id] = Some(sps);
                Ok(())
            }
            PICTURE_PARAMETER_SET => {
                let rbsp = remove_emulation_prevention(&nal[2..]);
                let pps = parse_pps(&rbsp, &self.sps_map)?;
                let id = pps.pps_id as usize;
                self.pps_map[id] = Some(pps);
                Ok(())
            }
            0..=21 => self.decode_slice_nal(nal_type, hdr.temporal_id, &nal[2..]),
            _ => Ok(()),
        }
    }

    pub(super) fn drain_ready(&mut self) -> Vec<SignalPicture> {
        std::mem::take(&mut self.output_queue)
    }

    pub(super) fn flush(&mut self) -> Vec<SignalPicture> {
        self.finalize_active_picture();
        self.drain_dpb_all();
        std::mem::take(&mut self.output_queue)
    }

    fn finalize_active_picture(&mut self) {
        let Some(active) = self.active.take() else {
            return;
        };
        super::dsp::set_sample_depth(active.sps.bit_depth);
        let reorder_limit = active.sps.max_num_reorder_pics;
        let pic = active.finish_to_dpb();
        self.dpb.push(pic);

        // Emit ready pictures in ascending POC order whenever buffered outputs exceed max_num_reorder_pics.
        loop {
            let output_cnt = self.dpb.iter().filter(|p| p.output_needed).count();
            if output_cnt <= reorder_limit {
                break;
            }
            let min_idx = self
                .dpb
                .iter()
                .enumerate()
                .filter(|(_, p)| p.output_needed)
                .min_by_key(|(_, p)| p.poc)
                .map(|(i, _)| i);
            if let Some(i) = min_idx {
                self.output_queue.push(self.dpb[i].to_cropped_frame());
                self.dpb[i].output_needed = false;
            } else {
                break;
            }
        }
        // Evict non-reference pictures that have already been output.
        self.dpb.retain(|p| p.is_ref || p.output_needed);
    }

    fn drain_dpb_all(&mut self) {
        loop {
            let min_idx = self
                .dpb
                .iter()
                .enumerate()
                .filter(|(_, p)| p.output_needed)
                .min_by_key(|(_, p)| p.poc)
                .map(|(i, _)| i);
            if let Some(i) = min_idx {
                self.output_queue.push(self.dpb[i].to_cropped_frame());
                self.dpb[i].output_needed = false;
            } else {
                break;
            }
        }
        self.dpb.retain(|p| p.is_ref);
    }

    fn compute_poc(&mut self, sps: &HevcSps, hdr: &SliceHeader) -> i32 {
        let is_idr = hdr.nal_unit_type == 19 || hdr.nal_unit_type == 20;
        let is_bla = (16..=18).contains(&hdr.nal_unit_type);
        let is_cra = hdr.nal_unit_type == 21;
        let is_irap = is_idr || is_bla || is_cra;

        if is_idr {
            self.no_rasl_output = true;
            self.prev_poc_lsb = 0;
            self.prev_poc_msb = 0;
            return 0;
        }
        if is_irap && (!self.first_pic_seen || is_bla) {
            self.no_rasl_output = true;
            self.prev_poc_lsb = hdr.poc_lsb;
            self.prev_poc_msb = 0;
            return hdr.poc_lsb as i32;
        }
        if is_cra {
            self.no_rasl_output = false;
        }

        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = hdr.poc_lsb as i32;
        let prev_lsb = self.prev_poc_lsb as i32;
        let msb = if lsb < prev_lsb && (prev_lsb - lsb) >= (max_lsb >> 1) {
            self.prev_poc_msb + max_lsb
        } else if lsb > prev_lsb && (lsb - prev_lsb) > (max_lsb >> 1) {
            self.prev_poc_msb - max_lsb
        } else {
            self.prev_poc_msb
        };
        let poc = msb + lsb;

        let is_slnr_or_radl_rasl = matches!(hdr.nal_unit_type, 0 | 2 | 4 | 6 | 7 | 8 | 9);
        if hdr.temporal_id == 0 && !is_slnr_or_radl_rasl {
            self.prev_poc_lsb = hdr.poc_lsb;
            self.prev_poc_msb = msb;
        }
        poc
    }

    fn build_ref_lists(
        &mut self,
        sps: &HevcSps,
        hdr: &SliceHeader,
        poc: i32,
    ) -> ([Vec<usize>; 2], [Vec<i32>; 2], [Vec<bool>; 2]) {
        let mut st_curr_before = Vec::new();
        let mut st_curr_after = Vec::new();
        let mut st_foll = Vec::new();
        let mut lt_curr = Vec::new();
        let mut lt_foll = Vec::new();

        for (&dp, &used) in hdr
            .st_rps
            .delta_poc_s0
            .iter()
            .zip(hdr.st_rps.used_s0.iter())
        {
            let target = poc + dp;
            if used {
                st_curr_before.push(target);
            } else {
                st_foll.push(target);
            }
        }
        for (&dp, &used) in hdr
            .st_rps
            .delta_poc_s1
            .iter()
            .zip(hdr.st_rps.used_s1.iter())
        {
            let target = poc + dp;
            if used {
                st_curr_after.push(target);
            } else {
                st_foll.push(target);
            }
        }
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let mut prev_delta_msb = 0u32;
        for (idx, &(lsb, used, msb_cycle)) in hdr.lt_pocs.iter().enumerate() {
            let target = if let Some(cyc) = msb_cycle {
                let d = if idx == 0 { cyc } else { prev_delta_msb + cyc };
                prev_delta_msb = d;
                poc - (d as i32) * max_lsb - (poc & (max_lsb - 1)) + (lsb as i32)
            } else {
                // Match by LSB
                self.dpb
                    .iter()
                    .find(|p| p.is_ref && ((p.poc & (max_lsb - 1)) as u32) == lsb)
                    .map_or(lsb as i32, |p| p.poc)
            };
            if used {
                lt_curr.push(target);
            } else {
                lt_foll.push(target);
            }
        }

        // Mark reference pictures in DPB according to RPS (Clause 8.3.2).
        for p in &mut self.dpb {
            p.is_ref = false;
            p.is_long_term = false;
        }
        let find_dpb = |dpb: &mut [DpbPicture], target_poc: i32, is_lt: bool| -> Option<usize> {
            let idx = dpb.iter().position(|p| p.poc == target_poc)?;
            dpb[idx].is_ref = true;
            dpb[idx].is_long_term = is_lt;
            Some(idx)
        };
        let mut rps_st_before = Vec::new();
        for &tp in &st_curr_before {
            if let Some(i) = find_dpb(&mut self.dpb, tp, false) {
                rps_st_before.push((i, tp, false));
            }
        }
        let mut rps_st_after = Vec::new();
        for &tp in &st_curr_after {
            if let Some(i) = find_dpb(&mut self.dpb, tp, false) {
                rps_st_after.push((i, tp, false));
            }
        }
        for &tp in &st_foll {
            let _ = find_dpb(&mut self.dpb, tp, false);
        }
        let mut rps_lt_curr = Vec::new();
        for &tp in &lt_curr {
            if let Some(i) = find_dpb(&mut self.dpb, tp, true) {
                rps_lt_curr.push((i, tp, true));
            }
        }
        for &tp in &lt_foll {
            let _ = find_dpb(&mut self.dpb, tp, true);
        }

        if hdr.slice_type == SLICE_I {
            return (
                [Vec::new(), Vec::new()],
                [Vec::new(), Vec::new()],
                [Vec::new(), Vec::new()],
            );
        }

        let mut temp_l0 = Vec::new();
        temp_l0.extend_from_slice(&rps_st_before);
        temp_l0.extend_from_slice(&rps_st_after);
        temp_l0.extend_from_slice(&rps_lt_curr);
        if temp_l0.is_empty() && !self.dpb.is_empty() {
            let fallback = self.dpb.len() - 1;
            temp_l0.push((fallback, self.dpb[fallback].poc, false));
        }

        let mut l0_idx = Vec::with_capacity(hdr.num_ref_idx_l0_active);
        let mut l0_poc = Vec::with_capacity(hdr.num_ref_idx_l0_active);
        let mut l0_lt = Vec::with_capacity(hdr.num_ref_idx_l0_active);
        for i in 0..hdr.num_ref_idx_l0_active {
            let pick = hdr
                .list_mod_l0
                .as_ref()
                .and_then(|m| m.get(i).copied())
                .unwrap_or(i);
            let &(di, dp, lt) = &temp_l0[pick % temp_l0.len().max(1)];
            l0_idx.push(di);
            l0_poc.push(dp);
            l0_lt.push(lt);
        }

        let mut l1_idx = Vec::new();
        let mut l1_poc = Vec::new();
        let mut l1_lt = Vec::new();
        if hdr.slice_type == SLICE_B {
            let mut temp_l1 = Vec::new();
            temp_l1.extend_from_slice(&rps_st_after);
            temp_l1.extend_from_slice(&rps_st_before);
            temp_l1.extend_from_slice(&rps_lt_curr);
            if temp_l1.is_empty() {
                temp_l1 = temp_l0.clone();
            }
            for i in 0..hdr.num_ref_idx_l1_active {
                let pick = hdr
                    .list_mod_l1
                    .as_ref()
                    .and_then(|m| m.get(i).copied())
                    .unwrap_or(i);
                let &(di, dp, lt) = &temp_l1[pick % temp_l1.len().max(1)];
                l1_idx.push(di);
                l1_poc.push(dp);
                l1_lt.push(lt);
            }
        }

        ([l0_idx, l1_idx], [l0_poc, l1_poc], [l0_lt, l1_lt])
    }

    fn decode_slice_nal(&mut self, nal_type: u8, temporal_id: u8, payload: &[u8]) -> R<()> {
        // Skip undecodable RASL pictures immediately following an initial CRA/BLA.
        if (nal_type == 8 || nal_type == 9) && self.no_rasl_output {
            return Ok(());
        }
        let (rbsp, raw_to_rbsp) = remove_epb_with_map(payload);
        let hdr = parse_slice_header(
            &rbsp,
            nal_type,
            temporal_id,
            &self.sps_map,
            &self.pps_map,
            self.prev_indep_hdr.as_ref(),
        )?;
        let pps = self.pps_map[hdr.pps_id as usize]
            .as_ref()
            .ok_or("HEVC missing PPS")?
            .clone();
        let sps = self.sps_map[pps.sps_id as usize]
            .as_ref()
            .ok_or("HEVC missing SPS")?
            .clone();
        super::dsp::set_sample_depth(sps.bit_depth);

        if hdr.first_slice_in_pic {
            self.finalize_active_picture();
            let is_idr = nal_type == 19 || nal_type == 20;
            if is_idr {
                self.drain_dpb_all();
                for p in &mut self.dpb {
                    p.is_ref = false;
                }
                self.dpb.clear();
            }
            let poc = self.compute_poc(&sps, &hdr);
            self.first_pic_seen = true;
            let (ref_list, ref_poc, ref_is_lt) = self.build_ref_lists(&sps, &hdr, poc);
            let mut active = ActivePicture::new(sps.clone(), pps.clone(), poc, hdr.pic_output_flag);
            active.ref_list = ref_list;
            active.ref_poc = ref_poc;
            active.ref_is_lt = ref_is_lt;
            self.active = Some(active);
            self.dep_slice_ctx = None;
            self.dep_wpp_ctx = None;
            self.dep_prev_qp_y = hdr.slice_qp_y;
        }

        if !hdr.dependent_slice {
            self.prev_indep_hdr = Some(hdr.clone());
        }

        let init_type = match hdr.slice_type {
            SLICE_I => 0usize,
            SLICE_P => {
                if hdr.cabac_init_flag {
                    2
                } else {
                    1
                }
            }
            _ => {
                if hdr.cabac_init_flag {
                    1
                } else {
                    2
                }
            }
        };

        let mut active = self
            .active
            .take()
            .ok_or_else(|| "HEVC slice arrived before first slice of picture".to_owned())?;

        if !hdr.first_slice_in_pic && !hdr.dependent_slice {
            let (ref_list, ref_poc, ref_is_lt) = self.build_ref_lists(&sps, &hdr, active.poc);
            active.ref_list = ref_list;
            active.ref_poc = ref_poc;
            active.ref_is_lt = ref_is_lt;
        }

        // ITU-T H.265 Clause 7.4.7.1: entry_point_offset_minus1+1 is measured in RAW NAL bytes
        // (including emulation_prevention_three_byte 0x03), so map each raw boundary to RBSP!
        let mut substream_starts = Vec::with_capacity(hdr.entry_point_offsets.len() + 1);
        let raw_start = raw_to_rbsp
            .iter()
            .rposition(|&rbsp_off| rbsp_off == hdr.payload_byte_offset)
            .unwrap_or(payload.len());
        let mut raw_off = raw_start;
        substream_starts.push(hdr.payload_byte_offset);
        for &delta in &hdr.entry_point_offsets {
            raw_off = raw_off.saturating_add(delta).min(payload.len());
            let rbsp_off = raw_to_rbsp.get(raw_off).copied().unwrap_or(rbsp.len());
            substream_starts.push(rbsp_off);
        }

        let mut cabac = CabacDecoder::new(&rbsp, substream_starts[0], init_type, hdr.slice_qp_y);
        let mut wpp_saved_ctx: Option<[CabacCtx; HEVC_CONTEXT_COUNT]> = if hdr.dependent_slice {
            self.dep_wpp_ctx
        } else {
            None
        };

        active.cur_slice_addr = hdr.slice_addr as u32;
        if hdr.dependent_slice {
            let total_ctbs_chk = active.sps.ctb_width * active.sps.ctb_height;
            let seg_rs = hdr.slice_segment_addr.min(total_ctbs_chk - 1);
            let seg_cx = seg_rs % active.sps.ctb_width;
            let seg_cy = seg_rs / active.sps.ctb_width;
            let seg_tid = active.ctb_tile_id[seg_rs];
            let seg_tcol = usize::from(seg_tid) % (active.pps.tile_col_bd.len() - 1);
            let seg_tx0 = active.pps.tile_col_bd[seg_tcol];
            let seg_tw = active.pps.tile_col_bd[seg_tcol + 1] - seg_tx0;
            let seg_ts = active.ctb_rs_to_ts[seg_rs];
            let starts_new_tile =
                seg_ts > 0 && active.ctb_tile_id[active.ctb_ts_to_rs[seg_ts - 1]] != seg_tid;
            let starts_new_wpp_row = !starts_new_tile
                && active.pps.entropy_coding_sync_enabled
                && seg_cx == seg_tx0
                && seg_cy > 0;

            if starts_new_tile {
                active.prev_qp_y = hdr.slice_qp_y;
                wpp_saved_ctx = None;
            } else if starts_new_wpp_row {
                active.prev_qp_y = hdr.slice_qp_y;
                if seg_tw >= 2 {
                    let up_right_rs = (seg_cy - 1) * active.sps.ctb_width + seg_tx0 + 1;
                    if active.ctb_slice_addr[up_right_rs] == active.cur_slice_addr {
                        if let Some(saved) = wpp_saved_ctx {
                            cabac.ctxs = saved;
                        }
                    }
                }
            } else {
                if let Some(saved) = self.dep_slice_ctx {
                    cabac.ctxs = saved;
                }
                active.prev_qp_y = self.dep_prev_qp_y;
            }
        } else {
            active.prev_qp_y = hdr.slice_qp_y;
        }
        active.cur_qp_y = active.prev_qp_y;
        active.qg_x = usize::MAX;
        active.qg_y = usize::MAX;

        let total_ctbs = active.sps.ctb_width * active.sps.ctb_height;
        let first_ts = active.ctb_rs_to_ts[hdr.slice_segment_addr.min(total_ctbs - 1)];
        let mut ctb_ts = first_ts;
        let mut substream_idx = 0usize;

        while ctb_ts < total_ctbs {
            let rs = active.ctb_ts_to_rs[ctb_ts];
            let cx = rs % active.sps.ctb_width;
            let cy = rs / active.sps.ctb_width;
            let tile_id = active.ctb_tile_id[rs];
            let tile_col = usize::from(tile_id) % (active.pps.tile_col_bd.len() - 1);
            let tile_x0 = active.pps.tile_col_bd[tile_col];
            let tile_w = active.pps.tile_col_bd[tile_col + 1] - tile_x0;

            if ctb_ts > first_ts {
                let prev_rs = active.ctb_ts_to_rs[ctb_ts - 1];
                let new_tile = active.ctb_tile_id[prev_rs] != tile_id;
                let new_wpp_row =
                    !new_tile && active.pps.entropy_coding_sync_enabled && cx == tile_x0;

                if new_tile || new_wpp_row {
                    let _ = cabac.decode_terminate(); // end_of_subset_one_bit
                    substream_idx += 1;
                    let next_byte = substream_starts
                        .get(substream_idx)
                        .copied()
                        .unwrap_or_else(|| cabac.pcm_aligned_byte_pos());
                    cabac.reinit_arithmetic(next_byte);
                    active.prev_qp_y = hdr.slice_qp_y;
                    active.cur_qp_y = hdr.slice_qp_y;
                    active.qg_x = usize::MAX;
                    active.qg_y = usize::MAX;

                    if new_tile {
                        cabac.init_contexts(init_type, hdr.slice_qp_y);
                        wpp_saved_ctx = None;
                    } else if tile_w >= 2 {
                        let up_right_rs = (cy - 1) * active.sps.ctb_width + tile_x0 + 1;
                        if active.ctb_slice_addr[up_right_rs] == active.cur_slice_addr {
                            if let Some(saved) = wpp_saved_ctx {
                                cabac.ctxs = saved;
                            } else {
                                cabac.init_contexts(init_type, hdr.slice_qp_y);
                            }
                        } else {
                            cabac.init_contexts(init_type, hdr.slice_qp_y);
                        }
                    } else {
                        cabac.init_contexts(init_type, hdr.slice_qp_y);
                    }
                }
            }

            active.cur_tile_id = tile_id;
            active.ctb_slice_addr[rs] = active.cur_slice_addr;

            // 1. SAO parameters for CTU
            if hdr.sao_luma_flag || hdr.sao_chroma_flag {
                decode_sao_ctu(&mut active, &hdr, &mut cabac, cx, cy, tile_id);
            }

            // 2. Coding quadtree for CTU
            let ctb_log2 = usize::from(active.sps.log2_ctb_size);
            decode_coding_quadtree(
                &mut active,
                &self.dpb,
                &hdr,
                &mut cabac,
                cx << ctb_log2,
                cy << ctb_log2,
                ctb_log2,
                0,
            )?;

            // Save WPP context after 2nd CTU of the tile row (`cx == tile_x0 + 1`).
            if active.pps.entropy_coding_sync_enabled && cx == tile_x0 + 1 {
                wpp_saved_ctx = Some(cabac.ctxs);
            }

            let end_of_slice = cabac.decode_terminate();
            ctb_ts += 1;
            if end_of_slice != 0 {
                break;
            }
        }

        self.dep_slice_ctx = Some(cabac.ctxs);
        self.dep_wpp_ctx = wpp_saved_ctx;
        self.dep_prev_qp_y = active.prev_qp_y;
        self.active = Some(active);
        Ok(())
    }
}

/// Remove emulation-prevention `0x03` bytes while recording `raw_to_rbsp[raw_idx] = rbsp_idx`
/// (with length `payload.len() + 1`) so ITU-T H.265 raw NAL `entry_point_offsets` map exactly
/// onto RBSP substream boundaries.
fn remove_epb_with_map(payload: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut rbsp = Vec::with_capacity(payload.len());
    let mut map = Vec::with_capacity(payload.len() + 1);
    let mut zeros = 0u8;
    for &b in payload {
        map.push(rbsp.len());
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        rbsp.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
    map.push(rbsp.len());
    (rbsp, map)
}

// ---------------------------------------------------------------------------
// SAO Syntax Decoding (Clause 7.3.8.3)
// ---------------------------------------------------------------------------

fn decode_sao_ctu(
    pic: &mut ActivePicture,
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    cx: usize,
    cy: usize,
    tile_id: u16,
) {
    let rs = cy * pic.sps.ctb_width + cx;
    let left_avail = cx > 0 && {
        let lrs = rs - 1;
        pic.ctb_tile_id[lrs] == tile_id && pic.ctb_slice_addr[lrs] == pic.cur_slice_addr
    };
    let up_avail = cy > 0 && {
        let urs = rs - pic.sps.ctb_width;
        pic.ctb_tile_id[urs] == tile_id && pic.ctb_slice_addr[urs] == pic.cur_slice_addr
    };

    if left_avail && cabac.decode_bin(ctx::SAO_MERGE_FLAG) != 0 {
        pic.sao_ctus[rs] = pic.sao_ctus[rs - 1];
        return;
    }
    if up_avail && cabac.decode_bin(ctx::SAO_MERGE_FLAG) != 0 {
        pic.sao_ctus[rs] = pic.sao_ctus[rs - pic.sps.ctb_width];
        return;
    }

    let mut params = CtuSaoParams::default();
    for c_idx in 0..3usize {
        let enabled = if c_idx == 0 {
            hdr.sao_luma_flag
        } else {
            hdr.sao_chroma_flag
        };
        if !enabled {
            continue;
        }
        if c_idx == 2 {
            params.comp[2].type_idx = params.comp[1].type_idx;
        } else {
            let b0 = cabac.decode_bin(ctx::SAO_TYPE_IDX);
            if b0 == 0 {
                params.comp[c_idx].type_idx = 0;
            } else {
                params.comp[c_idx].type_idx = if cabac.decode_bypass() == 0 { 1 } else { 2 };
            }
        }
        let ti = params.comp[c_idx].type_idx;
        if ti == 0 {
            continue;
        }
        let max_offset = (1 << (pic.sps.bit_depth.min(10) - 5)) - 1;
        let mut abs_off = [0i8; 4];
        for item in &mut abs_off {
            *item = cabac.decode_tu_bypass(max_offset) as i8;
        }
        if ti == 1 {
            // Band offset
            for item in &mut abs_off {
                if *item != 0 && cabac.decode_bypass() != 0 {
                    *item = -*item;
                }
            }
            params.comp[c_idx].band_pos = cabac.decode_bypass_bits(5) as u8;
            params.comp[c_idx].offsets = abs_off;
        } else {
            // Edge offset: classes 0/1 positive, 2/3 negative
            params.comp[c_idx].offsets = [abs_off[0], abs_off[1], -abs_off[2], -abs_off[3]];
            if c_idx == 2 {
                params.comp[2].eo_class = params.comp[1].eo_class;
            } else {
                params.comp[c_idx].eo_class = cabac.decode_bypass_bits(2) as u8;
            }
        }
    }
    pic.sao_ctus[rs] = params;
}

// ---------------------------------------------------------------------------
// Coding Quadtree & Coding Unit (Clause 7.3.8.4 – 7.3.8.5)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn decode_coding_quadtree(
    pic: &mut ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    x0: usize,
    y0: usize,
    log2_cb: usize,
    cqt_depth: u8,
) -> R<()> {
    let cb_size = 1usize << log2_cb;
    let min_cb_log2 = usize::from(pic.sps.log2_min_cb_size);
    let split = if x0 + cb_size > pic.sps.width || y0 + cb_size > pic.sps.height {
        log2_cb > min_cb_log2
    } else if log2_cb > min_cb_log2 {
        let mut inc = 0usize;
        if x0 > 0 && pic.is_neighbor_avail(x0 as i32 - 1, y0 as i32) {
            if pic.cb_depth[pic.idx_cb(x0 - 1, y0)] > cqt_depth {
                inc += 1;
            }
        }
        if y0 > 0 && pic.is_neighbor_avail(x0 as i32, y0 as i32 - 1) {
            if pic.cb_depth[pic.idx_cb(x0, y0 - 1)] > cqt_depth {
                inc += 1;
            }
        }
        cabac.decode_bin(ctx::SPLIT_CU_FLAG + inc) != 0
    } else {
        false
    };

    if pic.pps.cu_qp_delta_enabled && cqt_depth <= pic.pps.diff_cu_qp_delta_depth {
        pic.qg_qp_delta_coded = false;
        pic.qg_x = x0;
        pic.qg_y = y0;
        pic.qg_pred_y = pic.qpy_pred(x0, y0);
    }

    if split {
        let half = cb_size >> 1;
        let next_log2 = log2_cb - 1;
        let next_d = cqt_depth + 1;
        decode_coding_quadtree(pic, dpb, hdr, cabac, x0, y0, next_log2, next_d)?;
        if x0 + half < pic.sps.width {
            decode_coding_quadtree(pic, dpb, hdr, cabac, x0 + half, y0, next_log2, next_d)?;
        }
        if y0 + half < pic.sps.height {
            decode_coding_quadtree(pic, dpb, hdr, cabac, x0, y0 + half, next_log2, next_d)?;
        }
        if x0 + half < pic.sps.width && y0 + half < pic.sps.height {
            decode_coding_quadtree(
                pic,
                dpb,
                hdr,
                cabac,
                x0 + half,
                y0 + half,
                next_log2,
                next_d,
            )?;
        }
    } else {
        decode_coding_unit(pic, dpb, hdr, cabac, x0, y0, log2_cb, cqt_depth)?;
    }
    Ok(())
}

fn decode_part_mode(
    pic: &ActivePicture,
    cabac: &mut CabacDecoder<'_>,
    log2_cb: usize,
    is_intra: bool,
) -> PartMode {
    if is_intra {
        if log2_cb == usize::from(pic.sps.log2_min_cb_size) {
            if cabac.decode_bin(ctx::PART_MODE) != 0 {
                PartMode::Part2Nx2N
            } else {
                PartMode::PartNxN
            }
        } else {
            PartMode::Part2Nx2N
        }
    } else {
        if cabac.decode_bin(ctx::PART_MODE) != 0 {
            return PartMode::Part2Nx2N;
        }
        if log2_cb == usize::from(pic.sps.log2_min_cb_size) {
            if cabac.decode_bin(ctx::PART_MODE + 1) != 0 {
                return PartMode::Part2NxN;
            }
            if log2_cb == 3 {
                return PartMode::PartNx2N;
            }
            if cabac.decode_bin(ctx::PART_MODE + 2) != 0 {
                return PartMode::PartNx2N;
            }
            return PartMode::PartNxN;
        }
        if !pic.sps.amp_enabled {
            if cabac.decode_bin(ctx::PART_MODE + 1) != 0 {
                PartMode::Part2NxN
            } else {
                PartMode::PartNx2N
            }
        } else if cabac.decode_bin(ctx::PART_MODE + 1) != 0 {
            if cabac.decode_bin(ctx::PART_MODE + 3) != 0 {
                PartMode::Part2NxN
            } else if cabac.decode_bypass() != 0 {
                PartMode::Part2NxnD
            } else {
                PartMode::Part2NxnU
            }
        } else if cabac.decode_bin(ctx::PART_MODE + 3) != 0 {
            PartMode::PartNx2N
        } else if cabac.decode_bypass() != 0 {
            PartMode::PartnRx2N
        } else {
            PartMode::PartnLx2N
        }
    }
}

fn derive_intra_luma_mpm(
    pic: &ActivePicture,
    cu_x0: usize,
    cu_y0: usize,
    x0: usize,
    y0: usize,
) -> [u8; 3] {
    let ctb_mask = (1usize << pic.sps.log2_ctb_size) - 1;
    let mode_avail = |nx: i32, ny: i32| -> bool {
        if nx < 0 || ny < 0 {
            return false;
        }
        let ux = nx as usize;
        let uy = ny as usize;
        if ux >= pic.sps.width || uy >= pic.sps.height {
            return false;
        }
        let rs = pic.ctb_rs(ux, uy);
        if pic.ctb_tile_id[rs] != pic.cur_tile_id || pic.ctb_slice_addr[rs] != pic.cur_slice_addr {
            return false;
        }
        pic.decoded_4x4[pic.idx4(ux, uy)] || (ux >= cu_x0 && uy >= cu_y0)
    };
    let cand_a = if x0 > 0 && mode_avail(x0 as i32 - 1, y0 as i32) {
        let i4 = pic.idx4(x0 - 1, y0);
        if pic.is_intra_4x4[i4] {
            pic.intra_mode_4x4[i4]
        } else {
            1
        }
    } else {
        1
    };
    let cand_b = if y0 > 0 && (y0 & ctb_mask) != 0 && mode_avail(x0 as i32, y0 as i32 - 1) {
        let i4 = pic.idx4(x0, y0 - 1);
        if pic.is_intra_4x4[i4] {
            pic.intra_mode_4x4[i4]
        } else {
            1
        }
    } else {
        1
    };

    if cand_a == cand_b {
        if cand_a < 2 {
            [0, 1, 26]
        } else {
            [cand_a, 2 + ((cand_a + 29) % 32), 2 + ((cand_a - 1) % 32)]
        }
    } else {
        let c2 = if cand_a != 0 && cand_b != 0 {
            0
        } else if cand_a != 1 && cand_b != 1 {
            1
        } else {
            26
        };
        [cand_a, cand_b, c2]
    }
}

fn fill_cu_metadata(
    pic: &mut ActivePicture,
    hdr: &SliceHeader,
    x0: usize,
    y0: usize,
    cb_size: usize,
    cqt_depth: u8,
    cu_skip: bool,
    is_intra: bool,
    bypass_lf: bool,
) {
    let step = 1usize << pic.sps.log2_min_cb_size;
    let mut y = y0;
    while y < y0 + cb_size {
        let mut x = x0;
        while x < x0 + cb_size {
            let i = pic.idx_cb(x, y);
            pic.cb_depth[i] = cqt_depth;
            pic.cb_skip[i] = cu_skip;
            x += step;
        }
        y += step;
    }
    let mut y4 = y0;
    while y4 < y0 + cb_size {
        let mut x4 = x0;
        while x4 < x0 + cb_size {
            let i4 = pic.idx4(x4, y4);
            pic.is_intra_4x4[i4] = is_intra;
            pic.bypass_lf_4x4[i4] = bypass_lf;
            let info = &mut pic.deblock_info[i4];
            info.is_intra = is_intra;
            info.cbf_luma = false;
            info.bypass_lf = bypass_lf;
            info.slice_addr = pic.cur_slice_addr;
            info.tile_id = pic.cur_tile_id;
            info.deblock_disabled = hdr.deblocking_disabled;
            info.beta_off_div2 = hdr.beta_offset_div2 as i8;
            info.tc_off_div2 = hdr.tc_offset_div2 as i8;
            info.lf_across_slices = hdr.loop_filter_across_slices;
            x4 += 4;
        }
        y4 += 4;
    }
}

fn mark_decoded_4x4(pic: &mut ActivePicture, x0: usize, y0: usize, w: usize, h: usize) {
    let mut y = y0;
    while y < y0 + h {
        let mut x = x0;
        while x < x0 + w {
            let i4 = pic.idx4(x, y);
            pic.decoded_4x4[i4] = true;
            x += 4;
        }
        y += 4;
    }
}

fn mark_pu_edges(pic: &mut ActivePicture, x0: usize, y0: usize, w: usize, h: usize) {
    let mut y = y0;
    while y < y0 + h {
        let i4 = pic.idx4(x0, y);
        pic.ver_pu_edge[i4] = true;
        y += 4;
    }
    let mut x = x0;
    while x < x0 + w {
        let i4 = pic.idx4(x, y0);
        pic.hor_pu_edge[i4] = true;
        x += 4;
    }
}

fn mark_tu_edges(pic: &mut ActivePicture, x0: usize, y0: usize, size: usize) {
    let mut y = y0;
    while y < y0 + size {
        let i4 = pic.idx4(x0, y);
        pic.ver_tu_edge[i4] = true;
        y += 4;
    }
    let mut x = x0;
    while x < x0 + size {
        let i4 = pic.idx4(x, y0);
        pic.hor_tu_edge[i4] = true;
        x += 4;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_coding_unit(
    pic: &mut ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    x0: usize,
    y0: usize,
    log2_cb: usize,
    cqt_depth: u8,
) -> R<()> {
    let cb_size = 1usize << log2_cb;
    let transquant_bypass = if pic.pps.transquant_bypass_enabled {
        cabac.decode_bin(ctx::CU_TRANSQUANT_BYPASS_FLAG) != 0
    } else {
        false
    };

    let cu_skip = if hdr.slice_type != SLICE_I {
        let mut inc = 0usize;
        if x0 > 0
            && pic.is_neighbor_avail(x0 as i32 - 1, y0 as i32)
            && pic.cb_skip[pic.idx_cb(x0 - 1, y0)]
        {
            inc += 1;
        }
        if y0 > 0
            && pic.is_neighbor_avail(x0 as i32, y0 as i32 - 1)
            && pic.cb_skip[pic.idx_cb(x0, y0 - 1)]
        {
            inc += 1;
        }
        cabac.decode_bin(ctx::CU_SKIP_FLAG + inc) != 0
    } else {
        false
    };

    // Default CU QP to predicted QG QP if not overridden by cu_qp_delta.
    let qg_qp = if pic.pps.cu_qp_delta_enabled && !pic.qg_qp_delta_coded {
        pic.qg_pred_y
    } else {
        pic.cur_qp_y
    };
    pic.cur_qp_y = qg_qp;

    if cu_skip {
        fill_cu_metadata(
            pic,
            hdr,
            x0,
            y0,
            cb_size,
            cqt_depth,
            true,
            false,
            transquant_bypass,
        );
        let merge_idx = if hdr.max_num_merge_cand > 1 {
            decode_merge_idx(cabac, hdr.max_num_merge_cand)
        } else {
            0
        };
        let mv = derive_merge_mv(
            pic,
            dpb,
            hdr,
            x0,
            y0,
            cb_size,
            cb_size,
            x0,
            y0,
            cb_size,
            PartMode::Part2Nx2N,
            0,
            merge_idx,
        );
        apply_inter_pu(pic, dpb, hdr, x0, y0, cb_size, cb_size, mv);
        mark_pu_edges(pic, x0, y0, cb_size, cb_size);
        mark_tu_edges(pic, x0, y0, cb_size);
        pic.set_cu_qp_map(x0, y0, cb_size, pic.cur_qp_y);
        pic.prev_qp_y = pic.cur_qp_y;
        mark_decoded_4x4(pic, x0, y0, cb_size, cb_size);
        return Ok(());
    }

    let is_intra = if hdr.slice_type == SLICE_I {
        true
    } else {
        cabac.decode_bin(ctx::PRED_MODE_FLAG) != 0
    };

    let part_mode = decode_part_mode(pic, cabac, log2_cb, is_intra);

    if is_intra {
        // Check PCM coding unit
        if part_mode == PartMode::Part2Nx2N
            && pic.sps.pcm_enabled
            && log2_cb >= usize::from(pic.sps.log2_min_pcm_cb_size)
            && log2_cb <= usize::from(pic.sps.log2_max_pcm_cb_size)
            && cabac.decode_terminate() != 0
        {
            let bypass_lf = transquant_bypass || pic.sps.pcm_loop_filter_disabled;
            fill_cu_metadata(pic, hdr, x0, y0, cb_size, cqt_depth, false, true, bypass_lf);
            let mut bit_pos = cabac.pcm_aligned_byte_pos() * 8;
            let mut read_pcm = |depth: u8| -> R<u16> {
                let mut value = 0u16;
                for _ in 0..depth {
                    let byte = *cabac
                        .data
                        .get(bit_pos / 8)
                        .ok_or_else(|| "HEVC PCM sample ends inside the coding unit".to_string())?;
                    value = (value << 1) | u16::from((byte >> (7 - bit_pos % 8)) & 1);
                    bit_pos += 1;
                }
                Ok(value)
            };
            let shift_y = pic.sps.bit_depth - pic.sps.pcm_bit_depth_luma;
            let shift_c = pic.sps.bit_depth - pic.sps.pcm_bit_depth_chroma;
            for y in 0..cb_size {
                for x in 0..cb_size {
                    let b = read_pcm(pic.sps.pcm_bit_depth_luma)? << shift_y;
                    pic.y[(y0 + y) * pic.sps.width + (x0 + x)] = b;
                }
            }
            let cw = pic.sps.width / 2;
            let half = cb_size / 2;
            for y in 0..half {
                for x in 0..half {
                    let b = read_pcm(pic.sps.pcm_bit_depth_chroma)? << shift_c;
                    pic.u[(y0 / 2 + y) * cw + (x0 / 2 + x)] = b;
                }
            }
            for y in 0..half {
                for x in 0..half {
                    let b = read_pcm(pic.sps.pcm_bit_depth_chroma)? << shift_c;
                    pic.v[(y0 / 2 + y) * cw + (x0 / 2 + x)] = b;
                }
            }
            cabac.reinit_arithmetic(bit_pos.div_ceil(8));
            pic.set_cu_qp_map(x0, y0, cb_size, 0);
            mark_pu_edges(pic, x0, y0, cb_size, cb_size);
            mark_tu_edges(pic, x0, y0, cb_size);
            mark_decoded_4x4(pic, x0, y0, cb_size, cb_size);
            return Ok(());
        }

        fill_cu_metadata(
            pic,
            hdr,
            x0,
            y0,
            cb_size,
            cqt_depth,
            false,
            true,
            transquant_bypass,
        );
        let pb_cnt = if part_mode == PartMode::PartNxN { 4 } else { 1 };
        let pb_step = if pb_cnt == 4 { cb_size / 2 } else { cb_size };
        let mut prev_flags = [false; 4];
        for flag in prev_flags.iter_mut().take(pb_cnt) {
            *flag = cabac.decode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG) != 0;
        }
        let mut luma_modes = [1u8; 4];
        for i in 0..pb_cnt {
            let px = x0 + (i & 1) * pb_step;
            let py = y0 + (i >> 1) * pb_step;
            let mpm = derive_intra_luma_mpm(pic, x0, y0, px, py);
            let mode = if prev_flags[i] {
                let idx = cabac.decode_tu_bypass(2);
                mpm[idx]
            } else {
                let mut sorted = mpm;
                sorted.sort_unstable();
                let mut rem = cabac.decode_bypass_bits(5) as u8;
                for m in sorted {
                    if rem >= m {
                        rem += 1;
                    }
                }
                rem
            };
            luma_modes[i] = mode;
            let mut yy = py;
            while yy < py + pb_step {
                let mut xx = px;
                while xx < px + pb_step {
                    let i4 = pic.idx4(xx, yy);
                    pic.intra_mode_4x4[i4] = mode;
                    xx += 4;
                }
                yy += 4;
            }
            mark_pu_edges(pic, px, py, pb_step, pb_step);
        }

        let chroma_mode = if cabac.decode_bin(ctx::INTRA_CHROMA_PRED_MODE) == 0 {
            luma_modes[0]
        } else {
            let idx = cabac.decode_bypass_bits(2) as usize;
            let cand = [0u8, 26, 10, 1][idx];
            if cand == luma_modes[0] {
                34
            } else {
                cand
            }
        };

        let mut cbf_cb = false;
        let mut cbf_cr = false;
        decode_transform_tree(
            pic,
            hdr,
            cabac,
            x0,
            y0,
            x0,
            y0,
            log2_cb,
            0,
            0,
            true,
            part_mode == PartMode::PartNxN,
            false,
            transquant_bypass,
            chroma_mode,
            &mut cbf_cb,
            &mut cbf_cr,
        )?;
        pic.set_cu_qp_map(x0, y0, cb_size, pic.cur_qp_y);
        pic.prev_qp_y = pic.cur_qp_y;
        mark_decoded_4x4(pic, x0, y0, cb_size, cb_size);
        return Ok(());
    }

    // Inter coding unit
    fill_cu_metadata(
        pic,
        hdr,
        x0,
        y0,
        cb_size,
        cqt_depth,
        false,
        false,
        transquant_bypass,
    );
    let pus = partition_geometry(x0, y0, cb_size, part_mode);
    let mut first_pu_merged = false;
    for (part_idx, &(px, py, pw, ph)) in pus.iter().enumerate() {
        let (mv, merged) = decode_inter_pu_mv(
            pic, dpb, hdr, cabac, x0, y0, cb_size, part_mode, part_idx, px, py, pw, ph,
        );
        if part_idx == 0 {
            first_pu_merged = merged;
        }
        apply_inter_pu(pic, dpb, hdr, px, py, pw, ph, mv);
        mark_pu_edges(pic, px, py, pw, ph);
        mark_decoded_4x4(pic, px, py, pw, ph);
    }

    let rqt_root_cbf = if part_mode == PartMode::Part2Nx2N && first_pu_merged {
        true
    } else {
        cabac.decode_bin(ctx::RQT_ROOT_CBF) != 0
    };

    if rqt_root_cbf {
        let inter_split = pic.sps.max_tb_depth_inter == 0 && part_mode != PartMode::Part2Nx2N;
        let mut cbf_cb = false;
        let mut cbf_cr = false;
        decode_transform_tree(
            pic,
            hdr,
            cabac,
            x0,
            y0,
            x0,
            y0,
            log2_cb,
            0,
            0,
            false,
            false,
            inter_split,
            transquant_bypass,
            1,
            &mut cbf_cb,
            &mut cbf_cr,
        )?;
    } else {
        mark_tu_edges(pic, x0, y0, cb_size);
    }

    pic.set_cu_qp_map(x0, y0, cb_size, pic.cur_qp_y);
    pic.prev_qp_y = pic.cur_qp_y;
    Ok(())
}

// ---------------------------------------------------------------------------
// Inter Partition Geometry, Merge, AMVP, TMVP & Motion Compensation
// ---------------------------------------------------------------------------

fn partition_geometry(
    x0: usize,
    y0: usize,
    s: usize,
    mode: PartMode,
) -> Vec<(usize, usize, usize, usize)> {
    let h = s / 2;
    let q = s / 4;
    let q3 = s - q;
    match mode {
        PartMode::Part2Nx2N => vec![(x0, y0, s, s)],
        PartMode::Part2NxN => vec![(x0, y0, s, h), (x0, y0 + h, s, h)],
        PartMode::PartNx2N => vec![(x0, y0, h, s), (x0 + h, y0, h, s)],
        PartMode::PartNxN => vec![
            (x0, y0, h, h),
            (x0 + h, y0, h, h),
            (x0, y0 + h, h, h),
            (x0 + h, y0 + h, h, h),
        ],
        PartMode::Part2NxnU => vec![(x0, y0, s, q), (x0, y0 + q, s, q3)],
        PartMode::Part2NxnD => vec![(x0, y0, s, q3), (x0, y0 + q3, s, q)],
        PartMode::PartnLx2N => vec![(x0, y0, q, s), (x0 + q, y0, q3, s)],
        PartMode::PartnRx2N => vec![(x0, y0, q3, s), (x0 + q3, y0, q, s)],
    }
}

fn decode_merge_idx(cabac: &mut CabacDecoder<'_>, max_cand: usize) -> usize {
    if max_cand <= 1 {
        return 0;
    }
    if cabac.decode_bin(ctx::MERGE_IDX) == 0 {
        return 0;
    }
    let mut idx = 1usize;
    while idx + 1 < max_cand && cabac.decode_bypass() != 0 {
        idx += 1;
    }
    idx
}

fn decode_ref_idx(cabac: &mut CabacDecoder<'_>, _list: usize, num_active: usize) -> usize {
    if num_active <= 1 {
        return 0;
    }
    // ITU-T H.265 Table 9-4: ref_idx_l0 and ref_idx_l1 share context indices 0 and 1.
    let base = ctx::REF_IDX_L0;
    if cabac.decode_bin(base) == 0 {
        return 0;
    }
    if num_active == 2 {
        return 1;
    }
    if cabac.decode_bin(base + 1) == 0 {
        return 1;
    }
    let mut idx = 2usize;
    while idx + 1 < num_active && cabac.decode_bypass() != 0 {
        idx += 1;
    }
    idx
}

fn decode_mvd(cabac: &mut CabacDecoder<'_>) -> [i16; 2] {
    // ITU-T H.265 Clause 7.3.8.7: both greater0 flags, then both greater1 flags,
    // then x remainder+sign, then y remainder+sign.
    let gx = cabac.decode_bin(ctx::ABS_MVD_GREATER0_FLAG) != 0;
    let gy = cabac.decode_bin(ctx::ABS_MVD_GREATER0_FLAG) != 0;
    let g1x = if gx {
        cabac.decode_bin(ctx::ABS_MVD_GREATER1_FLAG + 1) != 0
    } else {
        false
    };
    let g1y = if gy {
        cabac.decode_bin(ctx::ABS_MVD_GREATER1_FLAG + 1) != 0
    } else {
        false
    };
    let mx = if gx {
        let mag = if g1x {
            2 + cabac.decode_eg0_bypass(1) as i32
        } else {
            1
        };
        if cabac.decode_bypass() != 0 {
            -mag
        } else {
            mag
        }
    } else {
        0
    };
    let my = if gy {
        let mag = if g1y {
            2 + cabac.decode_eg0_bypass(1) as i32
        } else {
            1
        };
        if cabac.decode_bypass() != 0 {
            -mag
        } else {
            mag
        }
    } else {
        0
    };
    [
        mx.clamp(-32768, 32767) as i16,
        my.clamp(-32768, 32767) as i16,
    ]
}

fn scale_mv_poc(
    mv: [i16; 2],
    cur_poc: i32,
    cur_ref_poc: i32,
    src_poc: i32,
    src_ref_poc: i32,
) -> [i16; 2] {
    let td = (src_poc - src_ref_poc).clamp(-128, 127);
    let tb = (cur_poc - cur_ref_poc).clamp(-128, 127);
    if td == 0 || td == tb {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let sx = {
        let p = dist_scale * i32::from(mv[0]);
        ((p + 127 + i32::from(p < 0)) >> 8).clamp(-32768, 32767) as i16
    };
    let sy = {
        let p = dist_scale * i32::from(mv[1]);
        ((p + 127 + i32::from(p < 0)) >> 8).clamp(-32768, 32767) as i16
    };
    [sx, sy]
}

#[allow(clippy::too_many_arguments)]
fn derive_temporal_mv(
    pic: &ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
    target_list: usize,
    target_ref_idx: usize,
) -> Option<[i16; 2]> {
    if !hdr.temporal_mvp_enabled {
        return None;
    }
    let col_list = if hdr.slice_type == SLICE_B && !hdr.collocated_from_l0 {
        1
    } else {
        0
    };
    let col_dpb_idx = *pic.ref_list[col_list].get(hdr.collocated_ref_idx)?;
    let col_pic = dpb.get(col_dpb_idx)?;
    let target_ref_poc = *pic.ref_poc[target_list].get(target_ref_idx)?;
    let target_is_lt = *pic.ref_is_lt[target_list].get(target_ref_idx)?;

    let ctb_log2 = usize::from(pic.sps.log2_ctb_size);
    let c0_x = x_pb + n_pb_w;
    let c0_y = y_pb + n_pb_h;
    let col_mv_field = if (y_pb >> ctb_log2) == (c0_y >> ctb_log2)
        && c0_x < col_pic.width
        && c0_y < col_pic.height
    {
        let f = col_pic.mv_16[(c0_y >> 4) * col_pic.mv_w16 + (c0_x >> 4)];
        if f.pred_l0 || f.pred_l1 {
            Some(f)
        } else {
            None
        }
    } else {
        None
    }
    .or_else(|| {
        let c1_x = (x_pb + (n_pb_w >> 1)).min(col_pic.width - 1);
        let c1_y = (y_pb + (n_pb_h >> 1)).min(col_pic.height - 1);
        let f = col_pic.mv_16[(c1_y >> 4) * col_pic.mv_w16 + (c1_x >> 4)];
        if f.pred_l0 || f.pred_l1 {
            Some(f)
        } else {
            None
        }
    })?;

    // Choose L0 or L1 from collocated PU (Clause 8.5.3.2.9)
    let use_l0 = if !col_mv_field.pred_l0 {
        false
    } else if !col_mv_field.pred_l1 {
        true
    } else {
        let all_past = pic.ref_poc[0].iter().all(|&p| p <= pic.poc)
            && pic.ref_poc[1].iter().all(|&p| p <= pic.poc);
        if all_past {
            target_list == 0
        } else {
            !hdr.collocated_from_l0
        }
    };
    let (mv, col_ref_poc, col_is_lt) = if use_l0 {
        (col_mv_field.mv_l0, col_mv_field.poc_l0, col_mv_field.lt_l0)
    } else {
        (col_mv_field.mv_l1, col_mv_field.poc_l1, col_mv_field.lt_l1)
    };
    if col_is_lt != target_is_lt {
        return None;
    }
    if target_is_lt {
        Some(mv)
    } else {
        Some(scale_mv_poc(
            mv,
            pic.poc,
            target_ref_poc,
            col_pic.poc,
            col_ref_poc,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_merge_mv(
    pic: &ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
    x_cb: usize,
    y_cb: usize,
    n_cb_s: usize,
    part_mode: PartMode,
    part_idx: usize,
    merge_idx: usize,
) -> MvField {
    // Single merge candidate list for 8x8 non-2Nx2N CU or parallel merge region
    let pml = usize::from(pic.pps.log2_parallel_merge_level);
    let single_mcl = pml > 2 && n_cb_s == 8;
    let (mx, my, mw, mh, pidx) = if single_mcl {
        (x_cb, y_cb, n_cb_s, n_cb_s, 0)
    } else {
        (x_pb, y_pb, n_pb_w, n_pb_h, part_idx)
    };
    let same_mer = |nx: i32, ny: i32| -> bool {
        if pml <= 2 {
            return false;
        }
        (mx >> pml) == (nx as usize >> pml) && (my >> pml) == (ny as usize >> pml)
    };
    let fetch_spatial = |nx: i32, ny: i32| -> Option<MvField> {
        if !pic.is_neighbor_avail(nx, ny) || same_mer(nx, ny) {
            return None;
        }
        let i4 = pic.idx4(nx as usize, ny as usize);
        if pic.is_intra_4x4[i4] {
            return None;
        }
        let f = pic.mv_4x4[i4];
        if f.pred_l0 || f.pred_l1 {
            Some(f)
        } else {
            None
        }
    };

    let skip_a1 = pidx == 1
        && matches!(
            part_mode,
            PartMode::PartNx2N | PartMode::PartnLx2N | PartMode::PartnRx2N
        );
    let skip_b1 = pidx == 1
        && matches!(
            part_mode,
            PartMode::Part2NxN | PartMode::Part2NxnU | PartMode::Part2NxnD
        );

    let a1 = if skip_a1 {
        None
    } else {
        fetch_spatial(mx as i32 - 1, (my + mh) as i32 - 1)
    };
    let b1 = if skip_b1 {
        None
    } else {
        fetch_spatial((mx + mw) as i32 - 1, my as i32 - 1)
    };
    let b0 = fetch_spatial((mx + mw) as i32, my as i32 - 1);
    let a0 = fetch_spatial(mx as i32 - 1, (my + mh) as i32);

    let mut cands: Vec<MvField> = Vec::with_capacity(6);
    if let Some(f) = a1 {
        cands.push(f);
    }
    if let Some(f) = b1 {
        if a1.is_none_or(|a| !a.same_merge_cand(f)) {
            cands.push(f);
        }
    }
    if let Some(f) = b0 {
        if b1.is_none_or(|b| !b.same_merge_cand(f)) {
            cands.push(f);
        }
    }
    if let Some(f) = a0 {
        if a1.is_none_or(|a| !a.same_merge_cand(f)) {
            cands.push(f);
        }
    }
    if cands.len() < 4 {
        if let Some(f) = fetch_spatial(mx as i32 - 1, my as i32 - 1) {
            if a1.is_none_or(|a| !a.same_merge_cand(f)) && b1.is_none_or(|b| !b.same_merge_cand(f))
            {
                cands.push(f);
            }
        }
    }

    // Temporal merge candidate (uses single-MCL coordinates `(mx, my, mw, mh)` per Clause 8.5.3.2.1)
    if cands.len() < hdr.max_num_merge_cand && hdr.temporal_mvp_enabled {
        let mv0 = derive_temporal_mv(pic, dpb, hdr, mx, my, mw, mh, 0, 0);
        let mv1 = if hdr.slice_type == SLICE_B {
            derive_temporal_mv(pic, dpb, hdr, mx, my, mw, mh, 1, 0)
        } else {
            None
        };
        if mv0.is_some() || mv1.is_some() {
            cands.push(MvField {
                pred_l0: mv0.is_some(),
                pred_l1: mv1.is_some(),
                ref_idx_l0: if mv0.is_some() { 0 } else { -1 },
                ref_idx_l1: if mv1.is_some() { 0 } else { -1 },
                lt_l0: if mv0.is_some() {
                    pic.ref_is_lt[0].first().copied().unwrap_or(false)
                } else {
                    false
                },
                lt_l1: if mv1.is_some() {
                    pic.ref_is_lt[1].first().copied().unwrap_or(false)
                } else {
                    false
                },
                poc_l0: if mv0.is_some() {
                    pic.ref_poc[0].first().copied().unwrap_or(0)
                } else {
                    0
                },
                poc_l1: if mv1.is_some() {
                    pic.ref_poc[1].first().copied().unwrap_or(0)
                } else {
                    0
                },
                mv_l0: mv0.unwrap_or([0, 0]),
                mv_l1: mv1.unwrap_or([0, 0]),
            });
        }
    }

    // Combined bi-predictive merge candidates (B slices)
    if hdr.slice_type == SLICE_B && cands.len() > 1 && cands.len() < hdr.max_num_merge_cand {
        const PAIRS: [(usize, usize); 12] = [
            (0, 1),
            (1, 0),
            (0, 2),
            (2, 0),
            (1, 2),
            (2, 1),
            (0, 3),
            (3, 0),
            (1, 3),
            (3, 1),
            (2, 3),
            (3, 2),
        ];
        let orig_len = cands.len();
        for &(i0, i1) in &PAIRS {
            if cands.len() >= hdr.max_num_merge_cand {
                break;
            }
            if i0 >= orig_len || i1 >= orig_len {
                continue;
            }
            let c0 = cands[i0];
            let c1 = cands[i1];
            if c0.pred_l0 && c1.pred_l1 && (c0.poc_l0 != c1.poc_l1 || c0.mv_l0 != c1.mv_l1) {
                cands.push(MvField {
                    pred_l0: true,
                    pred_l1: true,
                    ref_idx_l0: c0.ref_idx_l0,
                    ref_idx_l1: c1.ref_idx_l1,
                    lt_l0: c0.lt_l0,
                    lt_l1: c1.lt_l1,
                    poc_l0: c0.poc_l0,
                    poc_l1: c1.poc_l1,
                    mv_l0: c0.mv_l0,
                    mv_l1: c1.mv_l1,
                });
            }
        }
    }

    // Zero-MV merge candidates
    let mut zero_idx = 0usize;
    let num_ref_max = if hdr.slice_type == SLICE_B {
        hdr.num_ref_idx_l0_active.min(hdr.num_ref_idx_l1_active)
    } else {
        hdr.num_ref_idx_l0_active
    };
    while cands.len() < hdr.max_num_merge_cand {
        let r = if zero_idx < num_ref_max { zero_idx } else { 0 };
        cands.push(MvField {
            pred_l0: true,
            pred_l1: hdr.slice_type == SLICE_B,
            ref_idx_l0: r as i8,
            ref_idx_l1: if hdr.slice_type == SLICE_B {
                r as i8
            } else {
                -1
            },
            lt_l0: pic.ref_is_lt[0].get(r).copied().unwrap_or(false),
            lt_l1: if hdr.slice_type == SLICE_B {
                pic.ref_is_lt[1].get(r).copied().unwrap_or(false)
            } else {
                false
            },
            poc_l0: pic.ref_poc[0].get(r).copied().unwrap_or(0),
            poc_l1: if hdr.slice_type == SLICE_B {
                pic.ref_poc[1].get(r).copied().unwrap_or(0)
            } else {
                0
            },
            mv_l0: [0, 0],
            mv_l1: [0, 0],
        });
        zero_idx += 1;
    }

    let mut chosen = cands[merge_idx.min(cands.len() - 1)];
    // HEVC 8x4/4x8 bi-pred restriction: convert to L0 uni-pred
    if n_pb_w + n_pb_h == 12 && chosen.pred_l0 && chosen.pred_l1 {
        chosen.pred_l1 = false;
        chosen.ref_idx_l1 = -1;
        chosen.lt_l1 = false;
        chosen.poc_l1 = 0;
        chosen.mv_l1 = [0, 0];
    }
    chosen
}

#[allow(clippy::too_many_arguments)]
fn derive_amvp(
    pic: &ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
    list: usize,
    ref_idx: usize,
) -> [[i16; 2]; 2] {
    let target_poc = pic.ref_poc[list].get(ref_idx).copied().unwrap_or(0);
    let target_lt = pic.ref_is_lt[list].get(ref_idx).copied().unwrap_or(false);

    let check_unscaled = |nx: i32, ny: i32| -> Option<[i16; 2]> {
        if !pic.is_neighbor_avail(nx, ny) {
            return None;
        }
        let i4 = pic.idx4(nx as usize, ny as usize);
        if pic.is_intra_4x4[i4] {
            return None;
        }
        let f = pic.mv_4x4[i4];
        if list == 0 {
            if f.pred_l0 && f.poc_l0 == target_poc {
                return Some(f.mv_l0);
            }
            if f.pred_l1 && f.poc_l1 == target_poc {
                return Some(f.mv_l1);
            }
        } else {
            if f.pred_l1 && f.poc_l1 == target_poc {
                return Some(f.mv_l1);
            }
            if f.pred_l0 && f.poc_l0 == target_poc {
                return Some(f.mv_l0);
            }
        }
        None
    };

    let check_scaled = |nx: i32, ny: i32| -> Option<[i16; 2]> {
        if !pic.is_neighbor_avail(nx, ny) {
            return None;
        }
        let i4 = pic.idx4(nx as usize, ny as usize);
        if pic.is_intra_4x4[i4] {
            return None;
        }
        let f = pic.mv_4x4[i4];
        if list == 0 {
            if f.pred_l0 && f.lt_l0 == target_lt {
                return Some(if target_lt {
                    f.mv_l0
                } else {
                    scale_mv_poc(f.mv_l0, pic.poc, target_poc, pic.poc, f.poc_l0)
                });
            }
            if f.pred_l1 && f.lt_l1 == target_lt {
                return Some(if target_lt {
                    f.mv_l1
                } else {
                    scale_mv_poc(f.mv_l1, pic.poc, target_poc, pic.poc, f.poc_l1)
                });
            }
        } else {
            if f.pred_l1 && f.lt_l1 == target_lt {
                return Some(if target_lt {
                    f.mv_l1
                } else {
                    scale_mv_poc(f.mv_l1, pic.poc, target_poc, pic.poc, f.poc_l1)
                });
            }
            if f.pred_l0 && f.lt_l0 == target_lt {
                return Some(if target_lt {
                    f.mv_l0
                } else {
                    scale_mv_poc(f.mv_l0, pic.poc, target_poc, pic.poc, f.poc_l0)
                });
            }
        }
        None
    };

    let is_inter_avail = |nx: i32, ny: i32| -> bool {
        if !pic.is_neighbor_avail(nx, ny) {
            return false;
        }
        let i4 = pic.idx4(nx as usize, ny as usize);
        !pic.is_intra_4x4[i4]
    };

    let a_coords = [
        (x_pb as i32 - 1, (y_pb + n_pb_h) as i32),
        (x_pb as i32 - 1, (y_pb + n_pb_h) as i32 - 1),
    ];
    let b_coords = [
        ((x_pb + n_pb_w) as i32, y_pb as i32 - 1),
        ((x_pb + n_pb_w) as i32 - 1, y_pb as i32 - 1),
        (x_pb as i32 - 1, y_pb as i32 - 1),
    ];

    // ITU-T H.265 Clause 8.5.3.2.6: isScaledFlagLX is 1 iff A0 or A1 is available (non-intra).
    let is_scaled_a = is_inter_avail(a_coords[0].0, a_coords[0].1)
        || is_inter_avail(a_coords[1].0, a_coords[1].1);

    let mut mv_a = a_coords.iter().find_map(|&(x, y)| check_unscaled(x, y));
    if mv_a.is_none() {
        mv_a = a_coords.iter().find_map(|&(x, y)| check_scaled(x, y));
    }

    let mut mv_b = b_coords.iter().find_map(|&(x, y)| check_unscaled(x, y));
    if !is_scaled_a {
        if let Some(ub) = mv_b {
            mv_a = Some(ub);
        }
        mv_b = b_coords.iter().find_map(|&(x, y)| check_scaled(x, y));
    }

    let mut cands = Vec::with_capacity(3);
    if let Some(a) = mv_a {
        cands.push(a);
    }
    if let Some(b) = mv_b {
        if mv_a != Some(b) {
            cands.push(b);
        }
    }
    if cands.len() < 2 {
        if let Some(t) =
            derive_temporal_mv(pic, dpb, hdr, x_pb, y_pb, n_pb_w, n_pb_h, list, ref_idx)
        {
            cands.push(t);
        }
    }
    while cands.len() < 2 {
        cands.push([0, 0]);
    }
    [cands[0], cands[1]]
}

#[allow(clippy::too_many_arguments)]
fn decode_inter_pu_mv(
    pic: &ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    x_cb: usize,
    y_cb: usize,
    n_cb_s: usize,
    part_mode: PartMode,
    part_idx: usize,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
) -> (MvField, bool) {
    let merge_flag = cabac.decode_bin(ctx::MERGE_FLAG) != 0;
    if merge_flag {
        let merge_idx = if hdr.max_num_merge_cand > 1 {
            decode_merge_idx(cabac, hdr.max_num_merge_cand)
        } else {
            0
        };
        let mv = derive_merge_mv(
            pic, dpb, hdr, x_pb, y_pb, n_pb_w, n_pb_h, x_cb, y_cb, n_cb_s, part_mode, part_idx,
            merge_idx,
        );
        return (mv, true);
    }

    // inter_pred_idc: 0=L0, 1=L1, 2=BI
    let idc = if hdr.slice_type == SLICE_B {
        if n_pb_w + n_pb_h == 12 {
            // 8x4 or 4x8: only L0 or L1 (no BI)
            cabac.decode_bin(ctx::INTER_PRED_IDC + 4)
        } else {
            let depth = (usize::from(pic.sps.log2_ctb_size)
                .saturating_sub(n_cb_s.trailing_zeros() as usize))
            .min(3);
            if cabac.decode_bin(ctx::INTER_PRED_IDC + depth) != 0 {
                2 // BI
            } else {
                cabac.decode_bin(ctx::INTER_PRED_IDC + 4)
            }
        }
    } else {
        0 // P slice: L0 only
    };

    let mut f = MvField {
        ref_idx_l0: -1,
        ref_idx_l1: -1,
        ..MvField::default()
    };
    if idc != 1 {
        let r0 = decode_ref_idx(cabac, 0, hdr.num_ref_idx_l0_active);
        let mvd0 = decode_mvd(cabac);
        let mvp_idx = usize::from(cabac.decode_bin(ctx::MVP_LX_FLAG));
        let mvp = derive_amvp(pic, dpb, hdr, x_pb, y_pb, n_pb_w, n_pb_h, 0, r0)[mvp_idx];
        f.pred_l0 = true;
        f.ref_idx_l0 = r0 as i8;
        f.lt_l0 = pic.ref_is_lt[0].get(r0).copied().unwrap_or(false);
        f.poc_l0 = pic.ref_poc[0].get(r0).copied().unwrap_or(0);
        f.mv_l0 = [mvp[0].wrapping_add(mvd0[0]), mvp[1].wrapping_add(mvd0[1])];
    }
    if idc != 0 {
        let r1 = decode_ref_idx(cabac, 1, hdr.num_ref_idx_l1_active);
        let mvd1 = if hdr.mvd_l1_zero_flag && idc == 2 {
            [0, 0]
        } else {
            decode_mvd(cabac)
        };
        let mvp_idx = usize::from(cabac.decode_bin(ctx::MVP_LX_FLAG));
        let mvp = derive_amvp(pic, dpb, hdr, x_pb, y_pb, n_pb_w, n_pb_h, 1, r1)[mvp_idx];
        f.pred_l1 = true;
        f.ref_idx_l1 = r1 as i8;
        f.lt_l1 = pic.ref_is_lt[1].get(r1).copied().unwrap_or(false);
        f.poc_l1 = pic.ref_poc[1].get(r1).copied().unwrap_or(0);
        f.mv_l1 = [mvp[0].wrapping_add(mvd1[0]), mvp[1].wrapping_add(mvd1[1])];
    }
    (f, false)
}

#[allow(clippy::too_many_arguments)]
fn apply_inter_pu(
    pic: &mut ActivePicture,
    dpb: &[DpbPicture],
    hdr: &SliceHeader,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv: MvField,
) {
    // Store MV field into 4x4 grid & deblocking metadata
    let mut y4 = y0;
    while y4 < y0 + bh {
        let mut x4 = x0;
        while x4 < x0 + bw {
            let i4 = pic.idx4(x4, y4);
            pic.mv_4x4[i4] = mv;
            let d = &mut pic.deblock_info[i4];
            d.pred_l0 = mv.pred_l0;
            d.pred_l1 = mv.pred_l1;
            d.poc_l0 = mv.poc_l0;
            d.poc_l1 = mv.poc_l1;
            d.mv_l0 = mv.mv_l0;
            d.mv_l1 = mv.mv_l1;
            x4 += 4;
        }
        y4 += 4;
    }

    let w = pic.sps.width;
    let h = pic.sps.height;
    let cw = w / 2;
    let ch = h / 2;
    let cbw = bw / 2;
    let cbh = bh / 2;
    let cx0 = x0 / 2;
    let cy0 = y0 / 2;

    let weighted = (hdr.slice_type == SLICE_P && pic.pps.weighted_pred)
        || (hdr.slice_type == SLICE_B && pic.pps.weighted_bipred);

    if mv.pred_l0 && mv.pred_l1 {
        let r0 = mv.ref_idx_l0.max(0) as usize;
        let r1 = mv.ref_idx_l1.max(0) as usize;
        let Some(&d0) = pic.ref_list[0].get(r0) else {
            return;
        };
        let Some(&d1) = pic.ref_list[1].get(r1) else {
            return;
        };
        let (ref0, ref1) = (&dpb[d0], &dpb[d1]);

        let mut p0 = vec![0i32; bw * bh];
        let mut p1 = vec![0i32; bw * bh];
        mc_luma_pred(
            &ref0.y,
            w,
            h,
            x0,
            y0,
            bw,
            bh,
            mv.mv_l0[0],
            mv.mv_l0[1],
            &mut p0,
        );
        mc_luma_pred(
            &ref1.y,
            w,
            h,
            x0,
            y0,
            bw,
            bh,
            mv.mv_l1[0],
            mv.mv_l1[1],
            &mut p1,
        );
        write_bi_pred(
            &mut pic.y,
            w,
            x0,
            y0,
            bw,
            bh,
            &p0,
            &p1,
            weighted,
            &hdr.pred_weight,
            r0,
            r1,
            0,
        );

        let mut cp0 = vec![0i32; cbw * cbh];
        let mut cp1 = vec![0i32; cbw * cbh];
        mc_chroma_pred(
            &ref0.u,
            cw,
            ch,
            cx0,
            cy0,
            cbw,
            cbh,
            mv.mv_l0[0],
            mv.mv_l0[1],
            &mut cp0,
        );
        mc_chroma_pred(
            &ref1.u,
            cw,
            ch,
            cx0,
            cy0,
            cbw,
            cbh,
            mv.mv_l1[0],
            mv.mv_l1[1],
            &mut cp1,
        );
        write_bi_pred(
            &mut pic.u,
            cw,
            cx0,
            cy0,
            cbw,
            cbh,
            &cp0,
            &cp1,
            weighted,
            &hdr.pred_weight,
            r0,
            r1,
            1,
        );

        mc_chroma_pred(
            &ref0.v,
            cw,
            ch,
            cx0,
            cy0,
            cbw,
            cbh,
            mv.mv_l0[0],
            mv.mv_l0[1],
            &mut cp0,
        );
        mc_chroma_pred(
            &ref1.v,
            cw,
            ch,
            cx0,
            cy0,
            cbw,
            cbh,
            mv.mv_l1[0],
            mv.mv_l1[1],
            &mut cp1,
        );
        write_bi_pred(
            &mut pic.v,
            cw,
            cx0,
            cy0,
            cbw,
            cbh,
            &cp0,
            &cp1,
            weighted,
            &hdr.pred_weight,
            r0,
            r1,
            2,
        );
    } else if mv.pred_l0 || mv.pred_l1 {
        let (list, r_idx, mvec) = if mv.pred_l0 {
            (0usize, mv.ref_idx_l0.max(0) as usize, mv.mv_l0)
        } else {
            (1usize, mv.ref_idx_l1.max(0) as usize, mv.mv_l1)
        };
        let Some(&d_idx) = pic.ref_list[list].get(r_idx) else {
            return;
        };
        let ref_pic = &dpb[d_idx];

        let mut p = vec![0i32; bw * bh];
        mc_luma_pred(&ref_pic.y, w, h, x0, y0, bw, bh, mvec[0], mvec[1], &mut p);
        write_uni_pred(
            &mut pic.y,
            w,
            x0,
            y0,
            bw,
            bh,
            &p,
            weighted,
            &hdr.pred_weight,
            list,
            r_idx,
            0,
        );

        let mut cp = vec![0i32; cbw * cbh];
        mc_chroma_pred(
            &ref_pic.u, cw, ch, cx0, cy0, cbw, cbh, mvec[0], mvec[1], &mut cp,
        );
        write_uni_pred(
            &mut pic.u,
            cw,
            cx0,
            cy0,
            cbw,
            cbh,
            &cp,
            weighted,
            &hdr.pred_weight,
            list,
            r_idx,
            1,
        );

        mc_chroma_pred(
            &ref_pic.v, cw, ch, cx0, cy0, cbw, cbh, mvec[0], mvec[1], &mut cp,
        );
        write_uni_pred(
            &mut pic.v,
            cw,
            cx0,
            cy0,
            cbw,
            cbh,
            &cp,
            weighted,
            &hdr.pred_weight,
            list,
            r_idx,
            2,
        );
    }
}

// ---------------------------------------------------------------------------
// Transform Tree, Transform Unit & Residual Coding (Clause 7.3.8.8 – 7.3.8.11)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn decode_transform_tree(
    pic: &mut ActivePicture,
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    x0: usize,
    y0: usize,
    x_base: usize,
    y_base: usize,
    log2_tb: usize,
    trafo_depth: u8,
    blk_idx: usize,
    is_intra: bool,
    intra_split_flag: bool,
    inter_split_flag: bool,
    transquant_bypass: bool,
    intra_chroma_mode: u8,
    parent_cbf_cb: &mut bool,
    parent_cbf_cr: &mut bool,
) -> R<()> {
    let max_depth = if is_intra {
        pic.sps.max_tb_depth_intra + u8::from(intra_split_flag)
    } else {
        pic.sps.max_tb_depth_inter
    };
    let split = if log2_tb > usize::from(pic.sps.log2_max_tb_size)
        || (intra_split_flag && trafo_depth == 0)
        || (inter_split_flag && trafo_depth == 0)
    {
        true
    } else if log2_tb > usize::from(pic.sps.log2_min_tb_size) && trafo_depth < max_depth {
        let ctx_inc = 5usize.saturating_sub(log2_tb).min(2);
        cabac.decode_bin(ctx::SPLIT_TRANSFORM_FLAG + ctx_inc) != 0
    } else {
        false
    };

    let mut cbf_cb = *parent_cbf_cb;
    let mut cbf_cr = *parent_cbf_cr;
    if log2_tb > 2 {
        let ctx_c = usize::from(trafo_depth).min(4);
        if trafo_depth == 0 || *parent_cbf_cb {
            cbf_cb = cabac.decode_bin(ctx::CBF_CB_CR + ctx_c) != 0;
        }
        if trafo_depth == 0 || *parent_cbf_cr {
            cbf_cr = cabac.decode_bin(ctx::CBF_CB_CR + ctx_c) != 0;
        }
    }

    if split {
        let half = 1usize << (log2_tb - 1);
        let next_d = trafo_depth + 1;
        let next_log2 = log2_tb - 1;
        for sub_idx in 0..4usize {
            let sx = x0 + (sub_idx & 1) * half;
            let sy = y0 + (sub_idx >> 1) * half;
            let mut sub_cb = cbf_cb;
            let mut sub_cr = cbf_cr;
            decode_transform_tree(
                pic,
                hdr,
                cabac,
                sx,
                sy,
                x0,
                y0,
                next_log2,
                next_d,
                sub_idx,
                is_intra,
                intra_split_flag,
                inter_split_flag,
                transquant_bypass,
                intra_chroma_mode,
                &mut sub_cb,
                &mut sub_cr,
            )?;
        }
    } else {
        let cbf_luma = if is_intra || trafo_depth != 0 || cbf_cb || cbf_cr {
            let inc = usize::from(trafo_depth == 0);
            cabac.decode_bin(ctx::CBF_LUMA + inc) != 0
        } else {
            true
        };

        let do_chroma = log2_tb > 2 || blk_idx == 3;
        let tu_cbf_cb = if do_chroma { cbf_cb } else { false };
        let tu_cbf_cr = if do_chroma { cbf_cr } else { false };

        // ITU-T H.265 Clause 7.3.8.10: cbfChroma includes parent 8x8 chroma CBF even at log2_tb == 2.
        if (cbf_luma || cbf_cb || cbf_cr) && pic.pps.cu_qp_delta_enabled && !pic.qg_qp_delta_coded {
            let delta = cabac.decode_cu_qp_delta();
            let qpy_pred = pic.qg_pred_y;
            let offset = 6 * (i32::from(pic.sps.bit_depth) - 8);
            pic.cur_qp_y = (qpy_pred + delta + 52 + 2 * offset).rem_euclid(52 + offset) - offset;
            pic.prev_qp_y = pic.cur_qp_y;
            pic.qg_qp_delta_coded = true;
        }

        let n = 1usize << log2_tb;
        let luma_mode = pic.intra_mode_4x4[pic.idx4(x0, y0)];

        // Reconstruct Luma TU
        if is_intra {
            let w = pic.sps.width;
            let h = pic.sps.height;
            let strong = pic.sps.strong_intra_smoothing_enabled;
            let cip = pic.pps.constrained_intra_pred;
            let tile_id = pic.cur_tile_id;
            let slice_addr = pic.cur_slice_addr;
            let ctb_log2 = pic.sps.log2_ctb_size;
            let ctb_w = pic.sps.ctb_width;
            let bw4 = pic.bw4;
            let ctb_tile = &pic.ctb_tile_id;
            let ctb_slice = &pic.ctb_slice_addr;
            let dec4 = &pic.decoded_4x4;
            let intra4 = &pic.is_intra_4x4;
            let avail_fn = |px: i32, py: i32| -> bool {
                let ux = px as usize;
                let uy = py as usize;
                let rs = (uy >> ctb_log2) * ctb_w + (ux >> ctb_log2);
                if ctb_tile[rs] != tile_id || ctb_slice[rs] != slice_addr {
                    return false;
                }
                let i4 = (uy >> 2) * bw4 + (ux >> 2);
                dec4[i4] && (!cip || intra4[i4])
            };
            intra_predict_block(
                &mut pic.y, w, w, h, x0, y0, log2_tb, luma_mode, true, strong, &avail_fn,
            );
        }

        if cbf_luma {
            let scan_idx = select_scan_idx(is_intra, log2_tb, 0, luma_mode);
            let res = decode_residual_block(
                pic,
                hdr,
                cabac,
                log2_tb,
                0,
                scan_idx,
                is_intra,
                transquant_bypass,
            )?;
            let w = pic.sps.width;
            for y in 0..n {
                let row = &mut pic.y[(y0 + y) * w + x0..(y0 + y) * w + x0 + n];
                for x in 0..n {
                    row[x] = (i32::from(row[x]) + i32::from(res[y * n + x]))
                        .clamp(0, (1 << pic.sps.bit_depth) - 1) as u16;
                }
            }
            let mut y4 = y0;
            while y4 < y0 + n {
                let mut x4 = x0;
                while x4 < x0 + n {
                    let i4 = pic.idx4(x4, y4);
                    pic.deblock_info[i4].cbf_luma = true;
                    x4 += 4;
                }
                y4 += 4;
            }
        }
        mark_tu_edges(pic, x0, y0, n);
        mark_decoded_4x4(pic, x0, y0, n, n);

        // Reconstruct Chroma TUs (Cb & Cr)
        if do_chroma {
            let (cx0, cy0, log2_c) = if log2_tb > 2 {
                (x0 / 2, y0 / 2, log2_tb - 1)
            } else {
                (x_base / 2, y_base / 2, 2usize)
            };
            let nc = 1usize << log2_c;
            let cw = pic.sps.width / 2;
            let ch = pic.sps.height / 2;

            if is_intra {
                let cip = pic.pps.constrained_intra_pred;
                let tile_id = pic.cur_tile_id;
                let slice_addr = pic.cur_slice_addr;
                let ctb_log2 = pic.sps.log2_ctb_size;
                let ctb_w = pic.sps.ctb_width;
                let bw4 = pic.bw4;
                let ctb_tile = &pic.ctb_tile_id;
                let ctb_slice = &pic.ctb_slice_addr;
                let dec4 = &pic.decoded_4x4;
                let intra4 = &pic.is_intra_4x4;
                let avail_c = |px: i32, py: i32| -> bool {
                    let ux = (px as usize) * 2;
                    let uy = (py as usize) * 2;
                    let rs = (uy >> ctb_log2) * ctb_w + (ux >> ctb_log2);
                    if ctb_tile[rs] != tile_id || ctb_slice[rs] != slice_addr {
                        return false;
                    }
                    // For chroma at blk_idx == 3 of a 4x4 split luma block, the 4 luma 4x4s in the
                    // parent 8x8 were already marked decoded above, so disallow predicting chroma
                    // from pixels inside the current 8x8 chroma block itself.
                    if ux >= cx0 * 2 && uy >= cy0 * 2 && ux < (cx0 + nc) * 2 && uy < (cy0 + nc) * 2
                    {
                        return false;
                    }
                    let i4 = (uy >> 2) * bw4 + (ux >> 2);
                    dec4[i4] && (!cip || intra4[i4])
                };
                intra_predict_block(
                    &mut pic.u,
                    cw,
                    cw,
                    ch,
                    cx0,
                    cy0,
                    log2_c,
                    intra_chroma_mode,
                    false,
                    false,
                    &avail_c,
                );
                intra_predict_block(
                    &mut pic.v,
                    cw,
                    cw,
                    ch,
                    cx0,
                    cy0,
                    log2_c,
                    intra_chroma_mode,
                    false,
                    false,
                    &avail_c,
                );
            }

            let scan_c = select_scan_idx(is_intra, log2_c, 1, intra_chroma_mode);
            if tu_cbf_cb {
                let res = decode_residual_block(
                    pic,
                    hdr,
                    cabac,
                    log2_c,
                    1,
                    scan_c,
                    is_intra,
                    transquant_bypass,
                )?;
                for y in 0..nc {
                    let row = &mut pic.u[(cy0 + y) * cw + cx0..(cy0 + y) * cw + cx0 + nc];
                    for x in 0..nc {
                        row[x] = (i32::from(row[x]) + i32::from(res[y * nc + x]))
                            .clamp(0, (1 << pic.sps.bit_depth) - 1)
                            as u16;
                    }
                }
            }
            if tu_cbf_cr {
                let res = decode_residual_block(
                    pic,
                    hdr,
                    cabac,
                    log2_c,
                    2,
                    scan_c,
                    is_intra,
                    transquant_bypass,
                )?;
                for y in 0..nc {
                    let row = &mut pic.v[(cy0 + y) * cw + cx0..(cy0 + y) * cw + cx0 + nc];
                    for x in 0..nc {
                        row[x] = (i32::from(row[x]) + i32::from(res[y * nc + x]))
                            .clamp(0, (1 << pic.sps.bit_depth) - 1)
                            as u16;
                    }
                }
            }
        }
    }
    Ok(())
}

fn select_scan_idx(is_intra: bool, log2_tb: usize, c_idx: usize, mode: u8) -> usize {
    if is_intra && (log2_tb == 2 || (log2_tb == 3 && c_idx == 0)) {
        if (6..=14).contains(&mode) {
            2 // SCAN_VERT
        } else if (22..=30).contains(&mode) {
            1 // SCAN_HORIZ
        } else {
            0 // SCAN_DIAG
        }
    } else {
        0 // SCAN_DIAG
    }
}

fn decode_last_sig_prefix(
    cabac: &mut CabacDecoder<'_>,
    base_ctx: usize,
    c_idx: usize,
    log2_tb: usize,
) -> usize {
    let max_prefix = (log2_tb << 1) - 1;
    let (ctx_off, ctx_shift) = if c_idx == 0 {
        (3 * (log2_tb - 2) + ((log2_tb - 1) >> 2), (log2_tb + 1) >> 2)
    } else {
        (15, log2_tb - 2)
    };
    let mut prefix = 0usize;
    while prefix < max_prefix {
        let inc = ctx_off + (prefix >> ctx_shift);
        if cabac.decode_bin(base_ctx + inc) == 0 {
            break;
        }
        prefix += 1;
    }
    prefix
}

fn decode_last_sig_suffix(cabac: &mut CabacDecoder<'_>, prefix: usize) -> usize {
    if prefix > 3 {
        let suf_bits = (prefix - 2) >> 1;
        let suf = cabac.decode_bypass_bits(suf_bits) as usize;
        ((2 + (prefix & 1)) << suf_bits) + suf
    } else {
        prefix
    }
}

fn decode_coeff_abs_level_remaining(cabac: &mut CabacDecoder<'_>, rice_param: usize) -> i32 {
    let mut prefix = 0usize;
    while prefix < 31 && cabac.decode_bypass() != 0 {
        prefix += 1;
    }
    if prefix < 3 {
        let suf = cabac.decode_bypass_bits(rice_param) as i32;
        ((prefix as i32) << rice_param) + suf
    } else {
        let pm3 = prefix - 3;
        let suf_bits = (pm3 + rice_param).min(24);
        let suf = cabac.decode_bypass_bits(suf_bits) as i32;
        (((1i32 << pm3.min(20)) + 2) << rice_param) + suf
    }
}

fn scan_cg_pos(scan_idx: usize, log2_tb: usize, cg_idx: usize) -> (usize, usize) {
    match scan_idx {
        0 => match log2_tb {
            2 => (0, 0),
            3 => (
                usize::from(DIAG_SCAN_2X2_X[cg_idx]),
                usize::from(DIAG_SCAN_2X2_Y[cg_idx]),
            ),
            4 => (
                usize::from(DIAG_SCAN_4X4_X[cg_idx]),
                usize::from(DIAG_SCAN_4X4_Y[cg_idx]),
            ),
            _ => (
                usize::from(DIAG_SCAN_8X8_X[cg_idx]),
                usize::from(DIAG_SCAN_8X8_Y[cg_idx]),
            ),
        },
        1 => (
            usize::from(HORIZ_SCAN_2X2_X[cg_idx]),
            usize::from(HORIZ_SCAN_2X2_Y[cg_idx]),
        ),
        _ => (
            usize::from(HORIZ_SCAN_2X2_Y[cg_idx]),
            usize::from(HORIZ_SCAN_2X2_X[cg_idx]),
        ),
    }
}

fn scan_in_cg(scan_idx: usize, pos: usize) -> (usize, usize) {
    match scan_idx {
        0 => (
            usize::from(DIAG_SCAN_4X4_X[pos]),
            usize::from(DIAG_SCAN_4X4_Y[pos]),
        ),
        1 => (
            usize::from(HORIZ_SCAN_4X4_X[pos]),
            usize::from(HORIZ_SCAN_4X4_Y[pos]),
        ),
        _ => (
            usize::from(HORIZ_SCAN_4X4_Y[pos]),
            usize::from(HORIZ_SCAN_4X4_X[pos]),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_residual_block(
    pic: &ActivePicture,
    hdr: &SliceHeader,
    cabac: &mut CabacDecoder<'_>,
    log2_tb: usize,
    c_idx: usize,
    scan_idx: usize,
    is_intra: bool,
    transquant_bypass: bool,
) -> R<Vec<i16>> {
    let n = 1usize << log2_tb;
    let transform_skip = if pic.pps.transform_skip_enabled && !transquant_bypass && log2_tb == 2 {
        let ctx_ts = if c_idx == 0 { 0 } else { 1 };
        cabac.decode_bin(ctx::TRANSFORM_SKIP_FLAG + ctx_ts) != 0
    } else {
        false
    };

    // ITU-T H.265 Clause 7.3.8.11: decode BOTH prefixes before EITHER suffix.
    let last_x_pre = decode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb);
    let last_y_pre = decode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb);
    let mut last_x = decode_last_sig_suffix(cabac, last_x_pre);
    let mut last_y = decode_last_sig_suffix(cabac, last_y_pre);
    if scan_idx == 2 {
        std::mem::swap(&mut last_x, &mut last_y);
    }
    if last_x >= n || last_y >= n {
        return Err(format!(
            "HEVC last_sig_coeff ({last_x},{last_y}) outside {n}x{n} TU"
        ));
    }

    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;
    let last_x_cg = last_x >> 2;
    let last_y_cg = last_y >> 2;
    let mut last_sub_block = 0usize;
    for idx in 0..num_cgs {
        if scan_cg_pos(scan_idx, log2_tb, idx) == (last_x_cg, last_y_cg) {
            last_sub_block = idx;
            break;
        }
    }
    let mut last_scan_in_cg = 0usize;
    let lx_in = last_x & 3;
    let ly_in = last_y & 3;
    for p in 0..16usize {
        if scan_in_cg(scan_idx, p) == (lx_in, ly_in) {
            last_scan_in_cg = p;
            break;
        }
    }

    // Derive QP and scaling list parameters for this TU
    let offset = 6 * (i32::from(pic.sps.bit_depth) - 8);
    let qp = if c_idx == 0 {
        pic.cur_qp_y.clamp(-offset, 51)
    } else if c_idx == 1 {
        let chroma =
            (pic.cur_qp_y + pic.pps.cb_qp_offset + hdr.slice_cb_qp_offset).clamp(-offset, 57);
        if chroma < 0 {
            chroma
        } else {
            map_chroma_qp_420(chroma)
        }
    } else {
        let chroma =
            (pic.cur_qp_y + pic.pps.cr_qp_offset + hdr.slice_cr_qp_offset).clamp(-offset, 57);
        if chroma < 0 {
            chroma
        } else {
            map_chroma_qp_420(chroma)
        }
    };
    let qp = qp + offset;
    let qp_div6 = (qp / 6) as u32;
    let scale_m = LEVEL_SCALE[(qp % 6) as usize];
    let bd_shift = log2_tb + usize::from(pic.sps.bit_depth) - 5;
    let bd_add = 1i64 << (bd_shift - 1);
    let matrix_id = (if is_intra { 0 } else { 3 }) + c_idx;
    let sl = if pic.pps.scaling_list_present {
        &pic.pps.scaling_list
    } else {
        &pic.sps.scaling_list
    };

    let mut coeffs = vec![0i16; n * n];
    let mut csbf = [[0u8; 8]; 8];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let (x_cg, y_cg) = scan_cg_pos(scan_idx, log2_tb, sub_idx);
        let mut infer_sb_dc = false;

        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim {
                csbf[x_cg + 1][y_cg]
            } else {
                0
            };
            let below = if y_cg + 1 < cg_dim {
                csbf[x_cg][y_cg + 1]
            } else {
                0
            };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            csbf[x_cg][y_cg] = cabac.decode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc);
            infer_sb_dc = true;
        }
        if csbf[x_cg][y_cg] == 0 {
            continue;
        }

        let mut sig_positions = [0usize; 16];
        let mut num_sig = 0usize;
        let n_end = if sub_idx == last_sub_block {
            sig_positions[0] = last_scan_in_cg;
            num_sig = 1;
            last_scan_in_cg as i32 - 1
        } else {
            15i32
        };

        if n_end >= 0 {
            let right = if x_cg + 1 < cg_dim {
                usize::from(csbf[x_cg + 1][y_cg] != 0)
            } else {
                0
            };
            let below = if y_cg + 1 < cg_dim {
                usize::from(csbf[x_cg][y_cg + 1] != 0)
            } else {
                0
            };
            let prev_sig = right + (below << 1);
            let map_row = if log2_tb == 2 { 0 } else { (prev_sig + 1) * 16 };
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if log2_tb > 2 {
                if c_idx == 0 {
                    if x_cg > 0 || y_cg > 0 {
                        scf_offset += 3;
                    }
                    if log2_tb == 3 {
                        scf_offset += if scan_idx == 0 { 9 } else { 15 };
                    } else {
                        scf_offset += 21;
                    }
                } else if log2_tb == 3 {
                    scf_offset += 9;
                } else {
                    scf_offset += 12;
                }
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let inc = usize::from(SIG_CTX_MAP[scan_idx][map_row + p as usize]) + scf_offset;
                if cabac.decode_bin(ctx::SIG_COEFF_FLAG + inc) != 0 {
                    sig_positions[num_sig] = p as usize;
                    num_sig += 1;
                }
                p -= 1;
            }
            if num_sig != sig_before {
                infer_sb_dc = false;
            }
            if infer_sb_dc {
                sig_positions[num_sig] = 0;
                num_sig += 1;
            } else {
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 {
                        0
                    } else {
                        27
                    }
                } else {
                    scf_offset + 2
                };
                if cabac.decode_bin(ctx::SIG_COEFF_FLAG + dc_ctx) != 0 {
                    sig_positions[num_sig] = 0;
                    num_sig += 1;
                }
            }
        }

        if num_sig == 0 {
            continue;
        }

        let mut ctx_set = if sub_idx == 0 || c_idx > 0 {
            0usize
        } else {
            2usize
        };
        if sub_idx != last_sub_block && last_greater1_ctx == 0 {
            ctx_set += 1;
        }
        let mut greater1_ctx = 1usize;
        let mut gt1_flags = [false; 16];
        let mut first_gt1_idx: Option<usize> = None;
        let gt1_count = num_sig.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 } + ctx_set * 4;
        for k in 0..gt1_count {
            let f =
                cabac.decode_bin(ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx) != 0;
            gt1_flags[k] = f;
            if f {
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(k);
                }
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        last_greater1_ctx = greater1_ctx;

        let first_gt2 = if first_gt1_idx.is_some() {
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.decode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx) != 0
        } else {
            false
        };

        let first_nz_pos = sig_positions[num_sig - 1];
        let last_nz_pos = sig_positions[0];
        let sign_hidden = pic.pps.sign_data_hiding_enabled
            && !transquant_bypass
            && (last_nz_pos as i32 - first_nz_pos as i32 > 3);

        let sign_bits_to_read = if sign_hidden { num_sig - 1 } else { num_sig };
        let mut signs = [false; 16];
        for s in signs.iter_mut().take(sign_bits_to_read) {
            *s = cabac.decode_bypass() != 0;
        }

        let mut rice_param = 0usize;
        let mut sum_abs = 0i32;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem = (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            let abs_level = if need_rem {
                let rem = decode_coeff_abs_level_remaining(cabac, rice_param);
                let lvl = base_level + rem;
                if lvl > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
                lvl
            } else {
                base_level
            };
            sum_abs = sum_abs.wrapping_add(abs_level);
            let neg = if sign_hidden && k == num_sig - 1 {
                (sum_abs & 1) != 0
            } else {
                signs[k]
            };
            let signed_lvl = if neg { -abs_level } else { abs_level };

            let (dx, dy) = scan_in_cg(scan_idx, sig_positions[k]);
            let xc = (x_cg << 2) + dx;
            let yc = (y_cg << 2) + dy;

            let val = if transquant_bypass {
                signed_lvl.clamp(-32768, 32767) as i16
            } else {
                let m = if !pic.sps.scaling_list_enabled {
                    16i64
                } else {
                    match log2_tb {
                        2 => i64::from(sl.sl[0][matrix_id][yc * 4 + xc]),
                        3 => i64::from(sl.sl[1][matrix_id][yc * 8 + xc]),
                        4 => {
                            if xc == 0 && yc == 0 {
                                i64::from(sl.sl_dc[0][matrix_id])
                            } else {
                                i64::from(sl.sl[2][matrix_id][(yc >> 1) * 8 + (xc >> 1)])
                            }
                        }
                        _ => {
                            if xc == 0 && yc == 0 {
                                i64::from(sl.sl_dc[1][matrix_id])
                            } else {
                                i64::from(sl.sl[3][matrix_id][(yc >> 2) * 8 + (xc >> 2)])
                            }
                        }
                    }
                };
                let scaled = (((i64::from(signed_lvl) * m * i64::from(scale_m)) << qp_div6)
                    + bd_add)
                    >> bd_shift;
                scaled.clamp(-32768, 32767) as i16
            };
            coeffs[yc * n + xc] = val;
        }
    }

    if !transquant_bypass {
        let use_dst4 = is_intra && c_idx == 0 && log2_tb == 2;
        inverse_transform_2d(
            &mut coeffs,
            log2_tb,
            use_dst4,
            transform_skip,
            pic.sps.bit_depth,
        );
    }
    Ok(coeffs)
}

// ---------------------------------------------------------------------------
// Container Framing Entry Points (`hvcC` MP4 and Annex-B Elementary Streams)
// ---------------------------------------------------------------------------

fn split_length_prefixed_nals(sample: &[u8], len_size: usize) -> R<Vec<&[u8]>> {
    if !(1..=4).contains(&len_size) {
        return Err("HEVC NAL length size must be 1..=4".to_owned());
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        if pos + len_size > sample.len() {
            return Err("HEVC sample ends inside a NAL length field".to_owned());
        }
        let mut nlen = 0usize;
        for &b in &sample[pos..pos + len_size] {
            nlen = (nlen << 8) | usize::from(b);
        }
        pos += len_size;
        if nlen < 2 || pos + nlen > sample.len() {
            return Err("HEVC sample ends inside a NAL unit".to_owned());
        }
        out.push(&sample[pos..pos + nlen]);
        pos += nlen;
    }
    Ok(out)
}

fn split_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, i + 3));
            i += 3;
        } else if i + 4 <= data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push((i, i + 4));
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let start = starts[idx].1;
        let mut end = starts.get(idx + 1).map_or(data.len(), |s| s.0);
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if end >= start + 2 {
            out.push(&data[start..end]);
        }
    }
    out
}

/// Incremental O(DPB) streaming decoder for `hvcC`-framed HEVC Main and Main 10 streams.
pub struct HvccStreamDecoder {
    dec: HevcMainDecoder,
    len_size: usize,
}

impl HvccStreamDecoder {
    pub fn from_hvcc(configuration: &[u8]) -> R<Self> {
        let config = parse_hvcc(configuration)?;
        let mut dec = HevcMainDecoder::new();
        for arr in &config.arrays {
            for nal in &arr.units {
                dec.feed_nal(nal)?;
            }
        }
        Ok(Self {
            dec,
            len_size: usize::from(config.nal_length_size),
        })
    }

    pub fn push_sample(&mut self, sample: &[u8]) -> R<Vec<DecodedHevcFrame>> {
        Ok(self
            .push_signal(sample)?
            .into_iter()
            .map(signal_to_legacy)
            .collect())
    }

    pub(crate) fn push_signal(&mut self, sample: &[u8]) -> R<Vec<SignalPicture>> {
        for nal in split_length_prefixed_nals(sample, self.len_size)? {
            self.dec.feed_nal(nal)?;
        }
        Ok(self.dec.drain_ready())
    }

    pub fn flush(&mut self) -> Vec<DecodedHevcFrame> {
        self.flush_signal()
            .into_iter()
            .map(signal_to_legacy)
            .collect()
    }

    pub(crate) fn flush_signal(&mut self) -> Vec<SignalPicture> {
        self.dec.flush()
    }

    /// Active luma/chroma bit depth declared in the decoded SPS (`8` or `10`), if known.
    pub fn bit_depth(&self) -> Option<u8> {
        self.dec.sps_map.iter().flatten().next().map(|s| s.bit_depth)
    }

    /// Push one `hvcC` length-prefixed MP4/MKV sample and drain any display-ready
    /// pictures at native 8-bit or 10-bit sample precision without buffering the
    /// full stream in memory.
    pub fn push_native(&mut self, sample: &[u8]) -> R<Vec<DecodedHevcNativeFrame>> {
        Ok(self
            .push_signal(sample)?
            .into_iter()
            .map(|f| DecodedHevcNativeFrame {
                width: f.width,
                height: f.height,
                depth: f.depth,
                y: f.y,
                u: f.u,
                v: f.v,
            })
            .collect())
    }

    /// Flush remaining DPB-reordered pictures at native 8-bit or 10-bit precision.
    pub fn flush_native(&mut self) -> Vec<DecodedHevcNativeFrame> {
        self.flush_signal()
            .into_iter()
            .map(|f| DecodedHevcNativeFrame {
                width: f.width,
                height: f.height,
                depth: f.depth,
                y: f.y,
                u: f.u,
                v: f.v,
            })
            .collect()
    }
}

/// Incremental O(DPB) streaming decoder for Annex-B framed HEVC Main and Main 10 streams.
pub struct AnnexBStreamDecoder {
    dec: HevcMainDecoder,
}

impl Default for AnnexBStreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AnnexBStreamDecoder {
    pub fn new() -> Self {
        Self {
            dec: HevcMainDecoder::new(),
        }
    }

    pub fn bit_depth(&self) -> Option<u8> {
        self.dec.sps_map.iter().flatten().next().map(|s| s.bit_depth)
    }

    pub fn push_annexb_native(&mut self, access_unit: &[u8]) -> R<Vec<DecodedHevcNativeFrame>> {
        for nal in split_annex_b_nals(access_unit) {
            self.dec.feed_nal(nal)?;
        }
        Ok(self
            .dec
            .drain_ready()
            .into_iter()
            .map(|f| DecodedHevcNativeFrame {
                width: f.width,
                height: f.height,
                depth: f.depth,
                y: f.y,
                u: f.u,
                v: f.v,
            })
            .collect())
    }

    pub fn flush_native(&mut self) -> Vec<DecodedHevcNativeFrame> {
        self.dec
            .flush()
            .into_iter()
            .map(|f| DecodedHevcNativeFrame {
                width: f.width,
                height: f.height,
                depth: f.depth,
                y: f.y,
                u: f.u,
                v: f.v,
            })
            .collect()
    }
}

fn signal_to_legacy(frame: SignalPicture) -> DecodedHevcFrame {
    let shift = frame.depth.saturating_sub(8);
    let to_byte = |v: u16| -> u8 {
        if shift == 0 {
            v.min(255) as u8
        } else {
            let round = 1u32 << (shift - 1);
            ((u32::from(v) + round) >> shift).min(255) as u8
        }
    };
    DecodedHevcFrame {
        width: frame.width,
        height: frame.height,
        y: frame.y.into_iter().map(to_byte).collect(),
        u: frame.u.into_iter().map(to_byte).collect(),
        v: frame.v.into_iter().map(to_byte).collect(),
    }
}

/// Decode `hvcC`-framed HEVC samples into display-ordered eight-bit YUV420p frames.
pub fn decode_hvcc_samples_yuv420p(
    configuration: &[u8],
    samples: &[Vec<u8>],
) -> R<(usize, usize, Vec<DecodedHevcFrame>)> {
    let mut stream = HvccStreamDecoder::from_hvcc(configuration)?;
    let mut frames = Vec::with_capacity(samples.len());
    for sample in samples {
        frames.extend(stream.push_sample(sample)?);
    }
    frames.extend(stream.flush());
    let first = frames
        .first()
        .ok_or_else(|| "HEVC stream decoded zero pictures".to_owned())?;
    Ok((first.width, first.height, frames))
}

/// Decode an Annex-B HEVC stream into display-ordered eight-bit YUV420p frames
/// plus optional VUI frame rate.
pub fn decode_annexb_yuv420p(
    data: &[u8],
) -> R<(usize, usize, Option<(u32, u32)>, Vec<DecodedHevcFrame>)> {
    let nals = split_annex_b_nals(data);
    if nals.is_empty() {
        return Err("HEVC Annex-B stream contains no NAL units".to_owned());
    }
    let mut dec = HevcMainDecoder::new();
    for nal in nals {
        dec.feed_nal(nal)?;
    }
    let fr = dec.frame_rate;
    let frames = dec
        .flush()
        .into_iter()
        .map(signal_to_legacy)
        .collect::<Vec<_>>();
    let first = frames
        .first()
        .ok_or_else(|| "HEVC Annex-B stream decoded zero pictures".to_owned())?;
    Ok((first.width, first.height, fr, frames))
}

/// Decoded native-depth HEVC picture (`depth` is 8 or 10 bits per sample).
#[derive(Clone)]
pub struct DecodedHevcNativeFrame {
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

/// Decode an Annex-B HEVC stream while preserving native 8-bit or 10-bit sample precision.
pub fn decode_annexb_native(
    data: &[u8],
) -> R<(usize, usize, Option<(u32, u32)>, Vec<DecodedHevcNativeFrame>)> {
    let nals = split_annex_b_nals(data);
    if nals.is_empty() {
        return Err("HEVC Annex-B stream contains no NAL units".to_owned());
    }
    let mut dec = HevcMainDecoder::new();
    for nal in nals {
        dec.feed_nal(nal)?;
    }
    let fr = dec.frame_rate;
    let frames: Vec<DecodedHevcNativeFrame> = dec
        .flush()
        .into_iter()
        .map(|f| DecodedHevcNativeFrame {
            width: f.width,
            height: f.height,
            depth: f.depth,
            y: f.y,
            u: f.u,
            v: f.v,
        })
        .collect();
    let first = frames
        .first()
        .ok_or_else(|| "HEVC Annex-B stream decoded zero pictures".to_owned())?;
    Ok((first.width, first.height, fr, frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_to_legacy_preserves_ten_bit_limited_range_endpoints() {
        let frame = SignalPicture {
            width: 4,
            height: 2,
            y: vec![0, 64, 512, 940, 960, 1020, 1022, 1023],
            u: vec![64, 512],
            v: vec![960, 1023],
            depth: 10,
            color: (Some(9), Some(16), Some(9), Some(false)),
        };
        let legacy = signal_to_legacy(frame);
        assert_eq!(legacy.y, vec![0, 16, 128, 235, 240, 255, 255, 255]);
        assert_eq!(legacy.u, vec![16, 128]);
        assert_eq!(legacy.v, vec![240, 255]);
    }
}
