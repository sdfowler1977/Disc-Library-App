//! Spec-exact AV1 §7.11-§7.17 DSP kernels: block/transform geometry tables,
//! 1D/2D integer inverse transforms (DCT, ADST, FLIPADST, IDTX, WHT), intra
//! prediction (directional + intra edge filter + filter intra + smooth + paeth
//! + DC + CfL), subpixel inter prediction, deblocking (§7.14), CDEF (§7.15),
//! and loop restoration (§7.17 Wiener + SgrProj).
#![allow(dead_code)]

use disc_os_ffi::vulkan_video::av1::{
    StdVideoAV1CDEF, StdVideoAV1LoopFilter, StdVideoAV1LoopFilterFlags, StdVideoAV1LoopRestoration,
    StdVideoAV1Segmentation, STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ, STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR, STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SHARP,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH,
};

// ---------------------------------------------------------------------------
// Normative AV1 Block Size, Transform Size, Transform Type, & Mode Constants
// ---------------------------------------------------------------------------

// Intra modes (AV1 §6.10.24)
pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D113_PRED: u8 = 5;
pub const D157_PRED: u8 = 6;
pub const D203_PRED: u8 = 7;
pub const D67_PRED: u8 = 8;
pub const SMOOTH_PRED: u8 = 9;
pub const SMOOTH_V_PRED: u8 = 10;
pub const SMOOTH_H_PRED: u8 = 11;
pub const PAETH_PRED: u8 = 12;
pub const UV_CFL_PRED: u8 = 13;

// Inter modes (AV1 §6.10.24)
pub const NEARESTMV: u8 = 13;
pub const NEARMV: u8 = 14;
pub const GLOBALMV: u8 = 15;
pub const NEWMV: u8 = 16;
pub const NEAREST_NEARESTMV: u8 = 17;
pub const NEAR_NEARMV: u8 = 18;
pub const NEAREST_NEWMV: u8 = 19;
pub const NEW_NEARESTMV: u8 = 20;
pub const NEAR_NEWMV: u8 = 21;
pub const NEW_NEARMV: u8 = 22;
pub const GLOBAL_GLOBALMV: u8 = 23;
pub const NEW_NEWMV: u8 = 24;

// Block sizes (AV1 §3 / §6.10.4)
pub const BLOCK_4X4: usize = 0;
pub const BLOCK_4X8: usize = 1;
pub const BLOCK_8X4: usize = 2;
pub const BLOCK_8X8: usize = 3;
pub const BLOCK_8X16: usize = 4;
pub const BLOCK_16X8: usize = 5;
pub const BLOCK_16X16: usize = 6;
pub const BLOCK_16X32: usize = 7;
pub const BLOCK_32X16: usize = 8;
pub const BLOCK_32X32: usize = 9;
pub const BLOCK_32X64: usize = 10;
pub const BLOCK_64X32: usize = 11;
pub const BLOCK_64X64: usize = 12;
pub const BLOCK_64X128: usize = 13;
pub const BLOCK_128X64: usize = 14;
pub const BLOCK_128X128: usize = 15;
pub const BLOCK_4X16: usize = 16;
pub const BLOCK_16X4: usize = 17;
pub const BLOCK_8X32: usize = 18;
pub const BLOCK_32X8: usize = 19;
pub const BLOCK_16X64: usize = 20;
pub const BLOCK_64X16: usize = 21;
pub const BLOCK_INVALID: usize = 22;

pub const BLOCK_WIDTH: [usize; 22] = [
    4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64, 128, 128, 4, 16, 8, 32, 16, 64,
];
pub const BLOCK_HEIGHT: [usize; 22] = [
    4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 128, 64, 128, 16, 4, 32, 8, 64, 16,
];
pub const MI_WIDTH_LOG2: [usize; 22] = [
    0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 0, 2, 1, 3, 2, 4,
];
pub const MI_HEIGHT_LOG2: [usize; 22] = [
    0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 2, 0, 3, 1, 4, 2,
];
pub const NUM_4X4_WIDE: [usize; 22] = [
    1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 1, 4, 2, 8, 4, 16,
];
pub const NUM_4X4_HIGH: [usize; 22] = [
    1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 4, 1, 8, 2, 16, 4,
];

/// AV1 §5.11.35 `Subsampled_Size[bsize][1][1]` (for 4:2:0 subsampling).
pub const SUBSAMPLED_SIZE_420: [usize; 22] = [
    BLOCK_4X4,   // 4x4
    BLOCK_4X4,   // 4x8
    BLOCK_4X4,   // 8x4
    BLOCK_4X4,   // 8x8
    BLOCK_4X8,   // 8x16
    BLOCK_8X4,   // 16x8
    BLOCK_8X8,   // 16x16
    BLOCK_8X16,  // 16x32
    BLOCK_16X8,  // 32x16
    BLOCK_16X16, // 32x32
    BLOCK_16X32, // 32x64
    BLOCK_32X16, // 64x32
    BLOCK_32X32, // 64x64
    BLOCK_32X64, // 64x128
    BLOCK_64X32, // 128x64
    BLOCK_64X64, // 128x128
    BLOCK_4X8,   // 4x16
    BLOCK_8X4,   // 16x4
    BLOCK_4X16,  // 8x32
    BLOCK_16X4,  // 32x8
    BLOCK_8X32,  // 16x64
    BLOCK_32X8,  // 64x16
];

/// AV1 §5.11.35 `Subsampled_Size[bsize][1][0]` (for 4:2:2 subsampling).
pub const SUBSAMPLED_SIZE_422: [usize; 22] = [
    BLOCK_4X4,    // 4x4
    BLOCK_4X8,    // 4x8
    BLOCK_4X4,    // 8x4
    BLOCK_4X8,    // 8x8
    BLOCK_4X16,   // 8x16
    BLOCK_8X8,    // 16x8
    BLOCK_8X16,   // 16x16
    BLOCK_8X32,   // 16x32
    BLOCK_16X16,  // 32x16
    BLOCK_16X32,  // 32x32
    BLOCK_16X64,  // 32x64
    BLOCK_32X32,  // 64x32
    BLOCK_32X64,  // 64x64
    BLOCK_32X64,  // 64x128 (split at 64-luma boundary -> 32x64 chroma)
    BLOCK_64X64,  // 128x64
    BLOCK_64X128, // 128x128
    BLOCK_4X16,   // 4x16
    BLOCK_8X4,    // 16x4
    BLOCK_4X16,   // 8x32 (invalid in 4:2:2; bounded fallback)
    BLOCK_16X8,   // 32x8
    BLOCK_8X32,   // 16x64 (invalid in 4:2:2; bounded fallback)
    BLOCK_32X16,  // 64x16
];

/// AV1 §5.11.35 `Subsampled_Size[bsize][sub_x][sub_y]` for 4:2:0, 4:2:2, and 4:4:4.
#[inline]
pub fn subsampled_size(bsize: usize, sub_x: usize, sub_y: usize) -> usize {
    match (sub_x != 0, sub_y != 0) {
        (false, false) => bsize,
        (true, false) => SUBSAMPLED_SIZE_422[bsize],
        _ => SUBSAMPLED_SIZE_420[bsize],
    }
}

// Transform sizes (AV1 §3 / §10.1)
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_64X64: usize = 4;
pub const TX_4X8: usize = 5;
pub const TX_8X4: usize = 6;
pub const TX_8X16: usize = 7;
pub const TX_16X8: usize = 8;
pub const TX_16X32: usize = 9;
pub const TX_32X16: usize = 10;
pub const TX_32X64: usize = 11;
pub const TX_64X32: usize = 12;
pub const TX_4X16: usize = 13;
pub const TX_16X4: usize = 14;
pub const TX_8X32: usize = 15;
pub const TX_32X8: usize = 16;
pub const TX_16X64: usize = 17;
pub const TX_64X16: usize = 18;

pub const TX_WIDTH: [usize; 19] = [
    4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64,
];
pub const TX_HEIGHT: [usize; 19] = [
    4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16,
];
pub const TX_WIDTH_LOG2: [usize; 19] = [2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6];
pub const TX_HEIGHT_LOG2: [usize; 19] = [2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4];
pub const TX_SIZE_SQR: [usize; 19] = [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16,
    TX_16X16, TX_32X32, TX_32X32, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16, TX_16X16,
];
pub const TX_SIZE_SQR_UP: [usize; 19] = [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_8X8, TX_8X8, TX_16X16, TX_16X16, TX_32X32,
    TX_32X32, TX_64X64, TX_64X64, TX_16X16, TX_16X16, TX_32X32, TX_32X32, TX_64X64, TX_64X64,
];
pub const ADJUSTED_TX_SIZE: [usize; 19] = [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32,
    TX_32X16, TX_32X32, TX_32X32, TX_4X16, TX_16X4, TX_8X32, TX_32X8, TX_16X32, TX_32X16,
];
pub const MAX_TX_SIZE_RECT: [usize; 22] = [
    TX_4X4, TX_4X8, TX_8X4, TX_8X8, TX_8X16, TX_16X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
    TX_32X64, TX_64X32, TX_64X64, TX_64X64, TX_64X64, TX_64X64, TX_4X16, TX_16X4, TX_8X32, TX_32X8,
    TX_16X64, TX_64X16,
];
pub const MAX_TX_DEPTH: [usize; 22] = [
    0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 2, 3, 3, 4, 4,
];
pub const SPLIT_TX_SIZE: [usize; 19] = [
    TX_4X4, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16, TX_16X16,
    TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32, TX_32X16,
];
pub const TRANSFORM_ROW_SHIFT: [u32; 19] =
    [0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

/// Find `TxSize` matching exact pixel `(w, h)`.
#[inline]
pub fn find_tx_size(w: usize, h: usize) -> usize {
    for tx in 0..19 {
        if TX_WIDTH[tx] == w && TX_HEIGHT[tx] == h {
            return tx;
        }
    }
    TX_4X4
}

/// AV1 §5.11.35 `get_tx_size(plane, txSz)` generalized for 4:2:0, 4:2:2, and 4:4:4.
#[inline]
pub fn get_plane_tx_size(
    bsize: usize,
    plane: usize,
    luma_tx: usize,
    sub_x: usize,
    sub_y: usize,
) -> usize {
    if plane == 0 {
        return luma_tx;
    }
    let uv_tx = MAX_TX_SIZE_RECT[subsampled_size(bsize, sub_x, sub_y)];
    if TX_WIDTH[uv_tx] == 64 || TX_HEIGHT[uv_tx] == 64 {
        if TX_WIDTH[uv_tx] == 16 {
            return TX_16X32;
        }
        if TX_HEIGHT[uv_tx] == 16 {
            return TX_32X16;
        }
        return TX_32X32;
    }
    uv_tx
}

// Transform types (AV1 §5.11.40)
pub const DCT_DCT: u8 = 0;
pub const ADST_DCT: u8 = 1;
pub const DCT_ADST: u8 = 2;
pub const ADST_ADST: u8 = 3;
pub const FLIPADST_DCT: u8 = 4;
pub const DCT_FLIPADST: u8 = 5;
pub const FLIPADST_FLIPADST: u8 = 6;
pub const ADST_FLIPADST: u8 = 7;
pub const FLIPADST_ADST: u8 = 8;
pub const IDTX: u8 = 9;
pub const V_DCT: u8 = 10;
pub const H_DCT: u8 = 11;
pub const V_ADST: u8 = 12;
pub const H_ADST: u8 = 13;
pub const V_FLIPADST: u8 = 14;
pub const H_FLIPADST: u8 = 15;

// Transform sets (AV1 §5.11.40)
pub const TX_SET_DCTONLY: usize = 0;
pub const TX_SET_INTRA_1: usize = 1;
pub const TX_SET_INTRA_2: usize = 2;
pub const TX_SET_INTER_1: usize = 1;
pub const TX_SET_INTER_2: usize = 2;
pub const TX_SET_INTER_3: usize = 3;

// Transform classes (AV1 §8.3.2)
pub const TX_CLASS_2D: usize = 0;
pub const TX_CLASS_HORIZ: usize = 1;
pub const TX_CLASS_VERT: usize = 2;

pub const TX_TYPE_INTRA_INV_SET1: [u8; 7] =
    [IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
pub const TX_TYPE_INTRA_INV_SET2: [u8; 5] = [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
pub const TX_TYPE_INTER_INV_SET1: [u8; 16] = [
    IDTX,
    V_DCT,
    H_DCT,
    V_ADST,
    H_ADST,
    V_FLIPADST,
    H_FLIPADST,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];
pub const TX_TYPE_INTER_INV_SET2: [u8; 12] = [
    IDTX,
    V_DCT,
    H_DCT,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];
pub const TX_TYPE_INTER_INV_SET3: [u8; 2] = [IDTX, DCT_DCT];

pub const TX_TYPE_IN_SET_INTRA: [[bool; 16]; 3] = [
    [
        true, false, false, false, false, false, false, false, false, false, false, false, false,
        false, false, false,
    ],
    [
        true, true, true, true, false, false, false, false, false, true, true, true, false, false,
        false, false,
    ],
    [
        true, true, true, true, false, false, false, false, false, true, false, false, false,
        false, false, false,
    ],
];
pub const TX_TYPE_IN_SET_INTER: [[bool; 16]; 4] = [
    [
        true, false, false, false, false, false, false, false, false, false, false, false, false,
        false, false, false,
    ],
    [true; 16],
    [
        true, true, true, true, true, true, true, true, true, true, true, true, false, false,
        false, false,
    ],
    [
        true, false, false, false, false, false, false, false, false, true, false, false, false,
        false, false, false,
    ],
];

pub const MODE_TO_TXFM: [u8; 14] = [
    DCT_DCT,   // DC_PRED
    ADST_DCT,  // V_PRED
    DCT_ADST,  // H_PRED
    DCT_DCT,   // D45_PRED
    ADST_ADST, // D135_PRED
    ADST_DCT,  // D113_PRED
    DCT_ADST,  // D157_PRED
    DCT_ADST,  // D203_PRED
    ADST_DCT,  // D67_PRED
    ADST_ADST, // SMOOTH_PRED
    ADST_DCT,  // SMOOTH_V_PRED
    DCT_ADST,  // SMOOTH_H_PRED
    ADST_ADST, // PAETH_PRED
    DCT_DCT,   // UV_CFL_PRED
];

pub const FILTER_INTRA_MODE_TO_INTRA_DIR: [u8; 5] = [DC_PRED, V_PRED, H_PRED, D157_PRED, DC_PRED];

#[inline]
pub fn get_tx_class(tx_type: u8) -> usize {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

#[inline]
pub fn get_tx_set(tx_sz: usize, is_inter: bool, reduced_tx_set: bool) -> usize {
    let sqr = TX_SIZE_SQR[tx_sz];
    let sqr_up = TX_SIZE_SQR_UP[tx_sz];
    if sqr_up > TX_32X32 {
        return TX_SET_DCTONLY;
    }
    if is_inter {
        if reduced_tx_set || sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if sqr_up == TX_32X32 {
        TX_SET_DCTONLY
    } else if reduced_tx_set || sqr == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

/// AV1 §8.3.2 `Sig_Ref_Diff_Offset[txClass][5][2]`.
pub const SIG_REF_DIFF_OFFSET: [[[i32; 2]; 5]; 3] = [
    [[0, 1], [1, 0], [1, 1], [0, 2], [2, 0]],
    [[0, 1], [1, 0], [0, 2], [0, 3], [0, 4]],
    [[0, 1], [1, 0], [2, 0], [3, 0], [4, 0]],
];

/// AV1 §8.3.2 `Mag_Ref_Offset_With_Tx_Class[txClass][3][2]`.
pub const MAG_REF_OFFSET_WITH_TX_CLASS: [[[i32; 2]; 3]; 3] = [
    [[0, 1], [1, 0], [1, 1]],
    [[0, 1], [1, 0], [0, 2]],
    [[0, 1], [1, 0], [2, 0]],
];

/// AV1 §8.3.2 `Coeff_Base_Ctx_Offset` for square (0), tall rect (1), and wide rect (2).
#[inline]
pub fn coeff_base_ctx_offset(tx_sz: usize, row: usize, col: usize) -> usize {
    const SQ: [[usize; 5]; 5] = [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ];
    const TALL: [[usize; 5]; 5] = [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ];
    const WIDE: [[usize; 5]; 5] = [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ];
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let r = row.min(4);
    let c = col.min(4);
    if w == h {
        SQ[r][c]
    } else if w < h {
        TALL[r][c]
    } else {
        WIDE[r][c]
    }
}

/// Generate AV1 §5.11.39 / §10.1 exact scan order (`Default_Scan`, `Mrow_Scan`, `Mcol_Scan`).
pub fn av1_scan_order(tx_sz: usize, tx_type: u8) -> Vec<usize> {
    let adj = ADJUSTED_TX_SIZE[tx_sz];
    let w = TX_WIDTH[adj];
    let h = TX_HEIGHT[adj];
    let mut out = Vec::with_capacity(w * h);
    if TX_SIZE_SQR_UP[tx_sz] == TX_64X64 || tx_type == IDTX {
        fill_default_scan(w, h, &mut out);
        return out;
    }
    match get_tx_class(tx_type) {
        TX_CLASS_VERT => {
            // Mrow_Scan: row-major
            for r in 0..h {
                for c in 0..w {
                    out.push(r * w + c);
                }
            }
        }
        TX_CLASS_HORIZ => {
            // Mcol_Scan: column-major
            for c in 0..w {
                for r in 0..h {
                    out.push(r * w + c);
                }
            }
        }
        _ => fill_default_scan(w, h, &mut out),
    }
    out
}

fn fill_default_scan(w: usize, h: usize, out: &mut Vec<usize>) {
    if w == h {
        // AV1 normative zig-zag diagonal scan for square transforms
        for s in 0..(w + h - 1) {
            let r_min = s.saturating_sub(w - 1);
            let r_max = s.min(h - 1);
            if (s & 1) == 1 {
                for r in r_min..=r_max {
                    out.push(r * w + (s - r));
                }
            } else {
                for r in (r_min..=r_max).rev() {
                    out.push(r * w + (s - r));
                }
            }
        }
    } else if w < h {
        // Tall rectangular transforms: top-right to bottom-left diagonals
        for s in 0..(w + h - 1) {
            let r_min = s.saturating_sub(w - 1);
            let r_max = s.min(h - 1);
            for r in r_min..=r_max {
                out.push(r * w + (s - r));
            }
        }
    } else {
        // Wide rectangular transforms: bottom-left to top-right diagonals
        for s in 0..(w + h - 1) {
            let r_min = s.saturating_sub(w - 1);
            let r_max = s.min(h - 1);
            for r in (r_min..=r_max).rev() {
                out.push(r * w + (s - r));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Arithmetic Helpers (AV1 §4.7)
// ---------------------------------------------------------------------------

#[inline]
pub fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1i32 << (n - 1))) >> n
    }
}

#[inline]
pub fn round2_i64(x: i64, n: u32) -> i32 {
    if n == 0 {
        x as i32
    } else {
        ((x + (1i64 << (n - 1))) >> n) as i32
    }
}

#[inline]
pub fn round2_signed(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else if x >= 0 {
        (x + (1i32 << (n - 1))) >> n
    } else {
        -((-x + (1i32 << (n - 1))) >> n)
    }
}

#[inline]
pub fn clip1(x: i32, bit_depth: u8) -> u16 {
    x.clamp(0, (1i32 << bit_depth) - 1) as u16
}

#[inline]
pub fn floor_log2(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros()
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.12.3 & §7.13 Exact Integer Inverse Transforms (DCT/ADST/IDTX/WHT)
// ---------------------------------------------------------------------------

const COS128_LOOKUP: [i32; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

#[inline]
fn cos128(angle: i32) -> i64 {
    let a = (angle & 255) as usize;
    let v = if a <= 64 {
        COS128_LOOKUP[a]
    } else if a <= 128 {
        -COS128_LOOKUP[128 - a]
    } else if a <= 192 {
        -COS128_LOOKUP[a - 128]
    } else {
        COS128_LOOKUP[256 - a]
    };
    i64::from(v)
}

#[inline]
fn sin128(angle: i32) -> i64 {
    cos128(angle - 64)
}

#[inline]
fn brev(num_bits: usize, x: usize) -> usize {
    let mut t = 0usize;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

#[inline]
fn clamp_r(x: i64, r: u32) -> i32 {
    let lim = 1i64 << (r - 1);
    x.clamp(-lim, lim - 1) as i32
}

#[inline]
fn butterfly_b(t: &mut [i32], a: usize, b: usize, angle: i32, flip: usize, r: u32) {
    let ta = i64::from(t[a]);
    let tb = i64::from(t[b]);
    let c = cos128(angle);
    let s = sin128(angle);
    let x = ta * c - tb * s;
    let y = ta * s + tb * c;
    let na = clamp_r(i64::from(round2_i64(x, 12)), r);
    let nb = clamp_r(i64::from(round2_i64(y, 12)), r);
    if flip == 0 {
        t[a] = na;
        t[b] = nb;
    } else {
        t[a] = nb;
        t[b] = na;
    }
}

#[inline]
fn hadamard_h(t: &mut [i32], a: usize, b: usize, flip: usize, r: u32) {
    let (ia, ib) = if flip == 0 { (a, b) } else { (b, a) };
    let x = i64::from(t[ia]);
    let y = i64::from(t[ib]);
    t[ia] = clamp_r(x + y, r);
    t[ib] = clamp_r(x - y, r);
}

/// AV1 §7.13.2.3 exact 1D inverse DCT (`2 <= n <= 6`).
fn inverse_dct_1d(t: &mut [i32], n: usize, r: u32) {
    let len = 1usize << n;
    let mut copy = [0i32; 64];
    copy[..len].copy_from_slice(&t[..len]);
    for i in 0..len {
        t[i] = copy[brev(n, i)];
    }

    if n == 6 {
        for i in 0..16 {
            butterfly_b(t, 32 + i, 63 - i, 63 - 4 * (brev(4, i) as i32), 0, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            butterfly_b(t, 16 + i, 31 - i, 6 + ((brev(3, 7 - i) as i32) << 3), 0, r);
        }
    }
    if n == 6 {
        for i in 0..16 {
            hadamard_h(t, 32 + i * 2, 33 + i * 2, i & 1, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            butterfly_b(t, 8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), 0, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hadamard_h(t, 16 + 2 * i, 17 + 2 * i, i & 1, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                butterfly_b(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * (brev(2, i) as i32) + 64 * (j as i32),
                    1,
                    r,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            butterfly_b(t, 4 + i, 7 - i, 56 - 32 * (i as i32), 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hadamard_h(t, 8 + 2 * i, 9 + 2 * i, i & 1, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly_b(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    1,
                    r,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hadamard_h(t, 32 + i * 4 + j, 35 + i * 4 - j, i & 1, r);
            }
        }
    }
    for i in 0..2 {
        butterfly_b(t, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), 1 - i, r);
    }
    if n >= 3 {
        for i in 0..2 {
            hadamard_h(t, 4 + 2 * i, 5 + 2 * i, i, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly_b(t, 14 - i, 9 + i, 48 + 64 * (i as i32), 1, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hadamard_h(t, 16 + 4 * i + j, 19 + 4 * i - j, i & 1, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                butterfly_b(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - (i as i32) * 32 + ((j >> 1) as i32) * 64,
                    1,
                    r,
                );
            }
        }
    }
    for i in 0..2 {
        hadamard_h(t, i, 3 - i, 0, r);
    }
    if n >= 3 {
        butterfly_b(t, 6, 5, 32, 1, r);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hadamard_h(t, 8 + 4 * i + j, 11 + 4 * i - j, i, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly_b(t, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, 1, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hadamard_h(t, 32 + 8 * i + j, 39 + 8 * i - j, i & 1, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hadamard_h(t, i, 7 - i, 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly_b(t, 13 - i, 10 + i, 32, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hadamard_h(t, 16 + i * 8 + j, 23 + i * 8 - j, i, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly_b(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, 1, r);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hadamard_h(t, i, 15 - i, 0, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly_b(t, 27 - i, 20 + i, 32, 1, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hadamard_h(t, 32 + i, 47 - i, 0, r);
            hadamard_h(t, 48 + i, 63 - i, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hadamard_h(t, i, 31 - i, 0, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly_b(t, 55 - i, 40 + i, 32, 1, r);
        }
        for i in 0..32 {
            hadamard_h(t, i, 63 - i, 0, r);
        }
    }
}

fn adst_input_perm(t: &mut [i32], n: usize) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        t[i] = copy[idx];
    }
}

fn adst_output_perm(t: &mut [i32], n: usize) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[i] = if (i & 1) != 0 { -copy[idx] } else { copy[idx] };
    }
}

/// AV1 §7.13.2.6-9 exact 1D inverse ADST (`2 <= n <= 4`).
fn inverse_adst_1d(t: &mut [i32], n: usize, r: u32) {
    match n {
        2 => {
            const SINPI_1_9: i64 = 1321;
            const SINPI_2_9: i64 = 2482;
            const SINPI_3_9: i64 = 3344;
            const SINPI_4_9: i64 = 3803;
            let t0 = i64::from(t[0]);
            let t1 = i64::from(t[1]);
            let t2 = i64::from(t[2]);
            let t3 = i64::from(t[3]);
            let s0 = SINPI_1_9 * t0 + SINPI_4_9 * t2 + SINPI_2_9 * t3;
            let s1 = SINPI_2_9 * t0 - SINPI_1_9 * t2 - SINPI_4_9 * t3;
            let s3 = SINPI_3_9 * t1;
            let b7 = t0 - t2 + t3;
            let s2 = SINPI_3_9 * b7;
            t[0] = round2_i64(s0 + s3, 12);
            t[1] = round2_i64(s1 + s3, 12);
            t[2] = round2_i64(s2, 12);
            t[3] = round2_i64(s0 + s1 - s3, 12);
        }
        3 => {
            adst_input_perm(t, 3);
            for i in 0..4 {
                butterfly_b(t, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), 1, r);
            }
            for i in 0..4 {
                hadamard_h(t, i, 4 + i, 0, r);
            }
            for i in 0..2 {
                butterfly_b(t, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), 1, r);
            }
            for j in 0..2 {
                for i in 0..2 {
                    hadamard_h(t, 4 * j + i, 2 + 4 * j + i, 0, r);
                }
            }
            for i in 0..2 {
                butterfly_b(t, 2 + 4 * i, 3 + 4 * i, 32, 1, r);
            }
            adst_output_perm(t, 3);
        }
        4 => {
            adst_input_perm(t, 4);
            for i in 0..8 {
                butterfly_b(t, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), 1, r);
            }
            for i in 0..8 {
                hadamard_h(t, i, 8 + i, 0, r);
            }
            for i in 0..2 {
                butterfly_b(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), 1, r);
                butterfly_b(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), 1, r);
            }
            for j in 0..2 {
                for i in 0..4 {
                    hadamard_h(t, 8 * j + i, 4 + 8 * j + i, 0, r);
                }
            }
            for j in 0..2 {
                for i in 0..2 {
                    butterfly_b(
                        t,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * (i as i32),
                        1,
                        r,
                    );
                }
            }
            for j in 0..4 {
                for i in 0..2 {
                    hadamard_h(t, 4 * j + i, 2 + 4 * j + i, 0, r);
                }
            }
            for i in 0..4 {
                butterfly_b(t, 2 + 4 * i, 3 + 4 * i, 32, 1, r);
            }
            adst_output_perm(t, 4);
        }
        _ => {}
    }
}

/// AV1 §7.13.2.10 Inverse Walsh-Hadamard transform (4-point lossless).
fn inverse_wht_4(t: &mut [i32], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
}

/// AV1 §7.13.2.11-15 Inverse identity transform (`2 <= n <= 5`).
fn inverse_identity_1d(t: &mut [i32], n: usize) {
    let len = 1usize << n;
    match n {
        2 => {
            for x in &mut t[..len] {
                *x = round2_i64(i64::from(*x) * 5793, 12);
            }
        }
        3 => {
            for x in &mut t[..len] {
                *x *= 2;
            }
        }
        4 => {
            for x in &mut t[..len] {
                *x = round2_i64(i64::from(*x) * 11586, 12);
            }
        }
        5 => {
            for x in &mut t[..len] {
                *x *= 4;
            }
        }
        _ => {}
    }
}

/// AV1 §7.12.3 dequantization divisor (`dqDenom` = 1, 2, or 4).
#[inline]
pub fn tx_dq_denom(tx_sz: usize) -> i32 {
    match tx_sz {
        TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 2,
        TX_64X64 | TX_32X64 | TX_64X32 => 4,
        _ => 1,
    }
}

/// AV1 §7.12.3 + §7.13.3 exact dequantization, 2D inverse transform, and pixel
/// reconstruction onto `plane_buf` (`u16` samples at `bit_depth`).
///
/// `quant` holds quantized integer levels laid out as `th x tw` (`tw = min(32, w)`,
/// `th = min(32, h)`).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_tx_block(
    plane_buf: &mut [u16],
    stride: usize,
    plane_h: usize,
    start_x: usize,
    start_y: usize,
    tx_sz: usize,
    tx_type: u8,
    lossless: bool,
    bit_depth: u8,
    dq_dc: i32,
    dq_ac: i32,
    quant: &[i32],
) {
    let log2_w = TX_WIDTH_LOG2[tx_sz];
    let log2_h = TX_HEIGHT_LOG2[tx_sz];
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let tw = w.min(32);
    let th = h.min(32);
    let dq_denom = tx_dq_denom(tx_sz);
    let dq_max = (1i32 << (7 + u32::from(bit_depth))) - 1;
    let dq_min = -(1i32 << (7 + u32::from(bit_depth)));

    let rect_scale = log2_w.abs_diff(log2_h) == 1;
    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz]
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp_r = u32::from(bit_depth) + 8;
    let col_clamp_r = (u32::from(bit_depth) + 6).max(16);

    let mut res = vec![0i32; w * h];
    let mut t = [0i32; 64];

    // Row transforms
    for i in 0..h {
        if i < th {
            for j in 0..tw {
                let q = if i == 0 && j == 0 { dq_dc } else { dq_ac };
                let dq = i64::from(quant[i * tw + j]) * i64::from(q);
                let sign = if dq < 0 { -1i32 } else { 1i32 };
                let dq2 = sign * (((dq.unsigned_abs() & 0xFF_FFFF) as i32) / dq_denom);
                let mut val = dq2.clamp(dq_min, dq_max);
                if rect_scale {
                    val = round2_i64(i64::from(val) * 2896, 12);
                }
                t[j] = val;
            }
            for j in tw..w {
                t[j] = 0;
            }
        } else {
            t[..w].fill(0);
        }

        if lossless {
            inverse_wht_4(&mut t, 2);
        } else if matches!(tx_type, DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT) {
            inverse_dct_1d(&mut t, log2_w, row_clamp_r);
        } else if matches!(
            tx_type,
            DCT_ADST
                | ADST_ADST
                | DCT_FLIPADST
                | FLIPADST_FLIPADST
                | ADST_FLIPADST
                | FLIPADST_ADST
                | H_ADST
                | H_FLIPADST
        ) {
            inverse_adst_1d(&mut t, log2_w, row_clamp_r);
        } else {
            inverse_identity_1d(&mut t, log2_w);
        }

        for j in 0..w {
            res[i * w + j] = clamp_r(i64::from(round2(t[j], row_shift)), col_clamp_r);
        }
    }

    // Column transforms
    for j in 0..w {
        for i in 0..h {
            t[i] = res[i * w + j];
        }
        if lossless {
            inverse_wht_4(&mut t, 0);
        } else if matches!(tx_type, DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT) {
            inverse_dct_1d(&mut t, log2_h, col_clamp_r);
        } else if matches!(
            tx_type,
            ADST_DCT
                | ADST_ADST
                | FLIPADST_DCT
                | FLIPADST_FLIPADST
                | ADST_FLIPADST
                | FLIPADST_ADST
                | V_ADST
                | V_FLIPADST
        ) {
            inverse_adst_1d(&mut t, log2_h, col_clamp_r);
        } else {
            inverse_identity_1d(&mut t, log2_h);
        }
        for i in 0..h {
            res[i * w + j] = round2(t[i], col_shift);
        }
    }

    let flip_ud = matches!(
        tx_type,
        FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
    );
    let flip_lr = matches!(
        tx_type,
        DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
    );

    for i in 0..h {
        let yy = if flip_ud { h - 1 - i } else { i };
        let dy = start_y + yy;
        if dy >= plane_h {
            continue;
        }
        for j in 0..w {
            let xx = if flip_lr { w - 1 - j } else { j };
            let dx = start_x + xx;
            if dx >= stride {
                continue;
            }
            let idx = dy * stride + dx;
            plane_buf[idx] = clip1(i32::from(plane_buf[idx]) + res[i * w + j], bit_depth);
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.11.2 Exact Intra Prediction (Directional + Edge Filter + FilterIntra
// + Smooth + Paeth + DC + CfL)
// ---------------------------------------------------------------------------

pub const MODE_TO_ANGLE: [i32; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];

const DR_INTRA_DERIVATIVE: [i32; 90] = [
    0, 0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0, 273, 0, 0, 215, 0, 0, 178, 0, 0, 151, 0, 0,
    132, 0, 0, 116, 0, 0, 102, 0, 0, 0, 90, 0, 0, 80, 0, 0, 71, 0, 0, 64, 0, 0, 57, 0, 0, 51, 0, 0,
    45, 0, 0, 0, 40, 0, 0, 35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0, 0, 19, 0, 0, 15, 0, 0, 0, 0, 11, 0,
    0, 7, 0, 0, 3, 0, 0,
];

const INTRA_FILTER_TAPS: [[[i32; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

const INTRA_EDGE_KERNEL: [[i32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];

#[inline]
pub fn is_directional_mode(mode: u8) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

#[inline]
pub fn is_smooth_mode(mode: u8) -> bool {
    matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
}

fn smooth_weights(n: usize, idx: usize) -> i32 {
    const W4: [i32; 4] = [255, 149, 85, 64];
    const W8: [i32; 8] = [255, 197, 146, 105, 73, 50, 37, 32];
    const W16: [i32; 16] = [
        255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
    ];
    const W32: [i32; 32] = [
        255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52,
        45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
    ];
    const W64: [i32; 64] = [
        255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138,
        133, 127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44,
        41, 38, 35, 32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
    ];
    match n {
        4 => W4[idx.min(3)],
        8 => W8[idx.min(7)],
        16 => W16[idx.min(15)],
        32 => W32[idx.min(31)],
        _ => W64[idx.min(63)],
    }
}

fn intra_edge_filter_strength(w: usize, h: usize, filter_type: bool, delta: i32) -> usize {
    let d = delta.abs();
    let blk_wh = w + h;
    let mut strength = 0usize;
    if !filter_type {
        if blk_wh <= 8 {
            if d >= 56 {
                strength = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                strength = 1;
            }
            if d >= 16 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            strength = 1;
        }
        if d >= 64 {
            strength = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            strength = 1;
        }
        if d >= 48 {
            strength = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            strength = 3;
        }
    } else {
        strength = 3;
    }
    strength
}

fn intra_edge_upsample_sel(w: usize, h: usize, filter_type: bool, delta: i32) -> bool {
    let d = delta.abs();
    if d == 0 || d >= 40 {
        return false;
    }
    let blk_wh = w + h;
    if !filter_type {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

/// Filter `buf` (indexed by `pos + 2`, so logical `-1` is at index `1`).
fn apply_intra_edge_filter(buf: &mut [i32; 260], sz: usize, strength: usize) {
    if strength == 0 || sz <= 1 {
        return;
    }
    let mut edge = [0i32; 132];
    let n = sz.min(129);
    for i in 0..n {
        edge[i] = buf[i + 1]; // logical i - 1
    }
    let kernel = INTRA_EDGE_KERNEL[strength - 1];
    for i in 1..n {
        let mut s = 0i32;
        for j in 0..5 {
            let k = (i as i32 - 2 + j as i32).clamp(0, (n - 1) as i32) as usize;
            s += kernel[j] * edge[k];
        }
        buf[i + 1] = (s + 8) >> 4;
    }
}

/// Upsample `buf` (logical `-1..num_px` at indices `1..=num_px+1`) to logical
/// `-2..=2*num_px-2` at indices `0..=2*num_px`.
fn apply_intra_edge_upsample(buf: &mut [i32; 260], num_px: usize, bit_depth: u8) {
    let mut dup = [0i32; 132];
    dup[0] = buf[1]; // logical -1
    for i in 0..=num_px {
        dup[i + 1] = buf[i + 1]; // logical i - 1
    }
    dup[num_px + 2] = buf[num_px + 1]; // logical num_px - 1
    buf[0] = dup[0]; // logical -2
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        let c = i32::from(clip1(round2(s, 4), bit_depth));
        buf[2 * i + 1] = c; // logical 2*i - 1
        buf[2 * i + 2] = dup[i + 2]; // logical 2*i
    }
}

/// AV1 §7.11.2 exact intra prediction directly into `plane_buf` (`u16` samples).
#[allow(clippy::too_many_arguments)]
pub fn predict_intra_plane(
    plane_buf: &mut [u16],
    stride: usize,
    max_x: usize,
    max_y: usize,
    x: usize,
    y: usize,
    log2_w: usize,
    log2_h: usize,
    have_left: bool,
    have_above: bool,
    have_above_right: bool,
    have_below_left: bool,
    mode: u8,
    angle_delta: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    enable_intra_edge_filter: bool,
    filter_type: bool,
    bit_depth: u8,
) {
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let mid = 1i32 << (u32::from(bit_depth) - 1);

    // Indexed with +2 offset so logical index `idx >= -2` is `buf[(idx + 2) as usize]`.
    let mut above = [0i32; 260];
    let mut left = [0i32; 260];

    if !have_above && have_left {
        let v = i32::from(plane_buf[y * stride + (x - 1)]);
        above[2..2 + w + h].fill(v);
    } else if !have_above && !have_left {
        above[2..2 + w + h].fill(mid - 1);
    } else {
        let above_limit = max_x.min(x + (if have_above_right { 2 * w } else { w }) - 1);
        for i in 0..(w + h) {
            let col = (x + i).min(above_limit);
            above[2 + i] = i32::from(plane_buf[(y - 1) * stride + col]);
        }
    }

    if !have_left && have_above {
        let v = i32::from(plane_buf[(y - 1) * stride + x]);
        left[2..2 + w + h].fill(v);
    } else if !have_left && !have_above {
        left[2..2 + w + h].fill(mid + 1);
    } else {
        let left_limit = max_y.min(y + (if have_below_left { 2 * h } else { h }) - 1);
        for i in 0..(w + h) {
            let row = (y + i).min(left_limit);
            left[2 + i] = i32::from(plane_buf[row * stride + (x - 1)]);
        }
    }

    let tl = if have_above && have_left {
        i32::from(plane_buf[(y - 1) * stride + (x - 1)])
    } else if have_above {
        i32::from(plane_buf[(y - 1) * stride + x])
    } else if have_left {
        i32::from(plane_buf[y * stride + (x - 1)])
    } else {
        mid
    };
    above[1] = tl;
    left[1] = tl;

    let mut pred = vec![0u16; w * h];

    if use_filter_intra {
        let taps = &INTRA_FILTER_TAPS[filter_intra_mode.min(4)];
        let w4 = w >> 2;
        let h2 = h >> 1;
        for i2 in 0..h2 {
            for j4 in 0..w4 {
                let mut p = [0i32; 7];
                for i in 0..5 {
                    p[i] = if i2 == 0 {
                        above[2 + (j4 << 2) + i - 1]
                    } else if j4 == 0 && i == 0 {
                        left[2 + (i2 << 1) - 1]
                    } else {
                        i32::from(pred[((i2 << 1) - 1) * w + (j4 << 2) + i - 1])
                    };
                }
                for i in 5..7 {
                    p[i] = if j4 == 0 {
                        left[2 + (i2 << 1) + i - 5]
                    } else {
                        i32::from(pred[((i2 << 1) + i - 5) * w + (j4 << 2) - 1])
                    };
                }
                for i1 in 0..2 {
                    for j1 in 0..4 {
                        let mut pr = 0i32;
                        let k = (i1 << 2) + j1;
                        for t in 0..7 {
                            pr += taps[k][t] * p[t];
                        }
                        pred[((i2 << 1) + i1) * w + (j4 << 2) + j1] =
                            clip1(round2_signed(pr, 4), bit_depth);
                    }
                }
            }
        }
    } else if is_directional_mode(mode) {
        let p_angle = MODE_TO_ANGLE[usize::from(mode)] + angle_delta * 3;
        let mut upsample_above = 0usize;
        let mut upsample_left = 0usize;

        if enable_intra_edge_filter && p_angle != 90 && p_angle != 180 {
            if p_angle > 90 && p_angle < 180 && (w + h) >= 24 {
                let c = round2(left[2] * 5 + above[1] * 6 + above[2] * 5, 4);
                above[1] = c;
                left[1] = c;
            }
            if have_above {
                let str_a = intra_edge_filter_strength(w, h, filter_type, p_angle - 90);
                let num_px = w.min(max_x + 1 - x) + if p_angle < 90 { h } else { 0 } + 1;
                apply_intra_edge_filter(&mut above, num_px, str_a);
            }
            if have_left {
                let str_l = intra_edge_filter_strength(w, h, filter_type, p_angle - 180);
                let num_px = h.min(max_y + 1 - y) + if p_angle > 180 { w } else { 0 } + 1;
                apply_intra_edge_filter(&mut left, num_px, str_l);
            }
            if intra_edge_upsample_sel(w, h, filter_type, p_angle - 90) {
                upsample_above = 1;
                let num_px = w + if p_angle < 90 { h } else { 0 };
                apply_intra_edge_upsample(&mut above, num_px, bit_depth);
            }
            if intra_edge_upsample_sel(w, h, filter_type, p_angle - 180) {
                upsample_left = 1;
                let num_px = h + if p_angle > 180 { w } else { 0 };
                apply_intra_edge_upsample(&mut left, num_px, bit_depth);
            }
        }

        if p_angle == 90 {
            for r in 0..h {
                for c in 0..w {
                    pred[r * w + c] = above[2 + c] as u16;
                }
            }
        } else if p_angle == 180 {
            for r in 0..h {
                let lv = left[2 + r] as u16;
                pred[r * w..(r + 1) * w].fill(lv);
            }
        } else if p_angle < 90 {
            let dx = DR_INTRA_DERIVATIVE[p_angle as usize];
            let max_base_x = ((w + h - 1) << upsample_above) as i32;
            for i in 0..h {
                let idx = ((i + 1) as i32) * dx;
                let shift = ((idx << upsample_above) >> 1) & 0x1F;
                for j in 0..w {
                    let base = (idx >> (6 - upsample_above)) + ((j << upsample_above) as i32);
                    let v = if base < max_base_x {
                        let b = (base + 2) as usize;
                        round2(above[b] * (32 - shift) + above[b + 1] * shift, 5)
                    } else {
                        above[(max_base_x + 2) as usize]
                    };
                    pred[i * w + j] = v as u16;
                }
            }
        } else if p_angle < 180 {
            let dx = DR_INTRA_DERIVATIVE[(180 - p_angle) as usize];
            let dy = DR_INTRA_DERIVATIVE[(p_angle - 90) as usize];
            let min_above_base = -(1i32 << upsample_above);
            for i in 0..h {
                for j in 0..w {
                    let idx = ((j as i32) << 6) - ((i + 1) as i32) * dx;
                    let base = idx >> (6 - upsample_above);
                    let v = if base >= min_above_base {
                        let shift = ((idx << upsample_above) >> 1) & 0x1F;
                        let b = (base + 2) as usize;
                        round2(above[b] * (32 - shift) + above[b + 1] * shift, 5)
                    } else {
                        let idy = ((i as i32) << 6) - ((j + 1) as i32) * dy;
                        let base_y = idy >> (6 - upsample_left);
                        let shift = ((idy << upsample_left) >> 1) & 0x1F;
                        let b = (base_y + 2) as usize;
                        round2(left[b] * (32 - shift) + left[b + 1] * shift, 5)
                    };
                    pred[i * w + j] = v as u16;
                }
            }
        } else {
            let dy = DR_INTRA_DERIVATIVE[(270 - p_angle) as usize];
            let max_base_y = ((w + h - 1) << upsample_left) as i32;
            for i in 0..h {
                for j in 0..w {
                    let idx = ((j + 1) as i32) * dy;
                    let base = (idx >> (6 - upsample_left)) + ((i << upsample_left) as i32);
                    let shift = ((idx << upsample_left) >> 1) & 0x1F;
                    let v = if base < max_base_y {
                        let b = (base + 2) as usize;
                        round2(left[b] * (32 - shift) + left[b + 1] * shift, 5)
                    } else {
                        left[(max_base_y + 2) as usize]
                    };
                    pred[i * w + j] = v as u16;
                }
            }
        }
    } else if mode == DC_PRED {
        let dc = match (have_left, have_above) {
            (true, true) => {
                let mut sum = 0i32;
                for k in 0..h {
                    sum += left[2 + k];
                }
                for k in 0..w {
                    sum += above[2 + k];
                }
                let cnt = (w + h) as i32;
                ((sum + (cnt >> 1)) / cnt) as u16
            }
            (true, false) => {
                let mut sum = 0i32;
                for k in 0..h {
                    sum += left[2 + k];
                }
                clip1((sum + ((h as i32) >> 1)) >> log2_h, bit_depth)
            }
            (false, true) => {
                let mut sum = 0i32;
                for k in 0..w {
                    sum += above[2 + k];
                }
                clip1((sum + ((w as i32) >> 1)) >> log2_w, bit_depth)
            }
            (false, false) => mid as u16,
        };
        pred.fill(dc);
    } else if mode == SMOOTH_PRED {
        let below = left[2 + h - 1];
        let right = above[2 + w - 1];
        for r in 0..h {
            let wy = smooth_weights(h, r);
            for c in 0..w {
                let wx = smooth_weights(w, c);
                let p =
                    wy * above[2 + c] + (256 - wy) * below + wx * left[2 + r] + (256 - wx) * right;
                pred[r * w + c] = round2(p, 9) as u16;
            }
        }
    } else if mode == SMOOTH_V_PRED {
        let below = left[2 + h - 1];
        for r in 0..h {
            let wy = smooth_weights(h, r);
            for c in 0..w {
                let p = wy * above[2 + c] + (256 - wy) * below;
                pred[r * w + c] = round2(p, 8) as u16;
            }
        }
    } else if mode == SMOOTH_H_PRED {
        let right = above[2 + w - 1];
        for r in 0..h {
            for c in 0..w {
                let wx = smooth_weights(w, c);
                let p = wx * left[2 + r] + (256 - wx) * right;
                pred[r * w + c] = round2(p, 8) as u16;
            }
        }
    } else {
        // PAETH_PRED
        let top_left = above[1];
        for r in 0..h {
            let lv = left[2 + r];
            for c in 0..w {
                let av = above[2 + c];
                let base = lv + av - top_left;
                let dl = (base - lv).abs();
                let da = (base - av).abs();
                let dtl = (base - top_left).abs();
                pred[r * w + c] = if dl <= da && dl <= dtl {
                    lv as u16
                } else if da <= dtl {
                    av as u16
                } else {
                    top_left as u16
                };
            }
        }
    }

    let plane_h = plane_buf.len() / stride;
    for r in 0..h {
        let dy = y + r;
        if dy >= plane_h {
            break;
        }
        for c in 0..w {
            let dx = x + c;
            if dx >= stride {
                break;
            }
            plane_buf[dy * stride + dx] = pred[r * w + c];
        }
    }
}

/// AV1 §7.11.5 exact Chroma from Luma (CfL) prediction for 4:2:0, 4:2:2, and 4:4:4.
#[allow(clippy::too_many_arguments)]
pub fn predict_chroma_from_luma(
    y_buf: &[u16],
    y_stride: usize,
    c_buf: &mut [u16],
    c_stride: usize,
    start_x: usize,
    start_y: usize,
    tx_sz: usize,
    max_luma_w: usize,
    max_luma_h: usize,
    alpha: i32,
    sub_x: usize,
    sub_y: usize,
    bit_depth: u8,
) {
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let log2_w = TX_WIDTH_LOG2[tx_sz];
    let log2_h = TX_HEIGHT_LOG2[tx_sz];
    let y_h = y_buf.len() / y_stride;
    let c_h = c_buf.len() / c_stride;
    let mut luma_sub = vec![0i32; w * h];
    let mut luma_avg = 0i32;
    let step_x = 1usize << sub_x;
    let step_y = 1usize << sub_y;
    let luma_shift = (3 - sub_x - sub_y) as u32;

    for i in 0..h {
        let ly = ((start_y + i) << sub_y).min(max_luma_h.saturating_sub(step_y));
        for j in 0..w {
            let lx = ((start_x + j) << sub_x).min(max_luma_w.saturating_sub(step_x));
            let mut t = 0i32;
            for dy in 0..step_y {
                let yy = (ly + dy).min(y_h - 1);
                for dx in 0..step_x {
                    let xx = (lx + dx).min(y_stride - 1);
                    t += i32::from(y_buf[yy * y_stride + xx]);
                }
            }
            let v = t << luma_shift;
            luma_sub[i * w + j] = v;
            luma_avg += v;
        }
    }
    luma_avg = round2(luma_avg, (log2_w + log2_h) as u32);
    for i in 0..h {
        let dy = start_y + i;
        if dy >= c_h {
            break;
        }
        for j in 0..w {
            let dx = start_x + j;
            if dx >= c_stride {
                break;
            }
            let dc = i32::from(c_buf[dy * c_stride + dx]);
            let scaled = round2_signed(alpha * (luma_sub[i * w + j] - luma_avg), 6);
            c_buf[dy * c_stride + dx] = clip1(dc + scaled, bit_depth);
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.11.3 Exact 8-Tap Subpixel Inter Prediction (Single & Compound)
// ---------------------------------------------------------------------------

const SUBPEL_FILTERS_REGULAR: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 2, -6, 126, 8, -2, 0, 0],
    [0, 2, -10, 122, 18, -4, 0, 0],
    [0, 2, -12, 116, 28, -8, 2, 0],
    [0, 2, -14, 110, 38, -10, 2, 0],
    [0, 2, -14, 102, 48, -12, 2, 0],
    [0, 2, -16, 94, 58, -14, 4, 0],
    [0, 2, -14, 84, 66, -14, 4, 0],
    [0, 2, -14, 76, 76, -14, 2, 0],
    [0, 4, -14, 66, 84, -14, 2, 0],
    [0, 4, -14, 58, 94, -16, 2, 0],
    [0, 2, -12, 48, 102, -14, 2, 0],
    [0, 2, -10, 38, 110, -14, 2, 0],
    [0, 2, -8, 28, 116, -12, 2, 0],
    [0, 0, -4, 18, 122, -10, 2, 0],
    [0, 0, -2, 8, 126, -6, 2, 0],
];

const SUBPEL_FILTERS_SMOOTH: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 2, 28, 62, 34, 2, 0, 0],
    [0, 0, 26, 62, 36, 4, 0, 0],
    [0, 0, 22, 62, 40, 4, 0, 0],
    [0, 0, 20, 60, 42, 6, 0, 0],
    [0, 0, 18, 58, 44, 8, 0, 0],
    [0, 0, 16, 56, 46, 10, 0, 0],
    [0, -2, 16, 54, 48, 12, 0, 0],
    [0, -2, 14, 52, 52, 14, -2, 0],
    [0, 0, 12, 48, 54, 16, -2, 0],
    [0, 0, 10, 46, 56, 16, 0, 0],
    [0, 0, 8, 44, 58, 18, 0, 0],
    [0, 0, 6, 42, 60, 20, 0, 0],
    [0, 0, 4, 40, 62, 22, 0, 0],
    [0, 0, 4, 36, 62, 26, 0, 0],
    [0, 0, 2, 34, 62, 28, 2, 0],
];

const SUBPEL_FILTERS_SHARP: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [-2, 2, -6, 126, 8, -2, 2, 0],
    [-2, 6, -12, 124, 16, -6, 4, -2],
    [-2, 8, -18, 120, 26, -10, 6, -2],
    [-4, 10, -22, 116, 38, -14, 6, -2],
    [-4, 10, -22, 108, 48, -18, 8, -2],
    [-4, 10, -24, 100, 60, -20, 8, -2],
    [-4, 10, -24, 90, 70, -22, 10, -2],
    [-4, 12, -24, 80, 80, -24, 12, -4],
    [-2, 10, -22, 70, 90, -24, 10, -4],
    [-2, 8, -20, 60, 100, -24, 10, -4],
    [-2, 8, -18, 48, 108, -22, 10, -4],
    [-2, 6, -14, 38, 116, -22, 10, -4],
    [-2, 6, -10, 26, 120, -18, 8, -2],
    [-2, 4, -6, 16, 124, -12, 6, -2],
    [0, 2, -2, 8, 126, -6, 2, -2],
];

const SUBPEL_FILTERS_4TAP_REG: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 0, -4, 126, 8, -2, 0, 0],
    [0, 0, -8, 122, 18, -4, 0, 0],
    [0, 0, -10, 116, 28, -6, 0, 0],
    [0, 0, -12, 110, 38, -8, 0, 0],
    [0, 0, -12, 102, 48, -10, 0, 0],
    [0, 0, -14, 94, 58, -10, 0, 0],
    [0, 0, -12, 84, 66, -10, 0, 0],
    [0, 0, -12, 76, 76, -12, 0, 0],
    [0, 0, -10, 66, 84, -12, 0, 0],
    [0, 0, -10, 58, 94, -14, 0, 0],
    [0, 0, -10, 48, 102, -12, 0, 0],
    [0, 0, -8, 38, 110, -12, 0, 0],
    [0, 0, -6, 28, 116, -10, 0, 0],
    [0, 0, -4, 18, 122, -8, 0, 0],
    [0, 0, -2, 8, 126, -4, 0, 0],
];

const SUBPEL_FILTERS_4TAP_SMOOTH: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 0, 30, 62, 34, 2, 0, 0],
    [0, 0, 26, 62, 36, 4, 0, 0],
    [0, 0, 22, 62, 40, 4, 0, 0],
    [0, 0, 20, 60, 42, 6, 0, 0],
    [0, 0, 18, 58, 44, 8, 0, 0],
    [0, 0, 16, 56, 46, 10, 0, 0],
    [0, 0, 14, 54, 48, 12, 0, 0],
    [0, 0, 12, 52, 52, 12, 0, 0],
    [0, 0, 12, 48, 54, 14, 0, 0],
    [0, 0, 10, 46, 56, 16, 0, 0],
    [0, 0, 8, 44, 58, 18, 0, 0],
    [0, 0, 6, 42, 60, 20, 0, 0],
    [0, 0, 4, 40, 62, 22, 0, 0],
    [0, 0, 4, 36, 62, 26, 0, 0],
    [0, 0, 2, 34, 62, 30, 0, 0],
];

fn subpel_kernel(filter: u32, size: usize, phase: usize) -> [i32; 8] {
    if filter == STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR {
        let w1 = (phase as i32) * 8;
        return [0, 0, 0, 128 - w1, w1, 0, 0, 0];
    }
    if size <= 4 {
        return match filter {
            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH => SUBPEL_FILTERS_4TAP_SMOOTH[phase],
            _ => SUBPEL_FILTERS_4TAP_REG[phase],
        };
    }
    match filter {
        STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH => SUBPEL_FILTERS_SMOOTH[phase],
        STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SHARP => SUBPEL_FILTERS_SHARP[phase],
        _ => SUBPEL_FILTERS_REGULAR[phase],
    }
}

/// AV1 §7.11.3.4 block inter prediction returning raw unclipped intermediate
/// samples (`is_compound = false` -> final 0..max_sample precision;
/// `is_compound = true` -> shifted left by `InterPostRound = 4`).
#[allow(clippy::too_many_arguments)]
pub fn inter_predict_block_u16(
    ref_plane: &[u16],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv_x_16: i32,
    mv_y_16: i32,
    filter_h: u32,
    filter_v: u32,
    is_compound: bool,
    bit_depth: u8,
    out: &mut [i32],
) {
    let ix = x0 as i32 + (mv_x_16 >> 4);
    let iy = y0 as i32 + (mv_y_16 >> 4);
    let fx = (mv_x_16 & 15) as usize;
    let fy = (mv_y_16 & 15) as usize;
    // AV1 §7.11.3.4: InterRound0 = 5 for 12-bit, 3 for 8/10-bit;
    // InterRound1 = 7 for compound, or (14 - InterRound0) = 9 (12-bit) / 11 (8/10-bit) for single.
    let inter_round0 = if bit_depth == 12 { 5u32 } else { 3u32 };
    let inter_round1 = if is_compound {
        7u32
    } else if bit_depth == 12 {
        9u32
    } else {
        11u32
    };
    let kx = subpel_kernel(filter_h, bw, fx);
    let ky = subpel_kernel(filter_v, bh, fy);

    let sample_at = |sx: i32, sy: i32| -> i32 {
        let cx = sx.clamp(0, (ref_w as i32) - 1) as usize;
        let cy = sy.clamp(0, (ref_h as i32) - 1) as usize;
        i32::from(ref_plane[cy * ref_stride + cx])
    };

    let mut tmp = vec![0i32; (bh + 7) * bw];
    for r in 0..(bh + 7) {
        let sy = iy + (r as i32) - 3;
        for c in 0..bw {
            let mut sum = 0i32;
            for t in 0..8 {
                sum += kx[t] * sample_at(ix + (c as i32) + (t as i32) - 3, sy);
            }
            tmp[r * bw + c] = round2(sum, inter_round0);
        }
    }
    for r in 0..bh {
        for c in 0..bw {
            let mut sum = 0i32;
            for t in 0..8 {
                sum += ky[t] * tmp[(r + t) * bw + c];
            }
            let v = round2(sum, inter_round1);
            out[r * bw + c] = if is_compound {
                v
            } else {
                i32::from(clip1(v, bit_depth))
            };
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.14 Exact In-Loop Deblocking Filter
// ---------------------------------------------------------------------------

pub struct FrameFilterMeta {
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub mi_sizes: Vec<u8>,
    pub skips: Vec<bool>,
    pub ref_frames_0: Vec<u8>, // 0 = INTRA_FRAME, 1..=7 = LAST..ALTREF
    pub y_modes: Vec<u8>,
    pub segment_ids: Vec<u8>,
    pub delta_lfs: Vec<[i8; 4]>,
    pub lf_tx_sizes: [Vec<u8>; 3], // plane 0: mi_rows*mi_cols; plane 1,2: (mi_rows/2)*(mi_cols/2)
    pub cdef_idx: Vec<i8>,         // (mi_rows/16) * (mi_cols/16) -> per 64x64 CDEF unit
    pub cdef_cols: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn apply_av1_loop_filter(
    planes: &mut [Vec<u16>; 3],
    w: usize,
    h: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    lf: &StdVideoAV1LoopFilter,
    seg_enabled: bool,
    seg: &StdVideoAV1Segmentation,
    delta_lf_multi: bool,
    meta: &FrameFilterMeta,
) {
    if lf.loop_filter_level[0] == 0 && lf.loop_filter_level[1] == 0 {
        return;
    }
    let lf_delta_en = lf
        .flags
        .get(StdVideoAV1LoopFilterFlags::LOOP_FILTER_DELTA_ENABLED);

    let adaptive_strength =
        |row: usize, col: usize, plane: usize, pass: usize| -> (i32, i32, i32, i32) {
            let idx = row * meta.mi_cols + col;
            let segment = usize::from(meta.segment_ids[idx]);
            let r_ref = usize::from(meta.ref_frames_0[idx]);
            let mode = meta.y_modes[idx];
            let mode_type =
                usize::from(mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV);
            let i = if plane == 0 { pass } else { plane + 1 };
            let delta_lf = if delta_lf_multi {
                i32::from(meta.delta_lfs[idx][i])
            } else {
                i32::from(meta.delta_lfs[idx][0])
            };
            let mut lvl = (delta_lf + i32::from(lf.loop_filter_level[i])).clamp(0, 63);
            let feature = 1 + i; // SEG_LVL_ALT_LF_Y_V = 1
            if seg_enabled && (seg.feature_enabled[segment] & (1u8 << feature)) != 0 {
                lvl = (lvl + i32::from(seg.feature_data[segment][feature])).clamp(0, 63);
            }
            if lf_delta_en {
                let n_shift = lvl >> 5;
                if r_ref == 0 {
                    lvl += i32::from(lf.loop_filter_ref_deltas[0]) << n_shift;
                } else {
                    lvl += (i32::from(lf.loop_filter_ref_deltas[r_ref.min(7)]) << n_shift)
                        + (i32::from(lf.loop_filter_mode_deltas[mode_type]) << n_shift);
                }
                lvl = lvl.clamp(0, 63);
            }
            let sharp = i32::from(lf.loop_filter_sharpness);
            let shift = if sharp > 4 {
                2
            } else if sharp > 0 {
                1
            } else {
                0
            };
            let limit = if sharp > 0 {
                (lvl >> shift).clamp(1, 9 - sharp)
            } else {
                (lvl >> shift).max(1)
            };
            let blimit = 2 * (lvl + 2) + limit;
            let thresh = lvl >> 4;
            (lvl, limit, blimit, thresh)
        };

    let num_planes = if mono_chrome { 1 } else { 3 };
    for plane in 0..num_planes {
        if plane > 0 && lf.loop_filter_level[1 + plane] == 0 {
            continue;
        }
        let sub_x = usize::from(plane > 0 && subsampling_x);
        let sub_y = usize::from(plane > 0 && subsampling_y);
        let p_w = (w + sub_x) >> sub_x;
        let p_h = (h + sub_y) >> sub_y;
        let tx_cols = (meta.mi_cols + sub_x) >> sub_x;
        let row_step = 1usize << sub_y;
        let col_step = 1usize << sub_x;

        for pass in 0..2 {
            let (dx, dy): (isize, isize) = if pass == 0 { (1, 0) } else { (0, 1) };
            let mut r0 = 0usize;
            while r0 < meta.mi_rows {
                let mut c0 = 0usize;
                while c0 < meta.mi_cols {
                    let x = c0 * 4;
                    let y = r0 * 4;
                    let on_screen =
                        x < w && y < h && !(pass == 0 && x == 0) && !(pass == 1 && y == 0);
                    if on_screen {
                        let row = (r0 | sub_y).min(meta.mi_rows - 1);
                        let col = (c0 | sub_x).min(meta.mi_cols - 1);
                        let prev_row = row.saturating_sub((dy as usize) << sub_y);
                        let prev_col = col.saturating_sub((dx as usize) << sub_x);
                        let x_p = x >> sub_x;
                        let y_p = y >> sub_y;

                        let mi_idx = row * meta.mi_cols + col;
                        let mi_size = usize::from(meta.mi_sizes[mi_idx]);
                        let plane_size = if plane == 0 {
                            mi_size
                        } else {
                            subsampled_size(mi_size, sub_x, sub_y)
                        };
                        let tx_sz = usize::from(
                            meta.lf_tx_sizes[plane][(row >> sub_y) * tx_cols + (col >> sub_x)],
                        );
                        let prev_tx_sz = usize::from(
                            meta.lf_tx_sizes[plane]
                                [(prev_row >> sub_y) * tx_cols + (prev_col >> sub_x)],
                        );
                        let skip = meta.skips[mi_idx];
                        let is_intra = meta.ref_frames_0[mi_idx] == 0;

                        let is_block_edge = if pass == 0 {
                            x_p % BLOCK_WIDTH[plane_size] == 0
                        } else {
                            y_p % BLOCK_HEIGHT[plane_size] == 0
                        };
                        let is_tx_edge = if pass == 0 {
                            x_p % TX_WIDTH[tx_sz] == 0
                        } else {
                            y_p % TX_HEIGHT[tx_sz] == 0
                        };
                        let apply_filter = is_tx_edge && (is_block_edge || !skip || is_intra);

                        if apply_filter {
                            let base_sz = if pass == 0 {
                                TX_WIDTH[prev_tx_sz].min(TX_WIDTH[tx_sz])
                            } else {
                                TX_HEIGHT[prev_tx_sz].min(TX_HEIGHT[tx_sz])
                            };
                            let filter_size = if plane == 0 {
                                base_sz.min(16)
                            } else {
                                base_sz.min(8)
                            };
                            let (mut lvl, mut limit, mut blimit, mut thresh) =
                                adaptive_strength(row, col, plane, pass);
                            if lvl == 0 {
                                let p = adaptive_strength(prev_row, prev_col, plane, pass);
                                lvl = p.0;
                                limit = p.1;
                                blimit = p.2;
                                thresh = p.3;
                            }
                            if lvl > 0 {
                                for i in 0..4usize {
                                    let sx = x_p + (dy as usize) * i;
                                    let sy = y_p + (dx as usize) * i;
                                    if sx < p_w && sy < p_h {
                                        filter_edge_sample(
                                            &mut planes[plane],
                                            p_w,
                                            p_h,
                                            sx,
                                            sy,
                                            plane,
                                            limit,
                                            blimit,
                                            thresh,
                                            dx,
                                            dy,
                                            filter_size,
                                            bit_depth,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    c0 += col_step;
                }
                r0 += row_step;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_edge_sample(
    buf: &mut [u16],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    plane: usize,
    limit: i32,
    blimit: i32,
    thresh: i32,
    dx: isize,
    dy: isize,
    filter_size: usize,
    bit_depth: u8,
) {
    let get = |buf: &[u16], step: isize| -> i32 {
        let sx = (x as isize + dx * step).clamp(0, w as isize - 1) as usize;
        let sy = (y as isize + dy * step).clamp(0, h as isize - 1) as usize;
        i32::from(buf[sy * w + sx])
    };
    let set = |buf: &mut [u16], step: isize, val: u16| {
        let sx = x as isize + dx * step;
        let sy = y as isize + dy * step;
        if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
            buf[(sy as usize) * w + (sx as usize)] = val;
        }
    };

    // Bounds safety for filter taps
    let max_reach = if filter_size >= 16 {
        7
    } else if filter_size >= 8 {
        4
    } else {
        2
    };
    let pos_edge = if dx != 0 { x } else { y };
    let pos_lim = if dx != 0 { w } else { h };
    if pos_edge < 2 || pos_edge + 1 >= pos_lim {
        return;
    }
    let eff_filter_size = if pos_edge < max_reach || pos_edge + max_reach > pos_lim {
        if pos_edge >= 4 && pos_edge + 4 <= pos_lim {
            filter_size.min(8)
        } else {
            4
        }
    } else {
        filter_size
    };

    let q0 = get(buf, 0);
    let q1 = get(buf, 1);
    let p0 = get(buf, -1);
    let p1 = get(buf, -2);
    let bd_shift = u32::from(bit_depth) - 8;
    let thresh_bd = thresh << bd_shift;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;

    let hev_mask = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
    let filter_len = if eff_filter_size == 4 {
        4
    } else if plane > 0 {
        6
    } else if eff_filter_size == 8 {
        8
    } else {
        16
    };

    let mut mask = (p1 - p0).abs() > limit_bd
        || (q1 - q0).abs() > limit_bd
        || ((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2) > blimit_bd;
    if !mask && filter_len >= 6 {
        let p2 = get(buf, -3);
        let q2 = get(buf, 2);
        mask |= (p2 - p1).abs() > limit_bd || (q2 - q1).abs() > limit_bd;
        if !mask && filter_len >= 8 {
            let p3 = get(buf, -4);
            let q3 = get(buf, 3);
            mask |= (p3 - p2).abs() > limit_bd || (q3 - q2).abs() > limit_bd;
        }
    }
    if mask {
        return;
    }

    let flat_thr = 1i32 << bd_shift;
    let mut flat_mask = false;
    if eff_filter_size >= 8 {
        let p2 = get(buf, -3);
        let q2 = get(buf, 2);
        let mut fm = (p1 - p0).abs() <= flat_thr
            && (q1 - q0).abs() <= flat_thr
            && (p2 - p0).abs() <= flat_thr
            && (q2 - q0).abs() <= flat_thr;
        if fm && filter_len >= 8 {
            let p3 = get(buf, -4);
            let q3 = get(buf, 3);
            fm &= (p3 - p0).abs() <= flat_thr && (q3 - q0).abs() <= flat_thr;
        }
        flat_mask = fm;
    }

    let mut flat_mask2 = false;
    if eff_filter_size >= 16 && flat_mask {
        let p4 = get(buf, -5);
        let p5 = get(buf, -6);
        let p6 = get(buf, -7);
        let q4 = get(buf, 4);
        let q5 = get(buf, 5);
        let q6 = get(buf, 6);
        flat_mask2 = (p4 - p0).abs() <= flat_thr
            && (p5 - p0).abs() <= flat_thr
            && (p6 - p0).abs() <= flat_thr
            && (q4 - q0).abs() <= flat_thr
            && (q5 - q0).abs() <= flat_thr
            && (q6 - q0).abs() <= flat_thr;
    }

    if eff_filter_size == 4 || !flat_mask {
        // Narrow filter (§7.14.6.3)
        let mid = 0x80i32 << bd_shift;
        let lo = -(1i32 << (u32::from(bit_depth) - 1));
        let hi = (1i32 << (u32::from(bit_depth) - 1)) - 1;
        let f4 = |v: i32| v.clamp(lo, hi);
        let ps1 = p1 - mid;
        let ps0 = p0 - mid;
        let qs0 = q0 - mid;
        let qs1 = q1 - mid;
        let mut filter = if hev_mask { f4(ps1 - qs1) } else { 0 };
        filter = f4(filter + 3 * (qs0 - ps0));
        let filter1 = f4(filter + 4) >> 3;
        let filter2 = f4(filter + 3) >> 3;
        set(buf, 0, (f4(qs0 - filter1) + mid) as u16);
        set(buf, -1, (f4(ps0 + filter2) + mid) as u16);
        if !hev_mask {
            let f = round2(filter1, 1);
            set(buf, 1, (f4(qs1 - f) + mid) as u16);
            set(buf, -2, (f4(ps1 + f) + mid) as u16);
        }
    } else {
        // Wide filter (§7.14.6.4)
        let log2_size: u32 = if eff_filter_size == 8 || !flat_mask2 {
            3
        } else {
            4
        };
        let n: isize = if log2_size == 4 {
            6
        } else if plane == 0 {
            3
        } else {
            2
        };
        let n2: isize = if log2_size == 3 && plane == 0 { 0 } else { 1 };
        let mut out = [0u16; 12];
        for i in -n..n {
            let mut t = 0i32;
            for j in -n..=n {
                let p = (i + j).clamp(-(n + 1), n);
                let tap = if j.abs() <= n2 { 2 } else { 1 };
                t += get(buf, p) * tap;
            }
            out[(i + n) as usize] = round2(t, log2_size) as u16;
        }
        for i in -n..n {
            set(buf, i, out[(i + n) as usize]);
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.15 Exact CDEF (Constrained Directional Enhancement Filter)
// ---------------------------------------------------------------------------

const CDEF_DIRECTIONS: [[[isize; 2]; 2]; 8] = [
    [[-1, 1], [-2, 2]],
    [[0, 1], [-1, 2]],
    [[0, 1], [0, 2]],
    [[0, 1], [1, 2]],
    [[1, 1], [2, 2]],
    [[1, 0], [2, 1]],
    [[1, 0], [2, 0]],
    [[1, 0], [2, -1]],
];
const CDEF_PRI_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
const CDEF_SEC_TAPS: [[i32; 2]; 2] = [[2, 1], [2, 1]];
const CDEF_DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

#[inline]
fn cdef_constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let damping_adj = (damping - floor_log2(threshold as u32) as i32).max(0) as u32;
    let sign = if diff < 0 { -1 } else { 1 };
    let abs_d = diff.abs();
    sign * (threshold - (abs_d >> damping_adj)).clamp(0, abs_d)
}

/// Checked multiplication for buffer element counts.
#[inline]
pub fn checked_mul_usize(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("AV1 size overflow for {label} ({a} * {b})"))
}

/// Fallibly allocate a `Vec<T>` filled with `value` of length `len`, returning
/// a scoped error instead of aborting on OOM.
pub fn try_vec_filled<T: Clone>(value: T, len: usize, label: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        format!(
            "Memory allocation failed for {label} ({len} elements of {} bytes)",
            std::mem::size_of::<T>()
        )
    })?;
    out.resize(len, value);
    Ok(out)
}

/// Fallibly clone a 3-plane `Vec<u16>` frame buffer without aborting on OOM.
pub fn try_clone_planes(src: &[Vec<u16>; 3], label: &str) -> Result<[Vec<u16>; 3], String> {
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for plane in 0..3 {
        out[plane]
            .try_reserve_exact(src[plane].len())
            .map_err(|_| {
                format!(
                    "Memory allocation failed for {label} plane {plane} ({} samples)",
                    src[plane].len()
                )
            })?;
        out[plane].extend_from_slice(&src[plane]);
    }
    Ok(out)
}

/// AV1 §7.15 `Cdef_Uv_Dir[1][0]` direction mapping for 4:2:2 chroma.
const CDEF_UV_DIR_422: [usize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];

#[allow(clippy::too_many_arguments)]
pub fn apply_av1_cdef(
    src: &[Vec<u16>; 3],
    w: usize,
    h: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    cdef: &StdVideoAV1CDEF,
    meta: &FrameFilterMeta,
) -> Result<[Vec<u16>; 3], String> {
    let mut out = try_clone_planes(src, "AV1 CDEF output")?;
    let coeff_shift = u32::from(bit_depth) - 8;
    let cdef_damping = i32::from(cdef.cdef_damping_minus_3) + 3;
    let sx = usize::from(subsampling_x);
    let sy = usize::from(subsampling_y);
    let cw = (w + sx) >> sx;
    let ch = (h + sy) >> sy;

    let mut r = 0usize;
    while r < meta.mi_rows {
        let mut c = 0usize;
        while c < meta.mi_cols {
            let unit_r = r / 16;
            let unit_c = c / 16;
            let idx_raw = meta
                .cdef_idx
                .get(unit_r * meta.cdef_cols + unit_c)
                .copied()
                .unwrap_or(-1);
            if idx_raw >= 0 {
                let idx = idx_raw as usize;
                let s00 = meta.skips[r * meta.mi_cols + c];
                let s10 = if r + 1 < meta.mi_rows {
                    meta.skips[(r + 1) * meta.mi_cols + c]
                } else {
                    true
                };
                let s01 = if c + 1 < meta.mi_cols {
                    meta.skips[r * meta.mi_cols + c + 1]
                } else {
                    true
                };
                let s11 = if r + 1 < meta.mi_rows && c + 1 < meta.mi_cols {
                    meta.skips[(r + 1) * meta.mi_cols + c + 1]
                } else {
                    true
                };
                let skip = s00 && s10 && s01 && s11;
                if !skip {
                    let y_pri_raw = i32::from(cdef.cdef_y_pri_strength[idx]);
                    let y_sec_raw = {
                        let s = i32::from(cdef.cdef_y_sec_strength[idx]);
                        if s == 3 {
                            4
                        } else {
                            s
                        }
                    };
                    let uv_pri_raw = if mono_chrome {
                        0
                    } else {
                        i32::from(cdef.cdef_uv_pri_strength[idx])
                    };
                    let uv_sec_raw = if mono_chrome {
                        0
                    } else {
                        let s = i32::from(cdef.cdef_uv_sec_strength[idx]);
                        if s == 3 {
                            4
                        } else {
                            s
                        }
                    };

                    if y_pri_raw != 0 || y_sec_raw != 0 || uv_pri_raw != 0 || uv_sec_raw != 0 {
                        let (y_dir, var) = cdef_find_dir(&src[0], w, h, r, c, bit_depth);
                        if y_pri_raw != 0 || y_sec_raw != 0 {
                            let pri_base = y_pri_raw << coeff_shift;
                            let sec_str = y_sec_raw << coeff_shift;
                            let dir = if pri_base == 0 { 0 } else { y_dir };
                            let var_str = if (var >> 6) != 0 {
                                floor_log2((var >> 6) as u32).min(12) as i32
                            } else {
                                0
                            };
                            let pri_str = if var != 0 {
                                (pri_base * (4 + var_str) + 8) >> 4
                            } else {
                                0
                            };
                            cdef_filter_block(
                                &src[0],
                                &mut out[0],
                                w,
                                h,
                                r,
                                c,
                                0,
                                0,
                                pri_str,
                                sec_str,
                                cdef_damping + coeff_shift as i32,
                                dir,
                                coeff_shift,
                                meta.mi_rows,
                                meta.mi_cols,
                            );
                        }
                        if !mono_chrome && (uv_pri_raw != 0 || uv_sec_raw != 0) {
                            let pri_str = uv_pri_raw << coeff_shift;
                            let sec_str = uv_sec_raw << coeff_shift;
                            let dir = if pri_str == 0 {
                                0
                            } else if subsampling_x && !subsampling_y {
                                CDEF_UV_DIR_422[y_dir]
                            } else {
                                y_dir
                            };
                            let damp = cdef_damping + coeff_shift as i32 - 1;
                            for p in 1..3 {
                                cdef_filter_block(
                                    &src[p],
                                    &mut out[p],
                                    cw,
                                    ch,
                                    r,
                                    c,
                                    sx,
                                    sy,
                                    pri_str,
                                    sec_str,
                                    damp,
                                    dir,
                                    coeff_shift,
                                    meta.mi_rows,
                                    meta.mi_cols,
                                );
                            }
                        }
                    }
                }
            }
            c += 2;
        }
        r += 2;
    }
    Ok(out)
}

fn cdef_find_dir(
    y_plane: &[u16],
    w: usize,
    h: usize,
    r: usize,
    c: usize,
    bit_depth: u8,
) -> (usize, i32) {
    let mut partial = [[0i32; 15]; 8];
    let mut cost = [0i32; 8];
    let x0 = c * 4;
    let y0 = r * 4;
    let shift = u32::from(bit_depth) - 8;
    for i in 0..8 {
        let py = (y0 + i).min(h - 1);
        for j in 0..8 {
            let px = (x0 + j).min(w - 1);
            let x = (i32::from(y_plane[py * w + px]) >> shift) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    for i in 0..8 {
        cost[2] += partial[2][i] * partial[2][i];
        cost[6] += partial[6][i] * partial[6][i];
    }
    cost[2] *= CDEF_DIV_TABLE[8];
    cost[6] *= CDEF_DIV_TABLE[8];
    for i in 0..7 {
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i])
            * CDEF_DIV_TABLE[i + 1];
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i])
            * CDEF_DIV_TABLE[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * CDEF_DIV_TABLE[8];
    cost[4] += partial[4][7] * partial[4][7] * CDEF_DIV_TABLE[8];
    for i in (1..8).step_by(2) {
        for j in 0..5 {
            cost[i] += partial[i][3 + j] * partial[i][3 + j];
        }
        cost[i] *= CDEF_DIV_TABLE[8];
        for j in 0..3 {
            cost[i] += (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j])
                * CDEF_DIV_TABLE[2 * j + 2];
        }
    }
    let mut best_cost = 0i32;
    let mut y_dir = 0usize;
    for i in 0..8 {
        if cost[i] > best_cost {
            best_cost = cost[i];
            y_dir = i;
        }
    }
    let var = (best_cost - cost[(y_dir + 4) & 7]) >> 10;
    (y_dir, var)
}

#[allow(clippy::too_many_arguments)]
fn cdef_filter_block(
    src: &[u16],
    dst: &mut [u16],
    pw: usize,
    ph: usize,
    r: usize,
    c: usize,
    sub_x: usize,
    sub_y: usize,
    pri_str: i32,
    sec_str: i32,
    damping: i32,
    dir: usize,
    coeff_shift: u32,
    mi_rows: usize,
    mi_cols: usize,
) {
    let x0 = (c * 4) >> sub_x;
    let y0 = (r * 4) >> sub_y;
    let bw = 8 >> sub_x;
    let bh = 8 >> sub_y;
    let tap_sel = ((pri_str >> coeff_shift) & 1) as usize;

    let get_at = |i: usize, j: usize, d: usize, k: usize, sign: isize| -> Option<i32> {
        let yy = (y0 + i) as isize + sign * CDEF_DIRECTIONS[d][k][0];
        let xx = (x0 + j) as isize + sign * CDEF_DIRECTIONS[d][k][1];
        if yy < 0 || xx < 0 {
            return None;
        }
        let cand_r = ((yy as usize) << sub_y) >> 2;
        let cand_c = ((xx as usize) << sub_x) >> 2;
        if cand_r < mi_rows && cand_c < mi_cols && (yy as usize) < ph && (xx as usize) < pw {
            Some(i32::from(src[(yy as usize) * pw + (xx as usize)]))
        } else {
            None
        }
    };

    for i in 0..bh {
        if y0 + i >= ph {
            break;
        }
        for j in 0..bw {
            if x0 + j >= pw {
                break;
            }
            let x = i32::from(src[(y0 + i) * pw + (x0 + j)]);
            let mut sum = 0i32;
            let mut max_v = x;
            let mut min_v = x;
            for k in 0..2 {
                for sign in [-1isize, 1isize] {
                    if let Some(p) = get_at(i, j, dir, k, sign) {
                        sum += CDEF_PRI_TAPS[tap_sel][k] * cdef_constrain(p - x, pri_str, damping);
                        max_v = max_v.max(p);
                        min_v = min_v.min(p);
                    }
                    for dir_off in [-2isize, 2isize] {
                        let sd = ((dir as isize + dir_off) & 7) as usize;
                        if let Some(s) = get_at(i, j, sd, k, sign) {
                            sum +=
                                CDEF_SEC_TAPS[tap_sel][k] * cdef_constrain(s - x, sec_str, damping);
                            max_v = max_v.max(s);
                            min_v = min_v.min(s);
                        }
                    }
                }
            }
            let adj = (8 + sum - i32::from(sum < 0)) >> 4;
            dst[(y0 + i) * pw + (x0 + j)] = (x + adj).clamp(min_v, max_v) as u16;
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 §7.17 Exact Loop Restoration (Wiener & Self-Guided Projection SgrProj)
// ---------------------------------------------------------------------------

pub const SGR_PARAMS: [[i32; 4]; 16] = [
    [2, 12, 1, 4],
    [2, 15, 1, 6],
    [2, 18, 1, 8],
    [2, 21, 1, 9],
    [2, 24, 1, 10],
    [2, 29, 1, 11],
    [2, 36, 1, 12],
    [2, 45, 1, 13],
    [2, 56, 1, 14],
    [2, 68, 1, 15],
    [0, 0, 1, 5],
    [0, 0, 1, 8],
    [0, 0, 1, 11],
    [0, 0, 1, 14],
    [2, 30, 0, 0],
    [2, 75, 0, 0],
];

#[derive(Clone, Debug)]
pub struct LrUnitInfo {
    pub rtype: u32, // NONE, WIENER, SGRPROJ
    pub wiener: [[i32; 3]; 2],
    pub sgr_set: usize,
    pub sgr_xqd: [i32; 2],
}

impl Default for LrUnitInfo {
    fn default() -> Self {
        Self {
            rtype: STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            wiener: [[0; 3]; 2],
            sgr_set: 0,
            sgr_xqd: [0; 2],
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameLrState {
    pub unit_size: [usize; 3],
    pub unit_rows: [usize; 3],
    pub unit_cols: [usize; 3],
    pub units: [Vec<LrUnitInfo>; 3],
}

impl FrameLrState {
    pub fn try_new(
        lr: &StdVideoAV1LoopRestoration,
        w: usize,
        h: usize,
        subsampling_x: bool,
        subsampling_y: bool,
        mono_chrome: bool,
    ) -> Result<Self, String> {
        let mut unit_size = [64usize; 3];
        let mut unit_rows = [1usize; 3];
        let mut unit_cols = [1usize; 3];
        let mut units = [Vec::new(), Vec::new(), Vec::new()];
        let num_planes = if mono_chrome { 1 } else { 3 };
        for plane in 0..num_planes {
            if lr.frame_restoration_type[plane] != STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE {
                let sx = usize::from(plane > 0 && subsampling_x);
                let sy = usize::from(plane > 0 && subsampling_y);
                let sz = 1usize << (usize::from(lr.loop_restoration_size[plane]) + 5);
                let pw = (w + sx) >> sx;
                let ph = (h + sy) >> sy;
                let ur = ((ph + (sz >> 1)) / sz).max(1);
                let uc = ((pw + (sz >> 1)) / sz).max(1);
                unit_size[plane] = sz;
                unit_rows[plane] = ur;
                unit_cols[plane] = uc;
                let total = checked_mul_usize(ur, uc, "AV1 loop restoration unit grid")?;
                units[plane] = try_vec_filled(LrUnitInfo::default(), total, "AV1 LR units")?;
            }
        }
        Ok(Self {
            unit_size,
            unit_rows,
            unit_cols,
            units,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_av1_loop_restoration(
    deblocked: &[Vec<u16>; 3],
    cdef_frame: &[Vec<u16>; 3],
    w: usize,
    h: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    lr: &StdVideoAV1LoopRestoration,
    state: &FrameLrState,
) -> Result<[Vec<u16>; 3], String> {
    let mut out = try_clone_planes(cdef_frame, "AV1 loop restoration output")?;
    let num_planes = if mono_chrome { 1 } else { 3 };
    for plane in 0..num_planes {
        if lr.frame_restoration_type[plane] == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE {
            continue;
        }
        let sx = usize::from(plane > 0 && subsampling_x);
        let sy = usize::from(plane > 0 && subsampling_y);
        let pw = (w + sx) >> sx;
        let ph = (h + sy) >> sy;
        let unit_size = state.unit_size[plane];
        let unit_rows = state.unit_rows[plane];
        let unit_cols = state.unit_cols[plane];

        // Process in stripes (height 64 luma / 64>>sy chroma, offset -8 luma) and unit tiles.
        let stripe_h = 64usize >> sy;
        let num_stripes = (h + 8 + 63) / 64;
        for stripe_num in 0..num_stripes {
            let stripe_start_y = (-8isize + (stripe_num as isize) * 64) >> sy;
            let stripe_end_y = stripe_start_y + stripe_h as isize - 1;
            let y_start = stripe_start_y.max(0) as usize;
            let y_end = ((stripe_end_y + 1).max(0) as usize).min(ph);
            if y_start >= y_end {
                continue;
            }
            let mut y = y_start;
            while y < y_end {
                let luma_y = y << sy;
                let unit_row = (unit_rows - 1).min(((luma_y + 8) >> sy) / unit_size);
                let mut y2 = y + 1;
                while y2 < y_end {
                    let ur2 = (unit_rows - 1).min((((y2 << sy) + 8) >> sy) / unit_size);
                    if ur2 != unit_row {
                        break;
                    }
                    y2 += 1;
                }
                let bh = y2 - y;

                for unit_col in 0..unit_cols {
                    let x = unit_col * unit_size;
                    let x2 = if unit_col + 1 == unit_cols {
                        pw
                    } else {
                        ((unit_col + 1) * unit_size).min(pw)
                    };
                    if x >= x2 {
                        continue;
                    }
                    let bw = x2 - x;
                    let info = &state.units[plane][unit_row * unit_cols + unit_col];
                    match info.rtype {
                        STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER => {
                            lr_wiener_block(
                                &deblocked[plane],
                                &cdef_frame[plane],
                                &mut out[plane],
                                pw,
                                ph,
                                stripe_start_y,
                                stripe_end_y,
                                x,
                                y,
                                bw,
                                bh,
                                &info.wiener,
                                bit_depth,
                            );
                        }
                        STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ => {
                            lr_sgrproj_block(
                                &deblocked[plane],
                                &cdef_frame[plane],
                                &mut out[plane],
                                pw,
                                ph,
                                stripe_start_y,
                                stripe_end_y,
                                x,
                                y,
                                bw,
                                bh,
                                info.sgr_set,
                                info.sgr_xqd,
                                bit_depth,
                            );
                        }
                        _ => {}
                    }
                }
                y = y2;
            }
        }
    }
    Ok(out)
}

#[inline]
fn lr_source_sample(
    deblocked: &[u16],
    cdef_frame: &[u16],
    pw: usize,
    ph: usize,
    stripe_start_y: isize,
    stripe_end_y: isize,
    x: isize,
    y: isize,
) -> i32 {
    let cx = x.clamp(0, pw as isize - 1) as usize;
    let cy = y.clamp(0, ph as isize - 1);
    if cy < stripe_start_y {
        let ry = cy.max(stripe_start_y - 2).max(0) as usize;
        i32::from(deblocked[ry * pw + cx])
    } else if cy > stripe_end_y {
        let ry = cy.min(stripe_end_y + 2).min(ph as isize - 1) as usize;
        i32::from(deblocked[ry * pw + cx])
    } else {
        i32::from(cdef_frame[(cy as usize) * pw + cx])
    }
}

fn wiener_coeffs(c: &[i32; 3]) -> [i32; 7] {
    let mut f = [0i32; 7];
    f[3] = 128;
    for i in 0..3 {
        f[i] = c[i];
        f[6 - i] = c[i];
        f[3] -= 2 * c[i];
    }
    f
}

#[allow(clippy::too_many_arguments)]
fn lr_wiener_block(
    deblocked: &[u16],
    cdef_frame: &[u16],
    out: &mut [u16],
    pw: usize,
    ph: usize,
    stripe_start_y: isize,
    stripe_end_y: isize,
    x: usize,
    y: usize,
    bw: usize,
    bh: usize,
    wiener: &[[i32; 3]; 2],
    bit_depth: u8,
) {
    let vfilter = wiener_coeffs(&wiener[0]);
    let hfilter = wiener_coeffs(&wiener[1]);
    // AV1 §7.17.3: roundBitsHorizontal = 5 for 12-bit, 3 for 8/10-bit;
    // roundBitsVertical = 14 - roundBitsHorizontal (9 for 12-bit, 11 for 8/10-bit).
    let inter_round0 = if bit_depth == 12 { 5u32 } else { 3u32 };
    let inter_round1 = 14u32 - inter_round0;
    let offset = 1i32 << (u32::from(bit_depth) + 7 - inter_round0 - 1);
    let limit = (1i32 << (u32::from(bit_depth) + 1 + 7 - inter_round0)) - 1;
    let mut inter = vec![0i32; (bh + 6) * bw];

    for r in 0..(bh + 6) {
        let sy = (y as isize) + (r as isize) - 3;
        for c in 0..bw {
            let mut s = 0i32;
            for t in 0..7 {
                s += hfilter[t]
                    * lr_source_sample(
                        deblocked,
                        cdef_frame,
                        pw,
                        ph,
                        stripe_start_y,
                        stripe_end_y,
                        (x + c) as isize + t as isize - 3,
                        sy,
                    );
            }
            inter[r * bw + c] = round2(s, inter_round0).clamp(-offset, limit - offset);
        }
    }
    for r in 0..bh {
        for c in 0..bw {
            let mut s = 0i32;
            for t in 0..7 {
                s += vfilter[t] * inter[(r + t) * bw + c];
            }
            out[(y + r) * pw + (x + c)] = clip1(round2(s, inter_round1), bit_depth);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lr_sgrproj_box(
    deblocked: &[u16],
    cdef_frame: &[u16],
    pw: usize,
    ph: usize,
    stripe_start_y: isize,
    stripe_end_y: isize,
    x: usize,
    y: usize,
    bw: usize,
    bh: usize,
    set: usize,
    pass: usize,
    bit_depth: u8,
) -> Vec<i32> {
    let r = SGR_PARAMS[set][pass * 2];
    if r == 0 {
        return Vec::new();
    }
    let eps = SGR_PARAMS[set][pass * 2 + 1];
    let n = (2 * r + 1) * (2 * r + 1);
    let n2e = n * n * eps;
    let s_scale = ((1i32 << 20) + n2e / 2) / n2e;
    let one_over_n = ((1i32 << 12) + n / 2) / n;
    let aw = bw + 2;
    let ah = bh + 2;
    let mut a_arr = vec![0i32; aw * ah];
    let mut b_arr = vec![0i32; aw * ah];
    let bd_shift = u32::from(bit_depth) - 8;

    for i in 0..ah {
        let yi = (y as isize) + (i as isize) - 1;
        for j in 0..aw {
            let xj = (x as isize) + (j as isize) - 1;
            let mut a = 0i64;
            let mut b = 0i64;
            for dy in -r..=r {
                for dx in -r..=r {
                    let c = i64::from(lr_source_sample(
                        deblocked,
                        cdef_frame,
                        pw,
                        ph,
                        stripe_start_y,
                        stripe_end_y,
                        xj + dx as isize,
                        yi + dy as isize,
                    ));
                    a += c * c;
                    b += c;
                }
            }
            let a_r = i64::from(round2_i64(a, 2 * bd_shift));
            let d_r = i64::from(round2_i64(b, bd_shift));
            let p = (a_r * i64::from(n) - d_r * d_r).max(0);
            let z = round2_i64(p * i64::from(s_scale), 20);
            let a2 = if z >= 255 {
                256
            } else if z == 0 {
                1
            } else {
                ((z << 8) + (z / 2)) / (z + 1)
            };
            let b2 = i64::from(256 - a2) * b * i64::from(one_over_n);
            a_arr[i * aw + j] = a2;
            b_arr[i * aw + j] = round2_i64(b2, 12);
        }
    }

    let mut f = vec![0i32; bw * bh];
    for i in 0..bh {
        let shift = if pass == 0 && (i & 1) != 0 {
            4u32
        } else {
            5u32
        };
        for j in 0..bw {
            let mut a = 0i64;
            let mut b = 0i64;
            for dy in 0..3usize {
                for dx in 0..3usize {
                    let weight = if pass == 0 {
                        if ((i + dy).wrapping_sub(1) & 1) != 0 {
                            if dx == 1 {
                                6
                            } else {
                                5
                            }
                        } else {
                            0
                        }
                    } else if dx == 1 || dy == 1 {
                        4
                    } else {
                        3
                    };
                    if weight != 0 {
                        let idx = (i + dy) * aw + (j + dx);
                        a += weight * i64::from(a_arr[idx]);
                        b += weight * i64::from(b_arr[idx]);
                    }
                }
            }
            let u = i64::from(cdef_frame[(y + i) * pw + (x + j)]);
            f[i * bw + j] = round2_i64(a * u + b, 8 + shift - 4);
        }
    }
    f
}

#[allow(clippy::too_many_arguments)]
fn lr_sgrproj_block(
    deblocked: &[u16],
    cdef_frame: &[u16],
    out: &mut [u16],
    pw: usize,
    ph: usize,
    stripe_start_y: isize,
    stripe_end_y: isize,
    x: usize,
    y: usize,
    bw: usize,
    bh: usize,
    set: usize,
    xqd: [i32; 2],
    bit_depth: u8,
) {
    let flt0 = lr_sgrproj_box(
        deblocked,
        cdef_frame,
        pw,
        ph,
        stripe_start_y,
        stripe_end_y,
        x,
        y,
        bw,
        bh,
        set,
        0,
        bit_depth,
    );
    let flt1 = lr_sgrproj_box(
        deblocked,
        cdef_frame,
        pw,
        ph,
        stripe_start_y,
        stripe_end_y,
        x,
        y,
        bw,
        bh,
        set,
        1,
        bit_depth,
    );
    let w0 = xqd[0];
    let w1 = xqd[1];
    let w2 = (1 << 7) - w0 - w1;
    let r0 = SGR_PARAMS[set][0] != 0;
    let r1 = SGR_PARAMS[set][2] != 0;
    for i in 0..bh {
        for j in 0..bw {
            let u = i32::from(cdef_frame[(y + i) * pw + (x + j)]) << 4;
            let mut v = w1 * u;
            v += w0 * if r0 { flt0[i * bw + j] } else { u };
            v += w2 * if r1 { flt1[i * bw + j] } else { u };
            out[(y + i) * pw + (x + j)] = clip1(round2(v, 11), bit_depth);
        }
    }
}
