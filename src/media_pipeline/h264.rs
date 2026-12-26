//! Owned H.264/AVC Baseline Profile encoder & decoder with ITU-T H.264
//! Intra 16x16 + Inter P_16x16 motion estimation, 4x4 integer DCT + Hadamard DC
//! transform, QP quantization, drift-free local reconstruction, full CAVLC entropy
//! coding (Tables 9-4, 9-5, 9-7, 9-8, 9-9, 9-10), and configurable VBR/CBR/CQP rate control.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use super::h264_deblock::{
    deblock_decoded_picture, deblock_frame_yuv420p, DecodedMbDeblock, MbDeblockInfo,
};
use super::h264_cabac::{
    init_cabac_contexts, init_cabac_contexts_with_idc, CabacCtx, CabacDecoder, CabacEncoder,
    CabacSliceType,
};
use super::compute::{parallel_for, parallel_map, ComputeTopology, SyncPtr};
use super::types::ExecReceipt;
use std::collections::VecDeque;
use std::time::Instant;

const ZIGZAG_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// H.264 8x8 sub-block Z-order for the sixteen 4x4 luma blocks in a macroblock:
/// returns (blk_x, blk_y) for scan index 0..16.
const LUMA_4X4_ZORDER: [(usize, usize); 16] = [
    (0, 0), (1, 0), (0, 1), (1, 1),
    (2, 0), (3, 0), (2, 1), (3, 1),
    (0, 2), (1, 2), (0, 3), (1, 3),
    (2, 2), (3, 2), (2, 3), (3, 3),
];

/// The NAL unit types a production sample may carry.
///
/// A sample holds parameter sets, slices, the access unit delimiter and the
/// supplementary enhancement information that a player may need. Anything else
/// names the tool that produced the stream.
const PRODUCTION_NAL_TYPES: &[u8] = &[1, 5, 6, 7, 8, 9];

/// The SEI payload types a player needs in order to play the picture.
///
/// Buffering period, picture timing, film grain and recovery point describe
/// the picture itself. Every other message, including the
/// `user_data_unregistered` message an encoder uses to sign its own work, is
/// provenance and never reaches a file.
const PLAYBACK_SEI_PAYLOAD_TYPES: &[u8] = &[0, 1, 3, 4];

/// Split an AVCC sample into the NAL units it carries.
fn avcc_nal_units(sample: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        out.push(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

/// The payload types of the SEI messages inside one SEI NAL unit.
///
/// A message that cannot be read ends the list, so a malformed tail is never
/// mistaken for another message.
fn sei_payload_types(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 1usize; // the NAL header byte
    while pos < nal.len() {
        let mut payload_type = 0u32;
        while pos < nal.len() && nal[pos] == 0xFF {
            payload_type += 255;
            pos += 1;
        }
        if pos >= nal.len() {
            break;
        }
        payload_type += u32::from(nal[pos]);
        pos += 1;
        let mut payload_size = 0usize;
        while pos < nal.len() && nal[pos] == 0xFF {
            payload_size += 255;
            pos += 1;
        }
        if pos >= nal.len() {
            break;
        }
        payload_size += usize::from(nal[pos]);
        pos += 1;
        if payload_size == 0 || pos + payload_size > nal.len() {
            break;
        }
        out.push(payload_type as u8);
        pos += payload_size;
    }
    out
}

/// Remove the supplementary enhancement information a player does not need.
///
/// A production sample keeps only the messages that describe the picture, so
/// an encoder's own `user_data_unregistered` signature, a statistics block or
/// any other tool metadata never reaches the file.
pub fn strip_non_playback_sei(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len());
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        if len == 0 || pos + 4 + len > sample.len() {
            break;
        }
        let nal = &sample[pos + 4..pos + 4 + len];
        let nal_type = nal[0] & 0x1F;
        let keep = nal_type != 6
            || sei_payload_types(nal)
                .iter()
                .all(|t| PLAYBACK_SEI_PAYLOAD_TYPES.contains(t));
        if keep {
            out.extend_from_slice(&sample[pos..pos + 4 + len]);
        }
        pos += 4 + len;
    }
    out
}

/// Refuse a production sample that carries anything but playback information.
///
/// The check runs on every sample that is written, so a stream that arrived
/// from elsewhere cannot smuggle an encoder signature into a finished file.
pub fn verify_avcc_sample_clean(sample: &[u8]) -> Result<(), String> {
    let nals = avcc_nal_units(sample);
    if nals.is_empty() {
        return Err("the video sample carries no NAL unit".to_string());
    }
    for nal in nals {
        let nal_type = nal[0] & 0x1F;
        if !PRODUCTION_NAL_TYPES.contains(&nal_type) {
            return Err(format!(
                "forbidden NAL unit type {nal_type} in a production sample"
            ));
        }
        if nal_type == 6 {
            for payload_type in sei_payload_types(nal) {
                if !PLAYBACK_SEI_PAYLOAD_TYPES.contains(&payload_type) {
                    return Err(format!(
                        "forbidden supplemental payload type {payload_type} in a production sample"
                    ));
                }
            }
        }
    }
    Ok(())
}


/// ITU-T H.264 Table 8-15: mapping qPI (0..=51) to Chroma QP (qPC).
const QPC_TABLE: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34,
    35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
];

/// Forward quantization scaling factors MF[qp % 6][pos_class] (ISO/IEC 14496-10).
const MF_TABLE: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Inverse quantization scaling factors V[qp % 6][pos_class].
const V_TABLE: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// Expand the three position classes into the sixteen 4x4 lane factors so
/// the quantiser and dequantiser loops are straight-line and vectorise.
const fn expand_lanes(row: [i32; 3]) -> [i32; 16] {
    let mut out = [0i32; 16];
    let mut i = 0;
    while i < 16 {
        let r = i / 4;
        let c = i % 4;
        let class = if (r & 1) == 0 && (c & 1) == 0 {
            0
        } else if (r & 1) == 1 && (c & 1) == 1 {
            1
        } else {
            2
        };
        out[i] = row[class];
        i += 1;
    }
    out
}

const MF16: [[i32; 16]; 6] = [
    expand_lanes(MF_TABLE[0]),
    expand_lanes(MF_TABLE[1]),
    expand_lanes(MF_TABLE[2]),
    expand_lanes(MF_TABLE[3]),
    expand_lanes(MF_TABLE[4]),
    expand_lanes(MF_TABLE[5]),
];

const V16: [[i32; 16]; 6] = [
    expand_lanes(V_TABLE[0]),
    expand_lanes(V_TABLE[1]),
    expand_lanes(V_TABLE[2]),
    expand_lanes(V_TABLE[3]),
    expand_lanes(V_TABLE[4]),
    expand_lanes(V_TABLE[5]),
];

/// ITU-T H.264 Table 9-4: Inter 4:2:0 coded_block_pattern -> codeNum.
/// Indexed by cbp = (cbp_chroma << 4) | cbp_luma (0..48).
const INTER_CBP_TO_CODENUM: [u32; 48] = [
    0,  2,  3,  7,  4,  8, 17, 13,  5, 18,  9, 14, 10, 15, 16, 11,
    1, 32, 33, 36, 34, 37, 44, 40, 35, 45, 38, 41, 39, 42, 43, 19,
    6, 24, 25, 20, 26, 21, 46, 28, 27, 47, 22, 29, 23, 30, 31, 12,
];

/// Inverse of INTER_CBP_TO_CODENUM: codeNum (0..48) -> cbp.
const INTER_CODENUM_TO_CBP: [u8; 48] = [
    0,  16,  1,  2,  4,  8, 32,  3,  5, 10, 12, 15, 47,  7, 11, 13,
    14,  6,  9, 31, 35, 37, 42, 44, 33, 34, 36, 40, 39, 43, 45, 46,
    17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// Table 9-4 intra coded block pattern mapping, indexed by Exp-Golomb codeNum.
const INTRA_CODENUM_TO_CBP: [u8; 48] = [
    47,31,15,0,23,27,29,30,7,11,13,14,39,43,45,46,
    16,3,5,10,12,19,21,26,28,35,37,42,44,1,2,4,
    8,17,18,20,24,6,9,22,25,32,33,34,36,40,38,41,
];

/// ITU-T H.264 Table 9-5: coeff_token bit lengths for nC in {0..1, 2..3, 4..7, >=8}.
/// Each table has 17*4 entries indexed by total_coeffs*4 + trailing_ones.
const COEFF_TOKEN_LEN: [[u8; 68]; 4] = [
    [
        1, 0, 0, 0,
        6, 2, 0, 0,  8, 6, 3, 0,  9, 8, 7, 5, 10, 9, 8, 6,
       11,10, 9, 7, 13,11,10, 8, 13,13,11, 9, 13,13,13,10,
       14,14,13,11, 14,14,14,13, 15,15,14,14, 15,15,15,14,
       16,15,15,15, 16,16,16,15, 16,16,16,16, 16,16,16,16,
    ],
    [
        2, 0, 0, 0,
        6, 2, 0, 0,  6, 5, 3, 0,  7, 6, 6, 4,  8, 6, 6, 4,
        8, 7, 7, 5,  9, 8, 8, 6, 11, 9, 9, 6, 11,11,11, 7,
       12,11,11, 9, 12,12,12,11, 12,12,12,11, 13,13,13,12,
       13,13,13,13, 13,14,13,13, 14,14,14,13, 14,14,14,14,
    ],
    [
        4, 0, 0, 0,
        6, 4, 0, 0,  6, 5, 4, 0,  6, 5, 5, 4,  7, 5, 5, 4,
        7, 5, 5, 4,  7, 6, 6, 4,  7, 6, 6, 4,  8, 7, 7, 5,
        8, 8, 7, 6,  9, 8, 8, 7,  9, 9, 8, 8,  9, 9, 9, 8,
       10, 9, 9, 9, 10,10,10,10, 10,10,10,10, 10,10,10,10,
    ],
    [
        6, 0, 0, 0,
        6, 6, 0, 0,  6, 6, 6, 0,  6, 6, 6, 6,  6, 6, 6, 6,
        6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,
        6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,
        6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,  6, 6, 6, 6,
    ],
];

/// ITU-T H.264 Table 9-5: coeff_token bit values for nC in {0..1, 2..3, 4..7, >=8}.
const COEFF_TOKEN_BITS: [[u8; 68]; 4] = [
    [
        1, 0, 0, 0,
        5, 1, 0, 0,  7, 4, 1, 0,  7, 6, 5, 3,  7, 6, 5, 3,
        7, 6, 5, 4, 15, 6, 5, 4, 11,14, 5, 4,  8,10,13, 4,
       15,14, 9, 4, 11,10,13,12, 15,14, 9,12, 11,10,13, 8,
       15, 1, 9,12, 11,14,13, 8,  7,10, 9,12,  4, 6, 5, 8,
    ],
    [
        3, 0, 0, 0,
       11, 2, 0, 0,  7, 7, 3, 0,  7,10, 9, 5,  7, 6, 5, 4,
        4, 6, 5, 6,  7, 6, 5, 8, 15, 6, 5, 4, 11,14,13, 4,
       15,10, 9, 4, 11,14,13,12,  8,10, 9, 8, 15,14,13,12,
       11,10, 9,12,  7,11, 6, 8,  9, 8,10, 1,  7, 6, 5, 4,
    ],
    [
       15, 0, 0, 0,
       15,14, 0, 0, 11,15,13, 0,  8,12,14,12, 15,10,11,11,
       11, 8, 9,10,  9,14,13, 9,  8,10, 9, 8, 15,14,13,13,
       11,14,10,12, 15,10,13,12, 11,14, 9,12,  8,10,13, 8,
       13, 7, 9,12,  9,12,11,10,  5, 8, 7, 6,  1, 4, 3, 2,
    ],
    [
        3, 0, 0, 0,
        0, 1, 0, 0,  4, 5, 6, 0,  8, 9,10,11, 12,13,14,15,
       16,17,18,19, 20,21,22,23, 24,25,26,27, 28,29,30,31,
       32,33,34,35, 36,37,38,39, 40,41,42,43, 44,45,46,47,
       48,49,50,51, 52,53,54,55, 56,57,58,59, 60,61,62,63,
    ],
];

/// ITU-T H.264 Table 9-5: coeff_token for ChromaDC 2x2 (nC == -1), indexed by total_coeffs*4 + trailing_ones.
const CHROMA_DC_COEFF_TOKEN_LEN: [u8; 20] = [
    2, 0, 0, 0,
    6, 1, 0, 0,
    6, 6, 3, 0,
    6, 7, 7, 6,
    6, 8, 8, 7,
];

const CHROMA_DC_COEFF_TOKEN_BITS: [u8; 20] = [
    1, 0, 0, 0,
    7, 1, 0, 0,
    4, 6, 1, 0,
    3, 3, 2, 5,
    2, 3, 2, 0,
];

/// ITU-T H.264 Tables 9-7 & 9-8: total_zeros bit lengths for 4x4 blocks (total_coeffs = 1..=15).
const TOTAL_ZEROS_LEN: [[u8; 16]; 15] = [
    [1,3,3,4,4,5,5,6,6,7,7,8,8,9,9,9],
    [3,3,3,3,3,4,4,4,4,5,5,6,6,6,6,0],
    [4,3,3,3,4,4,3,3,4,5,5,6,5,6,0,0],
    [5,3,4,4,3,3,3,4,3,4,5,5,5,0,0,0],
    [4,4,4,3,3,3,3,3,4,5,4,5,0,0,0,0],
    [6,5,3,3,3,3,3,3,4,3,6,0,0,0,0,0],
    [6,5,3,3,3,2,3,4,3,6,0,0,0,0,0,0],
    [6,4,5,3,2,2,3,3,6,0,0,0,0,0,0,0],
    [6,6,4,2,2,3,2,5,0,0,0,0,0,0,0,0],
    [5,5,3,2,2,2,4,0,0,0,0,0,0,0,0,0],
    [4,4,3,3,1,3,0,0,0,0,0,0,0,0,0,0],
    [4,4,2,1,3,0,0,0,0,0,0,0,0,0,0,0],
    [3,3,1,2,0,0,0,0,0,0,0,0,0,0,0,0],
    [2,2,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
];

/// ITU-T H.264 Tables 9-7 & 9-8: total_zeros bit values for 4x4 blocks (total_coeffs = 1..=15).
const TOTAL_ZEROS_BITS: [[u8; 16]; 15] = [
    [1,3,2,3,2,3,2,3,2,3,2,3,2,3,2,1],
    [7,6,5,4,3,5,4,3,2,3,2,3,2,1,0,0],
    [5,7,6,5,4,3,4,3,2,3,2,1,1,0,0,0],
    [3,7,5,4,6,5,4,3,3,2,2,1,0,0,0,0],
    [5,4,3,7,6,5,4,3,2,1,1,0,0,0,0,0],
    [1,1,7,6,5,4,3,2,1,1,0,0,0,0,0,0],
    [1,1,5,4,3,3,2,1,1,0,0,0,0,0,0,0],
    [1,1,1,3,3,2,2,1,0,0,0,0,0,0,0,0],
    [1,0,1,3,2,1,1,1,0,0,0,0,0,0,0,0],
    [1,0,1,3,2,1,1,0,0,0,0,0,0,0,0,0],
    [0,1,1,2,1,3,0,0,0,0,0,0,0,0,0,0],
    [0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
];

/// ITU-T H.264 Table 9-9: total_zeros for ChromaDC 2x2 (total_coeffs = 1..=3).
const CHROMA_DC_TOTAL_ZEROS_LEN: [[u8; 4]; 3] = [
    [1, 2, 3, 3],
    [1, 2, 2, 0],
    [1, 1, 0, 0],
];

const CHROMA_DC_TOTAL_ZEROS_BITS: [[u8; 4]; 3] = [
    [1, 1, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 0, 0],
];

/// ITU-T H.264 Table 9-10: run_before bit lengths indexed by [zeros_left.min(7) - 1][run_before].
const RUN_BEFORE_LEN: [[u8; 15]; 7] = [
    [1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,2,2,0,0,0,0,0,0,0,0,0,0,0,0],
    [2,2,2,2,0,0,0,0,0,0,0,0,0,0,0],
    [2,2,2,3,3,0,0,0,0,0,0,0,0,0,0],
    [2,2,3,3,3,3,0,0,0,0,0,0,0,0,0],
    [2,3,3,3,3,3,3,0,0,0,0,0,0,0,0],
    [3,3,3,3,3,3,3,4,5,6,7,8,9,10,11],
];

/// ITU-T H.264 Table 9-10: run_before bit values indexed by [zeros_left.min(7) - 1][run_before].
const RUN_BEFORE_BITS: [[u8; 15]; 7] = [
    [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [3,2,1,0,0,0,0,0,0,0,0,0,0,0,0],
    [3,2,1,1,0,0,0,0,0,0,0,0,0,0,0],
    [3,2,3,2,1,0,0,0,0,0,0,0,0,0,0],
    [3,0,1,3,2,5,4,0,0,0,0,0,0,0,0],
    [7,6,5,4,3,2,1,1,1,1,1,1,1,1,1],
];

/// 0.4.41 bitrate quality preset (quality.rate_id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitratePreset {
    Normal,
    High,
    Maximum,
}

impl BitratePreset {
    /// Resolve target bitrate (kbps) using 0.4.41's exact per-height bitrate table.
    pub fn bitrate_kbps(self, target_height: usize, is_queen: bool) -> u32 {
        if target_height >= 2160 {
            match self {
                Self::Normal => 32_000,
                Self::High => 45_000,
                Self::Maximum => 60_000,
            }
        } else if target_height > 720 {
            if is_queen {
                match self {
                    Self::Normal => 5_900,
                    Self::High => 12_000,
                    Self::Maximum => 20_000,
                }
            } else {
                match self {
                    Self::Normal => 10_000,
                    Self::High => 14_000,
                    Self::Maximum => 20_000,
                }
            }
        } else {
            match self {
                Self::Normal => 5_500,
                Self::High => 8_000,
                Self::Maximum => 12_000,
            }
        }
    }
}

/// 0.4.41 texture cleanup mode (quality.texture_id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureCleanup {
    Off,
    Balanced,
    Grain,
}

/// 0.4.41 enhancement mode (detail, remote, queen).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnhancementMode {
    Standard,
    Adaptive,
    AiWorker,
    Queen,
}

/// 0.4.41 hardware/software encoder preference (hw, DISC_SOFTWARE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPreference {
    PreferHardware,
    ForceSoftware,
}

/// Rate-control mode for owned video encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControlMode {
    /// Variable bitrate with 4-second VBV window and optional 1-second sliding-window peak ceiling.
    Vbr,
    /// True two-pass variable bitrate: Pass 1 analyzes frame complexity across the sequence,
    /// solves global bit allocation respecting target + max bitrate, and Pass 2 encodes with that plan.
    Vbr2Pass,
    /// Constant bitrate with tight 1-second VBV window.
    Cbr,
    /// Average bitrate: cumulative long-horizon bitrate feedback with complexity-weighted QP scaling.
    Abr,
    /// Constant quantizer (fixed QP 0..=51; IDR uses qp.saturating_sub(2)).
    Cqp { qp: u8 },
    /// True psychovisual Constant Rate Factor (complexity- and motion-adaptive QP around `crf`,
    /// distinct from fixed-QP CQP, with optional `max_bitrate_kbps` 1-second sliding-window ceiling).
    Crf { crf: u8 },
    /// True ITU-T H.264 lossless coding (`profile_idc = 244`,
    /// `qpprime_y_zero_transform_bypass_flag = 1`, QP = 0, deblocking disabled).
    Lossless,
}

/// Truthful ITU-T H.264 profile emitted in SPS/PPS and slice syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H264Profile {
    /// Constrained Baseline Profile (`profile_idc = 66`, CAVLC, no B-frames, no 8x8 transform).
    Baseline,
    /// Main Profile (`profile_idc = 77`, CABAC, B-frames allowed, no 8x8 transform).
    Main,
    /// High Profile (`profile_idc = 100`, CABAC, B-frames allowed, 8x8 transform).
    High,
    /// High 4:4:4 Predictive Profile (`profile_idc = 244`, CABAC, 8-bit 4:2:0
    /// lossless via `qpprime_y_zero_transform_bypass_flag = 1` at QP = 0).
    High444Predictive,
}

impl H264Profile {
    pub const fn profile_idc(self) -> u8 {
        match self {
            Self::Baseline => 66,
            Self::Main => 77,
            Self::High => 100,
            Self::High444Predictive => 244,
        }
    }

    pub const fn constraint_flags(self) -> u8 {
        match self {
            Self::Baseline => 0xC0,
            Self::Main => 0x40,
            Self::High | Self::High444Predictive => 0x00,
        }
    }

    pub const fn use_cabac(self) -> bool {
        !matches!(self, Self::Baseline)
    }

    pub const fn has_high_sps_ext(self) -> bool {
        matches!(self, Self::High | Self::High444Predictive)
    }

    pub const fn transform_8x8_mode(self) -> bool {
        matches!(self, Self::High)
    }

    pub const fn qpprime_y_zero_transform_bypass(self) -> bool {
        matches!(self, Self::High444Predictive)
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Main => "main",
            Self::High => "high",
            Self::High444Predictive => "high444",
        }
    }
}

/// Per-frame measurements collected during a real Pass-1 analysis encode.
#[derive(Debug, Clone, Copy)]
pub struct Pass1FrameStats {
    pub frame_index: usize,
    pub complexity: f64,
    pub first_pass_bits: u64,
    pub first_pass_qp: u8,
    pub is_idr: bool,
    pub duration_us: u64,
}

/// Per-frame rate-control target computed between Pass 1 and Pass 2.
#[derive(Debug, Clone, Copy)]
pub struct Pass2FramePlan {
    pub planned_qp: u8,
    pub target_bits: u64,
}

/// Compute global complexity-weighted Pass-2 bit budgets and planned QPs from
/// a complete Pass-1 analysis sequence, matching `target_bitrate_kbps` across
/// the full sequence while enforcing optional `max_bitrate_kbps` VBV ceilings.
pub fn plan_two_pass_rate_control(
    stats: &[Pass1FrameStats],
    target_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    fps: (u32, u32),
    qp_min: u8,
    qp_max: u8,
) -> Vec<Pass2FramePlan> {
    if stats.is_empty() {
        return Vec::new();
    }
    let qmin = qp_min.min(51);
    let qmax = qp_max.clamp(qmin, 51);
    let default_dur_us = ((1_000_000u128 * u128::from(fps.1.max(1))) / u128::from(fps.0.max(1))).max(1) as u64;
    let total_us: u128 = stats
        .iter()
        .map(|s| u128::from(if s.duration_us > 0 { s.duration_us } else { default_dur_us }))
        .sum();
    let total_target_bits = ((total_us * u128::from(target_bitrate_kbps.max(1))) / 1_000).max(stats.len() as u128 * 128) as f64;
    let qcomp = 0.60f64;

    // Complexity weight combining first-pass bits normalized to a common qscale
    // and measured spatial/temporal frame complexity.
    let mut weights: Vec<f64> = Vec::with_capacity(stats.len());
    let mut weight_sum = 0.0f64;
    for s in stats {
        let qscale = 2.0f64.powf((f64::from(s.first_pass_qp) - 24.0) / 6.0);
        let norm_bits = (s.first_pass_bits.max(128) as f64) * qscale;
        let comp = s.complexity.max(1.0);
        let idr_boost = if s.is_idr { 1.35 } else { 1.0 };
        let w = (norm_bits.powf(qcomp) * comp.powf(1.0 - qcomp) * idr_boost).max(1.0);
        weights.push(w);
        weight_sum += w;
    }

    let mut alloc: Vec<f64> = weights
        .iter()
        .map(|&w| (total_target_bits * (w / weight_sum.max(1.0))).max(128.0))
        .collect();

    // Enforce optional peak bitrate ceiling across every trailing 1-second
    // sliding window (`<= 1_000_000 us`) and redistribute excess budget ONLY
    // to unconstrained frames that have remaining 1-second window headroom.
    if let Some(max_kbps) = max_bitrate_kbps.filter(|&m| m > 0) {
        let peak_kbps = max_kbps.max(target_bitrate_kbps);
        let max_window_bits = (f64::from(peak_kbps) * 1_000.0).max(256.0);
        let durs: Vec<u64> = stats
            .iter()
            .map(|s| if s.duration_us > 0 { s.duration_us } else { default_dur_us })
            .collect();

        // Precompute the inclusive trailing 1-second window `[lo..=hi]` for each frame `hi`.
        let mut windows: Vec<(usize, usize, f64)> = Vec::with_capacity(stats.len());
        let mut lo = 0usize;
        let mut win_us: u128 = 0;
        for (hi, &dur) in durs.iter().enumerate() {
            win_us += u128::from(dur);
            while lo < hi && win_us > 1_000_000 {
                win_us -= u128::from(durs[lo]);
                lo += 1;
            }
            let cap_bits = if win_us > 1_000_000 {
                // Single frame longer than 1s: scale proportionally to its duration.
                max_window_bits * (win_us as f64 / 1_000_000.0)
            } else {
                max_window_bits
            };
            windows.push((lo, hi, cap_bits));
        }

        for _ in 0..8 {
            let mut clipped_excess = 0.0f64;
            let mut capped = vec![false; alloc.len()];
            for &(wlo, whi, cap_bits) in &windows {
                let win_bits: f64 = alloc[wlo..=whi].iter().sum();
                if win_bits > cap_bits {
                    let scale = cap_bits / win_bits;
                    for slot in &mut alloc[wlo..=whi] {
                        let next = (*slot * scale).max(128.0);
                        clipped_excess += (*slot - next).max(0.0);
                        *slot = next;
                    }
                    for flag in &mut capped[wlo..=whi] {
                        *flag = true;
                    }
                }
            }
            if clipped_excess <= 1.0 {
                break;
            }
            // Compute the tightest remaining headroom of every window containing frame `i`.
            let mut win_headroom = vec![0.0f64; windows.len()];
            for (wi, &(wlo, whi, cap_bits)) in windows.iter().enumerate() {
                let win_bits: f64 = alloc[wlo..=whi].iter().sum();
                win_headroom[wi] = (cap_bits - win_bits).max(0.0);
            }
            let mut free_weight = 0.0f64;
            let mut frame_headroom = vec![f64::INFINITY; alloc.len()];
            for (wi, &(wlo, whi, _)) in windows.iter().enumerate() {
                let hr = win_headroom[wi];
                for i in wlo..=whi {
                    if hr < frame_headroom[i] {
                        frame_headroom[i] = hr;
                    }
                }
            }
            for i in 0..alloc.len() {
                if !capped[i] && frame_headroom[i] > 1.0 {
                    free_weight += weights[i];
                }
            }
            if free_weight <= 0.0 {
                break;
            }
            let mut distributed = 0.0f64;
            for i in 0..alloc.len() {
                if !capped[i] && frame_headroom[i] > 1.0 {
                    let add = (clipped_excess * (weights[i] / free_weight)).min(frame_headroom[i] * 0.5);
                    alloc[i] += add;
                    distributed += add;
                }
            }
            if distributed <= 1.0 {
                break;
            }
        }

        // Final strict pass: guarantee NO 1-second sliding window exceeds `cap_bits`.
        for &(wlo, whi, cap_bits) in &windows {
            let win_bits: f64 = alloc[wlo..=whi].iter().sum();
            if win_bits > cap_bits {
                let scale = cap_bits / win_bits;
                for slot in &mut alloc[wlo..=whi] {
                    *slot = (*slot * scale).max(64.0);
                }
            }
        }
    }

    stats
        .iter()
        .zip(alloc.iter())
        .map(|(s, &target_bits)| {
            let ratio = (s.first_pass_bits.max(128) as f64) / target_bits.max(128.0);
            let delta_qp = (6.0 * ratio.log2()).round();
            let planned = (f64::from(s.first_pass_qp) + delta_qp)
                .round()
                .clamp(f64::from(qmin), f64::from(qmax)) as u8;
            Pass2FramePlan {
                planned_qp: planned,
                target_bits: target_bits.round().max(128.0) as u64,
            }
        })
        .collect()
}

/// Full encoder configuration driven by 0.4.41 settings (no hardcoded quality/bitrate).
#[derive(Debug, Clone)]
pub struct H264EncoderConfig {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub rate_control: RateControlMode,
    pub keyframe_interval: u32,
    pub qp_min: u8,
    pub qp_max: u8,
    pub texture_cleanup: TextureCleanup,
    pub enhancement_mode: EnhancementMode,
    pub encoder_preference: EncoderPreference,
    pub use_cabac: bool,
    /// Optional explicit H.264 profile. When `None`, derived from `rate_control`
    /// (`Lossless` -> `High444Predictive`) and `use_cabac` (`true` -> `High`, `false` -> `Baseline`).
    pub profile: Option<H264Profile>,
    /// Maximum active L0 reference frames (1 = default single-ref for best speed/RD; 2 = 2-ref DPB).
    pub max_ref_frames: u8,
    /// Integer motion-estimation search radius in luma pixels (4..=24).
    pub me_search_range: i32,
    /// Sub-pixel motion refinement depth: 0 = full-pel, 1 = half-pel, 2 = half-pel + quarter-pel.
    pub subpel_refine: u8,
    /// Variance-based adaptive quantization per macroblock.
    pub enable_vaq: bool,
    /// Evaluate 8x8 vs 4x4 inter DCT RD competition when High profile 8x8 transform is active.
    pub enable_8x8_rdo: bool,
    /// Evaluate Intra-in-P SATD RDO decision on inter slices.
    pub intra_in_p_rdo: bool,
    /// Low-latency mode: forces zero B-frame reordering and a tight 500 ms VBV window.
    pub zero_latency: bool,
    /// Optional explicit VUI colour primaries (ISO/IEC 23091-2: 1=BT.709, 6=BT.601, 9=BT.2020).
    pub color_primaries: Option<u8>,
    /// Optional explicit VUI transfer characteristics (1=BT.709, 6=BT.601, 16=PQ, 18=HLG).
    pub transfer_characteristics: Option<u8>,
    /// Optional explicit VUI matrix coefficients (1=BT.709, 6=BT.601, 9=BT.2020 NCL).
    pub matrix_coefficients: Option<u8>,
    /// True when the coded stream uses full-range (0..255) video levels.
    pub full_range: bool,
    /// How many pictures between two anchors wait for a later picture.
    ///
    /// A picture that waits is predicted from the picture before it and from
    /// the picture after it, which is what a B picture does. Zero codes every
    /// picture straight away.
    pub b_frames: u8,
}

impl H264EncoderConfig {
    pub fn new(width: usize, height: usize, fps: u32, bitrate_kbps: u32) -> Self {
        let f = fps.max(1);
        Self {
            width,
            height,
            fps: f,
            // The configured bitrate passes through: the 200 kbps floor was
            // artificial and silently rewrote every lower choice.
            bitrate_kbps,
            max_bitrate_kbps: None,
            rate_control: RateControlMode::Vbr,
            keyframe_interval: f * 2,
            // Let the VBR rate controller spend its configured bitrate budget
            // down to transparent low QPs (QP 10) on clean upscaled detail and
            // smooth dark gradients without blowing frame-0 VBR budget.
            qp_min: 10,
            qp_max: 46,
            texture_cleanup: TextureCleanup::Off,
            enhancement_mode: EnhancementMode::Standard,
            encoder_preference: EncoderPreference::PreferHardware,
            use_cabac: true,
            profile: None,
            max_ref_frames: 1,
            me_search_range: 16,
            subpel_refine: 2,
            enable_vaq: true,
            enable_8x8_rdo: false,
            intra_in_p_rdo: true,
            zero_latency: false,
            color_primaries: None,
            transfer_characteristics: None,
            matrix_coefficients: None,
            full_range: false,
            b_frames: 0,
        }
    }

    /// Resolve the exact H.264 profile that will be emitted in SPS/PPS.
    pub fn resolved_profile(&self) -> H264Profile {
        if self.rate_control == RateControlMode::Lossless {
            H264Profile::High444Predictive
        } else if let Some(p) = self.profile {
            p
        } else if self.use_cabac {
            H264Profile::High
        } else {
            H264Profile::Baseline
        }
    }

    /// Apply one of the 6 distinct speed/quality presets (`ultrafast`, `fast`,
    /// `balanced`, `quality`, `max_quality`, `low_latency`) to real encoder
    /// coding tools rather than collapsing pairs into identical configurations.
    pub fn apply_preset(&mut self, preset: &str, psycho_visual: bool) -> Result<(), String> {
        match preset.trim().to_ascii_lowercase().as_str() {
            "ultrafast" => {
                self.me_search_range = 4;
                self.subpel_refine = 0;
                self.max_ref_frames = 1;
                self.enable_vaq = false;
                self.enable_8x8_rdo = false;
                self.intra_in_p_rdo = false;
                self.zero_latency = false;
                self.b_frames = 0;
                self.texture_cleanup = TextureCleanup::Off;
                self.enhancement_mode = EnhancementMode::Standard;
                Ok(())
            }
            "low_latency" => {
                self.me_search_range = 8;
                self.subpel_refine = 1;
                self.max_ref_frames = 1;
                self.enable_vaq = false;
                self.enable_8x8_rdo = false;
                self.intra_in_p_rdo = true;
                self.zero_latency = true;
                self.b_frames = 0;
                self.texture_cleanup = TextureCleanup::Off;
                self.enhancement_mode = EnhancementMode::Standard;
                Ok(())
            }
            "fast" => {
                self.me_search_range = 8;
                self.subpel_refine = 1;
                self.max_ref_frames = 1;
                self.enable_vaq = true;
                self.enable_8x8_rdo = false;
                self.intra_in_p_rdo = true;
                self.zero_latency = false;
                self.texture_cleanup = TextureCleanup::Off;
                self.enhancement_mode = EnhancementMode::Standard;
                Ok(())
            }
            "balanced" | "" => {
                self.me_search_range = 16;
                self.subpel_refine = 2;
                self.max_ref_frames = 1;
                self.enable_vaq = true;
                self.enable_8x8_rdo = false;
                self.intra_in_p_rdo = true;
                self.zero_latency = false;
                self.texture_cleanup = if psycho_visual {
                    TextureCleanup::Balanced
                } else {
                    TextureCleanup::Off
                };
                self.enhancement_mode = EnhancementMode::Standard;
                Ok(())
            }
            "quality" => {
                self.me_search_range = 16;
                self.subpel_refine = 2;
                self.max_ref_frames = 2;
                self.enable_vaq = true;
                self.enable_8x8_rdo = false;
                self.intra_in_p_rdo = true;
                self.zero_latency = false;
                self.texture_cleanup = if psycho_visual {
                    TextureCleanup::Balanced
                } else {
                    TextureCleanup::Off
                };
                self.enhancement_mode = EnhancementMode::Adaptive;
                Ok(())
            }
            "max_quality" => {
                self.me_search_range = 24;
                self.subpel_refine = 2;
                self.max_ref_frames = 2;
                self.enable_vaq = true;
                self.enable_8x8_rdo = true;
                self.intra_in_p_rdo = true;
                self.zero_latency = false;
                self.texture_cleanup = if psycho_visual {
                    TextureCleanup::Grain
                } else {
                    TextureCleanup::Off
                };
                self.enhancement_mode = EnhancementMode::Queen;
                Ok(())
            }
            other => Err(format!(
                "Unsupported H.264 encoder preset {other:?}; expected one of ultrafast, fast, balanced, quality, max_quality, low_latency"
            )),
        }
    }

    pub fn from_preset(
        width: usize,
        height: usize,
        fps: u32,
        preset: BitratePreset,
        enhancement_mode: EnhancementMode,
        texture_cleanup: TextureCleanup,
        encoder_preference: EncoderPreference,
    ) -> Self {
        let is_queen = enhancement_mode == EnhancementMode::Queen;
        let kbps = preset.bitrate_kbps(height, is_queen);
        let mut cfg = Self::new(width, height, fps, kbps);
        cfg.texture_cleanup = texture_cleanup;
        cfg.enhancement_mode = enhancement_mode;
        cfg.encoder_preference = encoder_preference;
        cfg
    }
}

fn pos_class(idx: usize) -> usize {
    let r = idx / 4;
    let c = idx % 4;
    match (r & 1, c & 1) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

/// 4x4 H.264 integer forward transform: Y = Cf * X * Cf^T.
pub fn forward_dct_4x4(block: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let s0 = block[i] + block[i + 3];
        let s1 = block[i + 1] + block[i + 2];
        let d0 = block[i] - block[i + 3];
        let d1 = block[i + 1] - block[i + 2];
        tmp[i] = s0 + s1;
        tmp[i + 1] = (d0 << 1) + d1;
        tmp[i + 2] = s0 - s1;
        tmp[i + 3] = d0 - (d1 << 1);
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let s0 = tmp[c] + tmp[12 + c];
        let s1 = tmp[4 + c] + tmp[8 + c];
        let d0 = tmp[c] - tmp[12 + c];
        let d1 = tmp[4 + c] - tmp[8 + c];
        out[c] = s0 + s1;
        out[4 + c] = (d0 << 1) + d1;
        out[8 + c] = s0 - s1;
        out[12 + c] = d0 - (d1 << 1);
    }
    out
}

/// 4x4 H.264 integer inverse transform (scaled by 64, shifted by 6 with rounding).
pub fn inverse_dct_4x4(coeff: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let e0 = coeff[i] + coeff[i + 2];
        let e1 = coeff[i] - coeff[i + 2];
        let e2 = (coeff[i + 1] >> 1) - coeff[i + 3];
        let e3 = coeff[i + 1] + (coeff[i + 3] >> 1);
        tmp[i] = e0 + e3;
        tmp[i + 1] = e1 + e2;
        tmp[i + 2] = e1 - e2;
        tmp[i + 3] = e0 - e3;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let e0 = tmp[c] + tmp[8 + c];
        let e1 = tmp[c] - tmp[8 + c];
        let e2 = (tmp[4 + c] >> 1) - tmp[12 + c];
        let e3 = tmp[4 + c] + (tmp[12 + c] >> 1);
        out[c] = (e0 + e3 + 32) >> 6;
        out[4 + c] = (e1 + e2 + 32) >> 6;
        out[8 + c] = (e1 - e2 + 32) >> 6;
        out[12 + c] = (e0 - e3 + 32) >> 6;
    }
    out
}

/// 4x4 Hadamard forward transform for Intra 16x16 luma DC coefficients (with >> 1).
pub fn hadamard_4x4(block: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let s0 = block[i] + block[i + 3];
        let s1 = block[i + 1] + block[i + 2];
        let d0 = block[i] - block[i + 3];
        let d1 = block[i + 1] - block[i + 2];
        tmp[i] = s0 + s1;
        tmp[i + 1] = d0 + d1;
        tmp[i + 2] = s0 - s1;
        tmp[i + 3] = d0 - d1;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let s0 = tmp[c] + tmp[12 + c];
        let s1 = tmp[4 + c] + tmp[8 + c];
        let d0 = tmp[c] - tmp[12 + c];
        let d1 = tmp[4 + c] - tmp[8 + c];
        out[c] = (s0 + s1) >> 1;
        out[4 + c] = (d0 + d1) >> 1;
        out[8 + c] = (s0 - s1) >> 1;
        out[12 + c] = (d0 - d1) >> 1;
    }
    out
}

/// 4x4 inverse Hadamard transform (unshifted) per ITU-T H.264 Section 8.5.10.
fn inv_hadamard_4x4(block: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let s0 = block[i] + block[i + 2];
        let s1 = block[i] - block[i + 2];
        let d0 = block[i + 1] + block[i + 3];
        let d1 = block[i + 1] - block[i + 3];
        tmp[i] = s0 + d0;
        tmp[i + 1] = s1 + d1;
        tmp[i + 2] = s1 - d1;
        tmp[i + 3] = s0 - d0;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let s0 = tmp[c] + tmp[8 + c];
        let s1 = tmp[c] - tmp[8 + c];
        let d0 = tmp[4 + c] + tmp[12 + c];
        let d1 = tmp[4 + c] - tmp[12 + c];
        out[c] = s0 + d0;
        out[4 + c] = s1 + d1;
        out[8 + c] = s1 - d1;
        out[12 + c] = s0 - d0;
    }
    out
}

/// Quantize a 4x4 transformed block at QP (0..=51) with deadzone rounding.
pub fn quantize_4x4(dct: &[i32; 16], qp: u8, intra: bool) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let qbits = 15 + (qp_clamped / 6);
    let mf = &MF16[qp_clamped % 6];
    let f = if intra { (1 << qbits) / 3 } else { (1 << qbits) / 6 };
    let mut q = [0i32; 16];
    for i in 0..16 {
        let val = dct[i];
        let sign = val >> 31;
        let mag = (((val ^ sign) - sign).wrapping_mul(mf[i]) + f) >> qbits;
        q[i] = ((mag ^ sign) - sign).clamp(-2047, 2047);
    }
    q
}

/// Dequantize a 4x4 quantized block at QP (0..=51).

/// ITU-T H.264 Table 8-14: 8x8 zig-zag scan order for frame macroblocks.
const ZIGZAG_8X8: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// ITU-T H.264 §8.5.12.1 8x8 dequantization scaling factors V8x8[qp%6][pos_class].
const V8X8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// Matching ITU-T H.264 JM forward 8x8 quantization multipliers (qbits = 18 + qp/6).
const MF8X8: [[i32; 6]; 6] = [
    [13107, 11428, 20972, 12222, 16777, 15481],
    [11916, 10826, 19174, 11058, 14980, 14290],
    [10082,  8943, 15978,  9675, 12710, 11985],
    [ 9362,  8228, 14913,  8931, 11984, 11259],
    [ 8192,  7346, 13159,  7740, 10486,  9777],
    [ 7282,  6428, 11570,  6830,  9118,  8640],
];

#[inline]
fn pos_class_8x8(r: usize, c: usize) -> usize {
    let r4 = r & 3;
    let c4 = c & 3;
    if r4 == 0 && c4 == 0 {
        0
    } else if (r & 1) == 1 && (c & 1) == 1 {
        1
    } else if r4 == 2 && c4 == 2 {
        2
    } else if (r4 == 0 && (c & 1) == 1) || (c4 == 0 && (r & 1) == 1) {
        3
    } else if (r4 == 0 && c4 == 2) || (c4 == 0 && r4 == 2) {
        4
    } else {
        5
    }
}

#[inline]
fn fdct8_1d(x: [i32; 8]) -> [i32; 8] {
    let s0 = x[0] + x[7]; let d0 = x[0] - x[7];
    let s1 = x[1] + x[6]; let d1 = x[1] - x[6];
    let s2 = x[2] + x[5]; let d2 = x[2] - x[5];
    let s3 = x[3] + x[4]; let d3 = x[3] - x[4];
    let a0 = s0 + s3; let a3 = s0 - s3;
    let a1 = s1 + s2; let a2 = s1 - s2;
    [
        (a0 + a1) * 8,
        12 * d0 + 10 * d1 + 6 * d2 + 3 * d3,
        8 * a3 + 4 * a2,
        10 * d0 - 3 * d1 - 12 * d2 - 6 * d3,
        (a0 - a1) * 8,
        6 * d0 - 12 * d1 + 3 * d2 + 10 * d3,
        4 * a3 - 8 * a2,
        3 * d0 - 6 * d1 + 10 * d2 - 12 * d3,
    ]
}

#[inline]
fn idct8_1d(d: [i32; 8]) -> [i32; 8] {
    let e0 = d[0] + d[4];
    let e1 = d[0] - d[4];
    let e2 = (d[2] >> 1) - d[6];
    let e3 = d[2] + (d[6] >> 1);
    let f0 = e0 + e3;
    let f1 = e1 + e2;
    let f2 = e1 - e2;
    let f3 = e0 - e3;
    let a0 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    let a1 =  d[1] + d[7] - d[3] - (d[3] >> 1);
    let a2 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    let a3 =  d[3] + d[5] + d[1] + (d[1] >> 1);
    let b1 = (a3 >> 2) + a0;
    let b3 =  a1 + (a2 >> 2);
    let b5 = (a1 >> 2) - a2;
    let b7 =  a3 - (a0 >> 2);
    [f0 + b7, f1 + b5, f2 + b3, f3 + b1, f3 - b1, f2 - b3, f1 - b5, f0 - b7]
}

pub fn forward_dct_8x8(block: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        let row = fdct8_1d([
            block[r * 8], block[r * 8 + 1], block[r * 8 + 2], block[r * 8 + 3],
            block[r * 8 + 4], block[r * 8 + 5], block[r * 8 + 6], block[r * 8 + 7],
        ]);
        tmp[r * 8..r * 8 + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let col = fdct8_1d([
            tmp[c], tmp[8 + c], tmp[16 + c], tmp[24 + c],
            tmp[32 + c], tmp[40 + c], tmp[48 + c], tmp[56 + c],
        ]);
        for r in 0..8 {
            out[r * 8 + c] = col[r];
        }
    }
    out
}

pub fn inverse_dct_8x8(coeff: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        let row = idct8_1d([
            coeff[r * 8], coeff[r * 8 + 1], coeff[r * 8 + 2], coeff[r * 8 + 3],
            coeff[r * 8 + 4], coeff[r * 8 + 5], coeff[r * 8 + 6], coeff[r * 8 + 7],
        ]);
        tmp[r * 8..r * 8 + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let col = idct8_1d([
            tmp[c], tmp[8 + c], tmp[16 + c], tmp[24 + c],
            tmp[32 + c], tmp[40 + c], tmp[48 + c], tmp[56 + c],
        ]);
        for r in 0..8 {
            out[r * 8 + c] = (col[r] + 32) >> 6;
        }
    }
    out
}

pub fn quantize_8x8(dct: &[i32; 64], qp: u8, intra: bool) -> [i32; 64] {
    let qper = (qp / 6) as u32;
    let qrem = (qp % 6) as usize;
    let qbits = 22 + qper;
    let f = if intra { (1i64 << qbits) / 3 } else { (1i64 << qbits) / 6 };
    let mut out = [0i32; 64];
    for i in 0..64 {
        let pc = pos_class_8x8(i / 8, i % 8);
        let v = dct[i] as i64;
        let mag = ((v.abs() * MF8X8[qrem][pc] as i64 + f) >> qbits) as i32;
        out[i] = if v < 0 { -mag } else { mag };
    }
    out
}


/// 4x4 Hadamard transform SATD (Sum of Absolute Transformed Differences) — far more accurate RD proxy than pixel SAD.
#[inline]
fn satd_4x4(orig: &[u8], w: usize, h: usize, ox: usize, oy: usize, pred: &[u8], pstride: usize, px0: usize, py0: usize) -> u32 {
    let mut d = [[0i32; 4]; 4];
    for r in 0..4 {
        let y = (oy + r).min(h - 1);
        for c in 0..4 {
            let x = (ox + c).min(w - 1);
            d[r][c] = i32::from(orig[y * w + x]) - i32::from(pred[(py0 + r) * pstride + (px0 + c)]);
        }
    }
    let mut t = [[0i32; 4]; 4];
    for r in 0..4 {
        let a0 = d[r][0] + d[r][1];
        let a1 = d[r][0] - d[r][1];
        let a2 = d[r][2] + d[r][3];
        let a3 = d[r][2] - d[r][3];
        t[r][0] = a0 + a2;
        t[r][1] = a1 + a3;
        t[r][2] = a0 - a2;
        t[r][3] = a1 - a3;
    }
    let mut sum = 0u32;
    for c in 0..4 {
        let a0 = t[0][c] + t[1][c];
        let a1 = t[0][c] - t[1][c];
        let a2 = t[2][c] + t[3][c];
        let a3 = t[2][c] - t[3][c];
        sum += (a0 + a2).unsigned_abs()
            + (a1 + a3).unsigned_abs()
            + (a0 - a2).unsigned_abs()
            + (a1 - a3).unsigned_abs();
    }
    (sum + 1) >> 1
}

fn mb_satd_16x16(orig: &[u8], w: usize, h: usize, bx: usize, by: usize, pred: &[u8; 256]) -> u32 {
    let mut total = 0u32;
    for by4 in 0..4 {
        for bx4 in 0..4 {
            total += satd_4x4(orig, w, h, bx + bx4 * 4, by + by4 * 4, pred, 16, bx4 * 4, by4 * 4);
        }
    }
    total
}

/// SATD of a 16x16 block against the integer quarter-pel prediction, without
/// the byte round-trip the old path used. Interior blocks read whole rows.
fn mb_satd_16x16_i32(orig: &[u8], w: usize, h: usize, bx: usize, by: usize, pred: &[i32; 256]) -> u32 {
    let interior = bx + 16 <= w && by + 16 <= h;
    let mut total = 0u32;
    for by4 in 0..4 {
        for bx4 in 0..4 {
            let mut t = [[0i32; 4]; 4];
            for r in 0..4 {
                let mut d = [0i32; 4];
                let poff = (by4 * 4 + r) * 16 + bx4 * 4;
                if interior {
                    let row = (by + by4 * 4 + r) * w + bx + bx4 * 4;
                    let orow = &orig[row..row + 4];
                    for c in 0..4 {
                        d[c] = i32::from(orow[c]) - pred[poff + c];
                    }
                } else {
                    let py = (by + by4 * 4 + r).min(h - 1);
                    for c in 0..4 {
                        let px = (bx + bx4 * 4 + c).min(w - 1);
                        d[c] = i32::from(orig[py * w + px]) - pred[poff + c];
                    }
                }
                let a0 = d[0] + d[1];
                let a1 = d[0] - d[1];
                let a2 = d[2] + d[3];
                let a3 = d[2] - d[3];
                t[r][0] = a0 + a2;
                t[r][1] = a1 + a3;
                t[r][2] = a0 - a2;
                t[r][3] = a1 - a3;
            }
            let mut sum = 0u32;
            for c in 0..4 {
                let a0 = t[0][c] + t[1][c];
                let a1 = t[0][c] - t[1][c];
                let a2 = t[2][c] + t[3][c];
                let a3 = t[2][c] - t[3][c];
                sum += (a0 + a2).unsigned_abs()
                    + (a1 + a3).unsigned_abs()
                    + (a0 - a2).unsigned_abs()
                    + (a1 - a3).unsigned_abs();
            }
            total += (sum + 1) >> 1;
        }
    }
    total
}


/// Precomputed (qstep^2) for QP 0..51: qstep = 0.625 * 2^(qp/6). Eliminates powf() in trellis inner loops.
#[inline]
fn qstep_sq_for_qp(qp: u8) -> f64 {
    const BASE: [f64; 6] = [
        0.625 * 0.625,
        0.70153878 * 0.70153878,
        0.78745066 * 0.78745066,
        0.88388348 * 0.88388348,
        0.99212566 * 0.99212566,
        1.11362340 * 1.11362340,
    ];
    let q = qp.min(51) as usize;
    BASE[q % 6] * f64::from(1u32 << (2 * (q / 6)))
}

/// Precomputed Lagrange multiplier lambda = max(1.0, 0.85 * 2^((qp - 12)/3)) without calling powf() in hot loops.
#[inline]
fn lambda_for_qp(qp: u8) -> f64 {
    const POW3: [f64; 3] = [1.0, 1.2599210498948732, 1.5874010519681994];
    let q = i32::from(qp.min(51)) - 12;
    if q <= 0 {
        return 1.0;
    }
    let shift = (q / 3) as u32;
    let rem = (q % 3) as usize;
    (0.85 * POW3[rem] * f64::from(1u32 << shift)).max(1.0)
}

/// Safe auto-vectorized 16x16 SAD (LLVM lowers fixed 16-byte slices to SSE2 psadbw / NEON vabd without unsafe).
#[inline]
fn sad_16x16_inbounds(src: &[u8], src_stride: usize, ref_p: &[u8], ref_stride: usize) -> u32 {
    let mut total = 0u32;
    for r in 0..16 {
        let srow: &[u8; 16] = src[r * src_stride..r * src_stride + 16].try_into().unwrap();
        let rrow: &[u8; 16] = ref_p[r * ref_stride..r * ref_stride + 16].try_into().unwrap();
        let mut row_sum = 0u32;
        for c in 0..16 {
            row_sum += u32::from(srow[c].abs_diff(rrow[c]));
        }
        total += row_sum;
    }
    total
}

/// RDOQ / Trellis quantization for 4x4 inter/intra blocks:
/// refines quantized levels in reverse scan order using exact RD cost (dist_delta vs lambda * bit_savings)
/// and applies x264-style block decimation when dropping sparse +-1s lowers RD cost.
fn quantize_4x4_trellis(dct: &[i32; 16], qp: u8, intra: bool) -> [i32; 16] {
    let mut q = quantize_4x4(dct, qp, intra);
    let qper = (qp / 6) as u32;
    let qrem = (qp % 6) as usize;
    let qbits = 15 + qper;
    let lambda_q = lambda_for_qp(qp);
    let qstep_sq = qstep_sq_for_qp(qp);
    // Reverse-scan trellis refinement on trailing/small levels
    let mut last_nz = None;
    for z in (0..16).rev() {
        let pos = ZIGZAG_4X4[z];
        let c = q[pos];
        if c == 0 { continue; }
        let mf = MF_TABLE[qrem][pos_class(pos)] as f64;
        let step_norm = (1u64 << qbits) as f64 / mf; // exact unquantized step in dct units
        // Approximate pixel-domain SSD delta from dct-domain error: scale factor ~ 1/16 for 4x4
        let raw = (dct[pos].abs() as f64) / step_norm;
        let c_abs = c.abs() as f64;
        let err_keep = (raw - c_abs) * (raw - c_abs);
        let err_drop = (raw - (c_abs - 1.0)) * (raw - (c_abs - 1.0));
        // Convert normalized coeff MSE delta to pixel SSD delta via (step_q^2 / 16)
        let d_delta = (err_drop - err_keep) * qstep_sq;
        let bit_save = if c.abs() == 1 {
            if last_nz.is_none() { 5.5 } else { 3.2 }
        } else {
            1.2
        };
        if d_delta < lambda_q * bit_save {
            q[pos] = if c > 0 { c - 1 } else { c + 1 };
        }
        if q[pos] != 0 && last_nz.is_none() {
            last_nz = Some(z);
        }
    }
    // Block decimation for inter blocks: if only 1..=2 +-1 coeffs remain, test zeroing whole block
    if !intra {
        let mut nz_cnt = 0u32;
        let mut max_abs = 0i32;
        for &v in &q {
            if v != 0 {
                nz_cnt += 1;
                max_abs = max_abs.max(v.abs());
            }
        }
        if nz_cnt > 0 && nz_cnt <= 2 && max_abs == 1 {
                let mut d_zero = 0.0_f64;
            for i in 0..16 {
                if q[i] != 0 {
                    let mf = MF_TABLE[qrem][pos_class(i)] as f64;
                    let raw = (dct[i].abs() as f64) * mf / ((1u64 << qbits) as f64);
                    let err_keep = (raw - 1.0) * (raw - 1.0);
                    let err_zero = raw * raw;
                    d_zero += (err_zero - err_keep) * qstep_sq;
                }
            }
            // Zeroing whole block saves CBF + sig_map + last_flag + sign bits (~7 + 3*nz_cnt bits)
            if d_zero < lambda_q * (6.5 + 3.0 * f64::from(nz_cnt)) {
                q = [0i32; 16];
            }
        }
    }
    q
}

/// RDOQ / Trellis quantization for 8x8 High-profile blocks.
fn quantize_8x8_trellis(dct: &[i32; 64], qp: u8, intra: bool) -> [i32; 64] {
    let mut q = quantize_8x8(dct, qp, intra);
    let qper = (qp / 6) as u32;
    let qrem = (qp % 6) as usize;
    let qbits = 22 + qper;
    let lambda_q = lambda_for_qp(qp);
    let qstep_sq = qstep_sq_for_qp(qp);
    let mut last_nz = None;
    for z in (0..64).rev() {
        let pos = ZIGZAG_8X8[z];
        let c = q[pos];
        if c == 0 { continue; }
        let pc = pos_class_8x8(pos / 8, pos % 8);
        let mf = MF8X8[qrem][pc] as f64;
        let raw = (dct[pos].abs() as f64) * mf / ((1u64 << qbits) as f64);
        let c_abs = c.abs() as f64;
        let err_keep = (raw - c_abs) * (raw - c_abs);
        let err_drop = (raw - (c_abs - 1.0)) * (raw - (c_abs - 1.0));
        let d_delta = (err_drop - err_keep) * qstep_sq;
        let bit_save = if c.abs() == 1 {
            if last_nz.is_none() { 6.0 } else { 3.5 }
        } else {
            1.2
        };
        if d_delta < lambda_q * bit_save {
            q[pos] = if c > 0 { c - 1 } else { c + 1 };
        }
        if q[pos] != 0 && last_nz.is_none() {
            last_nz = Some(z);
        }
    }
    if !intra {
        let mut nz_cnt = 0u32;
        let mut max_abs = 0i32;
        for &v in &q {
            if v != 0 {
                nz_cnt += 1;
                max_abs = max_abs.max(v.abs());
            }
        }
        if nz_cnt > 0 && nz_cnt <= 3 && max_abs == 1 {
            let mut d_zero = 0.0_f64;
            for i in 0..64 {
                if q[i] != 0 {
                    let pc = pos_class_8x8(i / 8, i % 8);
                    let mf = MF8X8[qrem][pc] as f64;
                    let raw = (dct[i].abs() as f64) * mf / ((1u64 << qbits) as f64);
                    let err_keep = (raw - 1.0) * (raw - 1.0);
                    let err_zero = raw * raw;
                    d_zero += (err_zero - err_keep) * qstep_sq;
                }
            }
            if d_zero < lambda_q * (6.0 + 3.2 * f64::from(nz_cnt)) {
                q = [0i32; 64];
            }
        }
    }
    q
}

pub fn dequantize_8x8(q: &[i32; 64], qp: u8) -> [i32; 64] {
    let qper = (qp / 6) as i32;
    let qrem = (qp % 6) as usize;
    let mut out = [0i32; 64];
    for i in 0..64 {
        let pc = pos_class_8x8(i / 8, i % 8);
        let scaled = q[i] * V8X8[qrem][pc] * 16;
        out[i] = if qper >= 6 {
            scaled << (qper - 6)
        } else {
            (scaled + (1 << (5 - qper))) >> (6 - qper)
        };
    }
    out
}

pub fn dequantize_4x4(q: &[i32; 16], qp: u8) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let shift = qp_clamped / 6;
    let v16 = &V16[qp_clamped % 6];
    let mut dq = [0i32; 16];
    for i in 0..16 {
        dq[i] = (q[i] * v16[i]) << shift;
    }
    dq
}

/// Quantize Intra16x16 LumaDC Hadamard coefficients (ITU-T H.264 Section 8.5.10).
fn quantize_luma_dc_4x4(dc_had: &[i32; 16], qp: u8) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let qbits = 16 + (qp_clamped / 6);
    let mf = MF_TABLE[qp_clamped % 6][0];
    let f = (1i64 << qbits) / 3;
    let mut q = [0i32; 16];
    for i in 0..16 {
        let val = i64::from(dc_had[i]);
        let sign = if val < 0 { -1i64 } else { 1i64 };
        let mag = ((val.abs() * i64::from(mf)) + f) >> qbits;
        q[i] = (sign * mag).clamp(-2047, 2047) as i32;
    }
    q
}

/// Dequantize & inverse-Hadamard Intra16x16 LumaDC coefficients (ITU-T H.264 Section 8.5.10).
fn dequantize_luma_dc_4x4(dc_q: &[i32; 16], qp: u8) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let v = V_TABLE[qp_clamped % 6][0];
    let qp_div6 = qp_clamped / 6;
    let inv = inv_hadamard_4x4(dc_q);
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = if qp_div6 >= 2 {
            (inv[i] * v) << (qp_div6 - 2)
        } else {
            let r = 1 << (1 - qp_div6);
            (inv[i] * v + r) >> (2 - qp_div6)
        };
    }
    out
}

/// Forward 2x2 Hadamard + quantization for ChromaDC (ITU-T H.264 Section 8.5.11).
fn quantize_chroma_dc_2x2(cdc: &[i32; 4], qpc: u8, intra: bool) -> [i32; 4] {
    let h = [
        cdc[0] + cdc[1] + cdc[2] + cdc[3],
        cdc[0] - cdc[1] + cdc[2] - cdc[3],
        cdc[0] + cdc[1] - cdc[2] - cdc[3],
        cdc[0] - cdc[1] - cdc[2] + cdc[3],
    ];
    let qp_clamped = usize::from(qpc.min(51));
    let qbits = 16 + (qp_clamped / 6);
    let mf = MF_TABLE[qp_clamped % 6][0];
    let f = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mut q = [0i32; 4];
    for i in 0..4 {
        let val = i64::from(h[i]);
        let sign = if val < 0 { -1i64 } else { 1i64 };
        let mag = ((val.abs() * i64::from(mf)) + f) >> qbits;
        q[i] = (sign * mag).clamp(-2047, 2047) as i32;
    }
    q
}

/// Inverse 2x2 Hadamard + dequantization for ChromaDC (ITU-T H.264 Section 8.5.11).
fn dequantize_chroma_dc_2x2(cdc_q: &[i32; 4], qpc: u8) -> [i32; 4] {
    let ih = [
        cdc_q[0] + cdc_q[1] + cdc_q[2] + cdc_q[3],
        cdc_q[0] - cdc_q[1] + cdc_q[2] - cdc_q[3],
        cdc_q[0] + cdc_q[1] - cdc_q[2] - cdc_q[3],
        cdc_q[0] - cdc_q[1] - cdc_q[2] + cdc_q[3],
    ];
    let qp_clamped = usize::from(qpc.min(51));
    let v = V_TABLE[qp_clamped % 6][0];
    let shift = qp_clamped / 6;
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = ((ih[i] * v) << shift) >> 1;
    }
    out
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(2048),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code_num = u64::from(val) + 1;
        let bits = 64 - code_num.leading_zeros();
        for _ in 0..(bits - 1) {
            self.write_bit(false);
        }
        for i in (0..bits).rev() {
            self.write_bit(((code_num >> i) & 1) != 0);
        }
    }

    fn write_se(&mut self, val: i32) {
        let code_num = if val <= 0 {
            (-2 * i64::from(val)) as u32
        } else {
            (2 * i64::from(val) - 1) as u32
        };
        self.write_ue(code_num);
    }

    fn write_cabac_align_one_bits(&mut self) {
        while self.bits != 0 {
            self.write_bit(true);
        }
    }

    fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        while self.bits != 0 {
            self.write_bit(false);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        while self.bits != 0 {
            self.write_bit(false);
        }
        self.bytes
    }
}

fn rbsp_to_ebsp(nal_header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 16);
    out.push(nal_header);
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn ebsp_to_rbsp(nal: &[u8]) -> Result<Vec<u8>, String> {
    if nal.is_empty() {
        return Ok(Vec::new());
    }
    let body = &nal[1..];
    let mut out = Vec::new();
    out.try_reserve_exact(body.len()).map_err(|_| "Cannot allocate AVC payload")?;
    let mut zeros = 0u32;
    for &b in body {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    Ok(out)
}

/// Compute CAVLC neighbor context nC (ITU-T H.264 Section 9.2.1).
fn compute_nc(nz: &[u8], stride: usize, bx: usize, by: usize) -> i32 {
    let left = if bx > 0 { Some(i32::from(nz[by * stride + (bx - 1)])) } else { None };
    let top = if by > 0 { Some(i32::from(nz[(by - 1) * stride + bx])) } else { None };
    match (left, top) {
        (Some(a), Some(b)) => (a + b + 1) >> 1,
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 0,
    }
}

/// Spec-compliant CAVLC block writer (ITU-T H.264 Section 9.2):
/// - nc: neighbor non-zero count (-1 for ChromaDC 2x2, >= 0 for 4x4 luma/chroma blocks)
/// - coeffs: zigzag-ordered quantized coefficients (len 4, 15, or 16)
fn write_cavlc_block(bw: &mut BitWriter, nc: i32, coeffs: &[i32]) -> usize {
    let max_num = coeffs.len();
    let mut nz_positions = [0usize; 16];
    let mut total_coeffs = 0usize;
    for (idx, &c) in coeffs.iter().enumerate() {
        if c != 0 {
            nz_positions[total_coeffs] = idx;
            total_coeffs += 1;
        }
    }

    // Count trailing +/-1 coefficients (max 3)
    let mut trailing_ones = 0usize;
    for k in (0..total_coeffs).rev() {
        let pos = nz_positions[k];
        if coeffs[pos].abs() == 1 && trailing_ones < 3 {
            trailing_ones += 1;
        } else {
            break;
        }
    }

    // 1. coeff_token via ITU-T H.264 Table 9-5
    let ct_idx = total_coeffs * 4 + trailing_ones;
    if nc < 0 {
        debug_assert!(total_coeffs <= 4);
        let len = CHROMA_DC_COEFF_TOKEN_LEN[ct_idx];
        let bits = CHROMA_DC_COEFF_TOKEN_BITS[ct_idx];
        bw.write_bits(u32::from(bits), len);
    } else {
        let tbl = if nc < 2 {
            0
        } else if nc < 4 {
            1
        } else if nc < 8 {
            2
        } else {
            3
        };
        let len = COEFF_TOKEN_LEN[tbl][ct_idx];
        let bits = COEFF_TOKEN_BITS[tbl][ct_idx];
        bw.write_bits(u32::from(bits), len);
    }

    if total_coeffs == 0 {
        return 0;
    }

    // 2. Trailing ones sign flags (reverse scan order)
    for k in 0..trailing_ones {
        let pos = nz_positions[total_coeffs - 1 - k];
        bw.write_bit(coeffs[pos] < 0);
    }

    // 3. Remaining non-zero levels in reverse scan order with H.264 Section 9.2.2 escape coding
    let mut suffix_len: u8 = if total_coeffs > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for k in trailing_ones..total_coeffs {
        let pos = nz_positions[total_coeffs - 1 - k];
        let level = coeffs[pos];
        let mut level_code: u32 = if level > 0 {
            ((level as u32) << 1) - 2
        } else {
            (((-level) as u32) << 1) - 1
        };
        if k == trailing_ones && trailing_ones < 3 {
            level_code -= 2;
        }

        if suffix_len == 0 {
            if level_code < 14 {
                for _ in 0..level_code {
                    bw.write_bit(false);
                }
                bw.write_bit(true);
            } else if level_code < 30 {
                // Escape 1: level_prefix = 14, 4-bit level_suffix
                for _ in 0..14 {
                    bw.write_bit(false);
                }
                bw.write_bit(true);
                bw.write_bits(level_code - 14, 4);
            } else {
                // Escape 2: level_prefix = 15, 12-bit level_suffix
                let esc = (level_code - 30).min(4095);
                for _ in 0..15 {
                    bw.write_bit(false);
                }
                bw.write_bit(true);
                bw.write_bits(esc, 12);
            }
        } else {
            let prefix = level_code >> suffix_len;
            if prefix < 15 {
                for _ in 0..prefix {
                    bw.write_bit(false);
                }
                bw.write_bit(true);
                let mask = (1u32 << suffix_len) - 1;
                bw.write_bits(level_code & mask, suffix_len);
            } else {
                // Escape: level_prefix = 15, 12-bit level_suffix
                let esc = (level_code - (15u32 << suffix_len)).min(4095);
                for _ in 0..15 {
                    bw.write_bit(false);
                }
                bw.write_bit(true);
                bw.write_bits(esc, 12);
            }
        }

        if suffix_len == 0 {
            suffix_len = 1;
        }
        let thresh = 3i32 << (suffix_len - 1);
        if level.abs() > thresh && suffix_len < 6 {
            suffix_len += 1;
        }
    }

    // 4. total_zeros via ITU-T H.264 Tables 9-7, 9-8, 9-9
    let mut zeros_left = 0usize;
    if total_coeffs < max_num {
        let last_pos = nz_positions[total_coeffs - 1];
        let total_zeros = (last_pos + 1) - total_coeffs;
        if max_num == 4 {
            let len = CHROMA_DC_TOTAL_ZEROS_LEN[total_coeffs - 1][total_zeros];
            let bits = CHROMA_DC_TOTAL_ZEROS_BITS[total_coeffs - 1][total_zeros];
            bw.write_bits(u32::from(bits), len);
        } else {
            let len = TOTAL_ZEROS_LEN[total_coeffs - 1][total_zeros];
            let bits = TOTAL_ZEROS_BITS[total_coeffs - 1][total_zeros];
            bw.write_bits(u32::from(bits), len);
        }
        zeros_left = total_zeros;
    }

    // 5. run_before via ITU-T H.264 Table 9-10
    for i in (1..total_coeffs).rev() {
        if zeros_left == 0 {
            break;
        }
        let run = nz_positions[i] - nz_positions[i - 1] - 1;
        let row = zeros_left.min(7) - 1;
        let len = RUN_BEFORE_LEN[row][run];
        let bits = RUN_BEFORE_BITS[row][run];
        bw.write_bits(u32::from(bits), len);
        zeros_left -= run;
    }

    total_coeffs
}

/// Per-frame complexity measurement gathered during Pass 1 of a two-pass VBR encode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pass1FrameStat {
    pub frame_index: u64,
    pub pts_us: u64,
    pub is_keyframe: bool,
    pub spatial_complexity: f64,
    pub temporal_complexity: f64,
    pub combined_complexity: f64,
    pub scene_cut: bool,
}

/// Solved per-frame target allocation handed to Pass 2 of a two-pass VBR encode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPassFramePlan {
    pub frame_index: u64,
    pub force_keyframe: bool,
    pub target_bits: u64,
    pub planned_qp: u8,
    pub complexity: f64,
}

/// Measured summary of a completed one-pass or two-pass encode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPassTelemetry {
    pub passes_executed: u8,
    pub pass1_frames_analyzed: u64,
    pub quarter_res_analysis: bool,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub achieved_bitrate_kbps: u32,
    pub peak_1s_bitrate_kbps: u32,
    pub rate_control: RateControlMode,
}

/// Measure spatial luma complexity (mean local gradient energy + variance) on an 8-bit Y plane.
/// Uses `step = 2` for full-resolution fast scan or `step = 4` for quarter-resolution pass-1 analysis.
pub fn measure_spatial_complexity(y: &[u8], width: usize, height: usize, step: usize) -> f64 {
    if width < 4 || height < 4 || y.len() < width * height {
        return 1.0;
    }
    let s = step.max(1);
    let mut grad_sum = 0u64;
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    let mut cnt = 0u64;
    let mut py = 0usize;
    while py + s < height {
        let row = py * width;
        let next_row = (py + s) * width;
        let mut px = 0usize;
        while px + s < width {
            let p = y[row + px];
            let pr = y[row + px + s];
            let pd = y[next_row + px];
            grad_sum += u64::from(p.abs_diff(pr)) + u64::from(p.abs_diff(pd));
            let pv = u64::from(p);
            sum += pv;
            sum_sq += pv * pv;
            cnt += 1;
            px += s;
        }
        py += s;
    }
    if cnt == 0 {
        return 1.0;
    }
    let n = cnt as f64;
    let mean = (sum as f64) / n;
    let var = ((sum_sq as f64) / n - mean * mean).max(0.0);
    let mean_grad = (grad_sum as f64) / (2.0 * n);
    (mean_grad * 1.5 + var.sqrt() * 0.5).max(1.0)
}

/// Run Pass-1 complexity analysis on one source luma frame for two-pass VBR.
#[allow(clippy::too_many_arguments)]
pub fn analyze_frame_pass1(
    y: &[u8],
    prev_y: Option<&[u8]>,
    width: usize,
    height: usize,
    frame_index: u64,
    pts_us: u64,
    force_keyframe: bool,
    frames_since_idr: u32,
    keyframe_interval: u32,
    quarter_res: bool,
) -> Pass1FrameStat {
    let step = if quarter_res { 4 } else { 2 };
    let spatial = measure_spatial_complexity(y, width, height, step);
    let temporal = if let Some(prev) = prev_y {
        if prev.len() >= width * height && y.len() >= width * height {
            let mut sum = 0u64;
            let mut cnt = 0u64;
            let mut py = 0usize;
            while py < height {
                let off = py * width;
                let mut px = 0usize;
                while px < width {
                    sum += u64::from(y[off + px].abs_diff(prev[off + px]));
                    cnt += 1;
                    px += step;
                }
                py += step;
            }
            (sum as f64) / (cnt.max(1) as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let scene_cut = prev_y.is_some() && frames_since_idr >= 12 && temporal > 45.0;
    let is_keyframe = force_keyframe
        || prev_y.is_none()
        || scene_cut
        || frames_since_idr >= keyframe_interval.max(1);
    let combined = if is_keyframe {
        (spatial * 2.2 + 8.0).max(1.0)
    } else {
        (spatial * 0.45 + temporal * 1.65 + 2.0).max(1.0)
    };
    Pass1FrameStat {
        frame_index,
        pts_us,
        is_keyframe,
        spatial_complexity: spatial,
        temporal_complexity: temporal,
        combined_complexity: combined,
        scene_cut,
    }
}

/// Solve global optimal bit allocation across Pass-1 frame stats using x264-style
/// `qcomp = 0.6` complexity scaling with exact VBV / max-bitrate window projection.
pub fn solve_two_pass_plan(
    stats: &[Pass1FrameStat],
    fps: f64,
    target_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    buffer_size_kbps: Option<u32>,
    qp_min: u8,
    qp_max: u8,
) -> Vec<TwoPassFramePlan> {
    if stats.is_empty() {
        return Vec::new();
    }
    let fps_eff = fps.max(1.0);
    let target_kbps = f64::from(target_bitrate_kbps.max(1));
    let max_kbps = max_bitrate_kbps
        .map(|m| f64::from(m.max(target_bitrate_kbps)))
        .unwrap_or(target_kbps * 2.5);
    let buf_bits = f64::from(
        buffer_size_kbps
            .unwrap_or_else(|| (max_kbps.round() as u32).max(target_bitrate_kbps))
            .max(1),
    ) * 1000.0;
    let target_frame_bits = target_kbps * 1000.0 / fps_eff;
    let total_target_bits = target_frame_bits * (stats.len() as f64);
    let max_frame_bits_cap = (max_kbps * 1000.0 / fps_eff) * 2.0;
    let max_window_bits = max_kbps * 1000.0;
    let win_len = fps_eff.round().max(1.0) as usize;
    let qcomp = 0.60f64;

    let weights: Vec<f64> = stats
        .iter()
        .map(|s| {
            let kf_boost = if s.is_keyframe { 1.45 } else { 1.0 };
            s.combined_complexity.max(1.0).powf(qcomp) * kf_boost
        })
        .collect();
    let weight_sum: f64 = weights.iter().sum::<f64>().max(1.0);
    let mean_weight = weight_sum / (stats.len() as f64);

    // Simulate allocating bits with a global multiplier `scale` under VBV & 1-second max-bitrate limits.
    let simulate = |scale: f64| -> (Vec<f64>, f64) {
        let mut alloc = Vec::with_capacity(stats.len());
        let mut win: VecDeque<f64> = VecDeque::with_capacity(win_len + 1);
        let mut win_sum = 0.0f64;
        let mut vbv_fill = buf_bits * 0.5;
        let drain_per_frame = max_kbps * 1000.0 / fps_eff;
        let mut total = 0.0f64;
        for &w in &weights {
            let desired = (scale * w).clamp(target_frame_bits * 0.15, max_frame_bits_cap);
            let win_headroom = (max_window_bits - win_sum).max(target_frame_bits * 0.25);
            let vbv_headroom = (buf_bits - vbv_fill + drain_per_frame).max(target_frame_bits * 0.25);
            let bits = desired.min(win_headroom).min(vbv_headroom);
            alloc.push(bits);
            total += bits;
            win.push_back(bits);
            win_sum += bits;
            if win.len() > win_len {
                if let Some(old) = win.pop_front() {
                    win_sum -= old;
                }
            }
            vbv_fill = (vbv_fill + bits - drain_per_frame).clamp(0.0, buf_bits);
        }
        (alloc, total)
    };

    // Bisection search for global scale matching total_target_bits within VBV constraints.
    let base_scale = total_target_bits / weight_sum;
    let mut lo = base_scale * 0.1;
    let mut hi = base_scale * 6.0;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let (_, sum) = simulate(mid);
        if sum < total_target_bits {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (alloc_bits, _) = simulate(0.5 * (lo + hi));

    // Base QP estimate from target bitrate.
    let base_qp: f64 = if target_bitrate_kbps >= 20_000 {
        14.0
    } else if target_bitrate_kbps >= 10_000 {
        17.0
    } else if target_bitrate_kbps >= 5_000 {
        20.0
    } else if target_bitrate_kbps >= 2_000 {
        24.0
    } else if target_bitrate_kbps >= 800 {
        28.0
    } else {
        32.0
    };
    let qlo = qp_min.min(51);
    let qhi = qp_max.clamp(qlo, 51);

    stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let bits = alloc_bits[i].max(64.0);
            let rel_complexity = (weights[i] / mean_weight.max(1e-6)).clamp(0.25, 4.0);
            let rel_bits = (bits / target_frame_bits.max(1.0)).clamp(0.25, 4.0);
            // Higher complexity needing more bits than allocated raises QP; generous bit allocation lowers QP.
            let q_adj = 6.0 * (rel_complexity / rel_bits).log2();
            let kf_off = if s.is_keyframe { -2.0 } else { 0.0 };
            let planned_qp = (base_qp + q_adj + kf_off)
                .round()
                .clamp(f64::from(qlo), f64::from(qhi)) as u8;
            TwoPassFramePlan {
                frame_index: s.frame_index,
                force_keyframe: s.is_keyframe,
                target_bits: bits.round() as u64,
                planned_qp,
                complexity: s.combined_complexity,
            }
        })
        .collect()
}

/// VBV-style rate controller supporting VBR 1-pass (with 1-second sliding-window
/// max-bitrate ceiling), VBR 2-pass (Pass-1 global complexity plan + Pass-2 closed-loop
/// tracking), CBR, ABR, true psychovisual CRF, fixed-QP CQP, and true QP=0 lossless.
#[derive(Debug, Clone)]
pub struct RateController {
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub fps: u32,
    pub mode: RateControlMode,
    pub qp_min: u8,
    pub qp_max: u8,
    pub current_qp: u8,
    pub zero_latency: bool,
    avg_qp_f64: f64,
    abr_complexity_ewma: f64,
    vbv_buffer_bits: i64,
    vbv_max_bits: i64,
    peak_vbv_bits: i64,
    peak_vbv_max_bits: i64,
    /// Trailing 1-second sliding window of actual encoded frames `(duration_us, actual_bytes)`.
    window_frames: VecDeque<(u64, u64)>,
    window_us: u64,
    window_bytes: u64,
    total_bits: u64,
    total_frames: u64,
    pass2_plan: Vec<Pass2FramePlan>,
    pass2_cursor: usize,
    pass2_planned_bits: u64,
    /// Exponentially smoothed complexity reference for true CRF rate-factor adaptation.
    crf_ref_complexity: f64,
    /// Most recently computed frame QP (used for CRF / 2-pass telemetry inspection).
    last_selected_qp: u8,
    /// Sliding 1-second window of encoded frame bit counts for peak bitrate telemetry.
    window_bits: VecDeque<u64>,
    window_bits_sum: u64,
    pub peak_window_kbps: u32,
    /// Optional Pass-1 solved global bit-allocation plan for VBR 2-pass.
    two_pass_plan: Vec<TwoPassFramePlan>,
    two_pass_cursor: usize,
    planned_bits_so_far: u64,
}

impl RateController {
    pub fn new(target_bitrate_kbps: u32, fps: u32) -> Self {
        Self::with_mode(target_bitrate_kbps, None, fps, RateControlMode::Vbr, 4, 46)
    }

    pub fn with_mode(
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        fps: u32,
        mode: RateControlMode,
        qp_min: u8,
        qp_max: u8,
    ) -> Self {
        Self::with_options(
            target_bitrate_kbps,
            max_bitrate_kbps,
            fps,
            mode,
            qp_min,
            qp_max,
            false,
        )
    }

    pub fn with_options(
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        fps: u32,
        mode: RateControlMode,
        qp_min: u8,
        qp_max: u8,
        zero_latency: bool,
    ) -> Self {
        // The configured bitrate passes through: the 200 kbps floor was
        // artificial and silently rewrote every lower choice.
        let kbps = target_bitrate_kbps;
        let f = fps.max(1);
        let qmin = if mode == RateControlMode::Lossless { 0 } else { qp_min.min(51) };
        let qmax = if mode == RateControlMode::Lossless { 0 } else { qp_max.clamp(qmin, 51) };
        let vbv_max = if zero_latency {
            (i64::from(kbps) * 500).max(1000) // 0.5-second low-latency VBV window
        } else {
            match mode {
                RateControlMode::Cbr => i64::from(kbps) * 1000, // 1.0-second CBR VBV window
                RateControlMode::Abr => i64::from(kbps) * 6000, // 6.0-second ABR smoothing horizon
                _ => i64::from(max_bitrate_kbps.unwrap_or(kbps).max(kbps)) * 4000, // 4.0-second VBR VBV window
            }
        };
        let peak_max = max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| i64::from(m) * 1000)
            .unwrap_or(0);
        let initial_qp = match mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => qp.min(51),
            RateControlMode::Crf { crf } => crf.clamp(qmin, qmax),
            _ => {
                let raw = if kbps >= 20_000 {
                    12
                } else if kbps >= 10_000 {
                    16
                } else if kbps >= 5_000 {
                    19
                } else if kbps >= 2_000 {
                    24
                } else {
                    28
                };
                raw.clamp(qmin, qmax)
            }
        };
        Self {
            target_bitrate_kbps: kbps,
            max_bitrate_kbps,
            fps: f,
            mode,
            qp_min: qmin,
            qp_max: qmax,
            current_qp: initial_qp,
            zero_latency,
            avg_qp_f64: f64::from(initial_qp),
            abr_complexity_ewma: 18.0,
            vbv_buffer_bits: vbv_max / 2,
            vbv_max_bits: vbv_max,
            peak_vbv_bits: peak_max / 4,
            peak_vbv_max_bits: peak_max,
            window_frames: VecDeque::with_capacity(f as usize + 2),
            window_us: 0,
            window_bytes: 0,
            total_bits: 0,
            total_frames: 0,
            pass2_plan: Vec::new(),
            pass2_cursor: 0,
            pass2_planned_bits: 0,
            crf_ref_complexity: 24.0,
            last_selected_qp: initial_qp,
            window_bits: VecDeque::with_capacity(f as usize + 1),
            window_bits_sum: 0,
            peak_window_kbps: 0,
            two_pass_plan: Vec::new(),
            two_pass_cursor: 0,
            planned_bits_so_far: 0,
        }
    }

    /// Maximum allowed encoded bytes over any trailing 1-second sliding window.
    pub fn max_window_bytes(&self) -> Option<u64> {
        self.max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| (u64::from(m) * 1_000) / 8)
    }

    /// Total actual encoded bytes currently inside the trailing 1-second sliding window.
    pub fn trailing_window_bytes(&self) -> u64 {
        self.window_bytes
    }

    /// Sum of actual encoded bytes of prior frames that remain inside the trailing
    /// 1-second sliding window once a new frame of duration `next_dur_us` is appended.
    pub fn trailing_window_bytes_for_next(&self, next_dur_us: u64) -> u64 {
        let dur = next_dur_us.max(1);
        let max_prev = (self.fps.max(1) as usize).saturating_sub(1);
        let mut kept_us = self.window_us;
        let mut kept_bytes = self.window_bytes;
        let mut kept_count = self.window_frames.len();
        for &(f_dur, f_bytes) in &self.window_frames {
            if kept_count <= max_prev && kept_us.saturating_add(dur) <= 1_000_000 {
                break;
            }
            kept_us = kept_us.saturating_sub(f_dur);
            kept_bytes = kept_bytes.saturating_sub(f_bytes);
            kept_count = kept_count.saturating_sub(1);
        }
        kept_bytes
    }

    /// Maximum bytes the next encoded frame may occupy without pushing the trailing
    /// 1-second sliding window over `max_bitrate_kbps`.
    pub fn allowed_next_frame_bytes(&self, next_dur_us: u64) -> Option<u64> {
        let max_bytes = self.max_window_bytes()?;
        let kept = self.trailing_window_bytes_for_next(next_dur_us);
        Some(max_bytes.saturating_sub(kept))
    }

    /// Paced per-frame byte budget inside the active 1-second sliding window so
    /// early frames cannot exhaust the trailing-window ceiling and starve later
    /// frames in the same 1-second interval.
    pub fn paced_next_frame_bytes(&self, next_dur_us: u64, is_idr: bool) -> Option<u64> {
        let max_bytes = self.max_window_bytes()?;
        let hard_cap = self.allowed_next_frame_bytes(next_dur_us)?;
        let fps = u64::from(self.fps.max(1));
        let avg = (max_bytes / fps).max(1);
        let (num, den) = if is_idr { (3u64, 1u64) } else { (3u64, 2u64) };
        let single_frame_ceiling = (avg.saturating_mul(num) / den).max(256);
        let remaining_slots = if self.window_frames.len() < fps as usize {
            (fps as usize - self.window_frames.len()) as u64
        } else if is_idr {
            1
        } else {
            2
        };
        let smooth_share = hard_cap
            .saturating_mul(num)
            / (remaining_slots.saturating_mul(den) + num.saturating_sub(den)).max(1);
        Some(smooth_share.min(single_frame_ceiling).min(hard_cap))
    }

    /// Install a global Pass-2 allocation schedule computed from Pass-1 analysis.
    pub fn set_pass2_plan(&mut self, plan: Vec<Pass2FramePlan>) {
        self.pass2_plan = plan;
        self.pass2_cursor = 0;
        self.pass2_planned_bits = 0;
    }

    pub fn has_pass2_plan(&self) -> bool {
        !self.pass2_plan.is_empty()
    }

    pub fn set_two_pass_plan(&mut self, plan: Vec<TwoPassFramePlan>) {
        self.two_pass_plan = plan;
        self.two_pass_cursor = 0;
        self.planned_bits_so_far = 0;
        if !self.two_pass_plan.is_empty() {
            self.mode = RateControlMode::Vbr2Pass;
            self.current_qp = self.two_pass_plan[0].planned_qp;
        }
    }

    pub fn has_two_pass_plan(&self) -> bool {
        !self.two_pass_plan.is_empty()
    }

    pub fn two_pass_plan_len(&self) -> usize {
        self.two_pass_plan.len()
    }

    pub fn next_planned_keyframe(&self) -> Option<bool> {
        self.two_pass_plan
            .get(self.two_pass_cursor)
            .map(|p| p.force_keyframe)
    }

    pub fn last_selected_qp(&self) -> u8 {
        self.last_selected_qp
    }

    pub fn select_qp(&self, is_idr: bool) -> u8 {
        match self.mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => {
                if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
                }
            }
            RateControlMode::Crf { crf } => {
                if is_idr {
                    crf.saturating_sub(2).max(self.qp_min)
                } else {
                    crf.clamp(self.qp_min, self.qp_max)
                }
            }
            RateControlMode::Vbr2Pass => {
                let base = self
                    .two_pass_plan
                    .get(self.two_pass_cursor)
                    .map(|p| p.planned_qp)
                    .unwrap_or(self.current_qp);
                if is_idr {
                    base.saturating_sub(2).max(self.qp_min)
                } else {
                    base.clamp(self.qp_min, self.qp_max)
                }
            }
            _ => {
                if is_idr {
                    self.current_qp.saturating_sub(2).max(self.qp_min)
                } else {
                    self.current_qp.clamp(self.qp_min, self.qp_max)
                }
            }
        }
    }

    /// Select slice QP for the current picture using measured frame complexity,
    /// active Pass-2 plan (when multipass), and optional `max_bitrate_kbps`
    /// trailing 1-second sliding-window peak-rate protection.
    pub fn select_qp_for_frame(&mut self, is_idr: bool, complexity: f64) -> u8 {
        if self.mode == RateControlMode::Lossless {
            self.current_qp = 0;
            self.last_selected_qp = 0;
            return 0;
        }
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        let window_boost = if let Some(max_bytes) = self.max_window_bytes() {
            let kept = self.trailing_window_bytes_for_next(default_dur_us);
            let fill_pct = (kept.saturating_mul(100)) / max_bytes.max(1);
            if fill_pct >= 92 {
                10i32
            } else if fill_pct >= 82 {
                6i32
            } else if fill_pct >= 70 {
                3i32
            } else if fill_pct >= 55 {
                1i32
            } else {
                0i32
            }
        } else {
            0i32
        };
        let vbv_peak_boost = if self.peak_vbv_max_bits > 0 {
            let peak_fill = (self.peak_vbv_bits * 100) / self.peak_vbv_max_bits.max(1);
            if peak_fill >= 90 {
                4i32
            } else if peak_fill >= 75 {
                2i32
            } else if peak_fill >= 60 {
                1i32
            } else {
                0i32
            }
        } else {
            0i32
        };
        let peak_boost = window_boost.max(vbv_peak_boost);

        if let Some(plan) = self.pass2_plan.get(self.pass2_cursor).copied() {
            let err_dqp = if self.pass2_planned_bits > 0 {
                let drift = (self.total_bits as f64) / (self.pass2_planned_bits as f64);
                if drift > 1.15 {
                    2
                } else if drift > 1.05 {
                    1
                } else if drift < 0.85 {
                    -2
                } else if drift < 0.95 {
                    -1
                } else {
                    0
                }
            } else {
                0
            };
            let qp = (i32::from(plan.planned_qp) + err_dqp + peak_boost)
                .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
            self.current_qp = qp;
            let chosen = if is_idr {
                qp.saturating_sub(1).max(self.qp_min)
            } else {
                qp
            };
            self.last_selected_qp = chosen;
            return chosen;
        }

        let qp = match self.mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => {
                if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
                }
            }
            RateControlMode::Crf { crf } => {
                // Perceptual CRF curve (qcomp = 0.60): calmer/low-motion frames
                // get finer quantization, while high-complexity / high-motion
                // frames absorb slightly coarser QP where masking hides error.
                let qcomp = 0.60f64;
                let ref_complexity = 18.0f64;
                let c = complexity.clamp(2.0, 140.0);
                let delta = ((1.0 - qcomp) * 6.0 * (c / ref_complexity).log2())
                    .round()
                    .clamp(-4.0, 6.0) as i32;
                let idr_bias = if is_idr { -2 } else { 0 };
                let qp = (i32::from(crf) + delta + idr_bias + peak_boost)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
                self.current_qp = qp;
                qp
            }
            RateControlMode::Abr => {
                // Genuine single-pass Average Bitrate (ABR): combines complexity-weighted
                // per-frame QP adaptation (qcomp = 0.60 against EWMA complexity) with
                // cumulative long-horizon average-bitrate convergence feedback.
                let c = complexity.clamp(2.0, 140.0);
                if self.total_frames == 0 {
                    self.abr_complexity_ewma = c;
                } else {
                    self.abr_complexity_ewma = self.abr_complexity_ewma * 0.90 + c * 0.10;
                }
                let c_ratio = (c / self.abr_complexity_ewma.max(1.0)).clamp(0.45, 2.25);
                let comp_delta = (0.40 * 6.0 * c_ratio.log2()).round().clamp(-3.0, 4.0) as i32;
                let target_frame_bits =
                    (f64::from(self.target_bitrate_kbps.max(1)) * 1_000.0) / f64::from(self.fps.max(1));
                let abr_feedback = if self.total_frames >= 1 {
                    let expected_bits = (self.total_frames as f64) * target_frame_bits;
                    let ratio = (self.total_bits.max(1) as f64) / expected_bits.max(1.0);
                    (6.0 * ratio.log2() * 0.70).round().clamp(-6.0, 8.0) as i32
                } else {
                    0
                };
                let idr_bias = if is_idr { -2 } else { 0 };
                let qp = (self.avg_qp_f64.round() as i32
                    + comp_delta
                    + abr_feedback
                    + idr_bias
                    + peak_boost)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
                self.current_qp = qp;
                qp
            }
            RateControlMode::Vbr2Pass => {
                let planned = self.two_pass_plan.get(self.two_pass_cursor).copied();
                let base_qp = planned.map(|p| p.planned_qp).unwrap_or(self.current_qp);
                let mut adj = 0i32;
                if self.planned_bits_so_far > 0 && self.total_bits > 0 {
                    let drift = (self.total_bits as f64) / (self.planned_bits_so_far as f64);
                    if drift > 1.25 {
                        adj += 3;
                    } else if drift > 1.08 {
                        adj += 1;
                    } else if drift < 0.78 {
                        adj -= 3;
                    } else if drift < 0.92 {
                        adj -= 1;
                    }
                }
                let kf_off = if is_idr { -2 } else { 0 };
                (i32::from(base_qp) + adj + kf_off + peak_boost)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            RateControlMode::Cbr | RateControlMode::Vbr => {
                let base = (i32::from(self.current_qp) + peak_boost)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
                if is_idr {
                    base.saturating_sub(2).max(self.qp_min)
                } else {
                    base
                }
            }
        };
        self.last_selected_qp = qp;
        qp
    }

    /// Select QP for a specific picture using measured spatial and temporal complexity.
    ///
    /// - `Lossless`: strictly QP = 0 (transform bypass).
    /// - `Cqp`: fixed constant quantizer (ignores scene/motion complexity).
    /// - `Crf`: true psychovisual Constant Rate Factor (`qcomp = 0.6` complexity/motion
    ///   adaptation + optional constrained-CRF `max_bitrate_kbps` VBV ceiling).
    /// - `Abr`: cumulative average-bitrate convergence with EWMA complexity adaptation.
    /// - `Vbr2Pass`: uses the solved Pass-1 global frame plan plus closed-loop cumulative
    ///   rate tracking and max-bitrate VBV protection.
    /// - `Vbr` / `Cbr`: single-pass causal VBV rate control with max-bitrate enforcement.
    pub fn select_qp_for_picture(
        &mut self,
        is_idr: bool,
        spatial_complexity: f64,
        temporal_mad: f64,
    ) -> u8 {
        if self.mode == RateControlMode::Lossless {
            self.current_qp = 0;
            self.last_selected_qp = 0;
            return 0;
        }
        if self.mode == RateControlMode::Abr {
            let combined = (spatial_complexity * 0.7 + temporal_mad * 1.1).clamp(2.0, 140.0);
            return self.select_qp_for_frame(is_idr, combined);
        }
        let qp = match self.mode {
            RateControlMode::Lossless | RateControlMode::Abr => 0,
            RateControlMode::Cqp { qp } => {
                if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
                }
            }
            RateControlMode::Crf { crf } => {
                // True x264-style CRF: combine spatial detail complexity and temporal motion
                // masking. Fast motion increases QP (temporal masking hides quantization noise),
                // while calm/static scenes receive lower QP to preserve fine detail.
                let frame_complexity = (spatial_complexity * (1.0 + 0.08 * temporal_mad)).max(1.0);
                if self.total_frames == 0 {
                    self.crf_ref_complexity = frame_complexity.clamp(8.0, 64.0);
                } else {
                    self.crf_ref_complexity =
                        self.crf_ref_complexity * 0.90 + frame_complexity * 0.10;
                }
                let qcomp = 0.60f64;
                let ratio = (frame_complexity / self.crf_ref_complexity.max(1.0)).clamp(0.25, 6.0);
                let complexity_delta = 6.0 * (1.0 - qcomp) * ratio.log2();
                // Additional temporal motion masking shift on high-motion P-frames.
                let motion_delta = if is_idr {
                    -2.0
                } else {
                    ((temporal_mad - 6.0) * 0.16).clamp(-2.0, 6.0)
                };
                // Constrained-CRF VBV guard when max_bitrate_kbps is explicitly set.
                let vbv_boost = self.max_bitrate_qp_boost();
                let target = f64::from(crf) + complexity_delta + motion_delta + f64::from(vbv_boost);
                target
                    .round()
                    .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as u8
            }
            RateControlMode::Vbr2Pass => {
                let planned = self.two_pass_plan.get(self.two_pass_cursor).copied();
                let base_qp = planned.map(|p| p.planned_qp).unwrap_or(self.current_qp);
                let mut adj = 0i32;
                if self.planned_bits_so_far > 0 && self.total_bits > 0 {
                    let drift = (self.total_bits as f64) / (self.planned_bits_so_far as f64);
                    if drift > 1.25 {
                        adj += 3;
                    } else if drift > 1.08 {
                        adj += 1;
                    } else if drift < 0.78 {
                        adj -= 3;
                    } else if drift < 0.92 {
                        adj -= 1;
                    }
                }
                adj += self.max_bitrate_qp_boost();
                let kf_off = if is_idr { -2 } else { 0 };
                (i32::from(base_qp) + adj + kf_off)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            RateControlMode::Vbr | RateControlMode::Cbr => {
                let vbv_boost = self.max_bitrate_qp_boost();
                let base = if is_idr {
                    i32::from(self.current_qp) - 2
                } else {
                    i32::from(self.current_qp)
                };
                (base + vbv_boost).clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
        };
        self.last_selected_qp = qp;
        qp
    }

    /// Upward QP pressure when the 1-second sliding bitrate window approaches or exceeds `max_bitrate_kbps`.
    fn max_bitrate_qp_boost(&self) -> i32 {
        let Some(max_bytes) = self.max_window_bytes() else {
            return 0;
        };
        if self.window_frames.is_empty() && self.window_bits.is_empty() {
            return 0;
        }
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        let kept_bytes = self.trailing_window_bytes_for_next(default_dur_us);
        let byte_fill = (kept_bytes.saturating_mul(100)) / max_bytes.max(1);
        let byte_boost = if byte_fill >= 92 {
            10
        } else if byte_fill >= 82 {
            6
        } else if byte_fill >= 70 {
            3
        } else if byte_fill >= 55 {
            1
        } else {
            0
        };
        let max_win_bits = max_bytes.saturating_mul(8);
        let ratio = (self.window_bits_sum as f64) / (max_win_bits.max(1) as f64);
        let bit_boost = if ratio >= 1.10 {
            6
        } else if ratio >= 0.95 {
            4
        } else if ratio >= 0.85 {
            2
        } else {
            0
        };
        byte_boost.max(bit_boost)
    }

    pub fn update_after_frame(&mut self, frame_bits: u64) {
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        self.update_after_frame_with_duration(frame_bits.div_ceil(8), default_dur_us);
    }

    /// Record actual encoded frame bytes and duration into the trailing 1-second
    /// sliding window and update rate-control feedback state.
    pub fn update_after_frame_with_duration(&mut self, frame_bytes: u64, frame_dur_us: u64) {
        let frame_bits = frame_bytes.saturating_mul(8);
        let dur_us = frame_dur_us.max(1);
        self.total_bits = self.total_bits.saturating_add(frame_bits);
        self.total_frames += 1;

        // Maintain exact trailing 1-second sliding window of actual encoded bytes.
        let max_len = self.fps.max(1) as usize;
        while !self.window_frames.is_empty()
            && (self.window_frames.len() >= max_len
                || self.window_us.saturating_add(dur_us) > 1_000_000)
        {
            if let Some((old_dur, old_bytes)) = self.window_frames.pop_front() {
                self.window_us = self.window_us.saturating_sub(old_dur);
                self.window_bytes = self.window_bytes.saturating_sub(old_bytes);
            }
        }
        self.window_frames.push_back((dur_us, frame_bytes));
        self.window_us = self.window_us.saturating_add(dur_us);
        self.window_bytes = self.window_bytes.saturating_add(frame_bytes);

        // Track 1-second sliding bitrate window for peak telemetry.
        self.window_bits.push_back(frame_bits);
        self.window_bits_sum = self.window_bits_sum.saturating_add(frame_bits);
        if self.window_bits.len() > max_len {
            if let Some(old) = self.window_bits.pop_front() {
                self.window_bits_sum = self.window_bits_sum.saturating_sub(old);
            }
        }
        let win_kbps = if self.window_bits.len() == max_len {
            (self.window_bits_sum / 1000) as u32
        } else {
            let scaled = (self.window_bits_sum * u64::from(self.fps.max(1)))
                / (self.window_bits.len().max(1) as u64);
            (scaled / 1000) as u32
        };
        if win_kbps > self.peak_window_kbps {
            self.peak_window_kbps = win_kbps;
        }

        if let Some(plan) = self.pass2_plan.get(self.pass2_cursor) {
            self.pass2_planned_bits = self.pass2_planned_bits.saturating_add(plan.target_bits);
            self.pass2_cursor += 1;
        }
        if matches!(self.mode, RateControlMode::Vbr2Pass) {
            if let Some(plan) = self.two_pass_plan.get(self.two_pass_cursor) {
                self.planned_bits_so_far = self.planned_bits_so_far.saturating_add(plan.target_bits);
                self.two_pass_cursor += 1;
            }
        }
        if let Some(max_kbps) = self.max_bitrate_kbps.filter(|&m| m > 0) {
            let max_frame_bits = (i64::from(max_kbps) * 1000) / i64::from(self.fps.max(1));
            self.peak_vbv_bits = (self.peak_vbv_bits + frame_bits as i64 - max_frame_bits)
                .clamp(0, self.peak_vbv_max_bits);
        }
        if matches!(
            self.mode,
            RateControlMode::Cqp { .. } | RateControlMode::Crf { .. } | RateControlMode::Lossless
        ) {
            return;
        }

        let target_frame_bits = (i64::from(self.target_bitrate_kbps) * 1000) / i64::from(self.fps);
        self.vbv_buffer_bits = (self.vbv_buffer_bits + frame_bits as i64 - target_frame_bits)
            .clamp(0, self.vbv_max_bits);

        let ratio = (frame_bits as f64) / (target_frame_bits.max(1) as f64);
        if self.mode == RateControlMode::Abr {
            // Smooth cumulative ABR baseline QP anchor toward achieving target_bitrate_kbps.
            let expected_bits = (self.total_frames as f64) * (target_frame_bits.max(1) as f64);
            let cum_ratio = (self.total_bits.max(1) as f64) / expected_bits.max(1.0);
            let step = (1.5 * cum_ratio.log2()).clamp(-1.0, 1.0);
            self.avg_qp_f64 = (self.avg_qp_f64 * 0.90 + f64::from(self.current_qp) * 0.10 + step)
                .clamp(f64::from(self.qp_min), f64::from(self.qp_max));
            self.current_qp = self
                .avg_qp_f64
                .round()
                .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as u8;
            return;
        }

        // Smooth VBR/CBR controller with anti-windup + max_bitrate_kbps ceiling enforcement.
        let fill_pct = (self.vbv_buffer_bits * 100) / self.vbv_max_bits.max(1);
        let avg_ratio = if self.total_frames > 4 {
            let avg_b = (self.total_bits as f64) / (self.total_frames as f64);
            avg_b / (target_frame_bits.max(1) as f64)
        } else {
            ratio
        };
        if (0.30..=3.0).contains(&ratio) {
            self.avg_qp_f64 = self.avg_qp_f64 * 0.92 + f64::from(self.current_qp) * 0.08;
        }
        let mut dqp = 0i32;
        if let Some(max_kbps) = self.max_bitrate_kbps {
            if max_kbps > 0 && win_kbps > max_kbps {
                dqp = 3;
            } else if max_kbps > 0 && win_kbps * 100 > max_kbps * 90 {
                dqp = 2;
            }
        }
        if dqp == 0 && self.peak_vbv_max_bits > 0 && self.peak_vbv_bits * 100 >= self.peak_vbv_max_bits * 75 {
            dqp = 2;
        }
        if dqp == 0 {
            if fill_pct > 92 && ratio > 1.50 {
                dqp = 2;
            } else if fill_pct > 62 && (ratio > 1.05 || avg_ratio > 1.04) {
                dqp = 1;
            } else if fill_pct < 12 && ratio < 0.70 && ratio >= 0.25 {
                dqp = -1;
            } else if fill_pct < 38 && ratio < 0.95 && ratio >= 0.25 {
                dqp = -1;
            } else if fill_pct < 20 && avg_ratio < 0.88 {
                dqp = -1;
            }
        }
        let soft_lo = ((self.avg_qp_f64 - 5.0).round() as i32).max(i32::from(self.qp_min));
        let soft_hi = ((self.avg_qp_f64 + 8.0).round() as i32).min(i32::from(self.qp_max));
        let next_qp = (i32::from(self.current_qp) + dqp).clamp(soft_lo, soft_hi);
        self.current_qp = next_qp as u8;
    }

    pub fn average_bitrate_kbps(&self) -> u32 {
        if self.total_frames == 0 {
            return 0;
        }
        let bits_per_sec = (self.total_bits * u64::from(self.fps)) / self.total_frames;
        (bits_per_sec / 1000) as u32
    }
}

#[derive(Debug, Clone)]
pub struct CompressedFrame {
    pub avcc_sample: Vec<u8>,
    pub keyframe: bool,
    pub qp_used: u8,
    pub pts_us: u64,
    pub skipped_macroblocks: usize,
    pub intra_macroblocks: usize,
    pub inter_macroblocks: usize,
    pub raw_yuv_bytes: usize,
    /// How many frames after the moment it is decoded the picture is shown.
    ///
    /// A picture that waited for a later picture is shown after it was
    /// decoded, so the number is negative for the pictures that come first
    /// in the order they are shown.
    pub composition_offset_frames: i32,
}

/// Owned H.264/AVC Baseline Profile encoder with real Intra/Inter prediction,
/// 4x4 integer DCT, quantization, spec-compliant CAVLC, local reconstruction,
/// and configurable VBR/CBR/CQP rate control.
/// Per-slice scratch buffers for the parallel CABAC picture encoder.
///
/// Each worker slice owns its reconstructed pixels for the macroblock rows it
/// codes and the coding state for those rows, so slices never share mutable
/// state. The buffers are kept between pictures and only the rows of the slice
/// are cleared before each picture.
struct SliceScratch {
    recon_y: Vec<u8>,
    recon_u: Vec<u8>,
    recon_v: Vec<u8>,
    nz_luma: Vec<u8>,
    nz_u: Vec<u8>,
    nz_v: Vec<u8>,
    mb_mvs: Vec<(i32, i32)>,
    mb_refs: Vec<i8>,
    mb_is_intra: Vec<bool>,
    mb_is_8x8: Vec<bool>,
    mb_qps: Vec<u8>,
    frame_mvs: Vec<(i32, i32)>,
    st: CabacSliceState,
    nal: Vec<u8>,
    row_lo: usize,
    row_hi: usize,
    skipped: usize,
    intra: usize,
    inter: usize,
}

impl SliceScratch {
    fn new(w: usize, h: usize, mb_w: usize, mb_h: usize) -> Self {
        let total = mb_w * mb_h;
        Self {
            recon_y: vec![128u8; w * h],
            recon_u: vec![128u8; (w / 2) * (h / 2)],
            recon_v: vec![128u8; (w / 2) * (h / 2)],
            nz_luma: vec![0u8; mb_w * 4 * mb_h * 4],
            nz_u: vec![0u8; mb_w * 2 * mb_h * 2],
            nz_v: vec![0u8; mb_w * 2 * mb_h * 2],
            mb_mvs: vec![(0i32, 0i32); total],
            mb_refs: vec![0i8; total],
            mb_is_intra: vec![false; total],
            mb_is_8x8: vec![false; total],
            mb_qps: vec![0u8; total],
            frame_mvs: vec![(0i32, 0i32); total],
            st: CabacSliceState::new(mb_w, mb_h),
            nal: Vec::new(),
            row_lo: 0,
            row_hi: 0,
            skipped: 0,
            intra: 0,
            inter: 0,
        }
    }

    /// Clear the coding state and counters of the macroblock rows this slice codes.
    fn prepare(&mut self, row_lo: usize, row_hi: usize, mb_w: usize, qp: u8, is_idr: bool) {
        self.row_lo = row_lo;
        self.row_hi = row_hi;
        self.nal.clear();
        self.skipped = 0;
        self.intra = 0;
        self.inter = 0;
        let m0 = row_lo * mb_w;
        let m1 = row_hi * mb_w;
        self.mb_mvs[m0..m1].fill((0, 0));
        self.mb_refs[m0..m1].fill(if is_idr { -1 } else { 0 });
        self.mb_is_intra[m0..m1].fill(is_idr);
        self.mb_is_8x8[m0..m1].fill(false);
        self.mb_qps[m0..m1].fill(qp);
        self.frame_mvs[m0..m1].fill((0, 0));
        let w4 = mb_w * 4;
        let r0 = row_lo * 4;
        let r1 = row_hi * 4;
        self.nz_luma[r0 * w4..r1 * w4].fill(0);
        let w2 = mb_w * 2;
        let c0 = row_lo * 2;
        let c1 = row_hi * 2;
        self.nz_u[c0 * w2..c1 * w2].fill(0);
        self.nz_v[c0 * w2..c1 * w2].fill(0);
        let st = &mut self.st;
        st.slice_top = row_lo;
        st.prev_qp_delta_nz = false;
        st.mb_skipped[m0..m1].fill(false);
        st.mb_is_i4x4[m0..m1].fill(false);
        st.mb_is_intra[m0..m1].fill(is_idr);
        st.mb_chroma_mode_nz[m0..m1].fill(false);
        st.mb_transform_8x8[m0..m1].fill(false);
        st.mb_mvd[m0..m1].fill((0, 0));
        st.mb_pred_list[m0..m1].fill(-1);
        st.mb_cbp_luma[m0..m1].fill(0);
        st.mb_cbp_chroma[m0..m1].fill(0);
        st.cbf_luma_dc[m0..m1].fill(0);
        st.cbf_chroma_dc_u[m0..m1].fill(0);
        st.cbf_chroma_dc_v[m0..m1].fill(0);
        st.cbf_luma_4x4[r0 * w4..r1 * w4].fill(0);
        st.cbf_chroma_ac_u[c0 * w2..c1 * w2].fill(0);
        st.cbf_chroma_ac_v[c0 * w2..c1 * w2].fill(0);
    }
}

pub struct RealH264Encoder {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub config: H264EncoderConfig,
    pub rate_ctrl: RateController,
    /// The thread count for the multi-reference motion vector tracking.
    /// compute.threads decides it; the default is the measured core count
    /// and no ceiling clamps it. The picture geometry bounds it where it
    /// is used.
    pub mv_track_threads: usize,
    mb_w: usize,
    mb_h: usize,
    sps_nal: Vec<u8>,
    pps_nal: Vec<u8>,
    frame_num: u32,
    frame_count: u32,
    idr_pic_id: u32,
    keyframe_interval: u32,
    frames_since_idr: u32,
    recon_y: Vec<u8>,
    recon_u: Vec<u8>,
    recon_v: Vec<u8>,
    prev_recon_y: Vec<u8>,
    prev_recon_u: Vec<u8>,
    prev_recon_v: Vec<u8>,
    has_ref: bool,
    has_prev_ref: bool,
    /// The source pictures that wait for a later picture.
    pending_pictures: VecDeque<PendingPicture>,
    /// How many source pictures have been handed to the encoder.
    pictures_seen: u64,
    /// How many pictures have been coded, in the order they are coded.
    pictures_coded: u64,
    /// The order in which the picture that is being coded is shown.
    display_index: u64,
    /// The order in which the picture before the last instant refresh was
    /// shown. The order count of a picture starts again at every refresh.
    poc_base: u64,
    /// Reused per-slice buffers for the parallel CABAC encoder.
    slice_scratch: Vec<SliceScratch>,
    /// Reused half-pel and quarter-pel reference planes.
    hpel_cache: HpelRef,
    /// Reused reconstruction buffers, so a picture does not allocate them again.
    next_recon_y: Vec<u8>,
    next_recon_u: Vec<u8>,
    next_recon_v: Vec<u8>,
}

/// A source picture that waits for a later picture before it can be coded.
struct PendingPicture {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    pts_us: u64,
    /// The order in which the picture is shown.
    display_index: u64,
}

impl RealH264Encoder {
    pub fn new(width: usize, height: usize, fps: u32, bitrate_kbps: u32) -> Self {
        Self::with_config(H264EncoderConfig::new(width, height, fps, bitrate_kbps))
    }

    pub fn with_config(mut config: H264EncoderConfig) -> Self {
        let w = (config.width & !1).max(16);
        let h = (config.height & !1).max(16);
        let fps = config.fps.max(1);
        config.width = w;
        config.height = h;
        config.fps = fps;
        let profile = config.resolved_profile();
        config.profile = Some(profile);
        config.use_cabac = profile.use_cabac();
        config.me_search_range = config.me_search_range.clamp(2, 32);
        config.subpel_refine = config.subpel_refine.min(2);
        if profile == H264Profile::Baseline || config.rate_control == RateControlMode::Lossless {
            config.b_frames = 0;
        }
        if config.zero_latency {
            config.b_frames = 0;
        }
        if config.rate_control == RateControlMode::Lossless {
            config.qp_min = 0;
            config.qp_max = 0;
            config.enable_vaq = false;
            config.enable_8x8_rdo = false;
        }
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let max_refs = if profile == H264Profile::Baseline {
            1
        } else {
            config.max_ref_frames.clamp(1, 2)
        };
        config.max_ref_frames = max_refs;
        // A picture that waits for a later picture is predicted from the
        // picture before it and from the picture after it, so the buffer the
        // sequence declares has to hold both of them.
        let sps_refs = if config.b_frames > 0 { 2 } else { max_refs };
        let sps_nal = build_sps_nal(
            w,
            h,
            mb_w,
            mb_h,
            fps,
            profile,
            sps_refs,
            config.color_primaries,
            config.transfer_characteristics,
            config.matrix_coefficients,
            config.full_range,
        );
        let pps_nal = build_pps_nal(profile);
        let rate_ctrl = RateController::with_options(
            config.bitrate_kbps,
            config.max_bitrate_kbps,
            fps,
            config.rate_control,
            config.qp_min,
            config.qp_max,
            config.zero_latency,
        );
        let keyframe_interval = config.keyframe_interval.max(1);
        // compute.threads: the configured thread count, or the measured core
        // count, with no ceiling. The picture geometry bounds it where it is
        // used.
        let mv_track_threads =
            crate::overrides::resolve_compute_threads(&crate::overrides::load_extra_settings())
                .value as usize;
        Self {
            width: w,
            height: h,
            fps,
            config,
            rate_ctrl,
            mv_track_threads,
            mb_w,
            mb_h,
            sps_nal,
            pps_nal,
            frame_num: 0,
            frame_count: 0,
            idr_pic_id: 0,
            keyframe_interval,
            frames_since_idr: 0,
            recon_y: vec![128u8; w * h],
            recon_u: vec![128u8; (w / 2) * (h / 2)],
            recon_v: vec![128u8; (w / 2) * (h / 2)],
            prev_recon_y: vec![128u8; w * h],
            prev_recon_u: vec![128u8; (w / 2) * (h / 2)],
            prev_recon_v: vec![128u8; (w / 2) * (h / 2)],
            has_ref: false,
            has_prev_ref: false,
            pending_pictures: VecDeque::new(),
            pictures_seen: 0,
            pictures_coded: 0,
            display_index: 0,
            poc_base: 0,
            slice_scratch: Vec::new(),
            hpel_cache: HpelRef::new(),
            next_recon_y: Vec::new(),
            next_recon_u: Vec::new(),
            next_recon_v: Vec::new(),
        }
    }

    pub fn sps_nal(&self) -> &[u8] {
        &self.sps_nal
    }

    pub fn pps_nal(&self) -> &[u8] {
        &self.pps_nal
    }

    pub fn recon_planes(&self) -> (&[u8], &[u8], &[u8]) {
        (&self.recon_y, &self.recon_u, &self.recon_v)
    }

    /// Install a solved Pass-1 bit-allocation plan so Pass-2 encodes every frame
    /// against its globally solved target bitrate, max-bitrate VBV envelope, and keyframes.
    pub fn set_two_pass_plan(&mut self, plan: Vec<TwoPassFramePlan>) {
        self.rate_ctrl.set_two_pass_plan(plan);
    }

    pub fn rate_controller(&self) -> &RateController {
        &self.rate_ctrl
    }

    pub fn avcc_record(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.sps_nal.len() + self.pps_nal.len());
        out.push(1);
        out.push(self.sps_nal.get(1).copied().unwrap_or(66));
        out.push(self.sps_nal.get(2).copied().unwrap_or(0xC0));
        out.push(self.sps_nal.get(3).copied().unwrap_or(42));
        out.push(0xFF);
        out.push(0xE1);
        out.extend_from_slice(&(self.sps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&self.sps_nal);
        out.push(1);
        out.extend_from_slice(&(self.pps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&self.pps_nal);
        out
    }

    /// Install a global Pass-2 allocation plan from Pass-1 statistics.
    pub fn set_pass2_plan(&mut self, plan: Vec<Pass2FramePlan>) {
        self.rate_ctrl.set_pass2_plan(plan);
    }

    /// Measured average bitrate achieved so far by this encoder (kbps).
    pub fn average_bitrate_kbps(&self) -> u32 {
        self.rate_ctrl.average_bitrate_kbps()
    }

    /// Measure combined spatial gradient and temporal motion complexity for
    /// CRF rate-factor scaling and Pass-1 multipass analysis.
    pub fn compute_frame_complexity(&self, y: &[u8]) -> f64 {
        let mut spatial_sum = 0u64;
        let mut spatial_cnt = 0u64;
        let mut py = 0usize;
        while py + 2 < self.height {
            let row = py * self.width;
            let next_row = (py + 2) * self.width;
            let mut px = 0usize;
            while px + 2 < self.width {
                let c = y[row + px];
                spatial_sum += u64::from(c.abs_diff(y[row + px + 2]))
                    + u64::from(c.abs_diff(y[next_row + px]));
                spatial_cnt += 2;
                px += 4;
            }
            py += 4;
        }
        let spatial = (spatial_sum as f64) / (spatial_cnt.max(1) as f64);
        let temporal = self.compute_temporal_mad(y);
        (spatial * 0.75 + temporal * 1.25).max(1.0)
    }

    /// Fast 4x4-strided temporal luma MAD between current frame and last reference for
    /// scene-cut IDR detection and MB-tree / lookahead complexity QP weighting.
    fn compute_temporal_mad(&self, y: &[u8]) -> f64 {
        if !self.has_ref || self.recon_y.len() != y.len() {
            return 0.0;
        }
        let mut sum = 0u64;
        let mut cnt = 0u64;
        let mut py = 0usize;
        while py < self.height {
            let row_off = py * self.width;
            let mut px = 0usize;
            while px < self.width {
                sum += u64::from(y[row_off + px].abs_diff(self.recon_y[row_off + px]));
                cnt += 1;
                px += 4;
            }
            py += 4;
        }
        (sum as f64) / (cnt.max(1) as f64)
    }

    pub fn encode_yuv420p(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> (CompressedFrame, ExecReceipt) {
        let is_idr = self.picture_is_idr(y, force_keyframe);
        self.encode_picture_slice(topo, y, u, v, pts_us, PictureKind::Anchor, is_idr)
    }

    /// Active resolved H.264 profile emitted in SPS/PPS.
    pub fn profile(&self) -> H264Profile {
        self.config.resolved_profile()
    }

    /// Encode an all-`P_Skip` AVCC access unit holding the latest reference picture.
    fn build_all_skip_p_avcc(&self, qp: u8, is_anchor: bool, disable_deblock: bool) -> Vec<u8> {
        let qp_delta = i32::from(qp) - 26;
        let total_mbs = self.mb_w * self.mb_h;
        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(5); // slice_type = P (all P)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(self.frame_num & 0x0F, 4); // frame_num
        bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // num_ref_idx_active_override_flag = 0 (ref 0 = latest anchor)
        bw.write_bit(false); // ref_pic_list_modification_flag_l0
        if is_anchor {
            bw.write_bit(false); // adaptive_ref_pic_marking_mode_flag
        }
        if self.config.use_cabac {
            bw.write_ue(0); // cabac_init_idc = 0
        }
        bw.write_se(qp_delta); // slice_qp_delta
        if disable_deblock {
            bw.write_ue(1); // disable_deblocking_filter_idc = 1
        } else {
            bw.write_ue(0); // disable_deblocking_filter_idc = 0
            bw.write_se(0); // slice_alpha_c0_offset_div2
            bw.write_se(0); // slice_beta_offset_div2
        }

        if self.config.use_cabac {
            bw.write_cabac_align_one_bits();
            let mut cabac = CabacEncoder::new();
            let mut ctx = init_cabac_contexts(CabacSliceType::P, qp);
            for idx in 0..total_mbs {
                cabac.encode_mb_skip_flag(&mut ctx, CabacSliceType::P, false, false, true);
                cabac.encode_terminate(u8::from(idx + 1 == total_mbs));
            }
            for byte in cabac.into_bytes() {
                bw.write_bits(u32::from(byte), 8);
            }
        } else {
            bw.write_ue(total_mbs as u32); // mb_skip_run
            bw.write_rbsp_trailing_bits();
        }

        let nal_header = if is_anchor { 0x41 } else { 0x01 };
        let nal = rbsp_to_ebsp(nal_header, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);
        avcc_sample
    }

    /// Code a non-reference all-`P_Skip` duplicate of the latest reference
    /// picture so CFR captures can hold a frame across missed intervals without
    /// re-running motion estimation or pixel conversion.
    pub fn encode_duplicate_frame(&mut self, pts_us: u64) -> Option<CompressedFrame> {
        if !self.has_ref {
            return None;
        }
        let is_lossless = self.config.rate_control == RateControlMode::Lossless;
        let qp = if is_lossless { 0 } else { self.rate_ctrl.select_qp(false) };
        let total_mbs = self.mb_w * self.mb_h;
        let raw_yuv_bytes = self.recon_y.len() + self.recon_u.len() + self.recon_v.len();
        let avcc_sample = self.build_all_skip_p_avcc(qp, false, is_lossless);

        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = self.frames_since_idr.saturating_add(1);
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        self.rate_ctrl
            .update_after_frame_with_duration(avcc_sample.len() as u64, default_dur_us);
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        Some(CompressedFrame {
            avcc_sample,
            keyframe: false,
            qp_used: qp,
            pts_us,
            skipped_macroblocks: total_mbs,
            intra_macroblocks: 0,
            inter_macroblocks: 0,
            raw_yuv_bytes,
            composition_offset_frames,
        })
    }

    /// True when the picture that is about to be coded starts a new sequence.
    fn picture_is_idr(&self, y: &[u8], force_keyframe: bool) -> bool {
        if force_keyframe || !self.has_ref {
            return true;
        }
        if let Some(planned_kf) = self.rate_ctrl.next_planned_keyframe() {
            if !planned_kf {
                return false;
            }
            if let Some(max_bytes) = self.rate_ctrl.max_window_bytes() {
                let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
                let avg = (max_bytes / u64::from(self.fps.max(1))).max(1);
                if let Some(avail) = self.rate_ctrl.allowed_next_frame_bytes(default_dur_us) {
                    if avail < avg.saturating_mul(2).min(max_bytes) {
                        return false;
                    }
                }
            }
            return true;
        }
        let temporal_mad = self.compute_temporal_mad(y);
        let scene_cut = self.frames_since_idr >= 12 && temporal_mad > 45.0;
        let periodic = self.frames_since_idr >= self.keyframe_interval;
        if !scene_cut && !periodic {
            return false;
        }
        // When a 1-second max_bitrate ceiling is active, defer unforced IDRs
        // while trailing-window headroom is too tight to absorb an intra picture.
        if let Some(max_bytes) = self.rate_ctrl.max_window_bytes() {
            let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
            let avg = (max_bytes / u64::from(self.fps.max(1))).max(1);
            if let Some(avail) = self.rate_ctrl.allowed_next_frame_bytes(default_dur_us) {
                if avail < avg.saturating_mul(2).min(max_bytes) {
                    return false;
                }
            }
        }
        true
    }

    /// Code one picture.
    ///
    /// The kind of the picture says what it is predicted from and whether it
    /// is kept as a reference for the pictures that follow it.
    fn encode_picture_slice(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        kind: PictureKind,
        is_idr: bool,
    ) -> (CompressedFrame, ExecReceipt) {
        let multi_ref = !is_idr
            && self.config.use_cabac
            && self.config.max_ref_frames >= 2
            && self.has_prev_ref
            && kind == PictureKind::Anchor;
        if self.config.use_cabac && !multi_ref {
            self.encode_picture_slice_parallel_cabac(topo, y, u, v, pts_us, kind, is_idr)
        } else {
            self.encode_picture_slice_serial(topo, y, u, v, pts_us, kind, is_idr)
        }
    }

    /// Code one picture with one independent CABAC slice per worker band.
    ///
    /// Every slice codes a contiguous band of macroblock rows into its own
    /// state buffers. Neighbour-dependent prediction and CABAC contexts treat
    /// the row above the band as unavailable, which is what the slice boundary
    /// means in H.264, so the slices can run at the same time and the owned
    /// decoder reconstructs the same picture from the resulting multi-slice
    /// access unit.
    fn encode_picture_slice_parallel_cabac(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        kind: PictureKind,
        is_idr: bool,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let is_lossless = self.config.rate_control == RateControlMode::Lossless;
        let profile = self.config.resolved_profile();
        let pps_transform_8x8 = profile.transform_8x8_mode();
        let enable_8x8_rdo = self.config.enable_8x8_rdo && pps_transform_8x8 && !is_lossless;
        let me_range = self.config.me_search_range;
        let subpel_refine = self.config.subpel_refine;
        let intra_in_p_rdo = self.config.intra_in_p_rdo;
        let enable_vaq = self.config.enable_vaq && !is_lossless;
        let deblock_off = if self.config.zero_latency { 0 } else { -1 };
        let mut qp = if is_lossless {
            0
        } else if self.rate_ctrl.has_pass2_plan()
            || matches!(self.config.rate_control, RateControlMode::Abr)
        {
            let complexity = self.compute_frame_complexity(y);
            self.rate_ctrl.select_qp_for_frame(is_idr, complexity)
        } else {
            let spatial_c = measure_spatial_complexity(y, self.width, self.height, 2);
            let temporal_mad = self.compute_temporal_mad(y);
            self.rate_ctrl
                .select_qp_for_picture(is_idr, spatial_c, temporal_mad)
        };
        let raw_yuv_bytes = y.len() + u.len() + v.len();
        let w = self.width;
        let h = self.height;
        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let w4 = mb_w * 4;
        let h4 = mb_h * 4;
        let cw = w / 2;
        let ch = h / 2;
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        let hard_window_cap = if is_lossless {
            None
        } else {
            self.rate_ctrl.allowed_next_frame_bytes(default_dur_us)
        };
        let max_window_bytes = self.rate_ctrl.max_window_bytes();
        // Keep at least 8 macroblock rows (128 px) per slice so vertical intra
        // prediction, motion-vector prediction, and CABAC probability adaptation
        // stay intact while still saturating CPU cores on 1080p (8 slices) and
        // 4K (10-12 slices).
        let num_slices = topo.active_workers(mb_h).min(mb_h / 8).max(1);
        let base_rows = mb_h / num_slices;
        let extra_rows = mb_h % num_slices;
        let mut ranges = Vec::with_capacity(num_slices);
        let mut next_row = 0usize;
        for index in 0..num_slices {
            let rows = base_rows + usize::from(index < extra_rows);
            ranges.push((next_row, next_row + rows));
            next_row += rows;
        }
        let need_new = self.slice_scratch.len() < num_slices
            || self
                .slice_scratch
                .first()
                .map_or(true, |slot| slot.recon_y.len() != w * h || slot.nz_luma.len() != w4 * h4);
        if need_new {
            self.slice_scratch = (0..num_slices)
                .map(|_| SliceScratch::new(w, h, mb_w, mb_h))
                .collect();
        }
        let poc_lsb = (self.poc_lsb() & 0xFF) as u32;
        let frame_num = if is_idr { 0 } else { self.frame_num & 0x0F };
        let idr_pic_id = self.idr_pic_id % 65535;
        let is_anchor = kind == PictureKind::Anchor;
        let nal_header: u8 = if is_idr {
            0x65
        } else if is_anchor {
            0x41
        } else {
            0x01
        };

        let hpel_opt = if !is_idr {
            let mut hpel = std::mem::replace(&mut self.hpel_cache, HpelRef::new());
            hpel.build_into(&self.recon_y, w, h);
            Some(hpel)
        } else {
            None
        };

        let mut avcc_sample = Vec::new();
        let mut all_skip_hold = false;
        let mut attempt = 0u8;
        loop {
            let qp_delta = i32::from(qp) - 26;
            let frame_vaq_qps = if enable_vaq {
                compute_frame_vaq_qps(y, w, h, mb_w, mb_h, qp, self.rate_ctrl.qp_min)
            } else {
                vec![qp; mb_w * mb_h]
            };
            for (slot, &(row_lo, row_hi)) in self.slice_scratch[..num_slices]
                .iter_mut()
                .zip(ranges.iter())
            {
                slot.prepare(row_lo, row_hi, mb_w, qp, is_idr);
            }

            if is_idr {
                let vaq = &frame_vaq_qps;
                let scratches = &mut self.slice_scratch[..num_slices];
                let slots_ptr = SyncPtr(scratches.as_mut_ptr());
                parallel_for(num_slices, |slice_index| {
                    let (row_lo, row_hi) = ranges[slice_index];
                    let slot = unsafe { &mut *slots_ptr.offset(slice_index) };
                    {
                        let mut bw = BitWriter::new();
                        bw.write_ue((row_lo * mb_w) as u32);
                        bw.write_ue(7); // slice_type = I (all I)
                        bw.write_ue(0); // pic_parameter_set_id
                        bw.write_bits(0, 4); // frame_num
                        bw.write_ue(idr_pic_id); // idr_pic_id
                        bw.write_bits(poc_lsb, 8); // pic_order_cnt_lsb
                        bw.write_bit(false); // no_output_of_prior_pics_flag
                        bw.write_bit(false); // long_term_reference_flag
                        bw.write_se(qp_delta); // slice_qp_delta
                        if is_lossless {
                            bw.write_ue(1); // disable_deblocking_filter_idc = 1 (lossless transform bypass)
                        } else {
                            bw.write_ue(0); // disable_deblocking_filter_idc = 0
                            bw.write_se(deblock_off); // slice_alpha_c0_offset_div2
                            bw.write_se(deblock_off); // slice_beta_offset_div2
                        }
                        bw.write_cabac_align_one_bits();
                        let mut cabac = CabacEncoder::new();
                        let mut ctx = init_cabac_contexts(CabacSliceType::I, qp);
                        let mut cur_qp = qp;
                        for mby in row_lo..row_hi {
                            for mbx in 0..mb_w {
                                let mbi = mby * mb_w + mbx;
                                let target_qp = vaq[mbi];
                                encode_intra_16x16_mb_cabac(
                                    &mut cabac,
                                    &mut ctx,
                                    &mut slot.st,
                                    y,
                                    u,
                                    v,
                                    &mut slot.recon_y,
                                    &mut slot.recon_u,
                                    &mut slot.recon_v,
                                    &mut slot.nz_luma,
                                    w,
                                    h,
                                    mb_w,
                                    mbx,
                                    mby,
                                    target_qp,
                                    &mut cur_qp,
                                    false,
                                    is_lossless,
                                );
                                slot.mb_qps[mbi] = cur_qp;
                                slot.mb_is_intra[mbi] = true;
                                slot.intra += 1;
                                let is_last = mby + 1 == row_hi && mbx + 1 == mb_w;
                                cabac.encode_terminate(u8::from(is_last));
                            }
                        }
                        for byte in cabac.into_bytes() {
                            bw.write_bits(u32::from(byte), 8);
                        }
                        slot.nal = rbsp_to_ebsp(nal_header, &bw.into_bytes());
                    }
                });
            } else {
                let hpel = hpel_opt.as_ref().expect("hpel built for non-IDR");
                let ref_y = &self.recon_y;
                let ref_u = &self.recon_u;
                let ref_v = &self.recon_v;
                let vaq = &frame_vaq_qps;
                let scratches = &mut self.slice_scratch[..num_slices];
                let slots_ptr = SyncPtr(scratches.as_mut_ptr());
                parallel_for(num_slices, |slice_index| {
                    let (row_lo, row_hi) = ranges[slice_index];
                    let slot = unsafe { &mut *slots_ptr.offset(slice_index) };
                    {
                        let mut bw = BitWriter::new();
                        bw.write_ue((row_lo * mb_w) as u32); // first_mb_in_slice
                        bw.write_ue(5); // slice_type = P (all P)
                        bw.write_ue(0); // pic_parameter_set_id
                        bw.write_bits(frame_num, 4); // frame_num
                        bw.write_bits(poc_lsb, 8); // pic_order_cnt_lsb
                        bw.write_bit(false); // num_ref_idx_active_override_flag = 0
                        bw.write_bit(false); // ref_pic_list_modification_flag_l0
                        if is_anchor {
                            bw.write_bit(false); // adaptive_ref_pic_marking_mode_flag
                        }
                        bw.write_ue(0); // cabac_init_idc = 0
                        bw.write_se(qp_delta); // slice_qp_delta
                        if is_lossless {
                            bw.write_ue(1); // disable_deblocking_filter_idc = 1 (lossless transform bypass)
                        } else {
                            bw.write_ue(0); // disable_deblocking_filter_idc = 0
                            bw.write_se(deblock_off); // slice_alpha_c0_offset_div2
                            bw.write_se(deblock_off); // slice_beta_offset_div2
                        }
                        bw.write_cabac_align_one_bits();
                        let mut cabac = CabacEncoder::new();
                        let mut ctx = init_cabac_contexts(CabacSliceType::P, qp);
                        let mut cur_qp = qp;
                        let skip_thresh = if is_lossless { 0 } else { u32::from(qp) * 12 };
                        for mby in row_lo..row_hi {
                            for mbx in 0..mb_w {
                                let mbi = mby * mb_w + mbx;
                                let (mvp_x, mvp_y) = predict_mv_16x16_l0_ref(
                                    &slot.mb_mvs,
                                    &slot.mb_refs,
                                    mb_w,
                                    mbx,
                                    mby,
                                    0,
                                    row_lo,
                                );
                                let (skip_x, skip_y) = predict_skip_mv_l0_ref(
                                    &slot.mb_mvs,
                                    &slot.mb_refs,
                                    mb_w,
                                    mbx,
                                    mby,
                                    row_lo,
                                );
                                let skip_sad = sad_at_mv(y, hpel, w, h, mbx, mby, skip_x, skip_y);
                                let mut skip_chroma = false;
                                if skip_sad <= skip_thresh {
                                    skip_chroma = if is_lossless {
                                        chroma_skip_exact_zero(
                                            u,
                                            v,
                                            ref_u,
                                            ref_v,
                                            w,
                                            h,
                                            mbx,
                                            mby,
                                            skip_x,
                                            skip_y,
                                        )
                                    } else {
                                        chroma_skip_ok(
                                            u,
                                            v,
                                            ref_u,
                                            ref_v,
                                            w,
                                            h,
                                            mbx,
                                            mby,
                                            skip_x,
                                            skip_y,
                                            qp,
                                        )
                                    };
                                }
                                let pre_skip = skip_sad <= skip_thresh && skip_chroma;
                                let (mvx, mvy, sad) = if pre_skip {
                                    (skip_x, skip_y, skip_sad)
                                } else {
                                    diamond_motion_search_with_opts(
                                        y,
                                        hpel,
                                        w,
                                        h,
                                        mbx,
                                        mby,
                                        mvp_x,
                                        mvp_y,
                                        me_range,
                                        subpel_refine,
                                    )
                                };
                                let can_skip = pre_skip
                                    || (mvx == skip_x
                                        && mvy == skip_y
                                        && sad <= skip_thresh
                                        && skip_chroma);
                                let left_not_skip = mbx > 0
                                    && !slot.st.mb_skipped[slot.st.mb_idx(mbx - 1, mby)];
                                let top_not_skip = mby > row_lo
                                    && !slot.st.mb_skipped[slot.st.mb_idx(mbx, mby - 1)];
                                if can_skip {
                                    cabac.encode_mb_skip_flag(
                                        &mut ctx,
                                        CabacSliceType::P,
                                        left_not_skip,
                                        top_not_skip,
                                        true,
                                    );
                                    slot.st.mark_skip(mbx, mby);
                                    copy_mb_from_ref(
                                        ref_y,
                                        ref_u,
                                        ref_v,
                                        &mut slot.recon_y,
                                        &mut slot.recon_u,
                                        &mut slot.recon_v,
                                        w,
                                        h,
                                        mbx,
                                        mby,
                                        skip_x,
                                        skip_y,
                                    );
                                    clear_mb_nz(
                                        &mut slot.nz_luma,
                                        &mut slot.nz_u,
                                        &mut slot.nz_v,
                                        mb_w,
                                        mbx,
                                        mby,
                                    );
                                    slot.mb_mvs[mbi] = (skip_x, skip_y);
                                    slot.frame_mvs[mbi] = (skip_x, skip_y);
                                    slot.mb_refs[mbi] = 0;
                                    slot.mb_qps[mbi] = cur_qp;
                                    slot.mb_is_intra[mbi] = false;
                                    slot.mb_is_8x8[mbi] = false;
                                    slot.skipped += 1;
                                } else {
                                    cabac.encode_mb_skip_flag(
                                        &mut ctx,
                                        CabacSliceType::P,
                                        left_not_skip,
                                        top_not_skip,
                                        false,
                                    );
                                    let mut inter_pred_i = [0i32; 256];
                                    predict_luma_block_qpel(
                                        ref_y,
                                        w,
                                        h,
                                        mbx * 16,
                                        mby * 16,
                                        mvx,
                                        mvy,
                                        &mut inter_pred_i,
                                    );
                                    let inter_satd = mb_satd_16x16_i32(
                                        y,
                                        w,
                                        h,
                                        mbx * 16,
                                        mby * 16,
                                        &inter_pred_i,
                                    );
                                    let lambda_satd = (0.85_f64
                                        * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0))
                                        .max(1.0) as u32;
                                    // Intra-in-P can only win when the inter residual is
                                    // above the gate (skipped in ultrafast preset).
                                    let mut prefer_intra = false;
                                    let edge_lossless_partial =
                                        is_lossless && (mbx * 16 + 16 > w || mby * 16 + 16 > h);
                                    if edge_lossless_partial {
                                        prefer_intra = true;
                                    } else if intra_in_p_rdo && inter_satd > u32::from(qp) * 48 {
                                        let modes: &[u8] = if is_lossless {
                                            &[2u8, 3]
                                        } else {
                                            &[2u8, 0, 1, 3]
                                        };
                                        for &mode in modes {
                                            if (mode == 0 && mby == row_lo)
                                                || (mode == 1 && mbx == 0)
                                                || (mode == 3 && (mbx == 0 || mby == row_lo))
                                            {
                                                continue;
                                            }
                                            let ip = build_intra16_pred(
                                                &slot.recon_y,
                                                w,
                                                h,
                                                mbx,
                                                mby,
                                                u32::from(mode),
                                                row_lo,
                                            );
                                            let isatd =
                                                mb_satd_16x16(y, w, h, mbx * 16, mby * 16, &ip);
                                            if isatd + 12 * lambda_satd < inter_satd {
                                                prefer_intra = true;
                                                break;
                                            }
                                        }
                                    }
                                    let target_qp = vaq[mbi];
                                    if prefer_intra {
                                        encode_intra_16x16_mb_cabac(
                                            &mut cabac,
                                            &mut ctx,
                                            &mut slot.st,
                                            y,
                                            u,
                                            v,
                                            &mut slot.recon_y,
                                            &mut slot.recon_u,
                                            &mut slot.recon_v,
                                            &mut slot.nz_luma,
                                            w,
                                            h,
                                            mb_w,
                                            mbx,
                                            mby,
                                            target_qp,
                                            &mut cur_qp,
                                            true,
                                            is_lossless,
                                        );
                                        slot.mb_refs[mbi] = -1;
                                        slot.mb_qps[mbi] = cur_qp;
                                        slot.mb_mvs[mbi] = (0, 0);
                                        slot.frame_mvs[mbi] = (0, 0);
                                        slot.mb_is_intra[mbi] = true;
                                        slot.mb_is_8x8[mbi] = false;
                                        slot.intra += 1;
                                    } else {
                                        let left_ref_nz = mbx > 0
                                            && !slot.st.mb_skipped[slot.st.mb_idx(mbx - 1, mby)]
                                            && slot.mb_refs[mby * mb_w + mbx - 1] > 0;
                                        let top_ref_nz = mby > row_lo
                                            && !slot.st.mb_skipped[slot.st.mb_idx(mbx, mby - 1)]
                                            && slot.mb_refs[(mby - 1) * mb_w + mbx] > 0;
                                        let used_8x8 = encode_inter_16x16_mb_cabac(
                                            &mut cabac,
                                            &mut ctx,
                                            &mut slot.st,
                                            y,
                                            u,
                                            v,
                                            ref_y,
                                            ref_u,
                                            ref_v,
                                            &mut slot.recon_y,
                                            &mut slot.recon_u,
                                            &mut slot.recon_v,
                                            &mut slot.nz_luma,
                                            w,
                                            h,
                                            mb_w,
                                            mbx,
                                            mby,
                                            mvx,
                                            mvy,
                                            mvp_x,
                                            mvp_y,
                                            target_qp,
                                            &mut cur_qp,
                                            false,
                                            0,
                                            left_ref_nz,
                                            top_ref_nz,
                                            false,
                                            0,
                                            Some(&inter_pred_i),
                                            pps_transform_8x8,
                                            enable_8x8_rdo,
                                            is_lossless,
                                        );
                                        slot.mb_refs[mbi] = 0;
                                        slot.mb_qps[mbi] = cur_qp;
                                        slot.mb_is_8x8[mbi] = used_8x8;
                                        slot.mb_is_intra[mbi] = false;
                                        slot.mb_mvs[mbi] = (mvx, mvy);
                                        slot.frame_mvs[mbi] = (mvx, mvy);
                                        slot.inter += 1;
                                    }
                                }
                                let is_last = mby + 1 == row_hi && mbx + 1 == mb_w;
                                cabac.encode_terminate(u8::from(is_last));
                            }
                        }
                        for byte in cabac.into_bytes() {
                            bw.write_bits(u32::from(byte), 8);
                        }
                        slot.nal = rbsp_to_ebsp(nal_header, &bw.into_bytes());
                    }
                });
            }

            avcc_sample.clear();
            for slot in self.slice_scratch[..num_slices].iter() {
                avcc_sample.extend_from_slice(&(slot.nal.len() as u32).to_be_bytes());
                avcc_sample.extend_from_slice(&slot.nal);
            }

            let sample_bytes = avcc_sample.len() as u64;
            if let Some(hard_cap) = hard_window_cap {
                let _ = max_window_bytes;
                let paced_cap = self
                    .rate_ctrl
                    .paced_next_frame_bytes(default_dur_us, is_idr)
                    .unwrap_or(hard_cap);
                let over_hard = sample_bytes > hard_cap;
                let over_paced = attempt < 4 && qp < 51 && sample_bytes > paced_cap;
                if (over_hard || over_paced) && qp < 51 && attempt < 8 {
                    let target = if over_hard {
                        hard_cap.max(1)
                    } else {
                        paced_cap.max(1)
                    };
                    let ratio = (sample_bytes as f64) / (target as f64);
                    let step = (6.0 * ratio.log2()).ceil().clamp(2.0, 14.0) as u8;
                    qp = qp.saturating_add(step).min(51);
                    attempt += 1;
                    continue;
                }
                if over_hard && !is_idr && self.has_ref {
                    avcc_sample = self.build_all_skip_p_avcc(qp, is_anchor, true);
                    all_skip_hold = true;
                }
            }
            break;
        }
        if let Some(hpel) = hpel_opt {
            self.hpel_cache = hpel;
        }
        if is_idr {
            self.frame_num = 0;
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
        }

        if self.next_recon_y.len() != w * h {
            self.next_recon_y = vec![0u8; w * h];
        }
        if self.next_recon_u.len() != cw * ch {
            self.next_recon_u = vec![0u8; cw * ch];
            self.next_recon_v = vec![0u8; cw * ch];
        }
        let mut next_recon_y = std::mem::take(&mut self.next_recon_y);
        let mut next_recon_u = std::mem::take(&mut self.next_recon_u);
        let mut next_recon_v = std::mem::take(&mut self.next_recon_v);
        let mut skipped_mbs = 0usize;
        let mut intra_mbs = 0usize;
        let mut inter_mbs = 0usize;
        if all_skip_hold {
            next_recon_y.copy_from_slice(&self.recon_y);
            next_recon_u.copy_from_slice(&self.recon_u);
            next_recon_v.copy_from_slice(&self.recon_v);
            skipped_mbs = mb_w * mb_h;
        } else {
            let mut deblock_info = Vec::with_capacity(mb_w * mb_h);
            for slot in self.slice_scratch[..num_slices].iter_mut() {
                let row_lo = slot.row_lo;
                let row_hi = slot.row_hi;
                let y0 = row_lo * 16;
                let y1 = (row_hi * 16).min(h);
                if y0 < y1 {
                    next_recon_y[y0 * w..y1 * w].copy_from_slice(&slot.recon_y[y0 * w..y1 * w]);
                }
                let cy0 = row_lo * 8;
                let cy1 = (row_hi * 8).min(ch);
                if cy0 < cy1 {
                    next_recon_u[cy0 * cw..cy1 * cw]
                        .copy_from_slice(&slot.recon_u[cy0 * cw..cy1 * cw]);
                    next_recon_v[cy0 * cw..cy1 * cw]
                        .copy_from_slice(&slot.recon_v[cy0 * cw..cy1 * cw]);
                }
                for mby in row_lo..row_hi {
                    for mbx in 0..mb_w {
                        let mut nz_mask = 0u16;
                        for dy in 0..4 {
                            for dx in 0..4 {
                                if slot.nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] != 0 {
                                    nz_mask |= 1 << (dy * 4 + dx);
                                }
                            }
                        }
                        let mbi = mby * mb_w + mbx;
                        let m_intra = slot.mb_is_intra[mbi];
                        deblock_info.push(MbDeblockInfo {
                            is_intra: m_intra,
                            qp: slot.mb_qps[mbi],
                            nz_luma_mask: nz_mask,
                            mv_l0: if m_intra {
                                (0, 0)
                            } else {
                                (slot.frame_mvs[mbi].0 as i16, slot.frame_mvs[mbi].1 as i16)
                            },
                            ref_l0: if m_intra { -1 } else { slot.mb_refs[mbi] },
                            mv_l1: (0, 0),
                            ref_l1: -1,
                            transform_8x8: slot.mb_is_8x8[mbi],
                        });
                    }
                }
                skipped_mbs += slot.skipped;
                intra_mbs += slot.intra;
                inter_mbs += slot.inter;
            }
            if !is_lossless {
                let off2 = deblock_off * 2;
                deblock_frame_yuv420p(
                    &mut next_recon_y,
                    &mut next_recon_u,
                    &mut next_recon_v,
                    w,
                    h,
                    &deblock_info,
                    off2,
                    off2,
                );
            }
        }
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = if is_idr { 1 } else { self.frames_since_idr + 1 };
        if kind == PictureKind::Anchor {
            if is_idr {
                self.has_prev_ref = false;
            } else if self.has_ref {
                std::mem::swap(&mut self.prev_recon_y, &mut self.recon_y);
                std::mem::swap(&mut self.prev_recon_u, &mut self.recon_u);
                std::mem::swap(&mut self.prev_recon_v, &mut self.recon_v);
                self.has_prev_ref = true;
            }
            std::mem::swap(&mut self.recon_y, &mut next_recon_y);
            std::mem::swap(&mut self.recon_u, &mut next_recon_u);
            std::mem::swap(&mut self.recon_v, &mut next_recon_v);
            self.has_ref = true;
            self.frame_num = (self.frame_num + 1) & 0x0F;
            if is_idr {
                self.poc_base = self.display_index;
            }
        }
        self.next_recon_y = next_recon_y;
        self.next_recon_u = next_recon_u;
        self.next_recon_v = next_recon_v;
        self.rate_ctrl
            .update_after_frame_with_duration(avcc_sample.len() as u64, default_dur_us);

        let receipt = ExecReceipt {
            operation: "h264_real_compress_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-dct-cavlc".to_string(),
            threads: num_slices,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);
        (
            CompressedFrame {
                avcc_sample,
                keyframe: is_idr,
                qp_used: qp,
                pts_us,
                skipped_macroblocks: skipped_mbs,
                intra_macroblocks: intra_mbs,
                inter_macroblocks: inter_mbs,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }

    fn encode_picture_slice_serial(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        kind: PictureKind,
        is_idr: bool,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let is_lossless = self.config.rate_control == RateControlMode::Lossless;
        let profile = self.config.resolved_profile();
        let pps_transform_8x8 = profile.transform_8x8_mode();
        let enable_8x8_rdo = self.config.enable_8x8_rdo && pps_transform_8x8 && !is_lossless;
        let me_range = self.config.me_search_range;
        let subpel_refine = self.config.subpel_refine;
        let intra_in_p_rdo = self.config.intra_in_p_rdo;
        let enable_vaq = self.config.enable_vaq && !is_lossless;
        let mut qp = if is_lossless {
            0
        } else if self.rate_ctrl.has_pass2_plan()
            || matches!(self.config.rate_control, RateControlMode::Abr)
        {
            let complexity = self.compute_frame_complexity(y);
            self.rate_ctrl.select_qp_for_frame(is_idr, complexity)
        } else {
            let spatial_c = measure_spatial_complexity(y, self.width, self.height, 2);
            let temporal_mad = self.compute_temporal_mad(y);
            self.rate_ctrl
                .select_qp_for_picture(is_idr, spatial_c, temporal_mad)
        };
        let raw_yuv_bytes = y.len() + u.len() + v.len();
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        let hard_window_cap = if is_lossless {
            None
        } else {
            self.rate_ctrl.allowed_next_frame_bytes(default_dur_us)
        };
        let max_window_bytes = self.rate_ctrl.max_window_bytes();
        let is_anchor = kind == PictureKind::Anchor;
        let nal_header = if is_idr {
            0x65
        } else if is_anchor {
            0x41
        } else {
            0x01
        };

        let w4 = self.mb_w * 4;
        let h4 = self.mb_h * 4;
        let w2 = self.mb_w * 2;
        let h2 = self.mb_h * 2;
        let mb_coords: Vec<(usize, usize)> = (0..self.mb_h)
            .flat_map(|mby| (0..self.mb_w).map(move |mbx| (mbx, mby)))
            .collect();
        let multi_ref = !is_idr
            && self.config.use_cabac
            && self.config.max_ref_frames >= 2
            && self.has_prev_ref
            && kind == PictureKind::Anchor;

        let mut used_threads = 1usize;
        let (mvs, ref1_mvs): (Vec<(i32, i32, u32)>, Vec<(i32, i32, u32)>) = if !is_idr {
            let hpel = HpelRef::build(&self.recon_y, self.width, self.height);
            let w = self.width;
            let h = self.height;
            let (mvs, me_receipt) =
                parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
                    diamond_motion_search_with_opts(
                        y,
                        &hpel,
                        w,
                        h,
                        mbx,
                        mby,
                        0,
                        0,
                        me_range,
                        subpel_refine,
                    )
                });
            used_threads = me_receipt.threads;
            let ref1_mvs = if multi_ref {
                let num_threads = self.mv_track_threads.min(self.mb_h.max(1));
                let rows_per_chunk = self.mb_h.div_ceil(num_threads);
                let mut out = vec![(0i32, 0i32, u32::MAX); self.mb_w * self.mb_h];
                let mb_w = self.mb_w;
                let prev_y = &self.prev_recon_y;
                let qp_thresh = if is_lossless { 0 } else { u32::from(qp) * 16 };
                std::thread::scope(|sc| {
                    for (chunk_idx, chunk) in out.chunks_mut(rows_per_chunk * mb_w).enumerate() {
                        let start_row = chunk_idx * rows_per_chunk;
                        let mvs_slice =
                            &mvs[start_row * mb_w..(start_row * mb_w + chunk.len()).min(mvs.len())];
                        sc.spawn(move || {
                            for (local_i, slot) in chunk.iter_mut().enumerate() {
                                let (_, _, sad0) = mvs_slice[local_i];
                                if sad0 > qp_thresh {
                                    let mbx = local_i % mb_w;
                                    let mby = start_row + (local_i / mb_w);
                                    *slot = search_ref1_mb(y, prev_y, w, h, mbx, mby, (0, 0));
                                }
                            }
                        });
                    }
                });
                out
            } else {
                Vec::new()
            };
            (mvs, ref1_mvs)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut next_recon_y = vec![128u8; self.width * self.height];
        let mut next_recon_u = vec![128u8; (self.width / 2) * (self.height / 2)];
        let mut next_recon_v = vec![128u8; (self.width / 2) * (self.height / 2)];
        let mut nz_luma = vec![0u8; w4 * h4];
        let mut nz_u = vec![0u8; w2 * h2];
        let mut nz_v = vec![0u8; w2 * h2];
        let mut mb_is_intra = vec![is_idr; self.mb_w * self.mb_h];
        let mut mb_is_8x8 = vec![false; self.mb_w * self.mb_h];
        let mut mb_qps = vec![qp; self.mb_w * self.mb_h];
        let mut mb_refs = vec![if is_idr { -1i8 } else { 0i8 }; self.mb_w * self.mb_h];
        let mut frame_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];
        let mut skipped_mbs;
        let mut intra_mbs;
        let mut inter_mbs;
        let mut avcc_sample;
        let mut all_skip_hold = false;
        let mut attempt = 0u8;

        loop {
            let qp_delta = i32::from(qp) - 26;
            let mut bw = BitWriter::new();
            next_recon_y.fill(128);
            next_recon_u.fill(128);
            next_recon_v.fill(128);
            nz_luma.fill(0);
            nz_u.fill(0);
            nz_v.fill(0);
            mb_is_intra.fill(is_idr);
            mb_is_8x8.fill(false);
            mb_qps.fill(qp);
            mb_refs.fill(if is_idr { -1i8 } else { 0i8 });
            frame_mvs.fill((0, 0));
            let frame_vaq_qps = if enable_vaq {
                compute_frame_vaq_qps(
                    y,
                    self.width,
                    self.height,
                    self.mb_w,
                    self.mb_h,
                    qp,
                    self.rate_ctrl.qp_min,
                )
            } else {
                vec![qp; self.mb_w * self.mb_h]
            };
            skipped_mbs = 0usize;
            intra_mbs = 0usize;
            inter_mbs = 0usize;

            if is_idr {
                bw.write_ue(0); // first_mb_in_slice
                bw.write_ue(7); // slice_type = I (all I)
                bw.write_ue(0); // pic_parameter_set_id
                bw.write_bits(0, 4); // frame_num (4 bits)
                bw.write_ue(self.idr_pic_id % 65535); // idr_pic_id
                bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
                bw.write_bit(false); // no_output_of_prior_pics_flag
                bw.write_bit(false); // long_term_reference_flag
                bw.write_se(qp_delta); // slice_qp_delta
                if is_lossless {
                    bw.write_ue(1); // disable_deblocking_filter_idc = 1
                } else {
                    bw.write_ue(0); // disable_deblocking_filter_idc = 0
                    bw.write_se(0); // slice_alpha_c0_offset_div2
                    bw.write_se(0); // slice_beta_offset_div2
                }

                if self.config.use_cabac {
                    bw.write_cabac_align_one_bits();
                    let mut cabac = CabacEncoder::new();
                    let mut ctx = init_cabac_contexts(CabacSliceType::I, qp);
                    let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
                    let total_mbs = self.mb_w * self.mb_h;
                    let mut cur_qp = qp;
                    for mby in 0..self.mb_h {
                        for mbx in 0..self.mb_w {
                            let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                            encode_intra_16x16_mb_cabac(
                                &mut cabac,
                                &mut ctx,
                                &mut st,
                                y,
                                u,
                                v,
                                &mut next_recon_y,
                                &mut next_recon_u,
                                &mut next_recon_v,
                                &mut nz_luma,
                                self.width,
                                self.height,
                                self.mb_w,
                                mbx,
                                mby,
                                target_qp,
                                &mut cur_qp,
                                false,
                                is_lossless,
                            );
                            mb_qps[mby * self.mb_w + mbx] = cur_qp;
                            intra_mbs += 1;
                            let is_last = mby * self.mb_w + mbx + 1 == total_mbs;
                            cabac.encode_terminate(u8::from(is_last));
                        }
                    }
                    for byte in cabac.into_bytes() {
                        bw.write_bits(u32::from(byte), 8);
                    }
                } else {
                    for mby in 0..self.mb_h {
                        for mbx in 0..self.mb_w {
                            encode_intra_16x16_mb(
                                &mut bw,
                                y,
                                u,
                                v,
                                &mut next_recon_y,
                                &mut next_recon_u,
                                &mut next_recon_v,
                                &mut nz_luma,
                                &mut nz_u,
                                &mut nz_v,
                                self.width,
                                self.height,
                                self.mb_w,
                                mbx,
                                mby,
                                qp,
                                0,
                            );
                            intra_mbs += 1;
                        }
                    }
                    bw.write_rbsp_trailing_bits();
                }
            } else {
                let w = self.width;
                let h = self.height;
                bw.write_ue(0); // first_mb_in_slice
                bw.write_ue(5); // slice_type = P (all P)
                bw.write_ue(0); // pic_parameter_set_id
                bw.write_bits(self.frame_num & 0x0F, 4); // frame_num
                bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
                if multi_ref {
                    bw.write_bit(true); // num_ref_idx_active_override_flag = 1
                    bw.write_ue(1); // num_ref_idx_l0_active_minus1 = 1 (2 active L0 refs)
                } else {
                    bw.write_bit(false); // num_ref_idx_active_override_flag = 0
                }
                bw.write_bit(false); // ref_pic_list_modification_flag_l0
                if is_anchor {
                    bw.write_bit(false); // adaptive_ref_pic_marking_mode_flag
                }
                if self.config.use_cabac {
                    bw.write_ue(0); // cabac_init_idc = 0
                }
                bw.write_se(qp_delta); // slice_qp_delta
                if is_lossless {
                    bw.write_ue(1); // disable_deblocking_filter_idc = 1
                } else {
                    bw.write_ue(0); // disable_deblocking_filter_idc = 0
                    bw.write_se(0); // slice_alpha_c0_offset_div2
                    bw.write_se(0); // slice_beta_offset_div2
                }

                let mut mb_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];
                if self.config.use_cabac {
                    bw.write_cabac_align_one_bits();
                    let mut cabac = CabacEncoder::new();
                    let mut ctx = init_cabac_contexts(CabacSliceType::P, qp);
                    let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
                    let mut cur_qp = qp;
                    let total_mbs = self.mb_w * self.mb_h;
                    let skip_thresh = if is_lossless { 0 } else { u32::from(qp) * 10 };
                    for (idx, &(mvx, mvy, sad)) in mvs.iter().enumerate() {
                        let (mbx, mby) = mb_coords[idx];
                        let (mvp_x, mvp_y) =
                            predict_mv_16x16_l0_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0, 0);
                        let (skip_x, skip_y) =
                            predict_skip_mv_l0_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0);
                        let can_skip = mvx == skip_x
                            && mvy == skip_y
                            && sad <= skip_thresh
                            && if is_lossless {
                                chroma_skip_exact_zero(
                                    u,
                                    v,
                                    &self.recon_u,
                                    &self.recon_v,
                                    self.width,
                                    self.height,
                                    mbx,
                                    mby,
                                    skip_x,
                                    skip_y,
                                )
                            } else {
                                chroma_skip_ok(
                                    u,
                                    v,
                                    &self.recon_u,
                                    &self.recon_v,
                                    self.width,
                                    self.height,
                                    mbx,
                                    mby,
                                    skip_x,
                                    skip_y,
                                    qp,
                                )
                            };

                        let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                        let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];

                        if can_skip {
                            cabac.encode_mb_skip_flag(
                                &mut ctx,
                                CabacSliceType::P,
                                left_not_skip,
                                top_not_skip,
                                true,
                            );
                            st.mark_skip(mbx, mby);
                            copy_mb_from_ref(
                                &self.recon_y,
                                &self.recon_u,
                                &self.recon_v,
                                &mut next_recon_y,
                                &mut next_recon_u,
                                &mut next_recon_v,
                                self.width,
                                self.height,
                                mbx,
                                mby,
                                skip_x,
                                skip_y,
                            );
                            clear_mb_nz(&mut nz_luma, &mut nz_u, &mut nz_v, self.mb_w, mbx, mby);
                            mb_mvs[idx] = (skip_x, skip_y);
                            frame_mvs[idx] = (skip_x, skip_y);
                            mb_refs[idx] = 0;
                            mb_qps[idx] = cur_qp;
                            skipped_mbs += 1;
                        } else {
                            cabac.encode_mb_skip_flag(
                                &mut ctx,
                                CabacSliceType::P,
                                left_not_skip,
                                top_not_skip,
                                false,
                            );
                            let mut inter_pred_i = [0i32; 256];
                            predict_luma_block_qpel(
                                &self.recon_y,
                                self.width,
                                self.height,
                                mbx * 16,
                                mby * 16,
                                mvx,
                                mvy,
                                &mut inter_pred_i,
                            );
                            let mut inter_pred_mb = [0u8; 256];
                            for i in 0..256 {
                                inter_pred_mb[i] = inter_pred_i[i] as u8;
                            }
                            let inter_satd = mb_satd_16x16(
                                y,
                                self.width,
                                self.height,
                                mbx * 16,
                                mby * 16,
                                &inter_pred_mb,
                            );
                            let lambda_satd = (0.85_f64
                                * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0))
                            .max(1.0) as u32;
                            let edge_lossless_partial =
                                is_lossless && (mbx * 16 + 16 > w || mby * 16 + 16 > h);
                            let prefer_intra = if edge_lossless_partial {
                                true
                            } else if intra_in_p_rdo && inter_satd > u32::from(qp) * 48 {
                                let modes: &[u8] = if is_lossless {
                                    &[2u8, 3]
                                } else {
                                    &[2u8, 0, 1, 3]
                                };
                                let mut best_intra_satd = u32::MAX;
                                for &mode in modes {
                                    if (mode == 0 && mby == 0)
                                        || (mode == 1 && mbx == 0)
                                        || (mode == 3 && (mbx == 0 || mby == 0))
                                    {
                                        continue;
                                    }
                                    let ip = build_intra16_pred(
                                        &next_recon_y,
                                        self.width,
                                        self.height,
                                        mbx,
                                        mby,
                                        u32::from(mode),
                                        0,
                                    );
                                    let isatd = mb_satd_16x16(
                                        y,
                                        self.width,
                                        self.height,
                                        mbx * 16,
                                        mby * 16,
                                        &ip,
                                    );
                                    if isatd < best_intra_satd {
                                        best_intra_satd = isatd;
                                    }
                                }
                                best_intra_satd + 12 * lambda_satd < inter_satd
                            } else {
                                false
                            };
                            if prefer_intra {
                                let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                                encode_intra_16x16_mb_cabac(
                                    &mut cabac,
                                    &mut ctx,
                                    &mut st,
                                    y,
                                    u,
                                    v,
                                    &mut next_recon_y,
                                    &mut next_recon_u,
                                    &mut next_recon_v,
                                    &mut nz_luma,
                                    self.width,
                                    self.height,
                                    self.mb_w,
                                    mbx,
                                    mby,
                                    target_qp,
                                    &mut cur_qp,
                                    true,
                                    is_lossless,
                                );
                                mb_refs[idx] = -1;
                                mb_qps[idx] = cur_qp;
                                mb_mvs[idx] = (0, 0);
                                mb_is_intra[idx] = true;
                                intra_mbs += 1;
                            } else {
                                let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                                let mut chosen_ref = 0u8;
                                let mut c_mvx = mvx;
                                let mut c_mvy = mvy;
                                let mut c_mvpx = mvp_x;
                                let mut c_mvpy = mvp_y;
                                if multi_ref && sad > u32::from(qp) * 16 {
                                    let (mvp1_x, mvp1_y) = predict_mv_16x16_l0_ref(
                                        &mb_mvs,
                                        &mb_refs,
                                        self.mb_w,
                                        mbx,
                                        mby,
                                        1,
                                        0,
                                    );
                                    let (r1x, r1y, r1_sad) = ref1_mvs[idx];
                                    if r1_sad + 3 * lambda_satd < sad {
                                        chosen_ref = 1;
                                        c_mvx = r1x;
                                        c_mvy = r1y;
                                        c_mvpx = mvp1_x;
                                        c_mvpy = mvp1_y;
                                    }
                                }
                                let left_ref_nz = mbx > 0
                                    && !st.mb_skipped[st.mb_idx(mbx - 1, mby)]
                                    && mb_refs[mby * self.mb_w + mbx - 1] > 0;
                                let top_ref_nz = mby > 0
                                    && !st.mb_skipped[st.mb_idx(mbx, mby - 1)]
                                    && mb_refs[(mby - 1) * self.mb_w + mbx] > 0;
                                let (ry_ref, ru_ref, rv_ref) = if chosen_ref == 1 {
                                    (
                                        &self.prev_recon_y[..],
                                        &self.prev_recon_u[..],
                                        &self.prev_recon_v[..],
                                    )
                                } else {
                                    (&self.recon_y[..], &self.recon_u[..], &self.recon_v[..])
                                };
                                let used_8x8 = encode_inter_16x16_mb_cabac(
                                    &mut cabac,
                                    &mut ctx,
                                    &mut st,
                                    y,
                                    u,
                                    v,
                                    ry_ref,
                                    ru_ref,
                                    rv_ref,
                                    &mut next_recon_y,
                                    &mut next_recon_u,
                                    &mut next_recon_v,
                                    &mut nz_luma,
                                    self.width,
                                    self.height,
                                    self.mb_w,
                                    mbx,
                                    mby,
                                    c_mvx,
                                    c_mvy,
                                    c_mvpx,
                                    c_mvpy,
                                    target_qp,
                                    &mut cur_qp,
                                    multi_ref,
                                    chosen_ref,
                                    left_ref_nz,
                                    top_ref_nz,
                                    false,
                                    0,
                                    None,
                                    pps_transform_8x8,
                                    enable_8x8_rdo,
                                    is_lossless,
                                );
                                mb_refs[idx] = chosen_ref as i8;
                                mb_qps[idx] = cur_qp;
                                mb_is_8x8[idx] = used_8x8;
                                mb_mvs[idx] = (c_mvx, c_mvy);
                                frame_mvs[idx] = (c_mvx, c_mvy);
                                inter_mbs += 1;
                            }
                        }
                        cabac.encode_terminate(u8::from(idx + 1 == total_mbs));
                    }
                    for byte in cabac.into_bytes() {
                        bw.write_bits(u32::from(byte), 8);
                    }
                } else {
                    let mut skip_run = 0u32;
                    for (idx, &(mvx, mvy, sad)) in mvs.iter().enumerate() {
                        let (mbx, mby) = mb_coords[idx];
                        let (mvp_x, mvp_y) =
                            predict_mv_16x16(&mb_mvs, &mb_is_intra, self.mb_w, mbx, mby);
                        let (skip_x, skip_y) =
                            predict_skip_mv(&mb_mvs, &mb_is_intra, self.mb_w, mbx, mby);
                        let skip_thresh = u32::from(qp) * 10;

                        let can_skip = skip_x == mvx
                            && skip_y == mvy
                            && sad <= skip_thresh
                            && chroma_skip_ok(
                                u,
                                v,
                                &self.recon_u,
                                &self.recon_v,
                                self.width,
                                self.height,
                                mbx,
                                mby,
                                mvx,
                                mvy,
                                qp,
                            );

                        if can_skip {
                            copy_mb_from_ref(
                                &self.recon_y,
                                &self.recon_u,
                                &self.recon_v,
                                &mut next_recon_y,
                                &mut next_recon_u,
                                &mut next_recon_v,
                                self.width,
                                self.height,
                                mbx,
                                mby,
                                mvx,
                                mvy,
                            );
                            mb_mvs[idx] = (skip_x, skip_y);
                            clear_mb_nz(&mut nz_luma, &mut nz_u, &mut nz_v, self.mb_w, mbx, mby);
                            skip_run += 1;
                            skipped_mbs += 1;
                        } else {
                            bw.write_ue(skip_run);
                            skip_run = 0;
                            let prefer_intra = if intra_in_p_rdo {
                                let mut sum = 0u32;
                                let mut cnt = 0u32;
                                let bx0 = mbx * 16;
                                let by0 = mby * 16;
                                if mby > 0 {
                                    for dx in 0..16 {
                                        sum += u32::from(
                                            next_recon_y[(by0 - 1) * w + (bx0 + dx).min(w - 1)],
                                        );
                                        cnt += 1;
                                    }
                                }
                                if mbx > 0 {
                                    for dy in 0..16 {
                                        sum += u32::from(
                                            next_recon_y[(by0 + dy).min(h - 1) * w + (bx0 - 1)],
                                        );
                                        cnt += 1;
                                    }
                                }
                                let dc = if cnt > 0 {
                                    ((sum + cnt / 2) / cnt) as u8
                                } else {
                                    128u8
                                };
                                mb_sad(y, w, h, bx0, by0, &[dc; 256]) + 384 < sad
                            } else {
                                false
                            };
                            if prefer_intra {
                                encode_intra_16x16_mb(
                                    &mut bw,
                                    y,
                                    u,
                                    v,
                                    &mut next_recon_y,
                                    &mut next_recon_u,
                                    &mut next_recon_v,
                                    &mut nz_luma,
                                    &mut nz_u,
                                    &mut nz_v,
                                    self.width,
                                    self.height,
                                    self.mb_w,
                                    mbx,
                                    mby,
                                    qp,
                                    5,
                                );
                                mb_mvs[idx] = (0, 0);
                                mb_is_intra[idx] = true;
                                intra_mbs += 1;
                            } else {
                                encode_inter_16x16_mb(
                                    &mut bw,
                                    y,
                                    u,
                                    v,
                                    &self.recon_y,
                                    &self.recon_u,
                                    &self.recon_v,
                                    &mut next_recon_y,
                                    &mut next_recon_u,
                                    &mut next_recon_v,
                                    &mut nz_luma,
                                    &mut nz_u,
                                    &mut nz_v,
                                    self.width,
                                    self.height,
                                    self.mb_w,
                                    mbx,
                                    mby,
                                    mvx,
                                    mvy,
                                    mvp_x,
                                    mvp_y,
                                    qp,
                                );
                                mb_mvs[idx] = (mvx, mvy);
                                inter_mbs += 1;
                            }
                        }
                    }
                    if skip_run > 0 {
                        bw.write_ue(skip_run);
                    }
                    bw.write_rbsp_trailing_bits();
                }
            }

            let nal = rbsp_to_ebsp(nal_header, &bw.into_bytes());
            avcc_sample = Vec::with_capacity(4 + nal.len());
            avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            avcc_sample.extend_from_slice(&nal);

            let sample_bytes = avcc_sample.len() as u64;
            if let Some(hard_cap) = hard_window_cap {
                let _ = max_window_bytes;
                let paced_cap = self
                    .rate_ctrl
                    .paced_next_frame_bytes(default_dur_us, is_idr)
                    .unwrap_or(hard_cap);
                let over_hard = sample_bytes > hard_cap;
                let over_paced = attempt < 4 && qp < 51 && sample_bytes > paced_cap;
                if (over_hard || over_paced) && qp < 51 && attempt < 8 {
                    let target = if over_hard {
                        hard_cap.max(1)
                    } else {
                        paced_cap.max(1)
                    };
                    let ratio = (sample_bytes as f64) / (target as f64);
                    let step = (6.0 * ratio.log2()).ceil().clamp(2.0, 14.0) as u8;
                    qp = qp.saturating_add(step).min(51);
                    attempt += 1;
                    continue;
                }
                if over_hard && !is_idr && self.has_ref {
                    avcc_sample = self.build_all_skip_p_avcc(qp, is_anchor, true);
                    next_recon_y.copy_from_slice(&self.recon_y);
                    next_recon_u.copy_from_slice(&self.recon_u);
                    next_recon_v.copy_from_slice(&self.recon_v);
                    skipped_mbs = self.mb_w * self.mb_h;
                    intra_mbs = 0;
                    inter_mbs = 0;
                    all_skip_hold = true;
                }
            }
            break;
        }
        if is_idr {
            self.frame_num = 0;
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
        }

        if !is_lossless && !all_skip_hold {
            let mut deblock_info = Vec::with_capacity(self.mb_w * self.mb_h);
            for mby in 0..self.mb_h {
                for mbx in 0..self.mb_w {
                    let mut nz_mask = 0u16;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            if nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] != 0 {
                                nz_mask |= 1 << (dy * 4 + dx);
                            }
                        }
                    }
                    let mbi = mby * self.mb_w + mbx;
                    let m_intra = mb_is_intra[mbi];
                    deblock_info.push(MbDeblockInfo {
                        is_intra: m_intra,
                        qp: mb_qps[mbi],
                        nz_luma_mask: nz_mask,
                        mv_l0: if m_intra {
                            (0, 0)
                        } else {
                            (frame_mvs[mbi].0 as i16, frame_mvs[mbi].1 as i16)
                        },
                        ref_l0: if m_intra { -1 } else { mb_refs[mbi] },
                        mv_l1: (0, 0),
                        ref_l1: -1,
                        transform_8x8: mb_is_8x8[mbi],
                    });
                }
            }
            deblock_frame_yuv420p(
                &mut next_recon_y,
                &mut next_recon_u,
                &mut next_recon_v,
                self.width,
                self.height,
                &deblock_info,
                0,
                0,
            );
        }
        if kind == PictureKind::Anchor {
            if is_idr {
                self.has_prev_ref = false;
            } else if self.has_ref {
                std::mem::swap(&mut self.prev_recon_y, &mut self.recon_y);
                std::mem::swap(&mut self.prev_recon_u, &mut self.recon_u);
                std::mem::swap(&mut self.prev_recon_v, &mut self.recon_v);
                self.has_prev_ref = true;
            }
            self.recon_y = next_recon_y;
            self.recon_u = next_recon_u;
            self.recon_v = next_recon_v;
            self.has_ref = true;
            self.frame_num = (self.frame_num + 1) & 0x0F;
            if is_idr {
                self.poc_base = self.display_index;
            }
        }
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = if is_idr { 1 } else { self.frames_since_idr + 1 };
        self.rate_ctrl
            .update_after_frame_with_duration(avcc_sample.len() as u64, default_dur_us);

        let receipt = ExecReceipt {
            operation: "h264_real_compress_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-dct-cavlc".to_string(),
            threads: used_threads,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };

        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        (
            CompressedFrame {
                avcc_sample,
                keyframe: is_idr,
                qp_used: qp,
                pts_us,
                skipped_macroblocks: skipped_mbs,
                intra_macroblocks: intra_mbs,
                inter_macroblocks: inter_mbs,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }

    /// The order count of the picture that is being coded.
    ///
    /// The count starts again at every instant decoder refresh, because a
    /// refresh starts a new sequence of pictures.
    fn poc_lsb(&self) -> u64 {
        self.display_index.saturating_sub(self.poc_base)
    }

    /// How many frames after the moment it is decoded the picture is shown.
    fn composition_offset(&self) -> i32 {
        (self.display_index as i64 - self.pictures_coded as i64) as i32
    }

    /// How many pictures between two anchors wait for a later picture.
    fn b_frames(&self) -> u8 {
        if self.config.use_cabac {
            self.config.b_frames
        } else {
            0
        }
    }

    /// Code one source picture and hand back the pictures that are ready.
    ///
    /// A picture that waits for a later picture cannot be coded until that
    /// later picture has been coded, so a call can hand back nothing at all.
    /// The pictures come back in the order they are written to the file.
    pub fn encode_picture(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> Vec<(CompressedFrame, ExecReceipt)> {
        let display_index = self.pictures_seen;
        self.pictures_seen = self.pictures_seen.wrapping_add(1);
        let waiting = self.b_frames();
        let period = u64::from(waiting) + 1;
        if waiting == 0 || display_index % period == 0 {
            self.code_anchor(topo, y, u, v, pts_us, force_keyframe, display_index)
        } else {
            self.pending_pictures.push_back(PendingPicture {
                y: y.to_vec(),
                u: u.to_vec(),
                v: v.to_vec(),
                pts_us,
                display_index,
            });
            Vec::new()
        }
    }

    /// Code the pictures that are still waiting for a later picture.
    ///
    /// There is no later picture to wait for any more, so they are predicted
    /// from the picture before them.
    pub fn flush_pictures(
        &mut self,
        topo: &ComputeTopology,
    ) -> Vec<(CompressedFrame, ExecReceipt)> {
        let mut out = Vec::new();
        while let Some(picture) = self.pending_pictures.pop_back() {
            out.push(self.code_waiting_picture(topo, picture));
        }
        out
    }

    /// Code an ordinary picture and the pictures that wait for it.
    fn code_anchor(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
        display_index: u64,
    ) -> Vec<(CompressedFrame, ExecReceipt)> {
        let is_idr = self.picture_is_idr(y, force_keyframe);
        let mut out = Vec::new();
        if is_idr {
            // The pictures that wait for this one are shown before it, so
            // they are coded first and are predicted from the picture before
            // them.
            while let Some(picture) = self.pending_pictures.pop_back() {
                out.push(self.code_waiting_picture(topo, picture));
            }
        }
        self.display_index = display_index;
        let (frame, receipt) =
            self.encode_picture_slice(topo, y, u, v, pts_us, PictureKind::Anchor, is_idr);
        out.push((frame, receipt));
        if !is_idr {
            // The pictures that wait for this one are predicted from this one
            // and from the picture before it.
            while let Some(picture) = self.pending_pictures.pop_back() {
                out.push(self.code_b_picture(topo, picture));
            }
        }
        out
    }

    /// Code a picture that waits for a later picture that is not there.
    ///
    /// The picture is predicted from the picture before it and it is not kept
    /// as a reference.
    fn code_waiting_picture(
        &mut self,
        topo: &ComputeTopology,
        picture: PendingPicture,
    ) -> (CompressedFrame, ExecReceipt) {
        self.display_index = picture.display_index;
        self.encode_picture_slice(
            topo,
            &picture.y,
            &picture.u,
            &picture.v,
            picture.pts_us,
            PictureKind::Waiting,
            false,
        )
    }

    /// Code a picture that waits for a later picture.
    ///
    /// The picture is predicted from the picture before it and from the later
    /// picture, which is what a B picture does. Every macroblock takes the
    /// picture that predicts it best.
    fn code_b_picture(
        &mut self,
        topo: &ComputeTopology,
        picture: PendingPicture,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        self.display_index = picture.display_index;
        let profile = self.config.resolved_profile();
        let pps_transform_8x8 = profile.transform_8x8_mode();
        let enable_8x8_rdo = self.config.enable_8x8_rdo && pps_transform_8x8;
        let me_range = self.config.me_search_range;
        let subpel_refine = self.config.subpel_refine;
        let enable_vaq = self.config.enable_vaq;
        let complexity = self.compute_frame_complexity(&picture.y);
        let mut qp = self.rate_ctrl.select_qp_for_frame(false, complexity);
        let raw_yuv_bytes = picture.y.len() + picture.u.len() + picture.v.len();
        let w = self.width;
        let h = self.height;
        let default_dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);
        let hard_window_cap = self.rate_ctrl.allowed_next_frame_bytes(default_dur_us);

        let w4 = self.mb_w * 4;
        let mb_coords: Vec<(usize, usize)> = (0..self.mb_h)
            .flat_map(|mby| (0..self.mb_w).map(move |mbx| (mbx, mby)))
            .collect();
        let hpel_l0 = HpelRef::build(&self.prev_recon_y, w, h);
        let hpel_l1 = HpelRef::build(&self.recon_y, w, h);
        let (mvs_l0, me_receipt) =
            parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
                diamond_motion_search_with_opts(
                    &picture.y,
                    &hpel_l0,
                    w,
                    h,
                    mbx,
                    mby,
                    0,
                    0,
                    me_range,
                    subpel_refine,
                )
            });
        let used_threads = me_receipt.threads;
        let (mvs_l1, _) = parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
            diamond_motion_search_with_opts(
                &picture.y,
                &hpel_l1,
                w,
                h,
                mbx,
                mby,
                0,
                0,
                me_range,
                subpel_refine,
            )
        });

        let total_mbs = self.mb_w * self.mb_h;
        let mut avcc_sample;
        let mut attempt = 0u8;
        loop {
            let qp_delta = i32::from(qp) - 26;
            let mut bw = BitWriter::new();
            let mut next_recon_y = vec![128u8; w * h];
            let mut next_recon_u = vec![128u8; (w / 2) * (h / 2)];
            let mut next_recon_v = vec![128u8; (w / 2) * (h / 2)];
            let mut nz_luma = vec![0u8; w4 * self.mb_h * 4];
            let mut mb_qps = vec![qp; total_mbs];
            let mb_is_intra = vec![false; total_mbs];
            let mut mb_is_8x8 = vec![false; total_mbs];
            let mut mb_refs = vec![0i8; total_mbs];
            let mut frame_mvs = vec![(0i32, 0i32); total_mbs];
            let frame_vaq_qps = if enable_vaq {
                compute_frame_vaq_qps(
                    &picture.y,
                    w,
                    h,
                    self.mb_w,
                    self.mb_h,
                    qp,
                    self.rate_ctrl.qp_min,
                )
            } else {
                vec![qp; total_mbs]
            };

            bw.write_ue(0); // first_mb_in_slice
            bw.write_ue(6); // slice_type = B (all B)
            bw.write_ue(0); // pic_parameter_set_id
            bw.write_bits(self.frame_num & 0x0F, 4); // frame_num
            bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
            bw.write_bit(false); // direct_spatial_mv_pred_flag
            bw.write_bit(true); // num_ref_idx_active_override_flag = 1
            bw.write_ue(0); // num_ref_idx_l0_active_minus1
            bw.write_ue(0); // num_ref_idx_l1_active_minus1
            bw.write_bit(false); // ref_pic_list_modification_flag_l0
            bw.write_bit(false); // ref_pic_list_modification_flag_l1
            bw.write_ue(0); // cabac_init_idc = 0
            bw.write_se(qp_delta); // slice_qp_delta
            bw.write_ue(0); // disable_deblocking_filter_idc = 0
            bw.write_se(0); // slice_alpha_c0_offset_div2
            bw.write_se(0); // slice_beta_offset_div2

            bw.write_cabac_align_one_bits();
            let mut cabac = CabacEncoder::new();
            let mut ctx = init_cabac_contexts(CabacSliceType::B, qp);
            let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
            let mut cur_qp = qp;
            let mut mb_mvs = vec![(0i32, 0i32); total_mbs];
            let lambda = (0.85_f64 * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0)).max(1.0) as u64;

            for idx in 0..total_mbs {
                let mbx = idx % self.mb_w;
                let mby = idx / self.mb_w;
                let (mv_l0x, mv_l0y, sad_l0) = mvs_l0[idx];
                let (mv_l1x, mv_l1y, sad_l1) = mvs_l1[idx];
                let (mvp_l0x, mvp_l0y) =
                    predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0, 0);
                let (mvp_l1x, mvp_l1y) =
                    predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 1, 0);
                let cost_l0 = u64::from(sad_l0)
                    + lambda * mvd_bits(mv_l0x - mvp_l0x, mv_l0y - mvp_l0y);
                let cost_l1 = u64::from(sad_l1)
                    + lambda * mvd_bits(mv_l1x - mvp_l1x, mv_l1y - mvp_l1y);
                let list = u8::from(cost_l1 < cost_l0);
                let (mvx, mvy, mvp_x, mvp_y) = if list == 0 {
                    (mv_l0x, mv_l0y, mvp_l0x, mvp_l0y)
                } else {
                    (mv_l1x, mv_l1y, mvp_l1x, mvp_l1y)
                };

                let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];
                cabac.encode_mb_skip_flag(
                    &mut ctx,
                    CabacSliceType::B,
                    left_not_skip,
                    top_not_skip,
                    false,
                );

                let (ry_ref, ru_ref, rv_ref) = if list == 0 {
                    (&self.prev_recon_y[..], &self.prev_recon_u[..], &self.prev_recon_v[..])
                } else {
                    (&self.recon_y[..], &self.recon_u[..], &self.recon_v[..])
                };
                let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                let used_8x8 = encode_inter_16x16_mb_cabac(
                    &mut cabac,
                    &mut ctx,
                    &mut st,
                    &picture.y,
                    &picture.u,
                    &picture.v,
                    ry_ref,
                    ru_ref,
                    rv_ref,
                    &mut next_recon_y,
                    &mut next_recon_u,
                    &mut next_recon_v,
                    &mut nz_luma,
                    w,
                    h,
                    self.mb_w,
                    mbx,
                    mby,
                    mvx,
                    mvy,
                    mvp_x,
                    mvp_y,
                    target_qp,
                    &mut cur_qp,
                    false,
                    0,
                    false,
                    false,
                    true,
                    list,
                    None,
                    pps_transform_8x8,
                    enable_8x8_rdo,
                    false,
                );
                mb_refs[idx] = list as i8;
                mb_qps[idx] = cur_qp;
                mb_is_8x8[idx] = used_8x8;
                mb_mvs[idx] = (mvx, mvy);
                frame_mvs[idx] = (mvx, mvy);
                cabac.encode_terminate(u8::from(idx + 1 == total_mbs));
            }
            for byte in cabac.into_bytes() {
                bw.write_bits(u32::from(byte), 8);
            }

            let mut deblock_info = Vec::with_capacity(total_mbs);
            for mby in 0..self.mb_h {
                for mbx in 0..self.mb_w {
                    let mut nz_mask = 0u16;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            if nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] != 0 {
                                nz_mask |= 1 << (dy * 4 + dx);
                            }
                        }
                    }
                    let mbi = mby * self.mb_w + mbx;
                    deblock_info.push(MbDeblockInfo {
                        is_intra: mb_is_intra[mbi],
                        qp: mb_qps[mbi],
                        nz_luma_mask: nz_mask,
                        mv_l0: (frame_mvs[mbi].0 as i16, frame_mvs[mbi].1 as i16),
                        ref_l0: mb_refs[mbi],
                        mv_l1: (0, 0),
                        ref_l1: -1,
                        transform_8x8: mb_is_8x8[mbi],
                    });
                }
            }
            deblock_frame_yuv420p(
                &mut next_recon_y,
                &mut next_recon_u,
                &mut next_recon_v,
                w,
                h,
                &deblock_info,
                0,
                0,
            );

            let nal = rbsp_to_ebsp(0x01, &bw.into_bytes());
            avcc_sample = Vec::with_capacity(4 + nal.len());
            avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            avcc_sample.extend_from_slice(&nal);

            if let Some(hard_cap) = hard_window_cap {
                let sample_bytes = avcc_sample.len() as u64;
                let paced_cap = self
                    .rate_ctrl
                    .paced_next_frame_bytes(default_dur_us, false)
                    .unwrap_or(hard_cap);
                let over_hard = sample_bytes > hard_cap;
                let over_paced = attempt < 4 && qp < 51 && sample_bytes > paced_cap;
                if (over_hard || over_paced) && qp < 51 && attempt < 8 {
                    let target = if over_hard {
                        hard_cap.max(1)
                    } else {
                        paced_cap.max(1)
                    };
                    let ratio = (sample_bytes as f64) / (target as f64);
                    let step = (6.0 * ratio.log2()).ceil().clamp(2.0, 14.0) as u8;
                    qp = qp.saturating_add(step).min(51);
                    attempt += 1;
                    continue;
                }
                if over_hard && self.has_ref {
                    avcc_sample = self.build_all_skip_p_avcc(qp, false, true);
                }
            }
            break;
        }

        // The picture is not kept as a reference, so the pictures that follow
        // it are still predicted from the picture before it.
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr += 1;
        self.rate_ctrl
            .update_after_frame_with_duration(avcc_sample.len() as u64, default_dur_us);

        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        let receipt = ExecReceipt {
            operation: "h264_real_compress_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-dct-cavlc".to_string(),
            threads: used_threads,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };

        (
            CompressedFrame {
                avcc_sample,
                keyframe: false,
                qp_used: qp,
                pts_us: picture.pts_us,
                skipped_macroblocks: 0,
                intra_macroblocks: 0,
                inter_macroblocks: total_mbs,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }
}

/// The number of bits a motion vector difference takes.
fn mvd_bits(mvd_x: i32, mvd_y: i32) -> u64 {
    let cost = |value: i32| -> u64 {
        let magnitude = value.unsigned_abs();
        if magnitude == 0 {
            1
        } else {
            2 * u64::from(32 - magnitude.leading_zeros()) + 3
        }
    };
    cost(mvd_x) + cost(mvd_y)
}

/// The kind of picture that is being coded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PictureKind {
    /// An ordinary picture. It is predicted from the picture before it and
    /// it is kept as a reference for the pictures that follow it.
    Anchor,
    /// A picture that waits for a later picture. It is predicted from the
    /// picture before it and it is not kept as a reference.
    Waiting,
}

fn clear_mb_nz(
    nz_luma: &mut [u8],
    nz_u: &mut [u8],
    nz_v: &mut [u8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
) {
    let w4 = mb_w * 4;
    for dy in 0..4 {
        for dx in 0..4 {
            nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
        }
    }
    let w2 = mb_w * 2;
    for dy in 0..2 {
        for dx in 0..2 {
            nz_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            nz_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
        }
    }
}

fn median3(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

/// ITU-T H.264 Section 8.4.1.3.1: ref-aware median MV predictor for 16x16 partition
/// (treats Intra neighbors as refIdx = -1 per spec so Intra-in-P MBs never desync MVP).
fn predict_mv_16x16(
    mb_mvs: &[(i32, i32)],
    mb_is_intra: &[bool],
    mb_w: usize,
    mbx: usize,
    mby: usize,
) -> (i32, i32) {
    let avail_a = mbx > 0;
    let avail_b = mby > 0;
    let avail_c = mby > 0 && (mbx + 1) < mb_w;
    let avail_d = mby > 0 && mbx > 0;

    let idx_a = if avail_a { Some(mby * mb_w + mbx - 1) } else { None };
    let idx_b = if avail_b { Some((mby - 1) * mb_w + mbx) } else { None };
    let idx_c = if avail_c {
        Some((mby - 1) * mb_w + mbx + 1)
    } else if avail_d {
        Some((mby - 1) * mb_w + mbx - 1)
    } else {
        None
    };

    let ref_a = idx_a.is_some_and(|i| !mb_is_intra[i]);
    let ref_b = idx_b.is_some_and(|i| !mb_is_intra[i]);
    let ref_c = idx_c.is_some_and(|i| !mb_is_intra[i]);

    let mv_a = if ref_a { mb_mvs[idx_a.unwrap()] } else { (0, 0) };
    let mv_b = if ref_b { mb_mvs[idx_b.unwrap()] } else { (0, 0) };
    let mv_c = if ref_c { mb_mvs[idx_c.unwrap()] } else { (0, 0) };

    if !avail_b && idx_c.is_none() {
        return mv_a;
    }
    let count = usize::from(ref_a) + usize::from(ref_b) + usize::from(ref_c);
    if count == 1 {
        if ref_a {
            mv_a
        } else if ref_b {
            mv_b
        } else {
            mv_c
        }
    } else {
        (
            median3(mv_a.0, mv_b.0, mv_c.0),
            median3(mv_a.1, mv_b.1, mv_c.1),
        )
    }
}

/// ITU-T H.264 Section 8.4.1.1: P_Skip MV derivation (ref-aware for Intra neighbors).
fn predict_skip_mv(
    mb_mvs: &[(i32, i32)],
    mb_is_intra: &[bool],
    mb_w: usize,
    mbx: usize,
    mby: usize,
) -> (i32, i32) {
    if mbx == 0 || mby == 0 {
        return (0, 0);
    }
    let ia = mby * mb_w + mbx - 1;
    let ib = (mby - 1) * mb_w + mbx;
    if (!mb_is_intra[ia] && mb_mvs[ia] == (0, 0)) || (!mb_is_intra[ib] && mb_mvs[ib] == (0, 0)) {
        return (0, 0);
    }
    predict_mv_16x16(mb_mvs, mb_is_intra, mb_w, mbx, mby)
}

/// ITU-T H.264 §8.4.1.3.1 median luma motion vector prediction.
///
/// A neighbouring macroblock only offers its motion vector to the reference
/// list it was predicted from, so a macroblock that took the other list
/// counts as absent for this one.
fn predict_mv_16x16_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
    cur_list: i8,
    slice_top: usize,
) -> (i32, i32) {
    let avail_a = mbx > 0;
    let avail_b = mby > slice_top;
    let avail_c = mby > slice_top && (mbx + 1) < mb_w;
    let avail_d = mby > slice_top && mbx > 0;

    let idx_a = if avail_a { Some(mby * mb_w + mbx - 1) } else { None };
    let idx_b = if avail_b { Some((mby - 1) * mb_w + mbx) } else { None };
    let idx_c = if avail_c {
        Some((mby - 1) * mb_w + mbx + 1)
    } else if avail_d {
        Some((mby - 1) * mb_w + mbx - 1)
    } else {
        None
    };

    // The motion vector and the reference index of a neighbouring partition
    // that is absent, that is coded as an intra macroblock, or that did not
    // use this reference list.
    let mut mv_a = (0i32, 0i32);
    let mut ref_a = -1i8;
    let mut mv_b = (0i32, 0i32);
    let mut ref_b = -1i8;
    let mut mv_c = (0i32, 0i32);
    let mut ref_c = -1i8;
    if let Some(i) = idx_a {
        if mb_refs[i] == cur_list {
            mv_a = mb_mvs[i];
            ref_a = 0;
        }
    }
    if let Some(i) = idx_b {
        if mb_refs[i] == cur_list {
            mv_b = mb_mvs[i];
            ref_b = 0;
        }
    }
    if let Some(i) = idx_c {
        if mb_refs[i] == cur_list {
            mv_c = mb_mvs[i];
            ref_c = 0;
        }
    }

    // When the second and the third neighbour are absent and the first one is
    // there, the first one stands in for both of them.
    if !avail_b && idx_c.is_none() && avail_a {
        mv_b = mv_a;
        ref_b = ref_a;
        mv_c = mv_a;
        ref_c = ref_a;
    }

    let matches_a = ref_a == 0;
    let matches_b = ref_b == 0;
    let matches_c = ref_c == 0;
    let count = usize::from(matches_a) + usize::from(matches_b) + usize::from(matches_c);
    if count == 1 {
        if matches_a {
            mv_a
        } else if matches_b {
            mv_b
        } else {
            mv_c
        }
    } else {
        (median3(mv_a.0, mv_b.0, mv_c.0), median3(mv_a.1, mv_b.1, mv_c.1))
    }
}

/// ITU-T H.264 §8.4.1.3.1 List-0 median MV predictor for P-slices where
/// `mb_refs[i]` holds `ref_idx_l0` (`0`, `1`, ...) or `-1` for intra MBs.
/// Unlike B-slice cross-list exclusion, every inter neighbour on List 0 keeps
/// its actual motion vector in the median even when its `ref_idx_l0` differs
/// from `target_ref`; `target_ref` only drives the single-match shortcut.
fn predict_mv_16x16_l0_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
    target_ref: i8,
    slice_top: usize,
) -> (i32, i32) {
    let avail_a = mbx > 0;
    let avail_b = mby > slice_top;
    let avail_c = mby > slice_top && (mbx + 1) < mb_w;
    let avail_d = mby > slice_top && mbx > 0;

    let idx_a = if avail_a { Some(mby * mb_w + mbx - 1) } else { None };
    let idx_b = if avail_b { Some((mby - 1) * mb_w + mbx) } else { None };
    let idx_c = if avail_c {
        Some((mby - 1) * mb_w + mbx + 1)
    } else if avail_d {
        Some((mby - 1) * mb_w + mbx - 1)
    } else {
        None
    };

    let mut mv_a = (0i32, 0i32);
    let mut ref_a = -1i8;
    let mut mv_b = (0i32, 0i32);
    let mut ref_b = -1i8;
    let mut mv_c = (0i32, 0i32);
    let mut ref_c = -1i8;
    if let Some(i) = idx_a {
        if mb_refs[i] >= 0 {
            mv_a = mb_mvs[i];
            ref_a = mb_refs[i];
        }
    }
    if let Some(i) = idx_b {
        if mb_refs[i] >= 0 {
            mv_b = mb_mvs[i];
            ref_b = mb_refs[i];
        }
    }
    if let Some(i) = idx_c {
        if mb_refs[i] >= 0 {
            mv_c = mb_mvs[i];
            ref_c = mb_refs[i];
        }
    }

    if !avail_b && idx_c.is_none() && avail_a {
        return mv_a;
    }

    let matches_a = ref_a == target_ref;
    let matches_b = ref_b == target_ref;
    let matches_c = ref_c == target_ref;
    let count = usize::from(matches_a) + usize::from(matches_b) + usize::from(matches_c);
    if count == 1 {
        if matches_a {
            mv_a
        } else if matches_b {
            mv_b
        } else {
            mv_c
        }
    } else {
        (median3(mv_a.0, mv_b.0, mv_c.0), median3(mv_a.1, mv_b.1, mv_c.1))
    }
}

/// ITU-T H.264 §8.4.1.1 List-0 ref_idx-aware P_Skip MV derivation (P_Skip always uses ref_idx_l0 = 0).
fn predict_skip_mv_l0_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
    slice_top: usize,
) -> (i32, i32) {
    if mbx == 0 || mby == slice_top {
        return (0, 0);
    }
    let ia = mby * mb_w + mbx - 1;
    let ib = (mby - 1) * mb_w + mbx;
    if (mb_refs[ia] == 0 && mb_mvs[ia] == (0, 0)) || (mb_refs[ib] == 0 && mb_mvs[ib] == (0, 0)) {
        return (0, 0);
    }
    predict_mv_16x16_l0_ref(mb_mvs, mb_refs, mb_w, mbx, mby, 0, slice_top)
}

/// ITU-T H.264 §8.4.1.1 ref_idx-aware P_Skip MV derivation (P_Skip always uses ref_idx_l0 = 0).
#[allow(dead_code)]
fn predict_skip_mv_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
    slice_top: usize,
) -> (i32, i32) {
    if mbx == 0 || mby == slice_top {
        return (0, 0);
    }
    let ia = mby * mb_w + mbx - 1;
    let ib = (mby - 1) * mb_w + mbx;
    if (mb_refs[ia] == 0 && mb_mvs[ia] == (0, 0)) || (mb_refs[ib] == 0 && mb_mvs[ib] == (0, 0)) {
        return (0, 0);
    }
    predict_mv_16x16_ref(mb_mvs, mb_refs, mb_w, mbx, mby, 0, slice_top)
}

/// Fast local full-pel + quarter-pel diamond search in ref1 (prev_recon_y) around (0,0) and mvp.
fn search_ref1_mb(
    y: &[u8],
    ref_y: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mvp: (i32, i32),
) -> (i32, i32, u32) {
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    let eval_fpel = |dx_f: i32, dy_f: i32| -> u32 {
        let rx0 = bx + dx_f;
        let ry0 = by + dy_f;
        if bx >= 0 && by >= 0 && (bx as usize) + 16 <= w && (by as usize) + 16 <= h
            && rx0 >= 0 && ry0 >= 0 && (rx0 as usize) + 16 <= w && (ry0 as usize) + 16 <= h
        {
            return sad_16x16_inbounds(
                &y[(by as usize) * w + (bx as usize)..], w,
                &ref_y[(ry0 as usize) * w + (rx0 as usize)..], w,
            );
        }
        let mut sad = 0u32;
        for dy in 0..16 {
            let sy = (by + dy).clamp(0, h as i32 - 1) as usize;
            let ry = (by + dy + dy_f).clamp(0, h as i32 - 1) as usize;
            let srow = &y[sy * w..];
            let rrow = &ref_y[ry * w..];
            for dx in 0..16 {
                let sx = (bx + dx).clamp(0, w as i32 - 1) as usize;
                let rx = (bx + dx + dx_f).clamp(0, w as i32 - 1) as usize;
                sad += srow[sx].abs_diff(rrow[rx]) as u32;
            }
        }
        sad
    };
    let mut best_fx = 0i32;
    let mut best_fy = 0i32;
    let mut best_sad = eval_fpel(0, 0);
    let mpx = (mvp.0 / 4).clamp(-16, 16);
    let mpy = (mvp.1 / 4).clamp(-16, 16);
    if mpx != 0 || mpy != 0 {
        let s = eval_fpel(mpx, mpy);
        if s < best_sad { best_sad = s; best_fx = mpx; best_fy = mpy; }
    }
    // 2-step diamond search (step 2, then step 1)
    for step in [4i32, 2, 1] {
        let mut improved = true;
        let mut iters = 0;
        while improved && iters < 3 {
            improved = false;
            iters += 1;
            let (cx, cy) = (best_fx, best_fy);
            for (ox, oy) in [(-step, 0), (step, 0), (0, -step), (0, step)] {
                let nx = (cx + ox).clamp(-24, 24);
                let ny = (cy + oy).clamp(-24, 24);
                let s = eval_fpel(nx, ny);
                if s < best_sad {
                    best_sad = s;
                    best_fx = nx;
                    best_fy = ny;
                    improved = true;
                }
            }
        }
    }
    // Refine to half-pel then quarter-pel
    let mut best_qx = best_fx * 4;
    let mut best_qy = best_fy * 4;
    for step in [2i32, 1] {
        let (cx, cy) = (best_qx, best_qy);
        for (ox, oy) in [(-step, 0), (step, 0), (0, -step), (0, step)] {
            let nx = cx + ox;
            let ny = cy + oy;
            let mut sad = 0u32;
            for dy in 0..16 {
                let sy = (by + dy).clamp(0, h as i32 - 1) as usize;
                for dx in 0..16 {
                    let sx = (bx + dx).clamp(0, w as i32 - 1) as usize;
                    let p = sample_luma_qpel(ref_y, w, h, sx as i32, sy as i32, nx, ny);
                    sad += y[sy * w + sx].abs_diff(p) as u32;
                }
            }
            if sad < best_sad {
                best_sad = sad;
                best_qx = nx;
                best_qy = ny;
            }
        }
    }
    (best_qx, best_qy, best_sad)
}


fn sample_clamped(plane: &[u8], w: usize, h: usize, x: i32, y: i32) -> u8 {
    let cx = x.clamp(0, (w - 1) as i32) as usize;
    let cy = y.clamp(0, (h - 1) as i32) as usize;
    plane[cy * w + cx]
}

/// The six-tap horizontal half-pel sum at a sample that is known to be inside
/// the picture, so no clamped reads are needed.
#[inline]
fn hpel_h_raw(plane: &[u8], w: usize, x: usize, y: usize) -> i32 {
    let i = y * w + x;
    i32::from(plane[i - 2])
        - 5 * i32::from(plane[i - 1])
        + 20 * i32::from(plane[i])
        + 20 * i32::from(plane[i + 1])
        - 5 * i32::from(plane[i + 2])
        + i32::from(plane[i + 3])
}

/// The six-tap vertical half-pel sum at a sample that is known to be inside
/// the picture.
#[inline]
fn hpel_v_raw(plane: &[u8], w: usize, x: usize, y: usize) -> i32 {
    let i = y * w + x;
    i32::from(plane[i - 2 * w])
        - 5 * i32::from(plane[i - w])
        + 20 * i32::from(plane[i])
        + 20 * i32::from(plane[i + w])
        - 5 * i32::from(plane[i + 2 * w])
        + i32::from(plane[i + 3 * w])
}

/// Unrounded horizontal six-tap for sixteen consecutive samples of one row,
/// eight samples at a time with NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn hpel_h_raw_row16_neon(prow: *const u8, out: *mut i32) {
    use std::arch::aarch64::*;
    let mut c = 0usize;
    while c < 16 {
        let q = prow.add(c);
        let v = hpel6_u8x8(
            vld1_u8(q),
            vld1_u8(q.add(1)),
            vld1_u8(q.add(2)),
            vld1_u8(q.add(3)),
            vld1_u8(q.add(4)),
            vld1_u8(q.add(5)),
        );
        vst1q_s32(out.add(c), vmovl_s16(vget_low_s16(v)));
        vst1q_s32(out.add(c + 4), vmovl_s16(vget_high_s16(v)));
        c += 8;
    }
}

/// Unrounded vertical six-tap for one row of up to seventeen columns with NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn hpel_v_raw_row_neon(
    r0: *const u8,
    r1: *const u8,
    r2: *const u8,
    r3: *const u8,
    r4: *const u8,
    r5: *const u8,
    out: *mut i32,
    cols: usize,
) {
    use std::arch::aarch64::*;
    let mut c = 0usize;
    while c + 8 <= cols {
        let v = hpel6_u8x8(
            vld1_u8(r0.add(c)),
            vld1_u8(r1.add(c)),
            vld1_u8(r2.add(c)),
            vld1_u8(r3.add(c)),
            vld1_u8(r4.add(c)),
            vld1_u8(r5.add(c)),
        );
        vst1q_s32(out.add(c), vmovl_s16(vget_low_s16(v)));
        vst1q_s32(out.add(c + 4), vmovl_s16(vget_high_s16(v)));
        c += 8;
    }
    while c < cols {
        let value = i32::from(*r0.add(c))
            - 5 * i32::from(*r1.add(c))
            + 20 * i32::from(*r2.add(c))
            + 20 * i32::from(*r3.add(c))
            - 5 * i32::from(*r4.add(c))
            + i32::from(*r5.add(c));
        *out.add(c) = value;
        c += 1;
    }
}

/// Quarter-pel luma motion compensation for a whole 16x16 block.
///
/// Gives the same samples as calling sample_luma_qpel for every pixel of the
/// block, but each half-pel filter runs once per sample the fractional offsets
/// read, and the clamped reads of the scalar path are skipped when the block
/// sits well inside the reference picture.
fn predict_luma_block_qpel(
    plane: &[u8],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
    qmvx: i32,
    qmvy: i32,
    out: &mut [i32; 256],
) {
    let ix0 = bx as i32 + (qmvx >> 2);
    let iy0 = by as i32 + (qmvy >> 2);
    let fx = qmvx & 3;
    let fy = qmvy & 3;
    let interior = bx + 16 <= w
        && by + 16 <= h
        && ix0 >= 2
        && iy0 >= 2
        && (ix0 as usize) + 20 <= w
        && (iy0 as usize) + 19 <= h;
    if !interior {
        for dy in 0..16 {
            let py = (by + dy).min(h - 1) as i32;
            for dx in 0..16 {
                let px = (bx + dx).min(w - 1) as i32;
                out[dy * 16 + dx] =
                    i32::from(sample_luma_qpel(plane, w, h, px, py, qmvx, qmvy));
            }
        }
        return;
    }
    let ux = ix0 as usize;
    let uy = iy0 as usize;
    if fx == 0 && fy == 0 {
        for dy in 0..16 {
            let row = &plane[(uy + dy) * w + ux..][..16];
            for dx in 0..16 {
                out[dy * 16 + dx] = i32::from(row[dx]);
            }
        }
        return;
    }
    let mut hraw = [[0i32; 16]; 21];
    let need_j = (fx == 2 && fy != 0) || (fy == 2 && fx != 0);
    if fx != 0 {
        if need_j {
            for (r, hrow) in hraw.iter_mut().enumerate() {
                let row_y = uy - 2 + r;
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    hpel_h_raw_row16_neon(plane.as_ptr().add(row_y * w + ux - 2), hrow.as_mut_ptr());
                }
                #[cfg(not(target_arch = "aarch64"))]
                for (c, cell) in hrow.iter_mut().enumerate() {
                    *cell = hpel_h_raw(plane, w, ux + c, row_y);
                }
            }
        } else {
            let base_r = if fy == 3 { 3 } else { 2 };
            for dy in 0..16 {
                let row_y = uy + base_r - 2 + dy;
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    hpel_h_raw_row16_neon(
                        plane.as_ptr().add(row_y * w + ux - 2),
                        hraw[base_r + dy].as_mut_ptr(),
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                for c in 0..16 {
                    hraw[base_r + dy][c] = hpel_h_raw(plane, w, ux + c, row_y);
                }
            }
        }
    }
    let mut vraw = [[0i32; 17]; 16];
    if fy != 0 && fx != 2 {
        let cols = if fx == 0 { 16 } else { 17 };
        for dy in 0..16 {
            let row_y = uy + dy;
            #[cfg(target_arch = "aarch64")]
            unsafe {
                let base = plane.as_ptr().add(ux);
                hpel_v_raw_row_neon(
                    base.add((row_y - 2) * w),
                    base.add((row_y - 1) * w),
                    base.add(row_y * w),
                    base.add((row_y + 1) * w),
                    base.add((row_y + 2) * w),
                    base.add((row_y + 3) * w),
                    vraw[dy].as_mut_ptr(),
                    cols,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            for c in 0..cols {
                vraw[dy][c] = hpel_v_raw(plane, w, ux + c, uy + dy);
            }
        }
    }
    let g = |dx: usize, dy: usize| -> i32 { i32::from(plane[(uy + dy) * w + ux + dx]) };
    let b_at = |dx: usize, r: usize| -> i32 { ((hraw[r][dx] + 16) >> 5).clamp(0, 255) };
    let h1_at = |dx: usize, dy: usize| -> i32 { ((vraw[dy][dx] + 16) >> 5).clamp(0, 255) };
    let j_at = |dx: usize, dy: usize| -> i32 {
        let j = hraw[dy][dx] - 5 * hraw[dy + 1][dx]
            + 20 * hraw[dy + 2][dx]
            + 20 * hraw[dy + 3][dx]
            - 5 * hraw[dy + 4][dx]
            + hraw[dy + 5][dx];
        ((j + 512) >> 10).clamp(0, 255)
    };
    match (fx, fy) {
        (2, 0) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = b_at(dx, dy + 2);
                }
            }
        }
        (0, 2) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = h1_at(dx, dy);
                }
            }
        }
        (1, 0) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (g(dx, dy) + b_at(dx, dy + 2) + 1) >> 1;
                }
            }
        }
        (3, 0) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (g(dx + 1, dy) + b_at(dx, dy + 2) + 1) >> 1;
                }
            }
        }
        (0, 1) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (g(dx, dy) + h1_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (0, 3) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (g(dx, dy + 1) + h1_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (1, 1) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 2) + h1_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (3, 1) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 2) + h1_at(dx + 1, dy) + 1) >> 1;
                }
            }
        }
        (1, 3) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 3) + h1_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (3, 3) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 3) + h1_at(dx + 1, dy) + 1) >> 1;
                }
            }
        }
        (2, 1) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 2) + j_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (2, 2) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = j_at(dx, dy);
                }
            }
        }
        (2, 3) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (b_at(dx, dy + 3) + j_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (1, 2) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (h1_at(dx, dy) + j_at(dx, dy) + 1) >> 1;
                }
            }
        }
        (3, 2) => {
            for dy in 0..16 {
                for dx in 0..16 {
                    out[dy * 16 + dx] = (h1_at(dx + 1, dy) + j_at(dx, dy) + 1) >> 1;
                }
            }
        }
        _ => {
            for dy in 0..16 {
                let py = (by + dy).min(h - 1) as i32;
                for dx in 0..16 {
                    let px = (bx + dx).min(w - 1) as i32;
                    out[dy * 16 + dx] =
                        i32::from(sample_luma_qpel(plane, w, h, px, py, qmvx, qmvy));
                }
            }
        }
    }
}

/// ITU-T H.264 §8.4.2.2.1: 6-tap Wiener half-pel filter [1, -5, 20, 20, -5, 1]
#[inline]
fn luma_hpel_h(plane: &[u8], w: usize, h: usize, x: i32, y: i32) -> i32 {
    i32::from(sample_clamped(plane, w, h, x - 2, y))
        - 5 * i32::from(sample_clamped(plane, w, h, x - 1, y))
        + 20 * i32::from(sample_clamped(plane, w, h, x, y))
        + 20 * i32::from(sample_clamped(plane, w, h, x + 1, y))
        - 5 * i32::from(sample_clamped(plane, w, h, x + 2, y))
        + i32::from(sample_clamped(plane, w, h, x + 3, y))
}

#[inline]
fn luma_hpel_v(plane: &[u8], w: usize, h: usize, x: i32, y: i32) -> i32 {
    i32::from(sample_clamped(plane, w, h, x, y - 2))
        - 5 * i32::from(sample_clamped(plane, w, h, x, y - 1))
        + 20 * i32::from(sample_clamped(plane, w, h, x, y))
        + 20 * i32::from(sample_clamped(plane, w, h, x, y + 1))
        - 5 * i32::from(sample_clamped(plane, w, h, x, y + 2))
        + i32::from(sample_clamped(plane, w, h, x, y + 3))
}

/// ITU-T H.264 §8.4.2.2.1: exact quarter-pel luma motion compensation for all 16 (fx, fy) positions.
fn sample_luma_qpel(
    plane: &[u8],
    w: usize,
    h: usize,
    x: i32,
    y: i32,
    qmvx: i32,
    qmvy: i32,
) -> u8 {
    let ix = x + (qmvx >> 2);
    let iy = y + (qmvy >> 2);
    let fx = qmvx & 3;
    let fy = qmvy & 3;
    match (fx, fy) {
        (0, 0) => sample_clamped(plane, w, h, ix, iy),
        (2, 0) => ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255) as u8,
        (0, 2) => ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255) as u8,
        (1, 0) => {
            let g = i32::from(sample_clamped(plane, w, h, ix, iy));
            let b = ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + b + 1) >> 1) as u8
        }
        (3, 0) => {
            let g = i32::from(sample_clamped(plane, w, h, ix + 1, iy));
            let b = ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + b + 1) >> 1) as u8
        }
        (0, 1) => {
            let g = i32::from(sample_clamped(plane, w, h, ix, iy));
            let h1 = ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + h1 + 1) >> 1) as u8
        }
        (0, 3) => {
            let g = i32::from(sample_clamped(plane, w, h, ix, iy + 1));
            let h1 = ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + h1 + 1) >> 1) as u8
        }
        (2, 2) => {
            let j1 = luma_hpel_h(plane, w, h, ix, iy - 2)
                - 5 * luma_hpel_h(plane, w, h, ix, iy - 1)
                + 20 * luma_hpel_h(plane, w, h, ix, iy)
                + 20 * luma_hpel_h(plane, w, h, ix, iy + 1)
                - 5 * luma_hpel_h(plane, w, h, ix, iy + 2)
                + luma_hpel_h(plane, w, h, ix, iy + 3);
            ((j1 + 512) >> 10).clamp(0, 255) as u8
        }
        (1, 2) => {
            let h1 = ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel(plane, w, h, ix, iy, 2, 2));
            ((h1 + j + 1) >> 1) as u8
        }
        (3, 2) => {
            let h1 = ((luma_hpel_v(plane, w, h, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel(plane, w, h, ix, iy, 2, 2));
            ((h1 + j + 1) >> 1) as u8
        }
        (2, 1) => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel(plane, w, h, ix, iy, 2, 2));
            ((b + j + 1) >> 1) as u8
        }
        (2, 3) => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel(plane, w, h, ix, iy, 2, 2));
            ((b + j + 1) >> 1) as u8
        }
        (1, 1) => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            let h1 = ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        (3, 1) => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            let h1 = ((luma_hpel_v(plane, w, h, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        (1, 3) => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let h1 = ((luma_hpel_v(plane, w, h, ix, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        _ => {
            let b = ((luma_hpel_h(plane, w, h, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let h1 = ((luma_hpel_v(plane, w, h, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
    }
}

/// ITU-T H.264 Section 8.4.2.2.2: 1/8-pel bilinear chroma motion compensation
/// directly from quarter-pel luma MV (qmvx, qmvy) (in 4:2:0, 1/4-pel luma == 1/8-pel chroma).
fn sample_chroma_mc(
    plane: &[u8],
    cw: usize,
    ch: usize,
    cx: i32,
    cy: i32,
    qmvx: i32,
    qmvy: i32,
) -> u8 {
    let mvx_8 = qmvx;
    let mvy_8 = qmvy;
    let ix = cx + (mvx_8 >> 3);
    let iy = cy + (mvy_8 >> 3);
    let fx = mvx_8 & 7;
    let fy = mvy_8 & 7;
    if fx == 0 && fy == 0 {
        return sample_clamped(plane, cw, ch, ix, iy);
    }
    let a = i32::from(sample_clamped(plane, cw, ch, ix, iy));
    let b = i32::from(sample_clamped(plane, cw, ch, ix + 1, iy));
    let c = i32::from(sample_clamped(plane, cw, ch, ix, iy + 1));
    let d = i32::from(sample_clamped(plane, cw, ch, ix + 1, iy + 1));
    let val = ((8 - fx) * (8 - fy) * a
        + fx * (8 - fy) * b
        + (8 - fx) * fy * c
        + fx * fy * d
        + 32)
        >> 6;
    val.clamp(0, 255) as u8
}

#[allow(clippy::too_many_arguments)]
fn chroma_skip_ok(
    u: &[u8],
    v: &[u8],
    ref_u: &[u8],
    ref_v: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mvx: i32,
    mvy: i32,
    qp: u8,
) -> bool {
    let cw = w / 2;
    let ch = h / 2;
    let bx = (mbx * 8) as i32;
    let by = (mby * 8) as i32;
    let mut sad = 0u32;
    for dy in (0..8).step_by(2) {
        for dx in (0..8).step_by(2) {
            let cu = i32::from(sample_clamped(u, cw, ch, bx + dx, by + dy));
            let ru = i32::from(sample_chroma_mc(ref_u, cw, ch, bx + dx, by + dy, mvx, mvy));
            let cv = i32::from(sample_clamped(v, cw, ch, bx + dx, by + dy));
            let rv = i32::from(sample_chroma_mc(ref_v, cw, ch, bx + dx, by + dy, mvx, mvy));
            sad += (cu - ru).unsigned_abs() + (cv - rv).unsigned_abs();
        }
    }
    sad * 4 <= u32::from(qp) * 8
}

/// Exact bit-for-bit 8x8 chroma residual check required for lossless `P_Skip`.
#[allow(clippy::too_many_arguments)]
fn chroma_skip_exact_zero(
    u: &[u8],
    v: &[u8],
    ref_u: &[u8],
    ref_v: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mvx: i32,
    mvy: i32,
) -> bool {
    let cw = w / 2;
    let ch = h / 2;
    let bx = (mbx * 8) as i32;
    let by = (mby * 8) as i32;
    for dy in 0..8 {
        for dx in 0..8 {
            if sample_clamped(u, cw, ch, bx + dx, by + dy)
                != sample_chroma_mc(ref_u, cw, ch, bx + dx, by + dy, mvx, mvy)
                || sample_clamped(v, cw, ch, bx + dx, by + dy)
                    != sample_chroma_mc(ref_v, cw, ch, bx + dx, by + dy, mvx, mvy)
            {
                return false;
            }
        }
    }
    true
}


/// Precomputed ITU-T H.264 §8.4.2.2.1 half-pel planes (full, h, v, hv) for O(1) quarter-pel lookup.
struct HpelRef {
    w: usize,
    h: usize,
    full: Vec<u8>,
    half_h: Vec<u8>,
    half_v: Vec<u8>,
    half_hv: Vec<u8>,
    /// The twelve interpolated quarter-pel phase planes other than the four
    /// base planes (indexed by `fy * 4 + fx`). Interior macroblocks read
    /// their prediction straight out of a phase plane with a single block
    /// SAD instead of recomputing the six-tap filter for every candidate.
    phases: Vec<Vec<u8>>,
    /// Row scratch for the vertical pass of the diagonal half-pel plane.
    tmp_h: Vec<i16>,
}

const HPEL_PHASE_PLANES: [usize; 12] = [1, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15];

#[inline]
unsafe fn hpel_h_edge(prow: *const u8, w: usize, x: usize) -> i32 {
    let at = |xx: usize| i32::from(*prow.add(xx.min(w - 1)));
    at(x.saturating_sub(2)) - 5 * at(x.saturating_sub(1)) + 20 * i32::from(*prow.add(x))
        + 20 * at(x + 1)
        - 5 * at(x + 2)
        + at(x + 3)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn hpel6_u8x8(
    c0: std::arch::aarch64::uint8x8_t,
    c1: std::arch::aarch64::uint8x8_t,
    c2: std::arch::aarch64::uint8x8_t,
    c3: std::arch::aarch64::uint8x8_t,
    c4: std::arch::aarch64::uint8x8_t,
    c5: std::arch::aarch64::uint8x8_t,
) -> std::arch::aarch64::int16x8_t {
    use std::arch::aarch64::*;
    let p0 = vreinterpretq_s16_u16(vmovl_u8(c0));
    let p1 = vreinterpretq_s16_u16(vmovl_u8(c1));
    let p2 = vreinterpretq_s16_u16(vmovl_u8(c2));
    let p3 = vreinterpretq_s16_u16(vmovl_u8(c3));
    let p4 = vreinterpretq_s16_u16(vmovl_u8(c4));
    let p5 = vreinterpretq_s16_u16(vmovl_u8(c5));
    let outer = vaddq_s16(p0, p5);
    let neg = vaddq_s16(p1, p4);
    let mid = vaddq_s16(p2, p3);
    vaddq_s16(
        vsubq_s16(outer, vmulq_n_s16(neg, 5)),
        vmulq_n_s16(mid, 20),
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hpel_h_row_neon(prow: *const u8, hh: *mut u8, tmp: *mut i16, w: usize) {
    use std::arch::aarch64::*;
    let rnd = vdupq_n_s16(16);
    let mut x = 0usize;
    while x < w {
        if x >= 2 && x + 19 <= w {
            let p = prow.add(x - 2);
            let a0 = vld1q_u8(p);
            let a1 = vld1q_u8(p.add(1));
            let a2 = vld1q_u8(p.add(2));
            let a3 = vld1q_u8(p.add(3));
            let a4 = vld1q_u8(p.add(4));
            let a5 = vld1q_u8(p.add(5));
            let lo = hpel6_u8x8(
                vget_low_u8(a0), vget_low_u8(a1), vget_low_u8(a2),
                vget_low_u8(a3), vget_low_u8(a4), vget_low_u8(a5),
            );
            let hi = hpel6_u8x8(
                vget_high_u8(a0), vget_high_u8(a1), vget_high_u8(a2),
                vget_high_u8(a3), vget_high_u8(a4), vget_high_u8(a5),
            );
            vst1q_s16(tmp.add(x), lo);
            vst1q_s16(tmp.add(x + 8), hi);
            vst1_u8(hh.add(x), vqmovun_s16(vshrq_n_s16::<5>(vaddq_s16(lo, rnd))));
            vst1_u8(hh.add(x + 8), vqmovun_s16(vshrq_n_s16::<5>(vaddq_s16(hi, rnd))));
            x += 16;
        } else {
            let v = hpel_h_edge(prow, w, x);
            *tmp.add(x) = v as i16;
            *hh.add(x) = ((v + 16) >> 5).clamp(0, 255) as u8;
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hpel_v_row_neon(
    r0: *const u8,
    r1: *const u8,
    r2: *const u8,
    r3: *const u8,
    r4: *const u8,
    r5: *const u8,
    out: *mut u8,
    w: usize,
) {
    use std::arch::aarch64::*;
    let rnd = vdupq_n_s16(16);
    let mut x = 0usize;
    while x + 16 <= w {
        let a0 = vld1q_u8(r0.add(x));
        let a1 = vld1q_u8(r1.add(x));
        let a2 = vld1q_u8(r2.add(x));
        let a3 = vld1q_u8(r3.add(x));
        let a4 = vld1q_u8(r4.add(x));
        let a5 = vld1q_u8(r5.add(x));
        let lo = hpel6_u8x8(
            vget_low_u8(a0), vget_low_u8(a1), vget_low_u8(a2),
            vget_low_u8(a3), vget_low_u8(a4), vget_low_u8(a5),
        );
        let hi = hpel6_u8x8(
            vget_high_u8(a0), vget_high_u8(a1), vget_high_u8(a2),
            vget_high_u8(a3), vget_high_u8(a4), vget_high_u8(a5),
        );
        vst1_u8(out.add(x), vqmovun_s16(vshrq_n_s16::<5>(vaddq_s16(lo, rnd))));
        vst1_u8(out.add(x + 8), vqmovun_s16(vshrq_n_s16::<5>(vaddq_s16(hi, rnd))));
        x += 16;
    }
    while x < w {
        let value = i32::from(*r0.add(x)) - 5 * i32::from(*r1.add(x))
            + 20 * i32::from(*r2.add(x))
            + 20 * i32::from(*r3.add(x))
            - 5 * i32::from(*r4.add(x))
            + i32::from(*r5.add(x));
        *out.add(x) = ((value + 16) >> 5).clamp(0, 255) as u8;
        x += 1;
    }
}

/// Average two rows of reference planes with rounding, vectorized with NEON
/// where available. The shift flags select the neighbouring sample for the
/// phases whose interpolation reaches one pixel to the right.
#[inline]
unsafe fn avg_plane_row(
    dest: *mut u8,
    a: *const u8,
    b: *const u8,
    w: usize,
    a_shift: usize,
    b_shift: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let max_shift = a_shift.max(b_shift);
        let mut x = 0usize;
        if w >= 16 + max_shift {
            let limit = w - 16 - max_shift;
            while x <= limit {
                let va = vld1q_u8(a.add(x + a_shift));
                let vb = vld1q_u8(b.add(x + b_shift));
                vst1q_u8(dest.add(x), vrhaddq_u8(va, vb));
                x += 16;
            }
        }
        while x < w {
            let ax = if x + a_shift < w { *a.add(x + a_shift) } else { *a.add(w - 1) };
            let bx = if x + b_shift < w { *b.add(x + b_shift) } else { *b.add(w - 1) };
            *dest.add(x) = ((u32::from(ax) + u32::from(bx) + 1) >> 1) as u8;
            x += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for x in 0..w {
            let ax = if x + a_shift < w { *a.add(x + a_shift) } else { *a.add(w - 1) };
            let bx = if x + b_shift < w { *b.add(x + b_shift) } else { *b.add(w - 1) };
            *dest.add(x) = ((u32::from(ax) + u32::from(bx) + 1) >> 1) as u8;
        }
    }
}

impl HpelRef {
    fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            full: Vec::new(),
            half_h: Vec::new(),
            half_v: Vec::new(),
            half_hv: Vec::new(),
            phases: Vec::new(),
            tmp_h: Vec::new(),
        }
    }

    fn build(plane: &[u8], w: usize, h: usize) -> Self {
        let mut reference = Self::new();
        reference.build_into(plane, w, h);
        reference
    }

    /// Rebuild every half-pel and quarter-pel plane in place, reusing the
    /// buffers across pictures so a frame pays no allocator traffic.
    fn build_into(&mut self, plane: &[u8], w: usize, h: usize) {
        self.w = w;
        self.h = h;
        let len = w * h;
        self.full.clear();
        self.full.extend_from_slice(&plane[..len]);
        self.half_h.resize(len, 0);
        self.half_v.resize(len, 0);
        self.half_hv.resize(len, 0);
        self.tmp_h.resize(len, 0);
        if self.phases.len() != 16 {
            self.phases = (0..16).map(|_| Vec::new()).collect();
        }
        if w == 0 || h == 0 {
            return;
        }
        // Pass 1: the horizontal and vertical six-tap half-pel planes and the
        // unrounded horizontal values the diagonal plane is built from.
        {
            let Self {
                half_h,
                half_v,
                tmp_h,
                ..
            } = self;
            let hh_ptr = SyncPtr(half_h.as_mut_ptr());
            let hv_ptr = SyncPtr(half_v.as_mut_ptr());
            let tmp_ptr = SyncPtr(tmp_h.as_mut_ptr());
            let src = plane;
            parallel_for(h, move |y| unsafe {
                let row_hh = std::slice::from_raw_parts_mut(hh_ptr.offset(y * w), w);
                let row_hv = std::slice::from_raw_parts_mut(hv_ptr.offset(y * w), w);
                let row_tmp = std::slice::from_raw_parts_mut(tmp_ptr.offset(y * w), w);
                let prow = src.as_ptr().add(y * w);
                let ym2 = y.saturating_sub(2) * w;
                let ym1 = y.saturating_sub(1) * w;
                let y0 = y * w;
                let yp1 = (y + 1).min(h - 1) * w;
                let yp2 = (y + 2).min(h - 1) * w;
                let yp3 = (y + 3).min(h - 1) * w;
                let r0 = src.as_ptr().add(ym2);
                let r1 = src.as_ptr().add(ym1);
                let r2 = src.as_ptr().add(y0);
                let r3 = src.as_ptr().add(yp1);
                let r4 = src.as_ptr().add(yp2);
                let r5 = src.as_ptr().add(yp3);
                #[cfg(target_arch = "aarch64")]
                {
                    hpel_h_row_neon(prow, row_hh.as_mut_ptr(), row_tmp.as_mut_ptr(), w);
                    hpel_v_row_neon(
                        r0, r1, r2, r3, r4, r5,
                        row_hv.as_mut_ptr(),
                        w,
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for x in 0..w {
                        let value = hpel_h_edge(prow, w, x);
                        row_tmp[x] = value as i16;
                        row_hh[x] = ((value + 16) >> 5).clamp(0, 255) as u8;
                    }
                    for x in 0..w {
                        let value = i32::from(*r0.add(x))
                            - 5 * i32::from(*r1.add(x))
                            + 20 * i32::from(*r2.add(x))
                            + 20 * i32::from(*r3.add(x))
                            - 5 * i32::from(*r4.add(x))
                            + i32::from(*r5.add(x));
                        row_hv[x] = ((value + 16) >> 5).clamp(0, 255) as u8;
                    }
                }
            });
        }
        // Pass 2: the diagonal half-pel plane is the vertical six-tap applied
        // to the unrounded horizontal values.
        {
            let Self { tmp_h, half_hv, .. } = self;
            let src: &[i16] = tmp_h;
            let out_ptr = SyncPtr(half_hv.as_mut_ptr());
            parallel_for(h, move |y| unsafe {
                let row = std::slice::from_raw_parts_mut(out_ptr.offset(y * w), w);
                let ym2 = y.saturating_sub(2) * w;
                let ym1 = y.saturating_sub(1) * w;
                let y0 = y * w;
                let yp1 = (y + 1).min(h - 1) * w;
                let yp2 = (y + 2).min(h - 1) * w;
                let yp3 = (y + 3).min(h - 1) * w;
                let r0 = &src[ym2..ym2 + w];
                let r1 = &src[ym1..ym1 + w];
                let r2 = &src[y0..y0 + w];
                let r3 = &src[yp1..yp1 + w];
                let r4 = &src[yp2..yp2 + w];
                let r5 = &src[yp3..yp3 + w];
                for x in 0..w {
                    let value = i32::from(r0[x])
                        - 5 * i32::from(r1[x])
                        + 20 * i32::from(r2[x])
                        + 20 * i32::from(r3[x])
                        - 5 * i32::from(r4[x])
                        + i32::from(r5[x]);
                    row[x] = ((value + 512) >> 10).clamp(0, 255) as u8;
                }
            });
        }
        // Pass 3 is no longer built: quarter-pel candidates are scored
        // directly from the four base planes, which keeps the reference
        // working set inside cache instead of touching 30 MB of phase planes.
        if false {
        let w = self.w;
        let h = self.h;
        {
            let Self {
                full,
                half_h,
                half_v,
                half_hv,
                phases,
                ..
            } = self;
            for &index in HPEL_PHASE_PLANES.iter() {
                phases[index].resize(len, 0);
            }
            let mut dest_ptrs = [SyncPtr(std::ptr::null_mut::<u8>()); 12];
            for (slot, &index) in dest_ptrs.iter_mut().zip(HPEL_PHASE_PLANES.iter()) {
                *slot = SyncPtr(phases[index].as_mut_ptr());
            }
            let full: &[u8] = full;
            let half_h: &[u8] = half_h;
            let half_v: &[u8] = half_v;
            let half_hv: &[u8] = half_hv;
            parallel_for(12 * h, move |task| unsafe {
                let plane_index = task / h;
                let y = task % h;
                let phase = HPEL_PHASE_PLANES[plane_index];
                let dest = dest_ptrs[plane_index].offset(y * w);
                let y1 = if y + 1 < h { y + 1 } else { h - 1 };
                let row = y * w;
                let next_row = y1 * w;
                let (a_ptr, a_row, a_shift, b_ptr, b_row, b_shift) = match phase {
                    1 => (full.as_ptr(), row, 0, half_h.as_ptr(), row, 0),
                    3 => (full.as_ptr(), row, 1, half_h.as_ptr(), row, 0),
                    4 => (full.as_ptr(), row, 0, half_v.as_ptr(), row, 0),
                    12 => (full.as_ptr(), next_row, 0, half_v.as_ptr(), row, 0),
                    9 => (half_v.as_ptr(), row, 0, half_hv.as_ptr(), row, 0),
                    11 => (half_v.as_ptr(), row, 1, half_hv.as_ptr(), row, 0),
                    6 => (half_h.as_ptr(), row, 0, half_hv.as_ptr(), row, 0),
                    14 => (half_h.as_ptr(), next_row, 0, half_hv.as_ptr(), row, 0),
                    5 => (half_h.as_ptr(), row, 0, half_v.as_ptr(), row, 0),
                    7 => (half_h.as_ptr(), row, 0, half_v.as_ptr(), row, 1),
                    13 => (half_h.as_ptr(), next_row, 0, half_v.as_ptr(), row, 0),
                    _ => (half_h.as_ptr(), next_row, 0, half_v.as_ptr(), row, 1),
                };
                avg_plane_row(
                    dest,
                    a_ptr.add(a_row),
                    b_ptr.add(b_row),
                    w,
                    a_shift,
                    b_shift,
                );
            });
        }
        }
    }

    #[inline]
    fn phase_plane(&self, phase: usize) -> &[u8] {
        match phase {
            0 => &self.full,
            2 => &self.half_h,
            8 => &self.half_v,
            10 => &self.half_hv,
            _ => &self.phases[phase],
        }
    }

    #[inline]
    fn get(p: &[u8], w: usize, h: usize, x: i32, y: i32) -> i32 {
        let cx = x.clamp(0, (w - 1) as i32) as usize;
        let cy = y.clamp(0, (h - 1) as i32) as usize;
        i32::from(p[cy * w + cx])
    }

    #[inline]
    fn sample_qpel(&self, x: i32, y: i32, qmvx: i32, qmvy: i32) -> u8 {
        let ix = x + (qmvx >> 2);
        let iy = y + (qmvy >> 2);
        let fx = qmvx & 3;
        let fy = qmvy & 3;
        let (w, h) = (self.w, self.h);
        match (fx, fy) {
            (0, 0) => Self::get(&self.full, w, h, ix, iy) as u8,
            (2, 0) => Self::get(&self.half_h, w, h, ix, iy) as u8,
            (0, 2) => Self::get(&self.half_v, w, h, ix, iy) as u8,
            (2, 2) => Self::get(&self.half_hv, w, h, ix, iy) as u8,
            (1, 0) => ((Self::get(&self.full, w, h, ix, iy) + Self::get(&self.half_h, w, h, ix, iy) + 1) >> 1) as u8,
            (3, 0) => ((Self::get(&self.full, w, h, ix + 1, iy) + Self::get(&self.half_h, w, h, ix, iy) + 1) >> 1) as u8,
            (0, 1) => ((Self::get(&self.full, w, h, ix, iy) + Self::get(&self.half_v, w, h, ix, iy) + 1) >> 1) as u8,
            (0, 3) => ((Self::get(&self.full, w, h, ix, iy + 1) + Self::get(&self.half_v, w, h, ix, iy) + 1) >> 1) as u8,
            (1, 2) => ((Self::get(&self.half_v, w, h, ix, iy) + Self::get(&self.half_hv, w, h, ix, iy) + 1) >> 1) as u8,
            (3, 2) => ((Self::get(&self.half_v, w, h, ix + 1, iy) + Self::get(&self.half_hv, w, h, ix, iy) + 1) >> 1) as u8,
            (2, 1) => ((Self::get(&self.half_h, w, h, ix, iy) + Self::get(&self.half_hv, w, h, ix, iy) + 1) >> 1) as u8,
            (2, 3) => ((Self::get(&self.half_h, w, h, ix, iy + 1) + Self::get(&self.half_hv, w, h, ix, iy) + 1) >> 1) as u8,
            (1, 1) => ((Self::get(&self.half_h, w, h, ix, iy) + Self::get(&self.half_v, w, h, ix, iy) + 1) >> 1) as u8,
            (3, 1) => ((Self::get(&self.half_h, w, h, ix, iy) + Self::get(&self.half_v, w, h, ix + 1, iy) + 1) >> 1) as u8,
            (1, 3) => ((Self::get(&self.half_h, w, h, ix, iy + 1) + Self::get(&self.half_v, w, h, ix, iy) + 1) >> 1) as u8,
            _ => ((Self::get(&self.half_h, w, h, ix, iy + 1) + Self::get(&self.half_v, w, h, ix + 1, iy) + 1) >> 1) as u8,
        }
    }
}

/// ITU-T H.264 §8.3.3.4: Intra 16x16 Plane prediction (mode 3, requires both top & left).
fn build_intra16_plane_pred(recon_y: &[u8], w: usize, h: usize, mbx: usize, mby: usize) -> [u8; 256] {
    let bx = mbx * 16;
    let by = mby * 16;
    let p = |x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, (w - 1) as i32) as usize;
        let cy = y.clamp(0, (h - 1) as i32) as usize;
        i32::from(recon_y[cy * w + cx])
    };
    let mut hh = 0i32;
    let mut vv = 0i32;
    for x in 0..8i32 {
        hh += (x + 1) * (p(bx as i32 + 8 + x, by as i32 - 1) - p(bx as i32 + 6 - x, by as i32 - 1));
    }
    for y in 0..8i32 {
        vv += (y + 1) * (p(bx as i32 - 1, by as i32 + 8 + y) - p(bx as i32 - 1, by as i32 + 6 - y));
    }
    let a = 16 * (p(bx as i32 - 1, by as i32 + 15) + p(bx as i32 + 15, by as i32 - 1));
    let b = (5 * hh + 32) >> 6;
    let c = (5 * vv + 32) >> 6;
    let mut pred = [128u8; 256];
    for dy in 0..16i32 {
        for dx in 0..16i32 {
            pred[(dy * 16 + dx) as usize] = ((a + b * (dx - 7) + c * (dy - 7) + 16) >> 5).clamp(0, 255) as u8;
        }
    }
    pred
}

/// Compute per-MB luma variance for Variance Adaptive Quantization (VAQ).
#[allow(dead_code)]
fn mb_luma_variance(y: &[u8], w: usize, h: usize, mbx: usize, mby: usize) -> f64 {
    let bx = mbx * 16;
    let by = mby * 16;
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    for dy in 0..16 {
        let row = (by + dy).min(h - 1) * w;
        for dx in 0..16 {
            let v = u64::from(y[row + (bx + dx).min(w - 1)]);
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = (sum as f64) / 256.0;
    ((sum_sq as f64) / 256.0 - mean * mean).max(1.0)
}

/// Sum of absolute differences of two interior 16x16 blocks with NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sad16_block_neon(
    a: *const u8,
    b: *const u8,
    stride_a: usize,
    stride_b: usize,
) -> u32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_u32(0);
    for row in 0..16 {
        let pa = a.add(row * stride_a);
        let pb = b.add(row * stride_b);
        // Each vld1q_u8 loads all 16 bytes of the 16-pixel macroblock row.
        let d = vabdq_u8(vld1q_u8(pa), vld1q_u8(pb));
        acc = vaddq_u32(acc, vpaddlq_u16(vpaddlq_u8(d)));
    }
    vaddvq_u32(acc)
}

#[inline]
unsafe fn sad16_block(a: *const u8, b: *const u8, stride_a: usize, stride_b: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return sad16_block_neon(a, b, stride_a, stride_b);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut total = 0u32;
        for row in 0..16 {
            let ra = a.add(row * stride_a);
            let rb = b.add(row * stride_b);
            for x in 0..16 {
                total += u32::from((*ra.add(x)).abs_diff(*rb.add(x)));
            }
        }
        total
    }
}

/// SAD between the current 16x16 block and the rounded average of two
/// reference blocks, computed directly from the base half-pel planes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sad16_avg_neon(
    cur: *const u8,
    a: *const u8,
    b: *const u8,
    stride_cur: usize,
    stride_a: usize,
    stride_b: usize,
) -> u32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_u32(0);
    for row in 0..16 {
        let pc = cur.add(row * stride_cur);
        let pa = a.add(row * stride_a);
        let pb = b.add(row * stride_b);
        // Each vld1q_u8 loads all 16 bytes of the 16-pixel macroblock row.
        let p = vrhaddq_u8(vld1q_u8(pa), vld1q_u8(pb));
        let d = vabdq_u8(vld1q_u8(pc), p);
        acc = vaddq_u32(acc, vpaddlq_u16(vpaddlq_u8(d)));
    }
    vaddvq_u32(acc)
}

#[inline]
unsafe fn sad16_avg_block(
    cur: *const u8,
    a: *const u8,
    b: *const u8,
    stride_cur: usize,
    stride_a: usize,
    stride_b: usize,
) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return sad16_avg_neon(cur, a, b, stride_cur, stride_a, stride_b);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut total = 0u32;
        for row in 0..16 {
            let pc = cur.add(row * stride_cur);
            let pa = a.add(row * stride_a);
            let pb = b.add(row * stride_b);
            for x in 0..16 {
                let pr = ((u32::from(*pa.add(x)) + u32::from(*pb.add(x)) + 1) >> 1) as u8;
                total += u32::from((*pc.add(x)).abs_diff(pr));
            }
        }
        total
    }
}

/// SAD of an interior quarter-pel candidate read from the base planes.
#[inline]
unsafe fn qpel_sad_at(
    hpel: &HpelRef,
    phase: usize,
    ix: usize,
    iy: usize,
    cur: *const u8,
    w: usize,
) -> u32 {
    let base = iy * w + ix;
    match phase {
        0 => sad16_block(cur, hpel.full.as_ptr().add(base), w, w),
        2 => sad16_block(cur, hpel.half_h.as_ptr().add(base), w, w),
        8 => sad16_block(cur, hpel.half_v.as_ptr().add(base), w, w),
        10 => sad16_block(cur, hpel.half_hv.as_ptr().add(base), w, w),
        _ => {
            let (a, b, a_off, b_off) = match phase {
                1 => (&hpel.full[..], &hpel.half_h[..], base, base),
                3 => (&hpel.full[..], &hpel.half_h[..], base + 1, base),
                4 => (&hpel.full[..], &hpel.half_v[..], base, base),
                12 => (&hpel.full[..], &hpel.half_v[..], base + w, base),
                9 => (&hpel.half_v[..], &hpel.half_hv[..], base, base),
                11 => (&hpel.half_v[..], &hpel.half_hv[..], base + 1, base),
                6 => (&hpel.half_h[..], &hpel.half_hv[..], base, base),
                14 => (&hpel.half_h[..], &hpel.half_hv[..], base + w, base),
                5 => (&hpel.half_h[..], &hpel.half_v[..], base, base),
                7 => (&hpel.half_h[..], &hpel.half_v[..], base, base + 1),
                13 => (&hpel.half_h[..], &hpel.half_v[..], base + w, base),
                _ => (&hpel.half_h[..], &hpel.half_v[..], base + w, base + 1),
            };
            sad16_avg_block(cur, a.as_ptr().add(a_off), b.as_ptr().add(b_off), w, w, w)
        }
    }
}

/// Residual of one 16x16 block at an exact quarter-pel vector.
fn sad_at_mv(
    cur_y: &[u8],
    hpel: &HpelRef,
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    qx: i32,
    qy: i32,
) -> u32 {
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    if bx >= 20 && by >= 20 && bx + 36 <= w as i32 && by + 36 <= h as i32 {
        let phase = ((qy & 3) * 4 + (qx & 3)) as usize;
        let ix = bx + (qx >> 2);
        let iy = by + (qy >> 2);
        if ix >= 0 && iy >= 0 && ix + 16 <= w as i32 && iy + 16 <= h as i32 {
            return unsafe {
                qpel_sad_at(
                    hpel,
                    phase,
                    ix as usize,
                    iy as usize,
                    cur_y.as_ptr().add((by as usize) * w + bx as usize),
                    w,
                )
            };
        }
    }
    let mut s = 0u32;
    for ry in 0..16 {
        let cy = (by + ry).clamp(0, h as i32 - 1) as usize;
        let crow = cy * w;
        for rx in 0..16 {
            let cx = (bx + rx).clamp(0, w as i32 - 1) as usize;
            let rp = hpel.sample_qpel(bx + rx, by + ry, qx, qy);
            s += (i32::from(cur_y[crow + cx]) - i32::from(rp)).unsigned_abs();
        }
    }
    s
}

/// Multi-scale diamond search + configurable sub-pel refinement (returns quarter-pel MV).
#[allow(clippy::too_many_arguments)]
fn diamond_motion_search_with_opts(
    cur_y: &[u8],
    hpel: &HpelRef,
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    start_dx: i32,
    start_dy: i32,
    search_range: i32,
    subpel_refine: u8,
) -> (i32, i32, u32) {
    let range = search_range.clamp(2, 32);
    let ref_y = &hpel.full;
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    let margin = range + 4;
    let interior = bx >= margin
        && by >= margin
        && bx + 16 + margin <= w as i32
        && by + 16 + margin <= h as i32;
    let cur_base = (by as usize) * w + (bx as usize);
    let sad_int_slow = |dx: i32, dy: i32| -> u32 {
        let mut s = 0u32;
        for ry in 0..16 {
            let cy = (by + ry).clamp(0, (h - 1) as i32) as usize;
            let py = (by + ry + dy).clamp(0, (h - 1) as i32) as usize;
            let crow = cy * w;
            let rrow = py * w;
            for rx in 0..16 {
                let cx = (bx + rx).clamp(0, (w - 1) as i32) as usize;
                let px = (bx + rx + dx).clamp(0, (w - 1) as i32) as usize;
                s += (i32::from(cur_y[crow + cx]) - i32::from(ref_y[rrow + px])).unsigned_abs();
            }
        }
        s
    };
    let sad_int = |dx: i32, dy: i32| -> u32 {
        if interior {
            let rx = (bx + dx) as usize;
            let ry = (by + dy) as usize;
            return unsafe {
                sad16_block(
                    cur_y.as_ptr().add(cur_base),
                    hpel.full.as_ptr().add(ry * w + rx),
                    w,
                    w,
                )
            };
        }
        sad_int_slow(dx, dy)
    };

    // Start from the neighbouring motion predictor (converted from quarter-pel
    // to full-pel units). When the predictor is already close the search only
    // refines at steps 2 and 1. Large residuals keep the full coarse ladder.
    let mut best_dx = (start_dx >> 2).clamp(-range, range);
    let mut best_dy = (start_dy >> 2).clamp(-range, range);
    let mut best_raw = sad_int(best_dx, best_dy);
    let mut best_sad = best_raw + ((best_dx.abs() + best_dy.abs()) as u32) * 2;
    if best_dx != 0 || best_dy != 0 {
        let zero_sad = sad_int(0, 0);
        if zero_sad < best_sad {
            best_dx = 0;
            best_dy = 0;
            best_raw = zero_sad;
            best_sad = zero_sad;
        }
    }
    if best_sad < 160 {
        return (best_dx * 4, best_dy * 4, best_raw);
    }

    let coarse_steps: &[i32] = if range >= 24 {
        &[12, 8, 4, 2, 1]
    } else if range >= 12 {
        &[8, 4, 2, 1]
    } else if range >= 6 {
        &[4, 2, 1]
    } else {
        &[2, 1]
    };
    let local_steps: [i32; 2] = [2, 1];
    let steps: &[i32] = if best_sad > 1400 { coarse_steps } else { &local_steps };
    for &step in steps {
        loop {
            let mut improved = false;
            let dirs8: [(i32, i32); 8] = [
                (-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (1, 1), (-1, 1), (1, -1),
            ];
            let dirs4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
            let dirs: &[(i32, i32)] = if step >= 4 { &dirs8 } else { &dirs4 };
            let base_dx = best_dx;
            let base_dy = best_dy;
            for &(ux, uy) in dirs {
                let cx = base_dx + ux * step;
                let cy = base_dy + uy * step;
                if cx.abs() <= range && cy.abs() <= range {
                    let s = sad_int(cx, cy) + ((cx.abs() + cy.abs()) as u32) * 2;
                    if s < best_sad {
                        best_sad = s;
                        best_dx = cx;
                        best_dy = cy;
                        improved = true;
                    }
                }
            }
            if !improved || step == 1 {
                break;
            }
        }
    }

    if subpel_refine == 0 {
        return (best_dx * 4, best_dy * 4, sad_int(best_dx, best_dy));
    }

    // Half-pel & quarter-pel refinement using exact ITU-T §8.4.2.2.1 6-tap Wiener MC.
    // Interior blocks read the prebuilt phase plane directly; only blocks at
    // the picture edge fall back to the clamped per-sample prediction.
    let sad_qpel_slow = |qx: i32, qy: i32| -> u32 {
        let mut s = 0u32;
        for ry in 0..16 {
            let cy = (by + ry).clamp(0, (h - 1) as i32) as usize;
            let crow = cy * w;
            for rx in 0..16 {
                let cx = (bx + rx).clamp(0, (w - 1) as i32) as usize;
                let rp = hpel.sample_qpel(bx + rx, by + ry, qx, qy);
                s += (i32::from(cur_y[crow + cx]) - i32::from(rp)).unsigned_abs();
            }
        }
        s
    };
    let sad_qpel = |qx: i32, qy: i32| -> u32 {
        if interior {
            let phase = ((qy & 3) * 4 + (qx & 3)) as usize;
            let ix = bx + (qx >> 2);
            let iy = by + (qy >> 2);
            if ix >= 0 && iy >= 0 && ix + 16 <= w as i32 && iy + 16 <= h as i32 {
                return unsafe {
                    qpel_sad_at(
                        hpel,
                        phase,
                        ix as usize,
                        iy as usize,
                        cur_y.as_ptr().add(cur_base),
                        w,
                    )
                };
            }
        }
        sad_qpel_slow(qx, qy)
    };

    let mut best_qx = best_dx * 4;
    let mut best_qy = best_dy * 4;
    let mut best_qsad = sad_int(best_dx, best_dy);
    // Half-pel 8-neighbor refinement
    for &(ox, oy) in &[(-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, 2), (-2, 2), (2, -2)] {
        let s = sad_qpel(best_qx + ox, best_qy + oy) + 12;
        if s < best_qsad {
            best_qsad = s;
            best_qx += ox;
            best_qy += oy;
        }
    }
    if subpel_refine >= 2 {
        // Quarter-pel 4-neighbor refinement
        for &(ox, oy) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let s = sad_qpel(best_qx + ox, best_qy + oy) + 12;
            if s < best_qsad {
                best_qsad = s;
                best_qx += ox;
                best_qy += oy;
            }
        }
    }
    (best_qx, best_qy, best_qsad)
}

/// ITU-T H.264 Section 8.3.4.1: Chroma 8x8 Intra DC prediction (4x4 sub-block rules).
fn predict_chroma_8x8(recon: &[u8], cw: usize, ch: usize, mbx: usize, mby: usize, mode: u32) -> [u8; 64] {
    if mode == 0 { return predict_chroma_dc_8x8(recon, cw, ch, mbx, mby, mby > 0); }
    let bx = mbx * 8; let by = mby * 8;
    let mut pred = [128u8; 64];
    if mode == 1 && bx > 0 {
        for y in 0..8 { for x in 0..8 { pred[y * 8 + x] = recon[(by + y).min(ch - 1) * cw + bx - 1]; }}
    } else if mode == 2 && by > 0 {
        for y in 0..8 { for x in 0..8 { pred[y * 8 + x] = recon[(by - 1) * cw + (bx + x).min(cw - 1)]; }}
    } else if mode == 3 && bx > 0 && by > 0 {
        let p = |x: usize, y: usize| i32::from(recon[y.min(ch - 1) * cw + x.min(cw - 1)]);
        let mut hh = 0i32; let mut vv = 0i32;
        for i in 0..4 { hh += (i as i32 + 1) * (p(bx + 4 + i, by - 1) - p(bx + 2 - i, by - 1));
            vv += (i as i32 + 1) * (p(bx - 1, by + 4 + i) - p(bx - 1, by + 2 - i)); }
        let a = 16 * (p(bx - 1, by + 7) + p(bx + 7, by - 1));
        let b = (17 * hh + 16) >> 5; let c = (17 * vv + 16) >> 5;
        for y in 0..8 { for x in 0..8 { pred[y * 8 + x] = ((a + b * (x as i32 - 3) + c * (y as i32 - 3) + 16) >> 5).clamp(0, 255) as u8; }}
    }
    pred
}

fn predict_chroma_dc_8x8(recon: &[u8], cw: usize, ch: usize, mbx: usize, mby: usize, has_top: bool) -> [u8; 64] {
    let bx = mbx * 8;
    let by = mby * 8;
    let has_left = mbx > 0;

    let mut top0 = 0u32;
    let mut top1 = 0u32;
    if has_top {
        let ty = by - 1;
        for dx in 0..4 {
            top0 += u32::from(recon[ty * cw + (bx + dx).min(cw - 1)]);
            top1 += u32::from(recon[ty * cw + (bx + 4 + dx).min(cw - 1)]);
        }
    }
    let mut left0 = 0u32;
    let mut left1 = 0u32;
    if has_left {
        let lx = bx - 1;
        for dy in 0..4 {
            left0 += u32::from(recon[(by + dy).min(ch - 1) * cw + lx]);
            left1 += u32::from(recon[(by + 4 + dy).min(ch - 1) * cw + lx]);
        }
    }

    let dc00 = match (has_top, has_left) {
        (true, true) => ((top0 + left0 + 4) >> 3) as u8,
        (true, false) => ((top0 + 2) >> 2) as u8,
        (false, true) => ((left0 + 2) >> 2) as u8,
        (false, false) => 128u8,
    };
    let dc10 = if has_top {
        ((top1 + 2) >> 2) as u8
    } else if has_left {
        ((left0 + 2) >> 2) as u8
    } else {
        128u8
    };
    let dc01 = if has_left {
        ((left1 + 2) >> 2) as u8
    } else if has_top {
        ((top0 + 2) >> 2) as u8
    } else {
        128u8
    };
    let dc11 = match (has_top, has_left) {
        (true, true) => ((top1 + left1 + 4) >> 3) as u8,
        (true, false) => ((top1 + 2) >> 2) as u8,
        (false, true) => ((left1 + 2) >> 2) as u8,
        (false, false) => 128u8,
    };

    let mut pred = [128u8; 64];
    for dy in 0..4 {
        for dx in 0..4 {
            pred[dy * 8 + dx] = dc00;
            pred[dy * 8 + 4 + dx] = dc10;
            pred[(4 + dy) * 8 + dx] = dc01;
            pred[(4 + dy) * 8 + 4 + dx] = dc11;
        }
    }
    pred
}

/// Transform, quantize, and reconstruct an 8x8 chroma plane (U or V) given its 8x8 prediction.
/// Returns (has_dc_nz, has_ac_nz, dc_q_2x2, ac_q_4x15).
#[allow(clippy::too_many_arguments)]
fn transform_quant_recon_chroma_8x8(
    src: &[u8],
    pred: &[u8; 64],
    recon: &mut [u8],
    cw: usize,
    ch: usize,
    mbx: usize,
    mby: usize,
    qpc: u8,
    intra: bool,
) -> (bool, bool, [i32; 4], [[i32; 15]; 4]) {
    let bx = mbx * 8;
    let by = mby * 8;
    let interior = bx + 8 <= cw && by + 8 <= ch;
    let mut cdc = [0i32; 4];
    let mut ac_q = [[0i32; 15]; 4];
    let mut q_blocks = [[0i32; 16]; 4];
    let mut has_ac_nz = false;

    for by4 in 0..2 {
        for bx4 in 0..2 {
            let bidx = by4 * 2 + bx4;
            let mut res = [0i32; 16];
            if interior {
                for dy in 0..4 {
                    let row = (by + by4 * 4 + dy) * cw + bx + bx4 * 4;
                    let srow = &src[row..row + 4];
                    let poff = (by4 * 4 + dy) * 8 + bx4 * 4;
                    for dx in 0..4 {
                        res[dy * 4 + dx] = i32::from(srow[dx]) - i32::from(pred[poff + dx]);
                    }
                }
            } else {
                for dy in 0..4 {
                    let py = (by + by4 * 4 + dy).min(ch - 1);
                    for dx in 0..4 {
                        let px = (bx + bx4 * 4 + dx).min(cw - 1);
                        let p = i32::from(pred[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                        res[dy * 4 + dx] = i32::from(src[py * cw + px]) - p;
                    }
                }
            }
            let dct = forward_dct_4x4(&res);
            cdc[bidx] = dct[0];
            let q = quantize_4x4(&dct, qpc, intra);
            q_blocks[bidx] = q;
            for z in 1..16 {
                let c = q[ZIGZAG_4X4[z]];
                ac_q[bidx][z - 1] = c;
                if c != 0 {
                    has_ac_nz = true;
                }
            }
        }
    }

    let cdc_q = quantize_chroma_dc_2x2(&cdc, qpc, intra);
    let has_dc_nz = cdc_q.iter().any(|&c| c != 0);
    if !has_dc_nz && !has_ac_nz {
        // Every coefficient quantized to zero: the reconstruction is the
        // prediction itself, so the inverse transform is skipped.
        if interior {
            for dy in 0..8 {
                let row = (by + dy) * cw + bx;
                recon[row..row + 8].copy_from_slice(&pred[dy * 8..dy * 8 + 8]);
            }
        } else {
            let lx = cw.saturating_sub(1);
            let ly = ch.saturating_sub(1);
            for dy in 0..8 {
                let py = (by + dy).min(ly);
                for dx in 0..8 {
                    let px = (bx + dx).min(lx);
                    recon[py * cw + px] = pred[dy * 8 + dx];
                }
            }
        }
        return (false, false, cdc_q, ac_q);
    }
    let dq_cdc = dequantize_chroma_dc_2x2(&cdc_q, qpc);

    for by4 in 0..2 {
        for bx4 in 0..2 {
            let bidx = by4 * 2 + bx4;
            let mut dq = if has_ac_nz {
                dequantize_4x4(&q_blocks[bidx], qpc)
            } else {
                [0i32; 16]
            };
            dq[0] = dq_cdc[bidx];
            let idct = inverse_dct_4x4(&dq);
            if interior {
                for dy in 0..4 {
                    let row = (by + by4 * 4 + dy) * cw + bx + bx4 * 4;
                    let poff = (by4 * 4 + dy) * 8 + bx4 * 4;
                    for dx in 0..4 {
                        recon[row + dx] = (pred[poff + dx] as i32 + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            } else {
                for dy in 0..4 {
                    let py = (by + by4 * 4 + dy).min(ch - 1);
                    for dx in 0..4 {
                        let px = (bx + bx4 * 4 + dx).min(cw - 1);
                        let p = pred[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)];
                        recon[py * cw + px] = (i32::from(p) + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }

    (has_dc_nz, has_ac_nz, cdc_q, ac_q)
}

#[allow(clippy::too_many_arguments)]
/// Shared neighbor state for ITU-T H.264 §9.3 CABAC context derivation (used symmetrically by encoder & decoder).
struct CabacSliceState {
    mb_w: usize,
    /// The first macroblock row of the slice this state belongs to.
    /// Neighbours above this row are outside the slice and do not count.
    slice_top: usize,
    mb_skipped: Vec<bool>,
    mb_is_i4x4: Vec<bool>,
    mb_is_intra: Vec<bool>,
    mb_chroma_mode_nz: Vec<bool>,
    mb_transform_8x8: Vec<bool>,
    mb_mvd: Vec<(i32, i32)>,
    mb_pred_list: Vec<i8>,
    mb_cbp_luma: Vec<u8>,
    mb_cbp_chroma: Vec<u8>,
    cbf_luma_dc: Vec<u8>,
    cbf_luma_4x4: Vec<u8>,
    cbf_chroma_dc_u: Vec<u8>,
    cbf_chroma_dc_v: Vec<u8>,
    cbf_chroma_ac_u: Vec<u8>,
    cbf_chroma_ac_v: Vec<u8>,
    prev_qp_delta_nz: bool,
}

impl CabacSliceState {
    fn new(mb_w: usize, mb_h: usize) -> Self {
        let total = mb_w * mb_h;
        Self {
            mb_w,
            slice_top: 0,
            mb_skipped: vec![false; total],
            mb_is_i4x4: vec![false; total],
            mb_is_intra: vec![false; total],
            mb_chroma_mode_nz: vec![false; total],
            mb_transform_8x8: vec![false; total],
            mb_mvd: vec![(0, 0); total],
            mb_pred_list: vec![-1; total],
            mb_cbp_luma: vec![0; total],
            mb_cbp_chroma: vec![0; total],
            cbf_luma_dc: vec![0; total],
            cbf_luma_4x4: vec![0; total * 16],
            cbf_chroma_dc_u: vec![0; total],
            cbf_chroma_dc_v: vec![0; total],
            cbf_chroma_ac_u: vec![0; total * 4],
            cbf_chroma_ac_v: vec![0; total * 4],
            prev_qp_delta_nz: false,
        }
    }

    #[inline]
    fn mb_idx(&self, mbx: usize, mby: usize) -> usize {
        mby * self.mb_w + mbx
    }

    fn cbf_cond_mb(&self, arr: &[u8], mbx: usize, mby: usize, cur_is_intra: bool) -> (u8, u8) {
        let unavail = u8::from(cur_is_intra);
        let ca = if mbx > 0 { arr[self.mb_idx(mbx - 1, mby)] } else { unavail };
        let cb = if mby > self.slice_top { arr[self.mb_idx(mbx, mby - 1)] } else { unavail };
        (ca, cb)
    }

    fn cbf_cond_4x4(
        &self,
        arr: &[u8],
        stride: usize,
        bx: usize,
        by: usize,
        cur_is_intra: bool,
    ) -> (u8, u8) {
        let unavail = u8::from(cur_is_intra);
        let ca = if bx > 0 { arr[by * stride + (bx - 1)] } else { unavail };
        let top_by = if stride == self.mb_w * 4 { self.slice_top * 4 } else { self.slice_top * 2 };
        let cb = if by > top_by { arr[(by - 1) * stride + bx] } else { unavail };
        (ca, cb)
    }

    fn cbp_luma_cond(&self, mbx: usize, mby: usize, blk8: usize, cur_cbp_luma: u8) -> (u8, u8) {
        let ca = if (blk8 & 1) == 1 {
            u8::from(((cur_cbp_luma >> (blk8 - 1)) & 1) == 0)
        } else if mbx > 0 {
            let li = self.mb_idx(mbx - 1, mby);
            if self.mb_skipped[li] {
                1
            } else {
                u8::from(((self.mb_cbp_luma[li] >> (blk8 + 1)) & 1) == 0)
            }
        } else {
            0
        };
        let cb = if blk8 >= 2 {
            u8::from(((cur_cbp_luma >> (blk8 - 2)) & 1) == 0)
        } else if mby > self.slice_top {
            let ti = self.mb_idx(mbx, mby - 1);
            if self.mb_skipped[ti] {
                1
            } else {
                u8::from(((self.mb_cbp_luma[ti] >> (blk8 + 2)) & 1) == 0)
            }
        } else {
            0
        };
        (ca, cb)
    }

    fn cbp_chroma_cond(&self, mbx: usize, mby: usize) -> (u8, u8) {
        let ca = if mbx > 0 {
            let li = self.mb_idx(mbx - 1, mby);
            if self.mb_skipped[li] { 0 } else { self.mb_cbp_chroma[li] }
        } else {
            0
        };
        let cb = if mby > self.slice_top {
            let ti = self.mb_idx(mbx, mby - 1);
            if self.mb_skipped[ti] { 0 } else { self.mb_cbp_chroma[ti] }
        } else {
            0
        };
        (ca, cb)
    }

    /// The magnitude of the motion vector difference of the neighbours.
    ///
    /// ITU-T H.264 clause 9.3.3.1.1.7 counts the neighbour only when its
    /// prediction mode is the one of the current macroblock, so a neighbour
    /// that takes its prediction from the other reference list of a B picture
    /// does not count.
    fn amvd_neighbors(&self, mbx: usize, mby: usize, comp: usize, list: i8) -> u32 {
        let left = if mbx > 0 {
            let li = self.mb_idx(mbx - 1, mby);
            if self.mb_skipped[li] || self.mb_is_intra[li] || self.mb_pred_list[li] != list {
                0
            } else if comp == 0 {
                self.mb_mvd[li].0.unsigned_abs()
            } else {
                self.mb_mvd[li].1.unsigned_abs()
            }
        } else {
            0
        };
        let top = if mby > self.slice_top {
            let ti = self.mb_idx(mbx, mby - 1);
            if self.mb_skipped[ti] || self.mb_is_intra[ti] || self.mb_pred_list[ti] != list {
                0
            } else if comp == 0 {
                self.mb_mvd[ti].0.unsigned_abs()
            } else {
                self.mb_mvd[ti].1.unsigned_abs()
            }
        } else {
            0
        };
        left + top
    }

    fn mark_skip(&mut self, mbx: usize, mby: usize) {
        let idx = self.mb_idx(mbx, mby);
        self.mb_skipped[idx] = true;
        self.mb_is_i4x4[idx] = false;
        self.mb_is_intra[idx] = false;
        self.mb_transform_8x8[idx] = false;
        self.mb_mvd[idx] = (0, 0);
        self.mb_cbp_luma[idx] = 0;
        self.mb_cbp_chroma[idx] = 0;
        self.cbf_luma_dc[idx] = 0;
        self.cbf_chroma_dc_u[idx] = 0;
        self.cbf_chroma_dc_v[idx] = 0;
        let w4 = self.mb_w * 4;
        for dy in 0..4 {
            for dx in 0..4 {
                self.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
        let w2 = self.mb_w * 2;
        for dy in 0..2 {
            for dx in 0..2 {
                self.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                self.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
        self.prev_qp_delta_nz = false;
    }
}

/// Compute zero-mean per-frame Variance-based Adaptive Quantization (VAQ) QP map.
/// Lowers QP on smooth/flat macroblocks and raises QP slightly on high-variance textures
/// while keeping frame-average QP equal to slice_qp (no rate-control bias).
fn compute_frame_vaq_qps(y: &[u8], w: usize, h: usize, mb_w: usize, mb_h: usize, slice_qp: u8, qp_min: u8) -> Vec<u8> {
    let total = mb_w * mb_h;
    let mut log_vars = vec![0.0_f64; total];
    let mut row_sums = vec![0.0_f64; mb_h];
    let lv_ptr = SyncPtr(log_vars.as_mut_ptr());
    let sum_ptr = SyncPtr(row_sums.as_mut_ptr());
    parallel_for(mb_h, move |mby| {
        let by = mby * 16;
        let mut row_sum = 0.0_f64;
        for mbx in 0..mb_w {
            let bx = mbx * 16;
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            for dy in 0..16 {
                let py = (by + dy).min(h - 1);
                let row = &y[py * w..];
                for dx in 0..16 {
                    let v = u64::from(row[(bx + dx).min(w - 1)]);
                    sum += v;
                    sum_sq += v * v;
                }
            }
            let var = sum_sq.saturating_sub((sum * sum) / 256) / 256;
            let lv = (var.max(1) as f64).log2();
            row_sum += lv;
            unsafe {
                *lv_ptr.offset(mby * mb_w + mbx) = lv;
            }
        }
        unsafe {
            *sum_ptr.offset(mby) = row_sum;
        }
    });
    let sum_lv: f64 = row_sums.iter().sum();
    let mean_lv = sum_lv / (total.max(1) as f64);
    let qlo = i32::from(qp_min.min(51));
    log_vars
        .into_iter()
        .map(|lv| {
            let off = ((lv - mean_lv) * 0.25).round().clamp(-1.0, 1.0) as i32;
            (i32::from(slice_qp) + off).clamp(qlo, 51) as u8
        })
        .collect()
}

/// Exact transform-bypass chroma 8x8 residual coding for ITU-T H.264 lossless
/// (`qpprime_y_zero_transform_bypass_flag = 1`, QP = 0).
#[allow(clippy::too_many_arguments)]
fn bypass_residual_chroma_8x8(
    plane: &[u8],
    pred: &[u8; 64],
    recon: &mut [u8],
    cw: usize,
    ch: usize,
    mbx: usize,
    mby: usize,
) -> (bool, bool, [i32; 4], [[i32; 15]; 4]) {
    let bx = mbx * 8;
    let by = mby * 8;
    let mut dc_q = [0i32; 4];
    let mut ac_q = [[0i32; 15]; 4];
    let mut dc_nz = false;
    let mut ac_nz = false;
    for by4 in 0..2 {
        for bx4 in 0..2 {
            let bidx = by4 * 2 + bx4;
            let mut res = [0i32; 16];
            for dy in 0..4 {
                let py = (by + by4 * 4 + dy).min(ch - 1);
                for dx in 0..4 {
                    let px = (bx + bx4 * 4 + dx).min(cw - 1);
                    let p = i32::from(pred[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                    let orig = i32::from(plane[py * cw + px]);
                    res[dy * 4 + dx] = orig - p;
                    recon[py * cw + px] = plane[py * cw + px];
                }
            }
            dc_q[bidx] = res[0];
            if res[0] != 0 {
                dc_nz = true;
            }
            for z in 1..16 {
                let c = res[ZIGZAG_4X4[z]];
                ac_q[bidx][z - 1] = c;
                if c != 0 {
                    ac_nz = true;
                }
            }
        }
    }
    (dc_nz, ac_nz, dc_q, ac_q)
}

#[allow(clippy::too_many_arguments)]
fn encode_intra_16x16_mb_cabac(
    cabac: &mut CabacEncoder,
    ctx: &mut [CabacCtx; 460],
    st: &mut CabacSliceState,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    nz_luma: &mut [u8],
    w: usize,
    h: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    qp: u8,
    cur_qp: &mut u8,
    in_p_slice: bool,
    transform_bypass: bool,
) {
    let has_top = mby > st.slice_top;
    let has_left = mbx > 0;
    let bx = mbx * 16;
    let by = mby * 16;

    let mut dc_sum = 0u32;
    let mut dc_cnt = 0u32;
    if has_top {
        for dx in 0..16 {
            dc_sum += u32::from(recon_y[(by - 1) * w + (bx + dx).min(w - 1)]);
            dc_cnt += 1;
        }
    }
    if has_left {
        for dy in 0..16 {
            dc_sum += u32::from(recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
            dc_cnt += 1;
        }
    }
    let dc_val = if dc_cnt > 0 { ((dc_sum + dc_cnt / 2) / dc_cnt) as u8 } else { 128u8 };
    let pred_dc = [dc_val; 256];
    let mut best_mode = 2u8;
    let mut best_pred = pred_dc;
    let mut best_sad = mb_sad(y, w, h, bx, by, &pred_dc);

    // In ITU-T H.264 §8.5.15 transform-bypass mode, Vertical (mode 0) and
    // Horizontal (mode 1) use sample-by-sample residual DPCM, whereas DC (2)
    // and Plane (3) use direct sample prediction identically across all decoders.
    if !transform_bypass && has_top {
        let mut pred_v = [0u8; 256];
        for dy in 0..16 {
            for dx in 0..16 {
                pred_v[dy * 16 + dx] = recon_y[(by - 1) * w + (bx + dx).min(w - 1)];
            }
        }
        let s = mb_sad(y, w, h, bx, by, &pred_v);
        if s < best_sad { best_sad = s; best_mode = 0; best_pred = pred_v; }
    }
    if !transform_bypass && has_left {
        let mut pred_h = [0u8; 256];
        for dy in 0..16 {
            let lv = recon_y[(by + dy).min(h - 1) * w + (bx - 1)];
            for dx in 0..16 { pred_h[dy * 16 + dx] = lv; }
        }
        let s = mb_sad(y, w, h, bx, by, &pred_h);
        if s < best_sad { best_sad = s; best_mode = 1; best_pred = pred_h; }
    }
    if has_top && has_left {
        let pred_p = build_intra16_plane_pred(recon_y, w, h, mbx, mby);
        let s = mb_sad(y, w, h, bx, by, &pred_p);
        if s < best_sad { best_mode = 3; best_pred = pred_p; }
    }

    let mut dc_block = [0i32; 16];
    let mut ac_blocks = [[0i32; 15]; 16];
    let mut dc_zz = [0i32; 16];
    let mut has_luma_ac = false;

    if transform_bypass {
        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let blk_idx = blk_y * 4 + blk_x;
                let mut res = [0i32; 16];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        let py = (by + blk_y * 4 + dy).min(h - 1);
                        let p = i32::from(best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                        res[dy * 4 + dx] = i32::from(y[py * w + px]) - p;
                        recon_y[py * w + px] = y[py * w + px];
                    }
                }
                dc_block[blk_idx] = res[0];
                for z in 1..16 {
                    let c = res[ZIGZAG_4X4[z]];
                    ac_blocks[blk_idx][z - 1] = c;
                    if c != 0 { has_luma_ac = true; }
                }
            }
        }
        for z in 0..16 {
            dc_zz[z] = dc_block[ZIGZAG_4X4[z]];
        }
    } else {
        let mut q_blocks = [[0i32; 16]; 16];
        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let blk_idx = blk_y * 4 + blk_x;
                let mut res = [0i32; 16];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        let py = (by + blk_y * 4 + dy).min(h - 1);
                        let p = i32::from(best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                        res[dy * 4 + dx] = i32::from(y[py * w + px]) - p;
                    }
                }
                let dct = forward_dct_4x4(&res);
                dc_block[blk_idx] = dct[0];
                let mut q = quantize_4x4(&dct, qp, true);
                q[0] = 0;
                q_blocks[blk_idx] = q;
                for z in 1..16 {
                    let c = q[ZIGZAG_4X4[z]];
                    ac_blocks[blk_idx][z - 1] = c;
                    if c != 0 { has_luma_ac = true; }
                }
            }
        }

        let dc_had = hadamard_4x4(&dc_block);
        let dc_q = quantize_luma_dc_4x4(&dc_had, qp);
        for z in 0..16 { dc_zz[z] = dc_q[ZIGZAG_4X4[z]]; }
        let dq_dc = dequantize_luma_dc_4x4(&dc_q, qp);

        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let blk_idx = blk_y * 4 + blk_x;
                let mut dq = if has_luma_ac { dequantize_4x4(&q_blocks[blk_idx], qp) } else { [0i32; 16] };
                dq[0] = dq_dc[blk_idx];
                let idct = inverse_dct_4x4(&dq);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        let py = (by + blk_y * 4 + dy).min(h - 1);
                        let p = i32::from(best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                        recon_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }

    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let has_top = mby > st.slice_top;
    let cbx = mbx * 8;
    let cby = mby * 8;
    let chroma_sad = |plane: &[u8], pred: &[u8; 64]| -> u32 {
        let mut s = 0u32;
        for dy in 0..8 {
            let py = (cby + dy).min(ch - 1);
            for dx in 0..8 {
                let px = (cbx + dx).min(cw - 1);
                s += u32::from(plane[py * cw + px].abs_diff(pred[dy * 8 + dx]));
            }
        }
        s
    };
    let mut best_chroma_mode = 0u8;
    let mut pred_u = predict_chroma_dc_8x8(recon_u, cw, ch, mbx, mby, has_top);
    let mut pred_v = predict_chroma_dc_8x8(recon_v, cw, ch, mbx, mby, has_top);
    let mut best_csad = chroma_sad(u, &pred_u) + chroma_sad(v, &pred_v);
    if !transform_bypass && has_left {
        let mut hu = [0u8; 64];
        let mut hv = [0u8; 64];
        for dy in 0..8 {
            let py = (cby + dy).min(ch - 1);
            let lu = recon_u[py * cw + (cbx - 1)];
            let lv = recon_v[py * cw + (cbx - 1)];
            for dx in 0..8 {
                hu[dy * 8 + dx] = lu;
                hv[dy * 8 + dx] = lv;
            }
        }
        let s = chroma_sad(u, &hu) + chroma_sad(v, &hv);
        if s < best_csad {
            best_csad = s;
            best_chroma_mode = 1;
            pred_u = hu;
            pred_v = hv;
        }
    }
    if !transform_bypass && has_top {
        let mut vu = [0u8; 64];
        let mut vv = [0u8; 64];
        for dy in 0..8 {
            for dx in 0..8 {
                let px = (cbx + dx).min(cw - 1);
                vu[dy * 8 + dx] = recon_u[(cby - 1) * cw + px];
                vv[dy * 8 + dx] = recon_v[(cby - 1) * cw + px];
            }
        }
        let s = chroma_sad(u, &vu) + chroma_sad(v, &vv);
        if s < best_csad {
            best_chroma_mode = 2;
            pred_u = vu;
            pred_v = vv;
        }
    }
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) = if transform_bypass {
        bypass_residual_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby)
    } else {
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, true)
    };
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) = if transform_bypass {
        bypass_residual_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby)
    } else {
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, true)
    };

    let cbp_chroma: u8 = if u_ac_nz || v_ac_nz { 2 } else if u_dc_nz || v_dc_nz { 1 } else { 0 };
    let idx = st.mb_idx(mbx, mby);

    if in_p_slice {
        cabac.encode_mb_type_p_intra_16x16(ctx, best_mode, has_luma_ac, cbp_chroma);
    } else {
        let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
        let top_not_i4 = mby > st.slice_top && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
        cabac.encode_mb_type_i_16x16(ctx, left_not_i4, top_not_i4, best_mode, has_luma_ac, cbp_chroma);
    }
    let left_cz = mbx > 0
        && st.mb_is_intra[st.mb_idx(mbx - 1, mby)]
        && st.mb_chroma_mode_nz[st.mb_idx(mbx - 1, mby)];
    let top_cz = has_top
        && st.mb_is_intra[st.mb_idx(mbx, mby - 1)]
        && st.mb_chroma_mode_nz[st.mb_idx(mbx, mby - 1)];
    cabac.encode_intra_chroma_pred_mode(ctx, left_cz, top_cz, best_chroma_mode);
    st.mb_chroma_mode_nz[idx] = best_chroma_mode != 0;
    let dq_qp = i32::from(qp) - i32::from(*cur_qp);
    cabac.encode_mb_qp_delta(ctx, st.prev_qp_delta_nz, dq_qp);
    st.prev_qp_delta_nz = dq_qp != 0;
    *cur_qp = qp;

    st.mb_skipped[idx] = false;
    st.mb_is_i4x4[idx] = false;
    st.mb_is_intra[idx] = true;
    st.mb_transform_8x8[idx] = false;
    st.mb_pred_list[idx] = -1;
    st.mb_mvd[idx] = (0, 0);
    st.mb_cbp_luma[idx] = if has_luma_ac { 0x0F } else { 0 };
    st.mb_cbp_chroma[idx] = cbp_chroma;

    let (ca, cb) = st.cbf_cond_mb(&st.cbf_luma_dc, mbx, mby, true);
    let dc_cbf = cabac.encode_residual_block(ctx, 0, &dc_zz, ca, cb);
    st.cbf_luma_dc[idx] = u8::from(dc_cbf);

    let w4 = mb_w * 4;
    if has_luma_ac {
        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
            let bx4 = mbx * 4 + blk_x;
            let by4 = mby * 4 + blk_y;
            let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, bx4, by4, true);
            let cbf = cabac.encode_residual_block(ctx, 1, &ac_blocks[blk_y * 4 + blk_x], ca, cb);
            st.cbf_luma_4x4[by4 * w4 + bx4] = u8::from(cbf);
            nz_luma[by4 * w4 + bx4] = u8::from(cbf);
        }
    } else {
        for dy in 0..4 {
            for dx in 0..4 {
                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
    }

    if cbp_chroma >= 1 {
        let (cau, cbu) = st.cbf_cond_mb(&st.cbf_chroma_dc_u, mbx, mby, true);
        st.cbf_chroma_dc_u[idx] = u8::from(cabac.encode_residual_block(ctx, 3, &u_dc_q, cau, cbu));
        let (cav, cbv) = st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, true);
        st.cbf_chroma_dc_v[idx] = u8::from(cabac.encode_residual_block(ctx, 3, &v_dc_q, cav, cbv));
    } else {
        st.cbf_chroma_dc_u[idx] = 0;
        st.cbf_chroma_dc_v[idx] = 0;
    }

    let w2 = mb_w * 2;
    if cbp_chroma == 2 {
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, cx2, cy2, true);
                let cbf = cabac.encode_residual_block(ctx, 4, &u_ac_q[by4 * 2 + bx4], ca, cb);
                st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
            }
        }
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, cx2, cy2, true);
                let cbf = cabac.encode_residual_block(ctx, 4, &v_ac_q[by4 * 2 + bx4], ca, cb);
                st.cbf_chroma_ac_v[cy2 * w2 + cx2] = u8::from(cbf);
            }
        }
    } else {
        for dy in 0..2 {
            for dx in 0..2 {
                st.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                st.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_inter_16x16_mb_cabac(
    cabac: &mut CabacEncoder,
    ctx: &mut [CabacCtx; 460],
    st: &mut CabacSliceState,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    ref_y: &[u8],
    ref_u: &[u8],
    ref_v: &[u8],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    nz_luma: &mut [u8],
    w: usize,
    h: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    mvx: i32,
    mvy: i32,
    mvp_x: i32,
    mvp_y: i32,
    qp: u8,
    cur_qp: &mut u8,
    multi_ref: bool,
    ref_idx: u8,
    left_ref_nz: bool,
    top_ref_nz: bool,
    b_slice: bool,
    list: u8,
    pred_opt: Option<&[i32; 256]>,
    pps_transform_8x8: bool,
    enable_8x8_rdo: bool,
    transform_bypass: bool,
) -> bool {
    let bx = mbx * 16;
    let by = mby * 16;
    let mvd_x = mvx - mvp_x;
    let mvd_y = mvy - mvp_y;

    if b_slice {
        // ITU-T H.264 clause 9.3.3.1.1.3 counts the neighbouring macroblocks
        // that are neither skipped nor direct. Every macroblock of this
        // picture is predicted, so only their presence counts.
        let inc = usize::from(mbx > 0) + usize::from(mby > st.slice_top);
        cabac.encode_mb_type_b(ctx, inc, list);
    } else {
        cabac.encode_mb_type_p_16x16(ctx);
    }
    if multi_ref {
        cabac.encode_ref_idx_l0(ctx, left_ref_nz, top_ref_nz, ref_idx);
    }
    let amvd_x = st.amvd_neighbors(mbx, mby, 0, list as i8);
    let amvd_y = st.amvd_neighbors(mbx, mby, 1, list as i8);
    cabac.encode_mvd(ctx, 0, amvd_x, mvd_x);
    cabac.encode_mvd(ctx, 1, amvd_y, mvd_y);

    let mut own_pred = [0i32; 256];
    let pred: &[i32; 256] = match pred_opt {
        Some(precomputed) => precomputed,
        None => {
            predict_luma_block_qpel(ref_y, w, h, bx, by, mvx, mvy, &mut own_pred);
            &own_pred
        }
    };
    let interior = bx + 16 <= w && by + 16 <= h;
    let mut res_abs = 0u32;
    if interior {
        for dy in 0..16 {
            let row = (by + dy) * w + bx;
            let orow = &y[row..row + 16];
            let pr = &pred[dy * 16..dy * 16 + 16];
            for dx in 0..16 {
                res_abs += (i32::from(orow[dx]) - pr[dx]).unsigned_abs();
            }
        }
    } else {
        for dy in 0..16 {
            let py = (by + dy).min(h - 1);
            for dx in 0..16 {
                let px = (bx + dx).min(w - 1);
                res_abs += (i32::from(y[py * w + px]) - pred[dy * 16 + dx]).unsigned_abs();
            }
        }
    }

    // An inter block whose luma AND chroma residuals are already inside the
    // quantiser's dead zone is sent with an empty residual: its reconstruction
    // is the motion-compensated prediction, exactly what the decoder builds,
    // and the transform, quantiser and residual coder are skipped entirely.
    if !transform_bypass
        && pred_opt.is_some()
        && res_abs <= u32::from(qp) * 10
        && chroma_skip_ok(u, v, ref_u, ref_v, w, h, mbx, mby, mvx, mvy, qp)
    {
        let cw = w / 2;
        let ch = h / 2;
        if bx + 16 <= w && by + 16 <= h {
            for dy in 0..16 {
                let row = (by + dy) * w + bx;
                let dst = &mut recon_y[row..row + 16];
                for dx in 0..16 {
                    dst[dx] = pred[dy * 16 + dx] as u8;
                }
            }
        } else {
            for dy in 0..16 {
                let py = (by + dy).min(h - 1);
                for dx in 0..16 {
                    let px = (bx + dx).min(w - 1);
                    recon_y[py * w + px] = pred[dy * 16 + dx] as u8;
                }
            }
        }
        let mut pred_u = [128u8; 64];
        let mut pred_v = [128u8; 64];
        predict_chroma_block(ref_u, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_u);
        predict_chroma_block(ref_v, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_v);
        if mbx * 8 + 8 <= cw && mby * 8 + 8 <= ch {
            for dy in 0..8 {
                let row = (mby * 8 + dy) * cw + mbx * 8;
                recon_u[row..row + 8].copy_from_slice(&pred_u[dy * 8..dy * 8 + 8]);
                recon_v[row..row + 8].copy_from_slice(&pred_v[dy * 8..dy * 8 + 8]);
            }
        } else {
            let lx = cw.saturating_sub(1);
            let ly = ch.saturating_sub(1);
            for dy in 0..8 {
                for dx in 0..8 {
                    let px = (mbx * 8 + dx).min(lx);
                    let py = (mby * 8 + dy).min(ly);
                    recon_u[py * cw + px] = pred_u[dy * 8 + dx];
                    recon_v[py * cw + px] = pred_v[dy * 8 + dx];
                }
            }
        }
        let idx = st.mb_idx(mbx, mby);
        let luma_cond = [
            st.cbp_luma_cond(mbx, mby, 0, 0),
            st.cbp_luma_cond(mbx, mby, 1, 0),
            st.cbp_luma_cond(mbx, mby, 2, 0),
            st.cbp_luma_cond(mbx, mby, 3, 0),
        ];
        let (cc_a, cc_b) = st.cbp_chroma_cond(mbx, mby);
        cabac.encode_cbp(ctx, 0, 0, luma_cond, cc_a, cc_b);
        st.mb_skipped[idx] = false;
        st.mb_is_i4x4[idx] = false;
        st.mb_is_intra[idx] = false;
        st.mb_transform_8x8[idx] = false;
        st.mb_mvd[idx] = (mvd_x, mvd_y);
        st.mb_pred_list[idx] = list as i8;
        st.mb_cbp_luma[idx] = 0;
        st.mb_cbp_chroma[idx] = 0;
        st.cbf_luma_dc[idx] = 0;
        st.prev_qp_delta_nz = false;
        st.cbf_chroma_dc_u[idx] = 0;
        st.cbf_chroma_dc_v[idx] = 0;
        let w4 = mb_w * 4;
        for dy in 0..4 {
            for dx in 0..4 {
                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
        let w2 = mb_w * 2;
        for dy in 0..2 {
            for dx in 0..2 {
                st.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                st.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
        return false;
    }

    // Candidate A: 4x4 transform (or exact pixel residual in lossless transform_bypass).
    let mut luma_4x4_zz = [[0i32; 16]; 16];
    let mut cbp_luma_4x4 = 0u8;
    let mut sse_4x4 = 0u64;
    let mut nz_4x4 = 0u64;
    for blk_y in 0..4 {
        for blk_x in 0..4 {
            let blk_idx = blk_y * 4 + blk_x;
            let mut res = [0i32; 16];
            if interior {
                for dy in 0..4 {
                    let row = (by + blk_y * 4 + dy) * w + bx + blk_x * 4;
                    let orow = &y[row..row + 4];
                    let poff = (blk_y * 4 + dy) * 16 + blk_x * 4;
                    for dx in 0..4 {
                        res[dy * 4 + dx] = i32::from(orow[dx]) - pred[poff + dx];
                    }
                }
            } else {
                for dy in 0..4 {
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        res[dy * 4 + dx] =
                            i32::from(y[py * w + px]) - pred[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx];
                    }
                }
            }
            if transform_bypass {
                let mut any_nz = false;
                for z in 0..16 {
                    let c = res[ZIGZAG_4X4[z]];
                    luma_4x4_zz[blk_idx][z] = c;
                    if c != 0 {
                        any_nz = true;
                    }
                }
                if any_nz {
                    let sub8 = (blk_y / 2) * 2 + (blk_x / 2);
                    cbp_luma_4x4 |= 1 << sub8;
                }
                for dy in 0..4 {
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        recon_y[py * w + px] = y[py * w + px];
                    }
                }
                continue;
            }
            let dct = forward_dct_4x4(&res);
            let q = quantize_4x4(&dct, qp, false);
            let mut any_nz = false;
            for z in 0..16 {
                let c = q[ZIGZAG_4X4[z]];
                luma_4x4_zz[blk_idx][z] = c;
                if c != 0 {
                    any_nz = true;
                    nz_4x4 += 1;
                }
            }
            if any_nz {
                let sub8 = (blk_y / 2) * 2 + (blk_x / 2);
                cbp_luma_4x4 |= 1 << sub8;
                let dq = dequantize_4x4(&q, qp);
                let idct = inverse_dct_4x4(&dq);
                if interior {
                    for dy in 0..4 {
                        let row = (by + blk_y * 4 + dy) * w + bx + blk_x * 4;
                        let poff = (blk_y * 4 + dy) * 16 + blk_x * 4;
                        for dx in 0..4 {
                            let rec = (pred[poff + dx] + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                            recon_y[row + dx] = rec;
                            if enable_8x8_rdo {
                                let d = i32::from(y[row + dx]) - i32::from(rec);
                                sse_4x4 += (d * d) as u64;
                            }
                        }
                    }
                } else {
                    for dy in 0..4 {
                        let py = (by + blk_y * 4 + dy).min(h - 1);
                        for dx in 0..4 {
                            let px = (bx + blk_x * 4 + dx).min(w - 1);
                            let poff = (blk_y * 4 + dy) * 16 + blk_x * 4 + dx;
                            let rec = (pred[poff] + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                            recon_y[py * w + px] = rec;
                            if enable_8x8_rdo {
                                let d = i32::from(y[py * w + px]) - i32::from(rec);
                                sse_4x4 += (d * d) as u64;
                            }
                        }
                    }
                }
            } else if interior {
                for dy in 0..4 {
                    let row = (by + blk_y * 4 + dy) * w + bx + blk_x * 4;
                    let poff = (blk_y * 4 + dy) * 16 + blk_x * 4;
                    for dx in 0..4 {
                        let rec = pred[poff + dx] as u8;
                        recon_y[row + dx] = rec;
                        if enable_8x8_rdo {
                            let d = i32::from(y[row + dx]) - i32::from(rec);
                            sse_4x4 += (d * d) as u64;
                        }
                    }
                }
            } else {
                for dy in 0..4 {
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        let rec = pred[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx] as u8;
                        recon_y[py * w + px] = rec;
                        if enable_8x8_rdo {
                            let d = i32::from(y[py * w + px]) - i32::from(rec);
                            sse_4x4 += (d * d) as u64;
                        }
                    }
                }
            }
        }
    }

    // Candidate B: High-profile 8x8 DCT RD competition (active in `max_quality` preset).
    let mut luma_8x8_zz = [[0i32; 64]; 4];
    let mut use_8x8 = false;
    let mut cbp_luma = cbp_luma_4x4;
    if pps_transform_8x8 && enable_8x8_rdo && !transform_bypass && cbp_luma_4x4 != 0 {
        let mut cbp_8x8 = 0u8;
        let mut sse_8x8 = 0u64;
        let mut nz_8x8 = 0u64;
        let mut recon_8x8 = [0u8; 256];
        for sub8 in 0..4usize {
            let sx = (sub8 % 2) * 8;
            let sy = (sub8 / 2) * 8;
            let mut res8 = [0i32; 64];
            for dy in 0..8 {
                let py = (by + sy + dy).min(h - 1);
                for dx in 0..8 {
                    let px = (bx + sx + dx).min(w - 1);
                    res8[dy * 8 + dx] =
                        i32::from(y[py * w + px]) - pred[(sy + dy) * 16 + sx + dx];
                }
            }
            let dct8 = forward_dct_8x8(&res8);
            let q8 = quantize_8x8(&dct8, qp, false);
            let mut any_nz = false;
            for z in 0..64 {
                let c = q8[ZIGZAG_8X8[z]];
                luma_8x8_zz[sub8][z] = c;
                if c != 0 {
                    any_nz = true;
                    nz_8x8 += 1;
                }
            }
            let idct8 = if any_nz {
                cbp_8x8 |= 1 << sub8;
                inverse_dct_8x8(&dequantize_8x8(&q8, qp))
            } else {
                [0i32; 64]
            };
            for dy in 0..8 {
                let py = (by + sy + dy).min(h - 1);
                for dx in 0..8 {
                    let px = (bx + sx + dx).min(w - 1);
                    let p = pred[(sy + dy) * 16 + sx + dx];
                    let rec = (p + idct8[dy * 8 + dx]).clamp(0, 255) as u8;
                    recon_8x8[(sy + dy) * 16 + sx + dx] = rec;
                    let d = i32::from(y[py * w + px]) - i32::from(rec);
                    sse_8x8 += (d * d) as u64;
                }
            }
        }
        let lambda_rdo = (0.85_f64 * 2.0_f64.powf((f64::from(qp) - 12.0) / 3.0)).max(1.0) as u64;
        let cost_4x4 = sse_4x4 + lambda_rdo * nz_4x4 * 4;
        let cost_8x8 = sse_8x8 + lambda_rdo * nz_8x8 * 4;
        if cbp_8x8 != 0 && cost_8x8 < cost_4x4 {
            use_8x8 = true;
            cbp_luma = cbp_8x8;
            for dy in 0..16 {
                let py = (by + dy).min(h - 1);
                for dx in 0..16 {
                    let px = (bx + dx).min(w - 1);
                    recon_y[py * w + px] = recon_8x8[dy * 16 + dx];
                }
            }
        }
    }

    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let mut pred_u = [128u8; 64];
    let mut pred_v = [128u8; 64];
    predict_chroma_block(ref_u, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_u);
    predict_chroma_block(ref_v, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_v);
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) = if transform_bypass {
        bypass_residual_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby)
    } else {
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, false)
    };
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) = if transform_bypass {
        bypass_residual_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby)
    } else {
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, false)
    };
    let cbp_chroma: u8 = if u_ac_nz || v_ac_nz { 2 } else if u_dc_nz || v_dc_nz { 1 } else { 0 };

    let luma_cond = [
        st.cbp_luma_cond(mbx, mby, 0, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 1, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 2, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 3, cbp_luma),
    ];
    let (cc_a, cc_b) = st.cbp_chroma_cond(mbx, mby);
    cabac.encode_cbp(ctx, cbp_luma, cbp_chroma, luma_cond, cc_a, cc_b);

    let idx = st.mb_idx(mbx, mby);
    if cbp_luma != 0 && pps_transform_8x8 {
        let left_8x8 = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)] && st.mb_transform_8x8[st.mb_idx(mbx - 1, mby)];
        let top_8x8 = mby > st.slice_top && !st.mb_skipped[st.mb_idx(mbx, mby - 1)] && st.mb_transform_8x8[st.mb_idx(mbx, mby - 1)];
        cabac.encode_transform_size_8x8_flag(ctx, left_8x8, top_8x8, use_8x8);
    }

    st.mb_skipped[idx] = false;
    st.mb_is_i4x4[idx] = false;
    st.mb_is_intra[idx] = false;
    st.mb_transform_8x8[idx] = use_8x8;
    st.mb_mvd[idx] = (mvd_x, mvd_y);
    st.mb_pred_list[idx] = list as i8;
    st.mb_cbp_luma[idx] = cbp_luma;
    st.mb_cbp_chroma[idx] = cbp_chroma;
    st.cbf_luma_dc[idx] = 0;

    let w4 = mb_w * 4;
    let w2 = mb_w * 2;
    if cbp_luma != 0 || cbp_chroma != 0 {
        let dq_qp = i32::from(qp) - i32::from(*cur_qp);
        cabac.encode_mb_qp_delta(ctx, st.prev_qp_delta_nz, dq_qp);
        st.prev_qp_delta_nz = dq_qp != 0;
        *cur_qp = qp;

        if use_8x8 {
            for sub8 in 0..4 {
                let sub_nz = (cbp_luma & (1 << sub8)) != 0;
                if sub_nz {
                    cabac.encode_residual_block_8x8(ctx, &luma_8x8_zz[sub8]);
                }
                let sy4 = (sub8 / 2) * 2;
                let sx4 = (sub8 % 2) * 2;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let off4 = (mby * 4 + sy4 + dy) * w4 + (mbx * 4 + sx4 + dx);
                        st.cbf_luma_4x4[off4] = u8::from(sub_nz);
                        nz_luma[off4] = u8::from(sub_nz);
                    }
                }
            }
        } else {
            for (z_idx, &(blk_x, blk_y)) in LUMA_4X4_ZORDER.iter().enumerate() {
                let sub8 = z_idx / 4;
                let bx4 = mbx * 4 + blk_x;
                let by4 = mby * 4 + blk_y;
                if (cbp_luma & (1 << sub8)) != 0 {
                    let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, bx4, by4, false);
                    let cbf = cabac.encode_residual_block(ctx, 2, &luma_4x4_zz[blk_y * 4 + blk_x], ca, cb);
                    st.cbf_luma_4x4[by4 * w4 + bx4] = u8::from(cbf);
                    nz_luma[by4 * w4 + bx4] = u8::from(cbf);
                } else {
                    st.cbf_luma_4x4[by4 * w4 + bx4] = 0;
                    nz_luma[by4 * w4 + bx4] = 0;
                }
            }
        }

        if cbp_chroma >= 1 {
            let (cau, cbu) = st.cbf_cond_mb(&st.cbf_chroma_dc_u, mbx, mby, false);
            st.cbf_chroma_dc_u[idx] = u8::from(cabac.encode_residual_block(ctx, 3, &u_dc_q, cau, cbu));
            let (cav, cbv) = st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, false);
            st.cbf_chroma_dc_v[idx] = u8::from(cabac.encode_residual_block(ctx, 3, &v_dc_q, cav, cbv));
        } else {
            st.cbf_chroma_dc_u[idx] = 0;
            st.cbf_chroma_dc_v[idx] = 0;
        }

        if cbp_chroma == 2 {
            for by4 in 0..2 {
                for bx4 in 0..2 {
                    let cx2 = mbx * 2 + bx4;
                    let cy2 = mby * 2 + by4;
                    let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, cx2, cy2, false);
                    let cbf = cabac.encode_residual_block(ctx, 4, &u_ac_q[by4 * 2 + bx4], ca, cb);
                    st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
                }
            }
            for by4 in 0..2 {
                for bx4 in 0..2 {
                    let cx2 = mbx * 2 + bx4;
                    let cy2 = mby * 2 + by4;
                    let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, cx2, cy2, false);
                    let cbf = cabac.encode_residual_block(ctx, 4, &v_ac_q[by4 * 2 + bx4], ca, cb);
                    st.cbf_chroma_ac_v[cy2 * w2 + cx2] = u8::from(cbf);
                }
            }
        } else {
            for dy in 0..2 {
                for dx in 0..2 {
                    st.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                    st.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                }
            }
        }
    } else {
        st.prev_qp_delta_nz = false;
        st.cbf_chroma_dc_u[idx] = 0;
        st.cbf_chroma_dc_v[idx] = 0;
        for dy in 0..4 {
            for dx in 0..4 {
                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
        for dy in 0..2 {
            for dx in 0..2 {
                st.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                st.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
    }
    use_8x8
}

fn encode_intra_16x16_mb(
    bw: &mut BitWriter,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    nz_luma: &mut [u8],
    nz_u: &mut [u8],
    nz_v: &mut [u8],
    w: usize,
    h: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    qp: u8,
    mb_type_offset: u32,
) {
    let has_top = mby > 0;
    let has_left = mbx > 0;
    let bx = mbx * 16;
    let by = mby * 16;

    // Intra 16x16 DC prediction (ITU-T H.264 Section 8.3.3.3)
    let mut dc_sum = 0u32;
    let mut dc_cnt = 0u32;
    if has_top {
        for dx in 0..16 {
            dc_sum += u32::from(recon_y[(by - 1) * w + (bx + dx).min(w - 1)]);
            dc_cnt += 1;
        }
    }
    if has_left {
        for dy in 0..16 {
            dc_sum += u32::from(recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
            dc_cnt += 1;
        }
    }
    let dc_val = if dc_cnt > 0 {
        ((dc_sum + dc_cnt / 2) / dc_cnt) as u8
    } else {
        128u8
    };

    let pred_dc = [dc_val; 256];
    let mut best_mode = 2u32;
    let mut best_pred = pred_dc;
    let mut best_sad = mb_sad(y, w, h, bx, by, &pred_dc);

    if has_top {
        let mut pred_v = [0u8; 256];
        for dy in 0..16 {
            for dx in 0..16 {
                pred_v[dy * 16 + dx] = recon_y[(by - 1) * w + (bx + dx).min(w - 1)];
            }
        }
        let s = mb_sad(y, w, h, bx, by, &pred_v);
        if s < best_sad {
            best_sad = s;
            best_mode = 0;
            best_pred = pred_v;
        }
    }
    if has_left {
        let mut pred_h = [0u8; 256];
        for dy in 0..16 {
            let lv = recon_y[(by + dy).min(h - 1) * w + (bx - 1)];
            for dx in 0..16 {
                pred_h[dy * 16 + dx] = lv;
            }
        }
        let s = mb_sad(y, w, h, bx, by, &pred_h);
        if s < best_sad {
            best_sad = s;
            best_mode = 1;
            best_pred = pred_h;
        }
    }
    if has_top && has_left {
        let pred_p = build_intra16_plane_pred(recon_y, w, h, mbx, mby);
        let s = mb_sad(y, w, h, bx, by, &pred_p);
        if s < best_sad {
            best_mode = 3;
            best_pred = pred_p;
        }
    }

    // Forward 4x4 DCT & quantize AC for all 16 luma blocks
    let mut dc_block = [0i32; 16];
    let mut ac_blocks = [[0i32; 15]; 16];
    let mut q_blocks = [[0i32; 16]; 16];
    let mut has_luma_ac = false;

    for blk_y in 0..4 {
        for blk_x in 0..4 {
            let blk_idx = blk_y * 4 + blk_x;
            let mut res = [0i32; 16];
            for dy in 0..4 {
                for dx in 0..4 {
                    let px = (bx + blk_x * 4 + dx).min(w - 1);
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    let p = i32::from(best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                    res[dy * 4 + dx] = i32::from(y[py * w + px]) - p;
                }
            }
            let dct = forward_dct_4x4(&res);
            dc_block[blk_idx] = dct[0];
            let q = quantize_4x4(&dct, qp, true);
            q_blocks[blk_idx] = q;
            for z in 1..16 {
                let c = q[ZIGZAG_4X4[z]];
                ac_blocks[blk_idx][z - 1] = c;
                if c != 0 {
                    has_luma_ac = true;
                }
            }
        }
    }

    // Intra 16x16 LumaDC 4x4 Hadamard + quant + exact decoder-matching dequant
    let dc_had = hadamard_4x4(&dc_block);
    let dc_q = quantize_luma_dc_4x4(&dc_had, qp);
    let dq_dc = dequantize_luma_dc_4x4(&dc_q, qp);
    let mut dc_zz = [0i32; 16];
    for z in 0..16 {
        dc_zz[z] = dc_q[ZIGZAG_4X4[z]];
    }

    // Reconstruct luma identically to the H.264 decoder
    for blk_y in 0..4 {
        for blk_x in 0..4 {
            let blk_idx = blk_y * 4 + blk_x;
            let mut dq = if has_luma_ac {
                dequantize_4x4(&q_blocks[blk_idx], qp)
            } else {
                [0i32; 16]
            };
            dq[0] = dq_dc[blk_idx];
            let idct = inverse_dct_4x4(&dq);
            for dy in 0..4 {
                for dx in 0..4 {
                    let px = (bx + blk_x * 4 + dx).min(w - 1);
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    let p = i32::from(best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                    recon_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                }
            }
        }
    }

    // Chroma 8x8 Intra DC prediction + DC/AC transform/quant/recon
    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let pred_u = predict_chroma_dc_8x8(recon_u, cw, ch, mbx, mby, mby > 0);
    let pred_v = predict_chroma_dc_8x8(recon_v, cw, ch, mbx, mby, mby > 0);
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, true);
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, true);

    let cbp_chroma: u32 = if u_ac_nz || v_ac_nz {
        2
    } else if u_dc_nz || v_dc_nz {
        1
    } else {
        0
    };
    let cbp_luma: u32 = if has_luma_ac { 1 } else { 0 };

    // I_16x16 mb_type = mb_type_offset + 1 + pred_mode + 4 * cbp_chroma + 12 * cbp_luma
    let mb_type = mb_type_offset + 1 + best_mode + 4 * cbp_chroma + 12 * cbp_luma;
    bw.write_ue(mb_type);
    bw.write_ue(0); // intra_chroma_pred_mode = DC (0)
    bw.write_se(0); // mb_qp_delta = 0

    let w4 = mb_w * 4;
    let w2 = mb_w * 2;

    // 1. LumaDC (nC from top-left 4x4 block of MB; does not update nz_luma)
    let dc_nc = compute_nc(nz_luma, w4, mbx * 4, mby * 4);
    write_cavlc_block(bw, dc_nc, &dc_zz);

    // 2. LumaAC in 8x8 Z-order
    if has_luma_ac {
        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
            let bx4 = mbx * 4 + blk_x;
            let by4 = mby * 4 + blk_y;
            let nc = compute_nc(nz_luma, w4, bx4, by4);
            let tc = write_cavlc_block(bw, nc, &ac_blocks[blk_y * 4 + blk_x]);
            nz_luma[by4 * w4 + bx4] = tc as u8;
        }
    } else {
        for dy in 0..4 {
            for dx in 0..4 {
                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
    }

    // 3. ChromaDC (nC = -1)
    if cbp_chroma >= 1 {
        write_cavlc_block(bw, -1, &u_dc_q);
        write_cavlc_block(bw, -1, &v_dc_q);
    }

    // 4. ChromaAC (raster 2x2 order for U then V)
    if cbp_chroma == 2 {
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let nc = compute_nc(nz_u, w2, cx2, cy2);
                let tc = write_cavlc_block(bw, nc, &u_ac_q[by4 * 2 + bx4]);
                nz_u[cy2 * w2 + cx2] = tc as u8;
            }
        }
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let nc = compute_nc(nz_v, w2, cx2, cy2);
                let tc = write_cavlc_block(bw, nc, &v_ac_q[by4 * 2 + bx4]);
                nz_v[cy2 * w2 + cx2] = tc as u8;
            }
        }
    } else {
        for dy in 0..2 {
            for dx in 0..2 {
                nz_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                nz_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
    }
}

fn mb_sad(y: &[u8], w: usize, h: usize, bx: usize, by: usize, pred: &[u8; 256]) -> u32 {
    let mut s = 0u32;
    for dy in 0..16 {
        let py = (by + dy).min(h - 1);
        for dx in 0..16 {
            let px = (bx + dx).min(w - 1);
            s += (i32::from(y[py * w + px]) - i32::from(pred[dy * 16 + dx])).unsigned_abs();
        }
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn encode_inter_16x16_mb(
    bw: &mut BitWriter,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    ref_y: &[u8],
    ref_u: &[u8],
    ref_v: &[u8],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    nz_luma: &mut [u8],
    nz_u: &mut [u8],
    nz_v: &mut [u8],
    w: usize,
    h: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    mvx: i32,
    mvy: i32,
    mvp_x: i32,
    mvp_y: i32,
    qp: u8,
) {
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;

    // P_L0_16x16 (mb_type = 0 in P-slice), mvd = mv_qpel - mvp_qpel
    bw.write_ue(0);
    bw.write_se(mvx - mvp_x);
    bw.write_se(mvy - mvp_y);

    let mut luma_blocks = [[0i32; 16]; 16];
    let mut cbp_luma = 0u32;

    for blk_y in 0..4 {
        for blk_x in 0..4 {
            let blk_idx = blk_y * 4 + blk_x;
            let mut res = [0i32; 16];
            for dy in 0..4 {
                for dx in 0..4 {
                    let cx = bx + (blk_x * 4 + dx) as i32;
                    let cy = by + (blk_y * 4 + dy) as i32;
                    let cur_p = i32::from(sample_clamped(y, w, h, cx, cy));
                    let ref_p = i32::from(sample_luma_qpel(ref_y, w, h, cx, cy, mvx, mvy));
                    res[dy * 4 + dx] = cur_p - ref_p;
                }
            }
            let dct = forward_dct_4x4(&res);
            let q = quantize_4x4(&dct, qp, false);
            let mut nz = false;
            for z in 0..16 {
                let c = q[ZIGZAG_4X4[z]];
                luma_blocks[blk_idx][z] = c;
                if c != 0 {
                    nz = true;
                }
            }
            if nz {
                let sub8 = (blk_y / 2) * 2 + (blk_x / 2);
                cbp_luma |= 1 << sub8;
            }
            let dq = dequantize_4x4(&q, qp);
            let idct = inverse_dct_4x4(&dq);
            for dy in 0..4 {
                for dx in 0..4 {
                    let cx = (bx + (blk_x * 4 + dx) as i32).clamp(0, (w - 1) as i32) as usize;
                    let cy = (by + (blk_y * 4 + dy) as i32).clamp(0, (h - 1) as i32) as usize;
                    let ref_p = i32::from(sample_luma_qpel(
                        ref_y,
                        w,
                        h,
                        cx as i32,
                        cy as i32,
                        mvx,
                        mvy,
                    ));
                    recon_y[cy * w + cx] = (ref_p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                }
            }
        }
    }

    // Motion-compensated chroma prediction + residual coding (drift-free)
    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let mut pred_u = [128u8; 64];
    let mut pred_v = [128u8; 64];
    predict_chroma_block(ref_u, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_u);
    predict_chroma_block(ref_v, cw, ch, mbx * 8, mby * 8, mvx, mvy, &mut pred_v);
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, false);
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, false);

    let cbp_chroma: u32 = if u_ac_nz || v_ac_nz {
        2
    } else if u_dc_nz || v_dc_nz {
        1
    } else {
        0
    };

    // Inter coded_block_pattern via ITU-T H.264 Table 9-4 me(v)
    let cbp = ((cbp_chroma << 4) | cbp_luma) as usize;
    bw.write_ue(INTER_CBP_TO_CODENUM[cbp]);

    let w4 = mb_w * 4;
    let w2 = mb_w * 2;

    if cbp != 0 {
        bw.write_se(0); // mb_qp_delta = 0

        // Luma 4x4 blocks in 8x8 Z-order
        for (z_idx, &(blk_x, blk_y)) in LUMA_4X4_ZORDER.iter().enumerate() {
            let sub8 = z_idx / 4;
            let bx4 = mbx * 4 + blk_x;
            let by4 = mby * 4 + blk_y;
            if (cbp_luma & (1 << sub8)) != 0 {
                let nc = compute_nc(nz_luma, w4, bx4, by4);
                let tc = write_cavlc_block(bw, nc, &luma_blocks[blk_y * 4 + blk_x]);
                nz_luma[by4 * w4 + bx4] = tc as u8;
            } else {
                nz_luma[by4 * w4 + bx4] = 0;
            }
        }

        // ChromaDC (nC = -1)
        if cbp_chroma >= 1 {
            write_cavlc_block(bw, -1, &u_dc_q);
            write_cavlc_block(bw, -1, &v_dc_q);
        }

        // ChromaAC
        if cbp_chroma == 2 {
            for by4 in 0..2 {
                for bx4 in 0..2 {
                    let cx2 = mbx * 2 + bx4;
                    let cy2 = mby * 2 + by4;
                    let nc = compute_nc(nz_u, w2, cx2, cy2);
                    let tc = write_cavlc_block(bw, nc, &u_ac_q[by4 * 2 + bx4]);
                    nz_u[cy2 * w2 + cx2] = tc as u8;
                }
            }
            for by4 in 0..2 {
                for bx4 in 0..2 {
                    let cx2 = mbx * 2 + bx4;
                    let cy2 = mby * 2 + by4;
                    let nc = compute_nc(nz_v, w2, cx2, cy2);
                    let tc = write_cavlc_block(bw, nc, &v_ac_q[by4 * 2 + bx4]);
                    nz_v[cy2 * w2 + cx2] = tc as u8;
                }
            }
        } else {
            for dy in 0..2 {
                for dx in 0..2 {
                    nz_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                    nz_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                }
            }
        }
    } else {
        clear_mb_nz(nz_luma, nz_u, nz_v, mb_w, mbx, mby);
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_mb_from_ref(
    ref_y: &[u8],
    ref_u: &[u8],
    ref_v: &[u8],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mvx: i32,
    mvy: i32,
) {
    let bx = mbx * 16;
    let by = mby * 16;
    let mut pred = [0i32; 256];
    predict_luma_block_qpel(ref_y, w, h, bx, by, mvx, mvy, &mut pred);
    if bx + 16 <= w && by + 16 <= h {
        for dy in 0..16 {
            let row = (by + dy) * w + bx;
            let dst = &mut recon_y[row..row + 16];
            for dx in 0..16 {
                dst[dx] = pred[dy * 16 + dx].clamp(0, 255) as u8;
            }
        }
    } else {
        for dy in 0..16 {
            let py = (by + dy).min(h - 1);
            for dx in 0..16 {
                let px = (bx + dx).min(w - 1);
                recon_y[py * w + px] = pred[dy * 16 + dx].clamp(0, 255) as u8;
            }
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    copy_chroma_block(ref_u, cw, ch, mbx * 8, mby * 8, mvx, mvy, recon_u);
    copy_chroma_block(ref_v, cw, ch, mbx * 8, mby * 8, mvx, mvy, recon_v);
}

/// Fill an 8x8 chroma prediction block with bilinear interpolation.
#[allow(clippy::too_many_arguments)]
fn predict_chroma_block(
    plane: &[u8],
    cw: usize,
    ch: usize,
    bx: usize,
    by: usize,
    mvx: i32,
    mvy: i32,
    out: &mut [u8; 64],
) {
    let fx = mvx & 7;
    let fy = mvy & 7;
    let ix0 = bx as i32 + (mvx >> 3);
    let iy0 = by as i32 + (mvy >> 3);
    let interior = ix0 >= 0 && iy0 >= 0 && ix0 + 8 < cw as i32 && iy0 + 8 < ch as i32;
    if interior {
        let ux = ix0 as usize;
        let uy = iy0 as usize;
        if fx == 0 && fy == 0 {
            for dy in 0..8 {
                let row = (uy + dy) * cw + ux;
                out[dy * 8..dy * 8 + 8].copy_from_slice(&plane[row..row + 8]);
            }
            return;
        }
        let w00 = ((8 - fx) * (8 - fy)) as u32;
        let w01 = (fx * (8 - fy)) as u32;
        let w10 = ((8 - fx) * fy) as u32;
        let w11 = (fx * fy) as u32;
        for dy in 0..8 {
            let base = (uy + dy) * cw + ux;
            for dx in 0..8 {
                let p = base + dx;
                let value = (w00 * u32::from(plane[p])
                    + w01 * u32::from(plane[p + 1])
                    + w10 * u32::from(plane[p + cw])
                    + w11 * u32::from(plane[p + cw + 1])
                    + 32)
                    >> 6;
                out[dy * 8 + dx] = value.min(255) as u8;
            }
        }
        return;
    }
    for dy in 0..8 {
        for dx in 0..8 {
            out[dy * 8 + dx] = sample_chroma_mc(
                plane,
                cw,
                ch,
                (bx + dx) as i32,
                (by + dy) as i32,
                mvx,
                mvy,
            );
        }
    }
}

/// Bilinear chroma prediction for one 8x8 block, with the edge handling
/// shared with the inter encoder's own prediction path.
#[allow(clippy::too_many_arguments)]
fn copy_chroma_block(
    plane: &[u8],
    cw: usize,
    ch: usize,
    bx: usize,
    by: usize,
    mvx: i32,
    mvy: i32,
    dst: &mut [u8],
) {
    let mut block = [128u8; 64];
    predict_chroma_block(plane, cw, ch, bx, by, mvx, mvy, &mut block);
    let last_x = cw.saturating_sub(1);
    let last_y = ch.saturating_sub(1);
    if bx + 8 <= cw && by + 8 <= ch {
        for dy in 0..8 {
            let row = (by + dy) * cw + bx;
            dst[row..row + 8].copy_from_slice(&block[dy * 8..dy * 8 + 8]);
        }
        return;
    }
    for dy in 0..8 {
        let py = (by + dy).min(last_y);
        for dx in 0..8 {
            let px = (bx + dx).min(last_x);
            dst[py * cw + px] = block[dy * 8 + dx];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sps_nal(
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    fps: u32,
    profile: H264Profile,
    max_ref_frames: u8,
    color_primaries: Option<u8>,
    transfer_characteristics: Option<u8>,
    matrix_coefficients: Option<u8>,
    full_range: bool,
) -> Vec<u8> {
    let level_idc: u32 = if mb_w * mb_h > 8704 { 51 } else { 42 };
    let mut bw = BitWriter::new();
    bw.write_bits(u32::from(profile.profile_idc()), 8); // exact profile_idc (66/77/100/244)
    bw.write_bits(u32::from(profile.constraint_flags()), 8); // exact constraint flags
    bw.write_bits(level_idc, 8); // level_idc
    bw.write_ue(0); // seq_parameter_set_id
    if profile.has_high_sps_ext() {
        bw.write_ue(1); // chroma_format_idc = 1 (4:2:0)
        bw.write_ue(0); // bit_depth_luma_minus8 = 0
        bw.write_ue(0); // bit_depth_chroma_minus8 = 0
        bw.write_bit(profile.qpprime_y_zero_transform_bypass()); // qpprime_y_zero_transform_bypass_flag
        bw.write_bit(false); // seq_scaling_matrix_present_flag
    }
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 (4 bits)
    bw.write_ue(0); // pic_order_cnt_type = 0
    bw.write_ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4 (8 bits)
    bw.write_ue(if profile == H264Profile::Baseline {
        1
    } else {
        u32::from(max_ref_frames.clamp(1, 2))
    }); // max_num_ref_frames
    bw.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    bw.write_ue((mb_w - 1) as u32);
    bw.write_ue((mb_h - 1) as u32);
    bw.write_bit(true); // frame_mbs_only_flag
    bw.write_bit(true); // direct_8x8_inference_flag
    let crop_right = (mb_w * 16 - width) / 2;
    let crop_bottom = (mb_h * 16 - height) / 2;
    if crop_right > 0 || crop_bottom > 0 {
        bw.write_bit(true);
        bw.write_ue(0);
        bw.write_ue(crop_right as u32);
        bw.write_ue(0);
        bw.write_ue(crop_bottom as u32);
    } else {
        bw.write_bit(false);
    }
    // VUI parameters (colorimetry + timing_info -- no encoder/app strings)
    let default_color: u32 = if height >= 720 { 1 } else { 6 }; // 1 = BT.709 (HD/4K), 6 = BT.601 (SD)
    let primaries = color_primaries.map(u32::from).unwrap_or(default_color);
    let transfer = transfer_characteristics.map(u32::from).unwrap_or(default_color);
    let matrix = matrix_coefficients.map(u32::from).unwrap_or(default_color);
    bw.write_bit(true); // vui_parameters_present_flag
    bw.write_bit(false); // aspect_ratio_info_present_flag
    bw.write_bit(false); // overscan_info_present_flag
    bw.write_bit(true); // video_signal_type_present_flag
    bw.write_bits(5, 3); // video_format = Unspecified
    bw.write_bit(full_range); // video_full_range_flag
    bw.write_bit(true); // colour_description_present_flag
    bw.write_bits(primaries, 8); // colour_primaries
    bw.write_bits(transfer, 8); // transfer_characteristics
    bw.write_bits(matrix, 8); // matrix_coefficients
    bw.write_bit(false); // chroma_loc_info_present_flag
    bw.write_bit(true); // timing_info_present_flag
    bw.write_bits(1, 32); // num_units_in_tick
    bw.write_bits(fps.max(1) * 2, 32); // time_scale
    bw.write_bit(true); // fixed_frame_rate_flag
    bw.write_bit(false); // nal_hrd_parameters_present_flag
    bw.write_bit(false); // vcl_hrd_parameters_present_flag
    bw.write_bit(false); // pic_struct_present_flag
    bw.write_bit(false); // bitstream_restriction_flag
    bw.write_rbsp_trailing_bits();
    rbsp_to_ebsp(0x67, &bw.into_bytes())
}

fn build_pps_nal(profile: H264Profile) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_bit(profile.use_cabac()); // entropy_coding_mode_flag
    bw.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0); // num_slice_groups_minus1
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_bit(false); // weighted_pred_flag
    bw.write_bits(0, 2); // weighted_bipred_idc
    bw.write_se(0); // pic_init_qp_minus26
    bw.write_se(0); // pic_init_qs_minus26
    bw.write_se(0); // chroma_qp_index_offset
    bw.write_bit(true); // deblocking_filter_control_present_flag = true
    bw.write_bit(false); // constrained_intra_pred_flag
    bw.write_bit(false); // redundant_pic_cnt_present_flag
    if profile.has_high_sps_ext() {
        bw.write_bit(profile.transform_8x8_mode()); // transform_8x8_mode_flag
        bw.write_bit(false); // pic_scaling_matrix_present_flag = false
        bw.write_se(0); // second_chroma_qp_index_offset = 0
    }
    bw.write_rbsp_trailing_bits();
    rbsp_to_ebsp(0x68, &bw.into_bytes())
}

// ============================================================================
// Owned H.264 Baseline Profile CAVLC Decoder (for self-verification & PSNR)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        let byte_idx = self.bit_pos / 8;
        if byte_idx >= self.data.len() {
            return Err("h264 bitstream unexpected EOF".to_string());
        }
        let bit_idx = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        Ok(u32::from((self.data[byte_idx] >> bit_idx) & 1))
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    fn read_ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0u8;
        while self.read_bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err("h264 invalid ue(v) prefix".to_string());
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(zeros)?;
        Ok(((1u32 << zeros) - 1) + suffix)
    }

    fn read_se(&mut self) -> Result<i32, String> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            Ok(0)
        } else if (code_num & 1) != 0 {
            Ok(((code_num + 1) >> 1) as i32)
        } else {
            Ok(-((code_num >> 1) as i32))
        }
    }
}

fn read_vlc(br: &mut BitReader<'_>, lens: &[u8], bits: &[u8]) -> Result<usize, String> {
    let mut code = 0u32;
    let mut len = 0u8;
    let max_len = lens.iter().copied().max().unwrap_or(0);
    while len < max_len {
        code = (code << 1) | br.read_bit()?;
        len += 1;
        for (idx, (&l, &b)) in lens.iter().zip(bits.iter()).enumerate() {
            if l == len && u32::from(b) == code {
                return Ok(idx);
            }
        }
    }
    Err(format!("h264 invalid VLC code=0x{code:x} len={len}"))
}

fn read_cavlc_block(br: &mut BitReader<'_>, nc: i32, out: &mut [i32]) -> Result<usize, String> {
    out.fill(0);
    let max_num = out.len();
    let ct_idx = if nc < 0 {
        read_vlc(br, &CHROMA_DC_COEFF_TOKEN_LEN, &CHROMA_DC_COEFF_TOKEN_BITS)?
    } else {
        let tbl = if nc < 2 {
            0
        } else if nc < 4 {
            1
        } else if nc < 8 {
            2
        } else {
            3
        };
        read_vlc(br, &COEFF_TOKEN_LEN[tbl], &COEFF_TOKEN_BITS[tbl])?
    };
    let total_coeffs = ct_idx / 4;
    let trailing_ones = ct_idx % 4;
    if total_coeffs == 0 {
        return Ok(0);
    }
    if total_coeffs > max_num {
        return Err(format!("h264 total_coeffs {total_coeffs} > {max_num}"));
    }

    let mut levels = [0i32; 16];
    for k in 0..trailing_ones {
        let sign = br.read_bit()?;
        levels[k] = if sign != 0 { -1 } else { 1 };
    }

    let mut suffix_len: u8 = if total_coeffs > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for k in trailing_ones..total_coeffs {
        let mut prefix = 0u32;
        while br.read_bit()? == 0 {
            prefix += 1;
            if prefix > 30 {
                return Err("h264 invalid level_prefix".to_string());
            }
        }
        let level_suffix_size: u8 = if prefix == 14 && suffix_len == 0 {
            4
        } else if prefix >= 15 {
            12
        } else {
            suffix_len
        };
        let suffix = if level_suffix_size > 0 {
            br.read_bits(level_suffix_size)?
        } else {
            0
        };
        let mut level_code = (prefix.min(15) << suffix_len) + suffix;
        if prefix >= 15 && suffix_len == 0 {
            level_code += 15;
        }
        if k == trailing_ones && trailing_ones < 3 {
            level_code += 2;
        }
        let level = if (level_code & 1) == 0 {
            ((level_code + 2) >> 1) as i32
        } else {
            -(((level_code + 1) >> 1) as i32)
        };
        levels[k] = level;

        if suffix_len == 0 {
            suffix_len = 1;
        }
        if level.abs() > (3i32 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
    }

    let mut zeros_left = if total_coeffs < max_num {
        if max_num == 4 {
            read_vlc(
                br,
                &CHROMA_DC_TOTAL_ZEROS_LEN[total_coeffs - 1],
                &CHROMA_DC_TOTAL_ZEROS_BITS[total_coeffs - 1],
            )?
        } else {
            read_vlc(
                br,
                &TOTAL_ZEROS_LEN[total_coeffs - 1],
                &TOTAL_ZEROS_BITS[total_coeffs - 1],
            )?
        }
    } else {
        0
    };

    let mut runs = [0usize; 16];
    for k in 0..(total_coeffs - 1) {
        if zeros_left == 0 {
            break;
        }
        let row = zeros_left.min(7) - 1;
        let run = read_vlc(br, &RUN_BEFORE_LEN[row], &RUN_BEFORE_BITS[row])?;
        if run > zeros_left {
            return Err(format!("h264 run_before {run} > zeros_left {zeros_left}"));
        }
        runs[k] = run;
        zeros_left -= run;
    }
    runs[total_coeffs - 1] = zeros_left;

    let mut pos = total_coeffs + runs.iter().take(total_coeffs).sum::<usize>() - 1;
    for k in 0..total_coeffs {
        if pos >= max_num {
            return Err(format!("h264 coeff pos {pos} >= {max_num}"));
        }
        out[pos] = levels[k];
        if k + 1 < total_coeffs {
            let step = 1 + runs[k];
            if step > pos {
                return Err("h264 negative coeff index".to_string());
            }
            pos -= step;
        }
    }
    Ok(total_coeffs)
}

/// ITU-T H.264 Table 8-13: 4x4 field scan order.
const FIELD_SCAN_4X4: [usize; 16] = [
    0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
];

/// ITU-T H.264 Table 8-14: 8x8 field scan order.
const FIELD_SCAN_8X8: [usize; 64] = [
     0,  8, 16,  1,  9, 24, 32, 17,  2, 10, 25, 40, 48, 33, 18,  3,
    11, 26, 41, 56, 49, 34, 19,  4, 12, 27, 42, 57, 50, 35, 20,  5,
    13, 28, 43, 58, 51, 36, 21,  6, 14, 29, 44, 59, 52, 37, 22,  7,
    15, 30, 45, 60, 53, 38, 23, 31, 46, 61, 54, 39, 47, 62, 55, 63,
];

/// ITU-T H.264 Table 7-3: Default 4x4 Intra/Inter scaling lists (in zigzag scan order).
const DEFAULT_4X4_INTRA_ZZ: [u8; 16] = [
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
];
const DEFAULT_4X4_INTER_ZZ: [u8; 16] = [
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
];

/// ITU-T H.264 Table 7-4: Default 8x8 Intra/Inter scaling lists (in zigzag scan order).
const DEFAULT_8X8_INTRA_ZZ: [u8; 64] = [
     6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23,
    23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
    27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
const DEFAULT_8X8_INTER_ZZ: [u8; 64] = [
     9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21,
    21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

fn rbsp_stop_bit(rbsp: &[u8]) -> usize {
    for (idx, &b) in rbsp.iter().enumerate().rev() {
        if b != 0 {
            let tz = b.trailing_zeros() as usize;
            return idx * 8 + (7 - tz);
        }
    }
    0
}

fn zz_to_raster_4x4(zz: &[u8; 16]) -> [u8; 16] {
    let mut out = [16u8; 16];
    for i in 0..16 {
        out[ZIGZAG_4X4[i]] = zz[i];
    }
    out
}

fn zz_to_raster_8x8(zz: &[u8; 64]) -> [u8; 64] {
    let mut out = [16u8; 64];
    for i in 0..64 {
        out[ZIGZAG_8X8[i]] = zz[i];
    }
    out
}

fn read_scaling_list<const N: usize>(
    br: &mut BitReader<'_>,
    default_zz: &[u8; N],
) -> Result<[u8; N], String> {
    let mut list_zz = [16u8; N];
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    for j in 0..N {
        if next_scale != 0 {
            let delta = br.read_se()?;
            next_scale = (last_scale + delta + 256).rem_euclid(256);
            if j == 0 && next_scale == 0 {
                return Ok(*default_zz);
            }
        }
        let cur = if next_scale == 0 { last_scale } else { next_scale };
        list_zz[j] = cur as u8;
        last_scale = cur;
    }
    Ok(list_zz)
}

#[derive(Debug, Clone)]
struct SpsData {
    sps_id: usize,
    chroma_format_idc: u32,
    qpprime_y_zero_transform_bypass: bool,
    frame_num_bits: u32,
    poc_type: u32,
    poc_lsb_bits: u32,
    delta_pic_order_always_zero: bool,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    poc_cycle_offsets: Vec<i32>,
    max_num_ref_frames: usize,
    mb_w: usize,
    frame_mb_h: usize,
    frame_mbs_only: bool,
    mbaff: bool,
    direct_8x8_inference: bool,
    crop_x: usize,
    crop_y: usize,
    width: usize,
    height: usize,
    seq_scaling_present: bool,
    scale4x4: [[u8; 16]; 6],
    scale8x8: [[u8; 64]; 2],
    cpb_dpb_delays_present: bool,
    cpb_removal_delay_bits: u8,
    dpb_output_delay_bits: u8,
    pic_struct_present: bool,
    color_primaries: Option<u8>,
    transfer_characteristics: Option<u8>,
    matrix_coefficients: Option<u8>,
    full_range: bool,
}

#[derive(Debug, Clone)]
struct PpsData {
    pps_id: usize,
    sps_id: usize,
    entropy_coding_mode: bool,
    bottom_field_pic_order_present: bool,
    num_ref_l0_default_minus1: u32,
    num_ref_l1_default_minus1: u32,
    weighted_pred: bool,
    weighted_bipred_idc: u8,
    pic_init_qp_minus26: i32,
    chroma_qp_offset_u: i32,
    chroma_qp_offset_v: i32,
    deblock_control_present: bool,
    constrained_intra_pred: bool,
    redundant_pic_cnt_present: bool,
    transform_8x8_mode: bool,
    scale4x4: [[u8; 16]; 6],
    scale8x8: [[u8; 64]; 2],
}

fn parse_sps_rbsp(rbsp: &[u8]) -> Result<SpsData, String> {
    let mut br = BitReader::new(rbsp);
    let profile = br.read_bits(8)?;
    let _constraint = br.read_bits(8)?;
    let _level = br.read_bits(8)?;
    let sps_id = br.read_ue()? as usize;
    if sps_id >= 32 {
        return Err("invalid H.264 sps_id".into());
    }
    let mut chroma_format_idc = 1u32;
    let mut qpprime_y_zero_transform_bypass = false;
    let mut seq_scaling_present = false;
    let mut scale4x4_zz = [[16u8; 16]; 6];
    let mut scale8x8_zz = [[16u8; 64]; 2];
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134
    ) {
        chroma_format_idc = br.read_ue()?;
        if chroma_format_idc == 3 {
            let _sep = br.read_bit()?;
        }
        if chroma_format_idc > 1 {
            return Err(format!(
                "unsupported H.264 chroma_format_idc {chroma_format_idc} (only 4:2:0 / 4:0:0 supported)"
            ));
        }
        let bit_depth_luma = br.read_ue()? + 8;
        let bit_depth_chroma = br.read_ue()? + 8;
        if bit_depth_luma != 8 || bit_depth_chroma != 8 {
            return Err(format!(
                "unsupported H.264 bit depth {bit_depth_luma}/{bit_depth_chroma} (only 8-bit supported)"
            ));
        }
        qpprime_y_zero_transform_bypass = br.read_bit()? != 0;
        seq_scaling_present = br.read_bit()? != 0;
        if seq_scaling_present {
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                let present = br.read_bit()? != 0;
                if i < 6 {
                    if present {
                        let def = if i < 3 {
                            &DEFAULT_4X4_INTRA_ZZ
                        } else {
                            &DEFAULT_4X4_INTER_ZZ
                        };
                        scale4x4_zz[i] = read_scaling_list(&mut br, def)?;
                    } else {
                        scale4x4_zz[i] = match i {
                            0 => DEFAULT_4X4_INTRA_ZZ,
                            3 => DEFAULT_4X4_INTER_ZZ,
                            _ => scale4x4_zz[i - 1],
                        };
                    }
                } else if i < 8 {
                    let idx8 = i - 6;
                    if present {
                        let def = if idx8 == 0 {
                            &DEFAULT_8X8_INTRA_ZZ
                        } else {
                            &DEFAULT_8X8_INTER_ZZ
                        };
                        scale8x8_zz[idx8] = read_scaling_list(&mut br, def)?;
                    } else {
                        scale8x8_zz[idx8] = if idx8 == 0 {
                            DEFAULT_8X8_INTRA_ZZ
                        } else {
                            DEFAULT_8X8_INTER_ZZ
                        };
                    }
                } else if present {
                    let _ = read_scaling_list(&mut br, &DEFAULT_8X8_INTRA_ZZ)?;
                }
            }
        }
    }
    let frame_num_bits = br.read_ue()? + 4;
    if frame_num_bits > 16 {
        return Err("unsupported AVC frame_num width".into());
    }
    let poc_type = br.read_ue()?;
    let mut poc_lsb_bits = 0u32;
    let mut delta_pic_order_always_zero = false;
    let mut offset_for_non_ref_pic = 0i32;
    let mut offset_for_top_to_bottom_field = 0i32;
    let mut poc_cycle_offsets = Vec::new();
    if poc_type == 0 {
        poc_lsb_bits = br.read_ue()? + 4;
        if poc_lsb_bits > 16 {
            return Err("unsupported AVC pic_order_cnt_lsb width".into());
        }
    } else if poc_type == 1 {
        delta_pic_order_always_zero = br.read_bit()? != 0;
        offset_for_non_ref_pic = br.read_se()?;
        offset_for_top_to_bottom_field = br.read_se()?;
        let cycle_len = br.read_ue()? as usize;
        if cycle_len > 255 {
            return Err("invalid H.264 poc cycle length".into());
        }
        for _ in 0..cycle_len {
            poc_cycle_offsets.push(br.read_se()?);
        }
    } else if poc_type > 2 {
        return Err("invalid H.264 pic_order_cnt_type".into());
    }
    let max_num_ref_frames = br.read_ue()? as usize;
    let _gaps = br.read_bit()?;
    let mb_w = (br.read_ue()? + 1) as usize;
    let map_h = (br.read_ue()? + 1) as usize;
    let frame_mbs_only = br.read_bit()? != 0;
    let mbaff = if !frame_mbs_only {
        br.read_bit()? != 0
    } else {
        false
    };
    let frame_mb_h = if frame_mbs_only { map_h } else { map_h * 2 };
    if mb_w == 0 || frame_mb_h == 0 || mb_w > 1024 || frame_mb_h > 1024 {
        return Err("invalid H.264 macroblock dimensions".into());
    }
    let direct_8x8_inference = br.read_bit()? != 0;
    let crop_flag = br.read_bit()? != 0;
    let (cl, cr, ct, cb) = if crop_flag {
        (
            br.read_ue()? as usize,
            br.read_ue()? as usize,
            br.read_ue()? as usize,
            br.read_ue()? as usize,
        )
    } else {
        (0, 0, 0, 0)
    };
    let cux = if chroma_format_idc == 0 { 1 } else { 2 };
    let cuy = cux * if frame_mbs_only { 1 } else { 2 };
    let coded_w = mb_w * 16;
    let coded_h = frame_mb_h * 16;
    let crop_x = cl * cux;
    let crop_y = ct * cuy;
    let sub_w = (cl + cr) * cux;
    let sub_h = (ct + cb) * cuy;
    if sub_w >= coded_w || sub_h >= coded_h {
        return Err("invalid H.264 frame cropping offsets".into());
    }
    let (
        cpb_dpb_delays_present,
        cpb_removal_delay_bits,
        dpb_output_delay_bits,
        pic_struct_present,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
    ) = parse_sps_vui(&mut br).unwrap_or((false, 24, 24, false, None, None, None, false));
    let mut scale4x4 = [[16u8; 16]; 6];
    for i in 0..6 {
        scale4x4[i] = zz_to_raster_4x4(&scale4x4_zz[i]);
    }
    let scale8x8 = [
        zz_to_raster_8x8(&scale8x8_zz[0]),
        zz_to_raster_8x8(&scale8x8_zz[1]),
    ];
    Ok(SpsData {
        sps_id,
        chroma_format_idc,
        qpprime_y_zero_transform_bypass,
        frame_num_bits,
        poc_type,
        poc_lsb_bits,
        delta_pic_order_always_zero,
        offset_for_non_ref_pic,
        offset_for_top_to_bottom_field,
        poc_cycle_offsets,
        max_num_ref_frames,
        mb_w,
        frame_mb_h,
        frame_mbs_only,
        mbaff,
        direct_8x8_inference,
        crop_x,
        crop_y,
        width: coded_w - sub_w,
        height: coded_h - sub_h,
        seq_scaling_present,
        scale4x4,
        scale8x8,
        cpb_dpb_delays_present,
        cpb_removal_delay_bits,
        dpb_output_delay_bits,
        pic_struct_present,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
    })
}

fn parse_hrd_delays(br: &mut BitReader<'_>) -> Option<(u8, u8)> {
    let cpb_cnt = br.read_ue().ok()?.min(31);
    let _ = br.read_bits(4).ok()?;
    let _ = br.read_bits(4).ok()?;
    for _ in 0..=cpb_cnt {
        let _ = br.read_ue().ok()?;
        let _ = br.read_ue().ok()?;
        let _ = br.read_bit().ok()?;
    }
    let _initial = br.read_bits(5).ok()?;
    let cpb_bits = (br.read_bits(5).ok()? as u8) + 1;
    let dpb_bits = (br.read_bits(5).ok()? as u8) + 1;
    let _time_off = br.read_bits(5).ok()?;
    Some((cpb_bits, dpb_bits))
}

#[allow(clippy::type_complexity)]
fn parse_sps_vui(
    br: &mut BitReader<'_>,
) -> Option<(bool, u8, u8, bool, Option<u8>, Option<u8>, Option<u8>, bool)> {
    if br.read_bit().ok()? == 0 {
        return Some((false, 24, 24, false, None, None, None, false));
    }
    if br.read_bit().ok()? != 0 {
        let idc = br.read_bits(8).ok()?;
        if idc == 255 {
            let _ = br.read_bits(16).ok()?;
            let _ = br.read_bits(16).ok()?;
        }
    }
    if br.read_bit().ok()? != 0 {
        let _ = br.read_bit().ok()?;
    }
    let mut color_primaries = None;
    let mut transfer_characteristics = None;
    let mut matrix_coefficients = None;
    let mut full_range = false;
    if br.read_bit().ok()? != 0 {
        let _ = br.read_bits(3).ok()?;
        full_range = br.read_bit().ok()? != 0;
        if br.read_bit().ok()? != 0 {
            color_primaries = Some(br.read_bits(8).ok()? as u8);
            transfer_characteristics = Some(br.read_bits(8).ok()? as u8);
            matrix_coefficients = Some(br.read_bits(8).ok()? as u8);
        }
    }
    if br.read_bit().ok()? != 0 {
        let _ = br.read_ue().ok()?;
        let _ = br.read_ue().ok()?;
    }
    if br.read_bit().ok()? != 0 {
        let _ = br.read_bits(32).ok()?;
        let _ = br.read_bits(32).ok()?;
        let _ = br.read_bit().ok()?;
    }
    let mut cpb_bits = 24u8;
    let mut dpb_bits = 24u8;
    let nal_hrd = br.read_bit().ok()? != 0;
    if nal_hrd {
        (cpb_bits, dpb_bits) = parse_hrd_delays(br)?;
    }
    let vcl_hrd = br.read_bit().ok()? != 0;
    if vcl_hrd {
        (cpb_bits, dpb_bits) = parse_hrd_delays(br)?;
    }
    if nal_hrd || vcl_hrd {
        let _ = br.read_bit().ok()?;
    }
    let pic_struct_present = br.read_bit().ok()? != 0;
    Some((
        nal_hrd || vcl_hrd,
        cpb_bits,
        dpb_bits,
        pic_struct_present,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
    ))
}

fn parse_sei_pic_struct(rbsp: &[u8], sps: &SpsData) -> Option<u8> {
    if !sps.pic_struct_present {
        return None;
    }
    let mut pos = 0usize;
    while pos < rbsp.len() {
        if pos + 1 == rbsp.len() && rbsp[pos] == 0x80 {
            break;
        }
        let mut payload_type = 0u32;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_type += 255;
            pos += 1;
        }
        let last_type = *rbsp.get(pos)?;
        payload_type += u32::from(last_type);
        pos += 1;

        let mut payload_size = 0usize;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_size += 255;
            pos += 1;
        }
        let last_size = usize::from(*rbsp.get(pos)?);
        payload_size += last_size;
        pos += 1;

        if pos + payload_size > rbsp.len() {
            break;
        }
        let payload = &rbsp[pos..pos + payload_size];
        pos += payload_size;
        if payload_type == 1 {
            let mut br = BitReader::new(payload);
            if sps.cpb_dpb_delays_present {
                let _ = br.read_bits(sps.cpb_removal_delay_bits).ok()?;
                let _ = br.read_bits(sps.dpb_output_delay_bits).ok()?;
            }
            if let Ok(ps) = br.read_bits(4) {
                return Some(ps as u8);
            }
        }
    }
    None
}

fn parse_pps_rbsp(rbsp: &[u8], sps_list: &[Option<SpsData>]) -> Result<PpsData, String> {
    let stop = rbsp_stop_bit(rbsp);
    let mut br = BitReader::new(rbsp);
    let pps_id = br.read_ue()? as usize;
    let sps_id = br.read_ue()? as usize;
    if pps_id >= 256 || sps_id >= 32 {
        return Err("invalid H.264 pps_id or sps_id".into());
    }
    let sps_opt = sps_list.get(sps_id).and_then(|s| s.as_ref());
    let entropy_coding_mode = br.read_bit()? != 0;
    let bottom_field_pic_order_present = br.read_bit()? != 0;
    let num_slice_groups_minus1 = br.read_ue()?;
    if num_slice_groups_minus1 > 0 {
        return Err("FMO slice groups are unsupported".into());
    }
    let num_ref_l0_default_minus1 = br.read_ue()?.min(31);
    let num_ref_l1_default_minus1 = br.read_ue()?.min(31);
    let weighted_pred = br.read_bit()? != 0;
    let weighted_bipred_idc = br.read_bits(2)? as u8;
    let pic_init_qp_minus26 = br.read_se()?;
    let _pic_init_qs_minus26 = br.read_se()?;
    let chroma_qp_offset_u = br.read_se()?.clamp(-12, 12);
    let deblock_control_present = br.read_bit()? != 0;
    let constrained_intra_pred = br.read_bit()? != 0;
    let redundant_pic_cnt_present = br.read_bit()? != 0;

    let mut transform_8x8_mode = false;
    let mut chroma_qp_offset_v = chroma_qp_offset_u;
    let mut scale4x4 = sps_opt.map(|s| s.scale4x4).unwrap_or([[16u8; 16]; 6]);
    let mut scale8x8 = sps_opt.map(|s| s.scale8x8).unwrap_or([[16u8; 64]; 2]);

    if br.bit_pos < stop {
        transform_8x8_mode = br.read_bit()? != 0;
        let pic_scaling_present = br.read_bit()? != 0;
        if pic_scaling_present {
            let mut s4_zz = [[16u8; 16]; 6];
            let mut s8_zz = [[16u8; 64]; 2];
            for i in 0..6 {
                for z in 0..16 {
                    s4_zz[i][z] = scale4x4[i][ZIGZAG_4X4[z]];
                }
            }
            for i in 0..2 {
                for z in 0..64 {
                    s8_zz[i][z] = scale8x8[i][ZIGZAG_8X8[z]];
                }
            }
            let seq_present = sps_opt.is_some_and(|s| s.seq_scaling_present);
            let count = if transform_8x8_mode { 8 } else { 6 };
            for i in 0..count {
                let present = br.read_bit()? != 0;
                if i < 6 {
                    if present {
                        let def = if i < 3 {
                            &DEFAULT_4X4_INTRA_ZZ
                        } else {
                            &DEFAULT_4X4_INTER_ZZ
                        };
                        s4_zz[i] = read_scaling_list(&mut br, def)?;
                    } else if !seq_present {
                        s4_zz[i] = match i {
                            0 => DEFAULT_4X4_INTRA_ZZ,
                            3 => DEFAULT_4X4_INTER_ZZ,
                            _ => s4_zz[i - 1],
                        };
                    } else if i != 0 && i != 3 {
                        s4_zz[i] = s4_zz[i - 1];
                    }
                } else {
                    let idx8 = i - 6;
                    if present {
                        let def = if idx8 == 0 {
                            &DEFAULT_8X8_INTRA_ZZ
                        } else {
                            &DEFAULT_8X8_INTER_ZZ
                        };
                        s8_zz[idx8] = read_scaling_list(&mut br, def)?;
                    } else if !seq_present {
                        s8_zz[idx8] = if idx8 == 0 {
                            DEFAULT_8X8_INTRA_ZZ
                        } else {
                            DEFAULT_8X8_INTER_ZZ
                        };
                    }
                }
            }
            for i in 0..6 {
                scale4x4[i] = zz_to_raster_4x4(&s4_zz[i]);
            }
            for i in 0..2 {
                scale8x8[i] = zz_to_raster_8x8(&s8_zz[i]);
            }
        }
        if br.bit_pos < stop {
            chroma_qp_offset_v = br.read_se()?.clamp(-12, 12);
        }
    }

    Ok(PpsData {
        pps_id,
        sps_id,
        entropy_coding_mode,
        bottom_field_pic_order_present,
        num_ref_l0_default_minus1,
        num_ref_l1_default_minus1,
        weighted_pred,
        weighted_bipred_idc,
        pic_init_qp_minus26,
        chroma_qp_offset_u,
        chroma_qp_offset_v,
        deblock_control_present,
        constrained_intra_pred,
        redundant_pic_cnt_present,
        transform_8x8_mode,
        scale4x4,
        scale8x8,
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct ColSubBlock {
    is_intra: bool,
    ref_idx_l0: i8,
    ref_id_l0: i32,
    mv_l0: (i16, i16),
    ref_idx_l1: i8,
    ref_id_l1: i32,
    mv_l1: (i16, i16),
}

#[derive(Debug, Clone)]
struct RefPic {
    pic_id: i32,
    frame_num: i32,
    long_term_idx: Option<u32>,
    poc: i32,
    top_poc: i32,
    bottom_poc: i32,
    has_top_field: bool,
    has_bottom_field: bool,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    col_grid: Vec<ColSubBlock>,
}

#[derive(Debug, Clone, Copy)]
struct WeightEntry {
    luma_weight: i32,
    luma_offset: i32,
    chroma_weight: [i32; 2],
    chroma_offset: [i32; 2],
}

#[derive(Debug, Clone, Copy)]
enum RplmOp {
    SubDiff(u32),
    AddDiff(u32),
    LongTerm(u32),
}

#[derive(Debug, Clone, Copy)]
enum MmcoOp {
    UnmarkShort(u32),
    UnmarkLong(u32),
    AssignLong { diff_minus1: u32, lt_idx: u32 },
    MaxLongIdxPlus1(u32),
    ClearAll,
    CurrentToLong(u32),
}

#[derive(Debug, Clone)]
struct SliceHeader {
    first_mb: usize,
    slice_type: u32,
    pps_id: usize,
    frame_num: i32,
    field_pic: bool,
    bottom_field: bool,
    is_idr: bool,
    nal_ref_idc: u8,
    poc_lsb: u32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    direct_spatial: bool,
    num_ref_l0: usize,
    num_ref_l1: usize,
    rplm_l0: Vec<RplmOp>,
    rplm_l1: Vec<RplmOp>,
    luma_log2_wd: u32,
    chroma_log2_wd: u32,
    has_explicit_weights: bool,
    weights_l0: Vec<WeightEntry>,
    weights_l1: Vec<WeightEntry>,
    long_term_idr: bool,
    mmco: Vec<MmcoOp>,
    cabac_init_idc: u8,
    slice_qp: u8,
    deblock_idc: u32,
    alpha_off: i32,
    beta_off: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum H264FieldOrder {
    #[default]
    Unknown,
    Progressive,
    TopFieldFirst,
    BottomFieldFirst,
}

#[derive(Debug, Clone)]
pub struct DecodedYuvFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub field_order: H264FieldOrder,
}

/// The two-reference form uses truncated rather than unsigned Exp-Golomb.
fn read_ref_index(br: &mut BitReader<'_>, active_minus1: u32) -> Result<u8, String> {
    if active_minus1 == 0 {
        return Ok(0);
    }
    let index = if active_minus1 == 1 {
        1 - br.read_bit()?
    } else {
        br.read_ue()?
    };
    if index > active_minus1 {
        return Err(format!("invalid reference index {index}"));
    }
    u8::try_from(index).map_err(|_| "Invalid picture reference".into())
}

fn read_rplm_list(br: &mut BitReader<'_>) -> Result<Vec<RplmOp>, String> {
    let mut ops = Vec::new();
    if br.read_bit()? != 0 {
        loop {
            let idc = br.read_ue()?;
            match idc {
                0 => ops.push(RplmOp::SubDiff(br.read_ue()? + 1)),
                1 => ops.push(RplmOp::AddDiff(br.read_ue()? + 1)),
                2 => ops.push(RplmOp::LongTerm(br.read_ue()?)),
                3 => break,
                _ => return Err(format!("invalid H.264 modification_of_pic_nums_idc {idc}")),
            }
            if ops.len() > 64 {
                return Err("excessive H.264 RPLM operations".into());
            }
        }
    }
    Ok(ops)
}

fn read_weight_list(
    br: &mut BitReader<'_>,
    count: usize,
    luma_log2_wd: u32,
    chroma_log2_wd: u32,
    has_chroma: bool,
) -> Result<Vec<WeightEntry>, String> {
    let def_lw = 1i32 << luma_log2_wd;
    let def_cw = 1i32 << chroma_log2_wd;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut entry = WeightEntry {
            luma_weight: def_lw,
            luma_offset: 0,
            chroma_weight: [def_cw, def_cw],
            chroma_offset: [0, 0],
        };
        if br.read_bit()? != 0 {
            entry.luma_weight = br.read_se()?;
            entry.luma_offset = br.read_se()?;
        }
        if has_chroma && br.read_bit()? != 0 {
            for c in 0..2 {
                entry.chroma_weight[c] = br.read_se()?;
                entry.chroma_offset[c] = br.read_se()?;
            }
        }
        out.push(entry);
    }
    Ok(out)
}

fn parse_slice_header<'a>(
    rbsp: &'a [u8],
    is_idr: bool,
    nal_ref_idc: u8,
    pps_list: &[Option<PpsData>],
    sps_list: &[Option<SpsData>],
) -> Result<(SliceHeader, BitReader<'a>), String> {
    let mut br = BitReader::new(rbsp);
    let first_mb = br.read_ue()? as usize;
    let raw_slice_type = br.read_ue()?;
    let slice_type = raw_slice_type % 5;
    if slice_type > 2 {
        return Err(format!("unsupported SP/SI slice_type {raw_slice_type}"));
    }
    let pps_id = br.read_ue()? as usize;
    let pps = pps_list
        .get(pps_id)
        .and_then(|p| p.as_ref())
        .ok_or_else(|| format!("missing PPS {pps_id}"))?;
    let sps = sps_list
        .get(pps.sps_id)
        .and_then(|s| s.as_ref())
        .ok_or_else(|| format!("missing SPS {}", pps.sps_id))?;

    let frame_num = br.read_bits(sps.frame_num_bits as u8)? as i32;
    let (field_pic, bottom_field) = if !sps.frame_mbs_only {
        let fp = br.read_bit()? != 0;
        let bf = if fp { br.read_bit()? != 0 } else { false };
        (fp, bf)
    } else {
        (false, false)
    };
    if is_idr {
        let _idr_pic_id = br.read_ue()?;
    }
    let mut poc_lsb = 0u32;
    let mut delta_poc_bottom = 0i32;
    let mut delta_poc = [0i32; 2];
    if sps.poc_type == 0 {
        poc_lsb = br.read_bits(sps.poc_lsb_bits as u8)?;
        if pps.bottom_field_pic_order_present && !field_pic {
            delta_poc_bottom = br.read_se()?;
        }
    } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        delta_poc[0] = br.read_se()?;
        if pps.bottom_field_pic_order_present && !field_pic {
            delta_poc[1] = br.read_se()?;
        }
    }
    if pps.redundant_pic_cnt_present {
        let rpc = br.read_ue()?;
        if rpc > 0 {
            return Err("redundant slice skipped".into());
        }
    }

    let mut direct_spatial = true;
    if slice_type == 1 {
        direct_spatial = br.read_bit()? != 0;
    }
    let mut num_ref_l0 = (pps.num_ref_l0_default_minus1 + 1) as usize;
    let mut num_ref_l1 = (pps.num_ref_l1_default_minus1 + 1) as usize;
    if slice_type == 0 || slice_type == 1 {
        if br.read_bit()? != 0 {
            num_ref_l0 = (br.read_ue()?.min(31) + 1) as usize;
            if slice_type == 1 {
                num_ref_l1 = (br.read_ue()?.min(31) + 1) as usize;
            }
        }
    }

    let mut rplm_l0 = Vec::new();
    let mut rplm_l1 = Vec::new();
    if slice_type != 2 {
        rplm_l0 = read_rplm_list(&mut br)?;
        if slice_type == 1 {
            rplm_l1 = read_rplm_list(&mut br)?;
        }
    }

    let mut luma_log2_wd = 0u32;
    let mut chroma_log2_wd = 0u32;
    let mut has_explicit_weights = false;
    let mut weights_l0 = Vec::new();
    let mut weights_l1 = Vec::new();
    if (pps.weighted_pred && slice_type == 0)
        || (pps.weighted_bipred_idc == 1 && slice_type == 1)
    {
        has_explicit_weights = true;
        luma_log2_wd = br.read_ue()?;
        let has_chroma = sps.chroma_format_idc != 0;
        if has_chroma {
            chroma_log2_wd = br.read_ue()?;
        }
        if luma_log2_wd > 7 || chroma_log2_wd > 7 {
            return Err("invalid prediction weight denominator".into());
        }
        weights_l0 =
            read_weight_list(&mut br, num_ref_l0, luma_log2_wd, chroma_log2_wd, has_chroma)?;
        if slice_type == 1 {
            weights_l1 = read_weight_list(
                &mut br,
                num_ref_l1,
                luma_log2_wd,
                chroma_log2_wd,
                has_chroma,
            )?;
        }
    }

    let mut long_term_idr = false;
    let mut mmco = Vec::new();
    if is_idr {
        let _no_output_prior = br.read_bit()?;
        long_term_idr = br.read_bit()? != 0;
    } else if nal_ref_idc != 0 && br.read_bit()? != 0 {
        loop {
            let op = br.read_ue()?;
            match op {
                0 => break,
                1 => mmco.push(MmcoOp::UnmarkShort(br.read_ue()?)),
                2 => mmco.push(MmcoOp::UnmarkLong(br.read_ue()?)),
                3 => mmco.push(MmcoOp::AssignLong {
                    diff_minus1: br.read_ue()?,
                    lt_idx: br.read_ue()?,
                }),
                4 => mmco.push(MmcoOp::MaxLongIdxPlus1(br.read_ue()?)),
                5 => mmco.push(MmcoOp::ClearAll),
                6 => mmco.push(MmcoOp::CurrentToLong(br.read_ue()?)),
                _ => return Err(format!("invalid H.264 MMCO op {op}")),
            }
            if mmco.len() > 64 {
                return Err("excessive H.264 MMCO operations".into());
            }
        }
    }

    let cabac_init_idc = if pps.entropy_coding_mode && slice_type != 2 {
        br.read_ue()?.min(2) as u8
    } else {
        0
    };
    let slice_qp = (26 + pps.pic_init_qp_minus26 + br.read_se()?).rem_euclid(52) as u8;
    let mut deblock_idc = 0u32;
    let mut alpha_off = 0i32;
    let mut beta_off = 0i32;
    if pps.deblock_control_present {
        deblock_idc = br.read_ue()?;
        if deblock_idc != 1 {
            alpha_off = br.read_se()?.clamp(-6, 6) * 2;
            beta_off = br.read_se()?.clamp(-6, 6) * 2;
        }
    }

    Ok((
        SliceHeader {
            first_mb,
            slice_type,
            pps_id,
            frame_num,
            field_pic,
            bottom_field,
            is_idr,
            nal_ref_idc,
            poc_lsb,
            delta_poc_bottom,
            delta_poc,
            direct_spatial,
            num_ref_l0,
            num_ref_l1,
            rplm_l0,
            rplm_l1,
            luma_log2_wd,
            chroma_log2_wd,
            has_explicit_weights,
            weights_l0,
            weights_l1,
            long_term_idr,
            mmco,
            cabac_init_idc,
            slice_qp,
            deblock_idc,
            alpha_off,
            beta_off,
        },
        br,
    ))
}

fn dequant4x4_scaled(q: &[i32; 16], qp: u8, weights: &[u8; 16]) -> [i32; 16] {
    let qpc = usize::from(qp.min(51));
    let qper = qpc / 6;
    let v_row = &V_TABLE[qpc % 6];
    let mut out = [0i32; 16];
    for i in 0..16 {
        let ls = i32::from(weights[i]) * v_row[pos_class(i)];
        out[i] = if qper >= 4 {
            (q[i] * ls) << (qper - 4)
        } else {
            (q[i] * ls + (1 << (3 - qper))) >> (4 - qper)
        };
    }
    out
}

fn dequant8x8_scaled(q: &[i32; 64], qp: u8, weights: &[u8; 64]) -> [i32; 64] {
    let qpc = usize::from(qp.min(51));
    let qper = (qpc / 6) as i32;
    let qrem = qpc % 6;
    let mut out = [0i32; 64];
    for i in 0..64 {
        let pc = pos_class_8x8(i / 8, i % 8);
        let scaled = q[i] * V8X8[qrem][pc] * i32::from(weights[i]);
        out[i] = if qper >= 6 {
            scaled << (qper - 6)
        } else {
            (scaled + (1 << (5 - qper))) >> (6 - qper)
        };
    }
    out
}

fn dequant_luma_dc_scaled(dc_q: &[i32; 16], qp: u8, weight0: u8) -> [i32; 16] {
    let qpc = usize::from(qp.min(51));
    let ls0 = i32::from(weight0) * V_TABLE[qpc % 6][0];
    let qper = qpc / 6;
    let inv = inv_hadamard_4x4(dc_q);
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = if qper >= 6 {
            (inv[i] * ls0) << (qper - 6)
        } else {
            (inv[i] * ls0 + (1 << (5 - qper))) >> (6 - qper)
        };
    }
    out
}

fn dequant_chroma_dc_scaled(cdc_q: &[i32; 4], qpc: u8, weight0: u8) -> [i32; 4] {
    let ih = [
        cdc_q[0] + cdc_q[1] + cdc_q[2] + cdc_q[3],
        cdc_q[0] - cdc_q[1] + cdc_q[2] - cdc_q[3],
        cdc_q[0] + cdc_q[1] - cdc_q[2] - cdc_q[3],
        cdc_q[0] - cdc_q[1] - cdc_q[2] + cdc_q[3],
    ];
    let qp_c = usize::from(qpc.min(51));
    let ls0 = i32::from(weight0) * V_TABLE[qp_c % 6][0];
    let qper = qp_c / 6;
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = ((ih[i] * ls0) << qper) >> 5;
    }
    out
}

#[inline]
fn sample_strided_clamped(
    plane: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    h_units: usize,
    x: i32,
    y: i32,
) -> i32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h_units as i32 - 1) as usize;
    i32::from(plane[base_y + cy * row_stride + cx])
}

fn sample_luma_qpel_strided(
    plane: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    h_units: usize,
    px: i32,
    py: i32,
    mvx: i32,
    mvy: i32,
) -> i32 {
    let qx = px * 4 + mvx;
    let qy = py * 4 + mvy;
    let ix = qx.div_euclid(4);
    let iy = qy.div_euclid(4);
    let fx = qx.rem_euclid(4);
    let fy = qy.rem_euclid(4);
    let g = |x: i32, y: i32| sample_strided_clamped(plane, base_y, row_stride, w, h_units, x, y);
    let h6 = |x: i32, y: i32| -> i32 {
        g(x - 2, y) - 5 * g(x - 1, y) + 20 * g(x, y) + 20 * g(x + 1, y) - 5 * g(x + 2, y)
            + g(x + 3, y)
    };
    let hpel_h = |x: i32, y: i32| ((h6(x, y) + 16) >> 5).clamp(0, 255);
    let hpel_v = |x: i32, y: i32| {
        ((g(x, y - 2) - 5 * g(x, y - 1) + 20 * g(x, y) + 20 * g(x, y + 1) - 5 * g(x, y + 2)
            + g(x, y + 3)
            + 16)
            >> 5)
            .clamp(0, 255)
    };
    let hpel_c = |x: i32, y: i32| {
        let hv = h6(x, y - 2) - 5 * h6(x, y - 1) + 20 * h6(x, y) + 20 * h6(x, y + 1)
            - 5 * h6(x, y + 2)
            + h6(x, y + 3);
        ((hv + 512) >> 10).clamp(0, 255)
    };
    let avg = |a: i32, b: i32| (a + b + 1) >> 1;
    match (fx, fy) {
        (0, 0) => g(ix, iy),
        (2, 0) => hpel_h(ix, iy),
        (0, 2) => hpel_v(ix, iy),
        (2, 2) => hpel_c(ix, iy),
        (1, 0) => avg(g(ix, iy), hpel_h(ix, iy)),
        (3, 0) => avg(hpel_h(ix, iy), g(ix + 1, iy)),
        (0, 1) => avg(g(ix, iy), hpel_v(ix, iy)),
        (0, 3) => avg(hpel_v(ix, iy), g(ix, iy + 1)),
        (2, 1) => avg(hpel_h(ix, iy), hpel_c(ix, iy)),
        (2, 3) => avg(hpel_c(ix, iy), hpel_h(ix, iy + 1)),
        (1, 2) => avg(hpel_v(ix, iy), hpel_c(ix, iy)),
        (3, 2) => avg(hpel_c(ix, iy), hpel_v(ix + 1, iy)),
        (1, 1) => avg(hpel_h(ix, iy), hpel_v(ix, iy)),
        (3, 1) => avg(hpel_h(ix, iy), hpel_v(ix + 1, iy)),
        (1, 3) => avg(hpel_h(ix, iy + 1), hpel_v(ix, iy)),
        _ => avg(hpel_h(ix, iy + 1), hpel_v(ix + 1, iy)),
    }
}

/// ITU-T H.264 §8.4.2.2.2 chroma 1/8-pel bilinear MC, including Table 8-12 vertical field phase shift.
#[allow(clippy::too_many_arguments)]
fn sample_chroma_mc_strided(
    plane: &[u8],
    base_y: usize,
    row_stride: usize,
    cw: usize,
    ch_units: usize,
    cx: i32,
    cy: i32,
    mvx: i32,
    mvy: i32,
    curr_parity: Option<u8>,
    ref_parity: Option<u8>,
) -> i32 {
    let phase_bias = match (curr_parity, ref_parity) {
        (Some(0), Some(1)) => -2,
        (Some(1), Some(0)) => 2,
        _ => 0,
    };
    let ex = cx * 8 + mvx;
    let ey = cy * 8 + mvy + phase_bias;
    let ix = ex.div_euclid(8);
    let iy = ey.div_euclid(8);
    let fx = ex.rem_euclid(8);
    let fy = ey.rem_euclid(8);
    let a = sample_strided_clamped(plane, base_y, row_stride, cw, ch_units, ix, iy);
    let b = sample_strided_clamped(plane, base_y, row_stride, cw, ch_units, ix + 1, iy);
    let c = sample_strided_clamped(plane, base_y, row_stride, cw, ch_units, ix, iy + 1);
    let d = sample_strided_clamped(plane, base_y, row_stride, cw, ch_units, ix + 1, iy + 1);
    (((8 - fx) * (8 - fy) * a + fx * (8 - fy) * b + (8 - fx) * fy * c + fx * fy * d + 32) >> 6)
        .clamp(0, 255)
}

#[allow(clippy::too_many_arguments)]
fn intra4_pred_strided(
    recon: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    bx: usize,
    by_unit: usize,
    mode: u8,
    has_top: bool,
    has_left: bool,
    has_top_left: bool,
    has_top_right: bool,
) -> [u8; 16] {
    let mut t = [128i32; 8];
    let mut l = [128i32; 8];
    if has_top && by_unit > 0 {
        let trow = base_y + (by_unit - 1) * row_stride;
        for i in 0..8 {
            let sx = if i >= 4 && !has_top_right {
                (bx + 3).min(w - 1)
            } else {
                (bx + i).min(w - 1)
            };
            t[i] = i32::from(recon[trow + sx]);
        }
    }
    if has_left && bx > 0 {
        for i in 0..4 {
            let r = base_y + (by_unit + i) * row_stride;
            l[i] = i32::from(recon[r + bx - 1]);
        }
        for i in 4..8 {
            l[i] = l[3];
        }
    }
    let tl = if has_top_left && by_unit > 0 && bx > 0 {
        i32::from(recon[base_y + (by_unit - 1) * row_stride + bx - 1])
    } else {
        128
    };
    let avg2 = |a: i32, b: i32| (a + b + 1) >> 1;
    let avg3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let mut p = [128u8; 16];
    for y in 0..4usize {
        for x in 0..4usize {
            let v = match mode {
                0 => t[x],
                1 => l[y],
                2 => match (has_top, has_left) {
                    (true, true) => {
                        (t[..4].iter().sum::<i32>() + l[..4].iter().sum::<i32>() + 4) >> 3
                    }
                    (true, false) => (t[..4].iter().sum::<i32>() + 2) >> 2,
                    (false, true) => (l[..4].iter().sum::<i32>() + 2) >> 2,
                    (false, false) => 128,
                },
                3 => {
                    if x == 3 && y == 3 {
                        avg3(t[6], t[7], t[7])
                    } else {
                        let k = x + y;
                        avg3(t[k], t[k + 1], t[(k + 2).min(7)])
                    }
                }
                4 => {
                    let k = x as i32 - y as i32;
                    let at = |n: i32| {
                        if n == -1 {
                            tl
                        } else if n < -1 {
                            l[(-n - 2) as usize]
                        } else {
                            t[n as usize]
                        }
                    };
                    avg3(at(k - 2), at(k - 1), at(k))
                }
                5 => {
                    let z = 2 * x as i32 - y as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            avg2(if k == 0 { tl } else { t[k - 1] }, t[k])
                        } else {
                            avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1])
                        }
                    } else if z == -1 {
                        avg3(l[0], tl, t[0])
                    } else {
                        let k = (-z - 2) as usize;
                        avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1])
                    }
                }
                6 => {
                    let z = 2 * y as i32 - x as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            avg2(if k == 0 { tl } else { l[k - 1] }, l[k])
                        } else {
                            avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1])
                        }
                    } else if z == -1 {
                        avg3(t[0], tl, l[0])
                    } else {
                        let k = (-z - 2) as usize;
                        avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1])
                    }
                }
                7 => {
                    let k = x + y / 2;
                    if y & 1 == 0 {
                        avg2(t[k], t[k + 1])
                    } else {
                        avg3(t[k], t[k + 1], t[k + 2])
                    }
                }
                8 => {
                    let z = x as i32 + 2 * y as i32;
                    if z < 5 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            avg2(l[k], l[k + 1])
                        } else {
                            avg3(l[k], l[k + 1], l[k + 2])
                        }
                    } else if z == 5 {
                        avg3(l[2], l[3], l[3])
                    } else {
                        l[3]
                    }
                }
                _ => 128,
            };
            p[y * 4 + x] = v.clamp(0, 255) as u8;
        }
    }
    p
}

#[allow(clippy::too_many_arguments)]
fn intra8_pred_strided(
    recon: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    bx: usize,
    by_unit: usize,
    mode: u8,
    has_top: bool,
    has_left: bool,
    has_top_left: bool,
    has_top_right: bool,
) -> [u8; 64] {
    let mut t = [128i32; 16];
    let mut l = [128i32; 8];
    if has_top && by_unit > 0 {
        let trow = base_y + (by_unit - 1) * row_stride;
        for i in 0..16 {
            let sx = if i >= 8 && !has_top_right {
                (bx + 7).min(w - 1)
            } else {
                (bx + i).min(w - 1)
            };
            t[i] = i32::from(recon[trow + sx]);
        }
    }
    if has_left && bx > 0 {
        for i in 0..8 {
            l[i] = i32::from(recon[base_y + (by_unit + i) * row_stride + bx - 1]);
        }
    }
    let tl_avail = has_top_left && by_unit > 0 && bx > 0;
    let corner = if tl_avail {
        i32::from(recon[base_y + (by_unit - 1) * row_stride + bx - 1])
    } else {
        128
    };
    let mut ft = t;
    let mut fl = l;
    if has_top {
        ft[0] = if tl_avail {
            (corner + 2 * t[0] + t[1] + 2) >> 2
        } else {
            (3 * t[0] + t[1] + 2) >> 2
        };
        for i in 1..15 {
            ft[i] = (t[i - 1] + 2 * t[i] + t[i + 1] + 2) >> 2;
        }
        ft[15] = (t[14] + 3 * t[15] + 2) >> 2;
    }
    if has_left {
        fl[0] = if tl_avail {
            (corner + 2 * l[0] + l[1] + 2) >> 2
        } else {
            (3 * l[0] + l[1] + 2) >> 2
        };
        for i in 1..7 {
            fl[i] = (l[i - 1] + 2 * l[i] + l[i + 1] + 2) >> 2;
        }
        fl[7] = (l[6] + 3 * l[7] + 2) >> 2;
    }
    let fc = if tl_avail {
        match (has_top, has_left) {
            (true, true) => (l[0] + 2 * corner + t[0] + 2) >> 2,
            (true, false) => (3 * corner + t[0] + 2) >> 2,
            (false, true) => (3 * corner + l[0] + 2) >> 2,
            (false, false) => corner,
        }
    } else {
        128
    };
    let a2 = |a: i32, b: i32| (a + b + 1) >> 1;
    let a3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let mut out = [128u8; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let v = match mode {
                0 => ft[x],
                1 => fl[y],
                2 => match (has_top, has_left) {
                    (true, true) => (ft[..8].iter().sum::<i32>() + fl.iter().sum::<i32>() + 8) >> 4,
                    (true, false) => (ft[..8].iter().sum::<i32>() + 4) >> 3,
                    (false, true) => (fl.iter().sum::<i32>() + 4) >> 3,
                    (false, false) => 128,
                },
                3 => {
                    if x == 7 && y == 7 {
                        a3(ft[14], ft[15], ft[15])
                    } else {
                        let k = x + y;
                        a3(ft[k], ft[k + 1], ft[(k + 2).min(15)])
                    }
                }
                4 => {
                    let k = x as i32 - y as i32;
                    let at = |n: i32| {
                        if n == -1 {
                            fc
                        } else if n < -1 {
                            fl[(-n - 2) as usize]
                        } else {
                            ft[n as usize]
                        }
                    };
                    a3(at(k - 2), at(k - 1), at(k))
                }
                5 => {
                    let z = 2 * x as i32 - y as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            a2(if k == 0 { fc } else { ft[k - 1] }, ft[k])
                        } else {
                            a3(if k == 0 { fc } else { ft[k - 1] }, ft[k], ft[k + 1])
                        }
                    } else if z == -1 {
                        a3(fl[0], fc, ft[0])
                    } else {
                        let k = (-z - 2) as usize;
                        a3(if k == 0 { fc } else { fl[k - 1] }, fl[k], fl[(k + 1).min(7)])
                    }
                }
                6 => {
                    let z = 2 * y as i32 - x as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            a2(if k == 0 { fc } else { fl[k - 1] }, fl[k])
                        } else {
                            a3(if k == 0 { fc } else { fl[k - 1] }, fl[k], fl[k + 1])
                        }
                    } else if z == -1 {
                        a3(ft[0], fc, fl[0])
                    } else {
                        let k = (-z - 2) as usize;
                        a3(if k == 0 { fc } else { ft[k - 1] }, ft[k], ft[k + 1])
                    }
                }
                7 => {
                    let k = x + y / 2;
                    if y & 1 == 0 {
                        a2(ft[k], ft[k + 1])
                    } else {
                        a3(ft[k], ft[k + 1], ft[k + 2])
                    }
                }
                8 => {
                    let z = x as i32 + 2 * y as i32;
                    if z < 13 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            a2(fl[k], fl[k + 1])
                        } else {
                            a3(fl[k], fl[k + 1], fl[k + 2])
                        }
                    } else if z == 13 {
                        a3(fl[6], fl[7], fl[7])
                    } else {
                        fl[7]
                    }
                }
                _ => 128,
            };
            out[y * 8 + x] = v.clamp(0, 255) as u8;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn intra16_pred_strided(
    recon_y: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    bx: usize,
    by_unit: usize,
    mode: u32,
    has_top: bool,
    has_left: bool,
    has_top_left: bool,
) -> [u8; 256] {
    let mut pred = [128u8; 256];
    match mode {
        0 => {
            if has_top && by_unit > 0 {
                let trow = base_y + (by_unit - 1) * row_stride;
                for dy in 0..16 {
                    for dx in 0..16 {
                        pred[dy * 16 + dx] = recon_y[trow + (bx + dx).min(w - 1)];
                    }
                }
            }
        }
        1 => {
            if has_left && bx > 0 {
                for dy in 0..16 {
                    let lv = recon_y[base_y + (by_unit + dy) * row_stride + bx - 1];
                    pred[dy * 16..dy * 16 + 16].fill(lv);
                }
            }
        }
        3 => {
            if has_top && has_left && has_top_left && by_unit > 0 && bx > 0 {
                let pt = |dx: isize| -> i32 {
                    let cx = (bx as isize + dx).clamp(0, w as isize - 1) as usize;
                    i32::from(recon_y[base_y + (by_unit - 1) * row_stride + cx])
                };
                let pl = |dy: isize| -> i32 {
                    if dy < 0 {
                        i32::from(recon_y[base_y + (by_unit - 1) * row_stride + bx - 1])
                    } else {
                        i32::from(recon_y[base_y + (by_unit + dy as usize) * row_stride + bx - 1])
                    }
                };
                let mut hh = 0i32;
                let mut vv = 0i32;
                for x in 0..8isize {
                    hh += (x as i32 + 1) * (pt(8 + x) - pt(6 - x));
                }
                for y in 0..8isize {
                    vv += (y as i32 + 1) * (pl(8 + y) - pl(6 - y));
                }
                let a = 16 * (pl(15) + pt(15));
                let b = (5 * hh + 32) >> 6;
                let c = (5 * vv + 32) >> 6;
                for dy in 0..16i32 {
                    for dx in 0..16i32 {
                        pred[(dy * 16 + dx) as usize] =
                            ((a + b * (dx - 7) + c * (dy - 7) + 16) >> 5).clamp(0, 255) as u8;
                    }
                }
            }
        }
        _ => {
            let mut sum = 0u32;
            let mut cnt = 0u32;
            if has_top && by_unit > 0 {
                let trow = base_y + (by_unit - 1) * row_stride;
                for dx in 0..16 {
                    sum += u32::from(recon_y[trow + (bx + dx).min(w - 1)]);
                }
                cnt += 16;
            }
            if has_left && bx > 0 {
                for dy in 0..16 {
                    sum += u32::from(recon_y[base_y + (by_unit + dy) * row_stride + bx - 1]);
                }
                cnt += 16;
            }
            let dc = if cnt == 32 {
                ((sum + 16) >> 5) as u8
            } else if cnt == 16 {
                ((sum + 8) >> 4) as u8
            } else {
                128
            };
            pred.fill(dc);
        }
    }
    pred
}

#[allow(clippy::too_many_arguments)]
fn chroma8_pred_strided(
    recon: &[u8],
    base_y: usize,
    row_stride: usize,
    cw: usize,
    bx: usize,
    by_unit: usize,
    mode: u32,
    has_top: bool,
    has_left: bool,
    has_top_left: bool,
) -> [u8; 64] {
    let mut pred = [128u8; 64];
    match mode {
        1 => {
            if has_left && bx > 0 {
                for y in 0..8 {
                    let lv = recon[base_y + (by_unit + y) * row_stride + bx - 1];
                    pred[y * 8..y * 8 + 8].fill(lv);
                }
            }
        }
        2 => {
            if has_top && by_unit > 0 {
                let trow = base_y + (by_unit - 1) * row_stride;
                for y in 0..8 {
                    for x in 0..8 {
                        pred[y * 8 + x] = recon[trow + (bx + x).min(cw - 1)];
                    }
                }
            }
        }
        3 => {
            if has_top && has_left && has_top_left && by_unit > 0 && bx > 0 {
                let pt = |dx: isize| -> i32 {
                    let cx = (bx as isize + dx).clamp(0, cw as isize - 1) as usize;
                    i32::from(recon[base_y + (by_unit - 1) * row_stride + cx])
                };
                let pl = |dy: isize| -> i32 {
                    if dy < 0 {
                        i32::from(recon[base_y + (by_unit - 1) * row_stride + bx - 1])
                    } else {
                        i32::from(recon[base_y + (by_unit + dy as usize) * row_stride + bx - 1])
                    }
                };
                let mut hh = 0i32;
                let mut vv = 0i32;
                for i in 0..4isize {
                    hh += (i as i32 + 1) * (pt(4 + i) - pt(2 - i));
                    vv += (i as i32 + 1) * (pl(4 + i) - pl(2 - i));
                }
                let a = 16 * (pl(7) + pt(7));
                let b = (17 * hh + 16) >> 5;
                let c = (17 * vv + 16) >> 5;
                for y in 0..8i32 {
                    for x in 0..8i32 {
                        pred[(y * 8 + x) as usize] =
                            ((a + b * (x - 3) + c * (y - 3) + 16) >> 5).clamp(0, 255) as u8;
                    }
                }
            }
        }
        _ => {
            let mut top0 = 0u32;
            let mut top1 = 0u32;
            let t_ok = has_top && by_unit > 0;
            let l_ok = has_left && bx > 0;
            if t_ok {
                let trow = base_y + (by_unit - 1) * row_stride;
                for dx in 0..4 {
                    top0 += u32::from(recon[trow + (bx + dx).min(cw - 1)]);
                    top1 += u32::from(recon[trow + (bx + 4 + dx).min(cw - 1)]);
                }
            }
            let mut left0 = 0u32;
            let mut left1 = 0u32;
            if l_ok {
                for dy in 0..4 {
                    left0 += u32::from(recon[base_y + (by_unit + dy) * row_stride + bx - 1]);
                    left1 += u32::from(recon[base_y + (by_unit + 4 + dy) * row_stride + bx - 1]);
                }
            }
            let dc00 = match (t_ok, l_ok) {
                (true, true) => ((top0 + left0 + 4) >> 3) as u8,
                (true, false) => ((top0 + 2) >> 2) as u8,
                (false, true) => ((left0 + 2) >> 2) as u8,
                (false, false) => 128,
            };
            let dc10 = if t_ok {
                ((top1 + 2) >> 2) as u8
            } else if l_ok {
                ((left0 + 2) >> 2) as u8
            } else {
                128
            };
            let dc01 = if l_ok {
                ((left1 + 2) >> 2) as u8
            } else if t_ok {
                ((top0 + 2) >> 2) as u8
            } else {
                128
            };
            let dc11 = match (t_ok, l_ok) {
                (true, true) => ((top1 + left1 + 4) >> 3) as u8,
                (true, false) => ((top1 + 2) >> 2) as u8,
                (false, true) => ((left1 + 2) >> 2) as u8,
                (false, false) => 128,
            };
            for dy in 0..4 {
                for dx in 0..4 {
                    pred[dy * 8 + dx] = dc00;
                    pred[dy * 8 + 4 + dx] = dc10;
                    pred[(4 + dy) * 8 + dx] = dc01;
                    pred[(4 + dy) * 8 + 4 + dx] = dc11;
                }
            }
        }
    }
    pred
}

#[derive(Clone, Default)]
struct MbSlot {
    decoded: bool,
    slice_id: u32,
    is_field: bool,
    is_intra: bool,
    is_ipcm: bool,
    is_i4x4: bool,
    is_skipped: bool,
    is_direct: bool,
    direct_sub8_mask: u8,
    transform_8x8: bool,
    chroma_pred_mode: u8,
    qp: u8,
    cbp_luma: u8,
    cbp_chroma: u8,
    cbf_luma_dc: u8,
    cbf_chroma_dc: [u8; 2],
    cbf_luma_4x4: [u8; 16],
    nz_luma: [u8; 16],
    intra4_mode: [u8; 16],
    cbf_chroma_ac: [[u8; 4]; 2],
    nz_chroma: [[u8; 4]; 2],
    ref_l0: [i8; 16],
    ref_id_l0: [i32; 16],
    mv_l0: [(i32, i32); 16],
    mvd_l0: [(i32, i32); 16],
    ref_l1: [i8; 16],
    ref_id_l1: [i32; 16],
    mv_l1: [(i32, i32); 16],
    mvd_l1: [(i32, i32); 16],
    deblock_idc: u32,
    alpha_off: i32,
    beta_off: i32,
    chroma_qp_off_u: i32,
    chroma_qp_off_v: i32,
}

impl MbSlot {
    fn fresh() -> Self {
        Self {
            intra4_mode: [2u8; 16],
            ref_l0: [-1i8; 16],
            ref_id_l0: [-1i32; 16],
            ref_l1: [-1i8; 16],
            ref_id_l1: [-1i32; 16],
            ..Self::default()
        }
    }
}

struct PicWorkBuf {
    mb_w: usize,
    mb_h: usize,
    coded_w: usize,
    coded_h: usize,
    mbaff: bool,
    field_pic: bool,
    bottom_field: bool,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    mbs: Vec<MbSlot>,
}

fn picture_array<T: Clone>(value: T, length: usize) -> Result<Vec<T>, String> {
    let mut data = Vec::new();
    data.try_reserve_exact(length).map_err(|_| "Cannot allocate AVC picture workspace")?;
    data.resize(length, value);
    Ok(data)
}

fn copy_plane(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut plane = Vec::new();
    plane.try_reserve_exact(src.len()).map_err(|_| "Cannot copy AVC picture plane")?;
    plane.extend_from_slice(src);
    Ok(plane)
}

impl PicWorkBuf {
    fn new(
        mb_w: usize,
        slice_mb_h: usize,
        coded_w: usize,
        coded_h: usize,
        mbaff: bool,
        field_pic: bool,
        bottom_field: bool,
    ) -> Result<Self, String> {
        let total = mb_w * slice_mb_h;
        Ok(Self {
            mb_w,
            mb_h: slice_mb_h,
            coded_w,
            coded_h,
            mbaff,
            field_pic,
            bottom_field,
            y: picture_array(128u8, coded_w * coded_h)?,
            u: picture_array(128u8, (coded_w / 2) * (coded_h / 2))?,
            v: picture_array(128u8, (coded_w / 2) * (coded_h / 2))?,
            mbs: picture_array(MbSlot::fresh(), total)?,
        })
    }

    #[inline]
    fn mb_coords(&self, mb_addr: usize) -> (usize, usize, usize, bool) {
        if self.mbaff {
            let pair = mb_addr / 2;
            let bot = mb_addr & 1;
            let px = pair % self.mb_w;
            let py = pair / self.mb_w;
            (px, py, bot, self.mbs[2 * pair].is_field)
        } else {
            (mb_addr % self.mb_w, mb_addr / self.mb_w, 0, self.field_pic)
        }
    }

    /// Return `(base_y_offset_luma, row_stride_luma, h_units_luma, base_y_chroma, row_stride_chroma, h_units_chroma, bx_luma, by_unit_luma, bx_chroma, by_unit_chroma)`.
    fn mb_plane_geom(&self, mb_addr: usize) -> (usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) {
        let cw = self.coded_w / 2;
        if self.field_pic {
            let mbx = mb_addr % self.mb_w;
            let mby = mb_addr / self.mb_w;
            let par = usize::from(self.bottom_field);
            (
                par * self.coded_w,
                2 * self.coded_w,
                self.coded_h / 2,
                par * cw,
                2 * cw,
                self.coded_h / 4,
                mbx * 16,
                mby * 16,
                mbx * 8,
                mby * 8,
            )
        } else if self.mbaff {
            let (px, py, bot, is_field) = self.mb_coords(mb_addr);
            if is_field {
                (
                    bot * self.coded_w,
                    2 * self.coded_w,
                    self.coded_h / 2,
                    bot * cw,
                    2 * cw,
                    self.coded_h / 4,
                    px * 16,
                    py * 16,
                    px * 8,
                    py * 8,
                )
            } else {
                (
                    0,
                    self.coded_w,
                    self.coded_h,
                    0,
                    cw,
                    self.coded_h / 2,
                    px * 16,
                    py * 32 + bot * 16,
                    px * 8,
                    py * 16 + bot * 8,
                )
            }
        } else {
            let mbx = mb_addr % self.mb_w;
            let mby = mb_addr / self.mb_w;
            (
                0,
                self.coded_w,
                self.coded_h,
                0,
                cw,
                self.coded_h / 2,
                mbx * 16,
                mby * 16,
                mbx * 8,
                mby * 8,
            )
        }
    }

    fn same_slice(&self, mb_addr: usize, cand: usize) -> bool {
        cand < self.mbs.len()
            && self.mbs[cand].decoded
            && self.mbs[cand].slice_id == self.mbs[mb_addr].slice_id
    }

    /// ITU-T H.264 Table 6-3 macroblock-level left neighbor `mbAddrA`.
    fn mb_neighbor_a(&self, mb_addr: usize, curr_field: bool) -> Option<usize> {
        if !self.mbaff {
            let mbx = mb_addr % self.mb_w;
            if mbx == 0 {
                return None;
            }
            let cand = mb_addr - 1;
            return self.same_slice(mb_addr, cand).then_some(cand);
        }
        let pair = mb_addr / 2;
        let bot = mb_addr & 1;
        let px = pair % self.mb_w;
        if px == 0 {
            return None;
        }
        let left_pair = pair - 1;
        let left_top = 2 * left_pair;
        if !self.same_slice(mb_addr, left_top) {
            return None;
        }
        let left_field = self.mbs[left_top].is_field;
        let cand = if curr_field == left_field {
            2 * left_pair + bot
        } else {
            2 * left_pair
        };
        self.same_slice(mb_addr, cand).then_some(cand)
    }

    /// ITU-T H.264 Table 6-3 macroblock-level top neighbor `mbAddrB`.
    fn mb_neighbor_b(&self, mb_addr: usize, curr_field: bool) -> Option<usize> {
        if !self.mbaff {
            if mb_addr < self.mb_w {
                return None;
            }
            let cand = mb_addr - self.mb_w;
            return self.same_slice(mb_addr, cand).then_some(cand);
        }
        let pair = mb_addr / 2;
        let bot = mb_addr & 1;
        let py = pair / self.mb_w;
        if !curr_field && bot == 1 {
            let cand = 2 * pair;
            return self.same_slice(mb_addr, cand).then_some(cand);
        }
        if py == 0 {
            return None;
        }
        let top_pair = pair - self.mb_w;
        let top_top = 2 * top_pair;
        if !self.same_slice(mb_addr, top_top) {
            return None;
        }
        let top_field = self.mbs[top_top].is_field;
        let cand = if curr_field && top_field {
            2 * top_pair + bot
        } else {
            2 * top_pair + 1
        };
        self.same_slice(mb_addr, cand).then_some(cand)
    }

    /// Locate `(mb_addr, bx4, by4)` covering frame coordinates `(fx, fy)` in coded frame pixels.
    fn locate_luma_pixel(&self, mb_ref: usize, fx: isize, fy: isize) -> Option<(usize, usize, usize)> {
        if fx < 0 || fy < 0 || fx >= self.coded_w as isize {
            return None;
        }
        let ux = fx as usize;
        let uy = fy as usize;
        if !self.mbaff {
            let max_h = self.mb_h * 16;
            if uy >= max_h {
                return None;
            }
            let cand = (uy / 16) * self.mb_w + (ux / 16);
            if cand != mb_ref && !self.same_slice(mb_ref, cand) {
                return None;
            }
            return Some((cand, (ux % 16) / 4, (uy % 16) / 4));
        }
        let pair_h = self.mb_h / 2;
        if uy >= pair_h * 32 {
            return None;
        }
        let px = ux / 16;
        let py = uy / 32;
        let y_in_pair = uy % 32;
        let pair = py * self.mb_w + px;
        let is_f = self.mbs[2 * pair].is_field;
        let (cand, local_y) = if is_f {
            (2 * pair + (y_in_pair & 1), y_in_pair / 2)
        } else if y_in_pair < 16 {
            (2 * pair, y_in_pair)
        } else {
            (2 * pair + 1, y_in_pair - 16)
        };
        if cand != mb_ref && !self.same_slice(mb_ref, cand) {
            return None;
        }
        Some((cand, (ux % 16) / 4, local_y / 4))
    }

    /// Return `(fx, fy, row_step)` for the top-left pixel of 4x4 luma sub-block `(bx4, by4)` in `mb_addr`.
    fn luma_subblock_origin(&self, mb_addr: usize, bx4: usize, by4: usize) -> (isize, isize, isize) {
        if !self.mbaff {
            let mbx = mb_addr % self.mb_w;
            let mby = mb_addr / self.mb_w;
            return ((mbx * 16 + bx4 * 4) as isize, (mby * 16 + by4 * 4) as isize, 1);
        }
        let (px, py, bot, is_f) = self.mb_coords(mb_addr);
        let fx = (px * 16 + bx4 * 4) as isize;
        let fy = if is_f {
            (py * 32 + 2 * (by4 * 4) + bot) as isize
        } else {
            (py * 32 + bot * 16 + by4 * 4) as isize
        };
        (fx, fy, if is_f { 2 } else { 1 })
    }

    /// Return `(left_subblock, top_subblock, top_right_subblock, top_left_subblock)` for a partition `(bx4, by4, pw4, ph4)`.
    fn luma_neighbors(
        &self,
        mb_addr: usize,
        bx4: usize,
        by4: usize,
        pw4: usize,
    ) -> (
        Option<(usize, usize, usize)>,
        Option<(usize, usize, usize)>,
        Option<(usize, usize, usize)>,
        Option<(usize, usize, usize)>,
    ) {
        let (fx, fy, step) = self.luma_subblock_origin(mb_addr, bx4, by4);
        let a = self.locate_luma_pixel(mb_addr, fx - 1, fy);
        let b = self.locate_luma_pixel(mb_addr, fx, fy - step);
        let tl = self.locate_luma_pixel(mb_addr, fx - 1, fy - step);
        let tr_raw = self.locate_luma_pixel(mb_addr, fx + (pw4 * 4) as isize, fy - step);
        let tr = tr_raw.filter(|&(cand, cbx, cby)| {
            if cand != mb_addr {
                self.mbs[cand].decoded
            } else {
                let z_cur = LUMA_4X4_ZORDER
                    .iter()
                    .position(|&p| p == (bx4, by4))
                    .unwrap_or(0);
                let z_tr = LUMA_4X4_ZORDER
                    .iter()
                    .position(|&p| p == (cbx, cby))
                    .unwrap_or(16);
                z_tr < z_cur
            }
        });
        (a, b, tr, tl)
    }

    fn chroma_neighbors(
        &self,
        mb_addr: usize,
        cx2: usize,
        cy2: usize,
    ) -> (Option<(usize, usize, usize)>, Option<(usize, usize, usize)>) {
        let (a, b, _, _) = self.luma_neighbors(mb_addr, cx2 * 2, cy2 * 2, 2);
        (
            a.map(|(m, x, y)| (m, x / 2, y / 2)),
            b.map(|(m, x, y)| (m, x / 2, y / 2)),
        )
    }

    fn map_ref_mv_to_curr(
        &self,
        curr_field: bool,
        nb_addr: usize,
        nb_blk: usize,
        list: usize,
    ) -> (i8, (i32, i32)) {
        let nb = &self.mbs[nb_addr];
        if nb.is_intra {
            return (-1, (0, 0));
        }
        let (raw_ref, raw_mv) = if list == 0 {
            (nb.ref_l0[nb_blk], nb.mv_l0[nb_blk])
        } else {
            (nb.ref_l1[nb_blk], nb.mv_l1[nb_blk])
        };
        if raw_ref < 0 {
            return (-1, (0, 0));
        }
        if !self.mbaff || curr_field == nb.is_field {
            (raw_ref, raw_mv)
        } else if !curr_field && nb.is_field {
            (raw_ref >> 1, (raw_mv.0, raw_mv.1 * 2))
        } else {
            (raw_ref << 1, (raw_mv.0, raw_mv.1 / 2))
        }
    }

    /// ITU-T H.264 §8.4.1.3 motion vector prediction for partition `(bx4, by4, pw4, ph4)`.
    fn predict_mv(
        &self,
        mb_addr: usize,
        bx4: usize,
        by4: usize,
        pw4: usize,
        ph4: usize,
        list: usize,
        target_ref: i8,
        is_p_skip: bool,
    ) -> (i32, i32) {
        let curr_field = self.mb_coords(mb_addr).3;
        let (na, nb, ntr, ntl) = self.luma_neighbors(mb_addr, bx4, by4, pw4);
        let nc = ntr.or(ntl);

        let get = |opt: Option<(usize, usize, usize)>| -> Option<(i8, (i32, i32))> {
            let (m, x, y) = opt?;
            Some(self.map_ref_mv_to_curr(curr_field, m, y * 4 + x, list))
        };
        let va = get(na);
        let vb = get(nb);
        let vc = get(nc);

        if is_p_skip {
            if na.is_none()
                || nb.is_none()
                || va.is_some_and(|(r, mv)| r == 0 && mv == (0, 0))
                || vb.is_some_and(|(r, mv)| r == 0 && mv == (0, 0))
            {
                return (0, 0);
            }
        }

        let (ra, mva) = va.unwrap_or((-1, (0, 0)));
        let (rb, mvb) = vb.unwrap_or((-1, (0, 0)));
        let (rc, mvc) = vc.unwrap_or((-1, (0, 0)));

        match (pw4, ph4) {
            (4, 2) if by4 == 0 && rb == target_ref => return mvb,
            (4, 2) if by4 == 2 && ra == target_ref => return mva,
            (2, 4) if bx4 == 0 && ra == target_ref => return mva,
            (2, 4) if bx4 == 2 && rc == target_ref => return mvc,
            _ => {}
        }

        if nb.is_none() && nc.is_none() && na.is_some() {
            return mva;
        }
        let match_cnt =
            usize::from(ra == target_ref) + usize::from(rb == target_ref) + usize::from(rc == target_ref);
        if match_cnt == 1 {
            if ra == target_ref {
                return mva;
            }
            if rb == target_ref {
                return mvb;
            }
            return mvc;
        }
        (
            median3(mva.0, mvb.0, mvc.0),
            median3(mva.1, mvb.1, mvc.1),
        )
    }

    /// ITU-T H.264 §9.3.3.1.1.7 `amvd` neighbor sum for CABAC MVD context selection.
    fn cabac_amvd(&self, mb_addr: usize, bx4: usize, by4: usize, pw4: usize, comp: usize, list: usize) -> u32 {
        let curr_field = self.mb_coords(mb_addr).3;
        let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx4, by4, pw4);
        let mut sum = 0u32;
        for opt in [na, nb] {
            let Some((m, x, y)) = opt else { continue };
            let slot = &self.mbs[m];
            if slot.is_intra || slot.is_skipped || slot.is_direct {
                continue;
            }
            let blk = y * 4 + x;
            let r = if list == 0 { slot.ref_l0[blk] } else { slot.ref_l1[blk] };
            if r < 0 {
                continue;
            }
            let mvd = if list == 0 { slot.mvd_l0[blk] } else { slot.mvd_l1[blk] };
            let raw = if comp == 0 { mvd.0.abs() } else { mvd.1.abs() };
            let scaled = if comp == 1 && self.mbaff && curr_field != slot.is_field {
                if !curr_field && slot.is_field {
                    raw * 2
                } else {
                    raw / 2
                }
            } else {
                raw
            };
            sum += scaled as u32;
        }
        sum
    }

    /// Compute CAVLC `nC` for 4x4 luma (`is_chroma == None`) or 2x2 chroma (`Some(plane)`).
    fn compute_nc_block(&self, mb_addr: usize, bx: usize, by: usize, chroma_plane: Option<usize>, constrained_intra: bool, curr_intra: bool) -> i32 {
        let allow = |cand: usize| -> bool {
            !(curr_intra && constrained_intra && !self.mbs[cand].is_intra)
        };
        if let Some(pl) = chroma_plane {
            let (na, nb) = self.chroma_neighbors(mb_addr, bx, by);
            let va = na.filter(|&(m, _, _)| allow(m)).map(|(m, x, y)| i32::from(self.mbs[m].nz_chroma[pl][y * 2 + x]));
            let vb = nb.filter(|&(m, _, _)| allow(m)).map(|(m, x, y)| i32::from(self.mbs[m].nz_chroma[pl][y * 2 + x]));
            match (va, vb) {
                (Some(a), Some(b)) => (a + b + 1) >> 1,
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => 0,
            }
        } else {
            let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx, by, 1);
            let va = na.filter(|&(m, _, _)| allow(m)).map(|(m, x, y)| i32::from(self.mbs[m].nz_luma[y * 4 + x]));
            let vb = nb.filter(|&(m, _, _)| allow(m)).map(|(m, x, y)| i32::from(self.mbs[m].nz_luma[y * 4 + x]));
            match (va, vb) {
                (Some(a), Some(b)) => (a + b + 1) >> 1,
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => 0,
            }
        }
    }

    /// ITU-T H.264 §8.4.1.2 Spatial & Temporal B-Direct derivation for one 8x8 quadrant `sub8 in 0..4`.
    #[allow(clippy::too_many_arguments)]
    fn derive_b_direct_sub8(
        &self,
        mb_addr: usize,
        sub8: usize,
        direct_spatial: bool,
        direct_8x8_inference: bool,
        curr_poc: i32,
        ref_l0: &[usize],
        ref_l1: &[usize],
        dpb: &[RefPic],
    ) -> [(i8, (i32, i32), i8, (i32, i32)); 4] {
        let curr_field = self.mb_coords(mb_addr).3;
        let sx4 = (sub8 % 2) * 2;
        let sy4 = (sub8 / 2) * 2;
        let dpb_idx_of = |entry: usize| if self.field_pic { entry >> 1 } else { entry };
        let col_pic = ref_l1.first().and_then(|&idx| dpb.get(dpb_idx_of(idx)));
        let w4 = self.mb_w * 4;

        let col_sub_at = |dx: usize, dy: usize| -> Option<ColSubBlock> {
            let cp = col_pic?;
            let (bx4, by4) = if direct_8x8_inference {
                ((sub8 % 2) * 3, (sub8 / 2) * 3)
            } else {
                (sx4 + dx, sy4 + dy)
            };
            let (fx, fy, _) = self.luma_subblock_origin(mb_addr, bx4, by4);
            let gx = (fx as usize / 4).min(w4.saturating_sub(1));
            let gy = (fy as usize / 4).min((self.coded_h / 4).saturating_sub(1));
            cp.col_grid.get(gy * w4 + gx).copied()
        };

        if direct_spatial {
            let (na, nb, ntr, ntl) = self.luma_neighbors(mb_addr, 0, 0, 4);
            let nc = ntr.or(ntl);
            let min_pos_ref = |list: usize| -> i8 {
                let mut best: i8 = -1;
                for opt in [na, nb, nc] {
                    if let Some((m, x, y)) = opt {
                        let (r, _) = self.map_ref_mv_to_curr(curr_field, m, y * 4 + x, list);
                        if r >= 0 && (best < 0 || r < best) {
                            best = r;
                        }
                    }
                }
                best
            };
            let mut r0 = min_pos_ref(0);
            let mut r1 = min_pos_ref(1);
            if r0 < 0 && r1 < 0 {
                return [(0, (0, 0), 0, (0, 0)); 4];
            }
            let mvp0 = if r0 >= 0 {
                self.predict_mv(mb_addr, 0, 0, 4, 4, 0, r0, false)
            } else {
                (0, 0)
            };
            let mvp1 = if r1 >= 0 {
                self.predict_mv(mb_addr, 0, 0, 4, 4, 1, r1, false)
            } else {
                (0, 0)
            };
            let col_is_short_term = col_pic.is_some_and(|p| p.long_term_idx.is_none());
            let mut out = [(r0, mvp0, r1, mvp1); 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let mut mv0 = mvp0;
                    let mut mv1 = mvp1;
                    if col_is_short_term && (r0 == 0 || r1 == 0) {
                        if let Some(cs) = col_sub_at(dx, dy) {
                            if !cs.is_intra {
                                let (cr, cmv) = if cs.ref_idx_l0 >= 0 {
                                    (cs.ref_idx_l0, cs.mv_l0)
                                } else {
                                    (cs.ref_idx_l1, cs.mv_l1)
                                };
                                let col_zero = cr == 0 && cmv.0.abs() <= 1 && cmv.1.abs() <= 1;
                                if col_zero {
                                    if r0 == 0 {
                                        mv0 = (0, 0);
                                    }
                                    if r1 == 0 {
                                        mv1 = (0, 0);
                                    }
                                }
                            }
                        }
                    }
                    if r0 < 0 {
                        r0 = -1;
                        mv0 = (0, 0);
                    }
                    if r1 < 0 {
                        r1 = -1;
                        mv1 = (0, 0);
                    }
                    out[dy * 2 + dx] = (r0, mv0, r1, mv1);
                }
            }
            return out;
        }

        // Temporal B-Direct (§8.4.1.2.3)
        let mut out = [(0i8, (0, 0), 0i8, (0, 0)); 4];
        let poc1 = col_pic.map_or(curr_poc, |p| p.poc);
        for dy in 0..2 {
            for dx in 0..2 {
                let mut r0 = 0i8;
                let mut col_mv = (0i32, 0i32);
                let mut poc0 = curr_poc;
                if let Some(cs) = col_sub_at(dx, dy) {
                    if !cs.is_intra {
                        let (cid, cmv) = if cs.ref_idx_l0 >= 0 {
                            (cs.ref_id_l0, cs.mv_l0)
                        } else {
                            (cs.ref_id_l1, cs.mv_l1)
                        };
                        col_mv = (i32::from(cmv.0), i32::from(cmv.1));
                        if let Some(pos) = ref_l0
                            .iter()
                            .position(|&di| dpb.get(dpb_idx_of(di)).is_some_and(|p| p.pic_id == cid))
                        {
                            r0 = pos as i8;
                        }
                    }
                }
                if let Some(&di0) = ref_l0.get(r0.max(0) as usize) {
                    if let Some(p0) = dpb.get(dpb_idx_of(di0)) {
                        poc0 = p0.poc;
                    }
                }
                let td = (poc1 - poc0).clamp(-128, 127);
                let (mv0, mv1) = if td == 0
                    || ref_l0
                        .get(r0.max(0) as usize)
                        .and_then(|&di| dpb.get(dpb_idx_of(di)))
                        .is_some_and(|p| p.long_term_idx.is_some())
                {
                    (col_mv, (0, 0))
                } else {
                    let tb = (curr_poc - poc0).clamp(-128, 127);
                    let tx = (16384 + (td.abs() >> 1)) / td;
                    let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                    let m0 = ((dsf * col_mv.0 + 128) >> 8, (dsf * col_mv.1 + 128) >> 8);
                    (m0, (m0.0 - col_mv.0, m0.1 - col_mv.1))
                };
                out[dy * 2 + dx] = (r0, mv0, 0, mv1);
            }
        }
        out
    }

    fn cabac_cbp_luma_cond(&self, mb_addr: usize, blk8: usize, cur_cbp_luma: u8) -> (u8, u8) {
        let bx4 = (blk8 & 1) * 2;
        let by4 = (blk8 >> 1) * 2;
        let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx4, by4, 2);
        let term = |opt: Option<(usize, usize, usize)>| -> u8 {
            let Some((m, x, y)) = opt else { return 0 };
            if m == mb_addr {
                let nblk8 = (y / 2) * 2 + (x / 2);
                u8::from(((cur_cbp_luma >> nblk8) & 1) == 0)
            } else {
                let slot = &self.mbs[m];
                if slot.is_ipcm {
                    0
                } else if slot.is_skipped {
                    1
                } else {
                    let nblk8 = (y / 2) * 2 + (x / 2);
                    u8::from(((slot.cbp_luma >> nblk8) & 1) == 0)
                }
            }
        };
        (term(na), term(nb))
    }

    fn cabac_cbp_chroma_cond(&self, mb_addr: usize, curr_field: bool) -> (u8, u8) {
        let term = |opt: Option<usize>| -> u8 {
            let Some(m) = opt else { return 0 };
            let slot = &self.mbs[m];
            if slot.is_ipcm {
                2
            } else if slot.is_skipped {
                0
            } else {
                slot.cbp_chroma
            }
        };
        (
            term(self.mb_neighbor_a(mb_addr, curr_field)),
            term(self.mb_neighbor_b(mb_addr, curr_field)),
        )
    }

    fn cabac_cbf_mb_cond(&self, mb_addr: usize, curr_field: bool, curr_intra: bool, constrained: bool, cat: usize, plane: usize) -> (u8, u8) {
        let unavail = u8::from(curr_intra);
        let term = |opt: Option<usize>| -> u8 {
            let Some(m) = opt else { return unavail };
            let slot = &self.mbs[m];
            if curr_intra && constrained && !slot.is_intra {
                return 1;
            }
            if slot.is_ipcm {
                return 1;
            }
            if slot.is_skipped {
                return 0;
            }
            if cat == 0 {
                slot.cbf_luma_dc
            } else {
                slot.cbf_chroma_dc[plane]
            }
        };
        (
            term(self.mb_neighbor_a(mb_addr, curr_field)),
            term(self.mb_neighbor_b(mb_addr, curr_field)),
        )
    }

    fn cabac_cbf_luma_cond(&self, mb_addr: usize, bx4: usize, by4: usize, curr_intra: bool, constrained: bool) -> (u8, u8) {
        let unavail = u8::from(curr_intra);
        let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx4, by4, 1);
        let term = |opt: Option<(usize, usize, usize)>| -> u8 {
            let Some((m, x, y)) = opt else { return unavail };
            let slot = &self.mbs[m];
            if m != mb_addr && curr_intra && constrained && !slot.is_intra {
                return 1;
            }
            if slot.is_ipcm {
                1
            } else if slot.is_skipped {
                0
            } else {
                slot.cbf_luma_4x4[y * 4 + x]
            }
        };
        (term(na), term(nb))
    }

    fn cabac_cbf_chroma_ac_cond(&self, mb_addr: usize, plane: usize, cx2: usize, cy2: usize, curr_intra: bool, constrained: bool) -> (u8, u8) {
        let unavail = u8::from(curr_intra);
        let (na, nb) = self.chroma_neighbors(mb_addr, cx2, cy2);
        let term = |opt: Option<(usize, usize, usize)>| -> u8 {
            let Some((m, x, y)) = opt else { return unavail };
            let slot = &self.mbs[m];
            if m != mb_addr && curr_intra && constrained && !slot.is_intra {
                return 1;
            }
            if slot.is_ipcm {
                1
            } else if slot.is_skipped {
                0
            } else {
                slot.cbf_chroma_ac[plane][y * 2 + x]
            }
        };
        (term(na), term(nb))
    }

    fn cabac_ref_idx_cond(&self, mb_addr: usize, bx4: usize, by4: usize, pw4: usize, list: usize) -> (bool, bool) {
        let curr_field = self.mb_coords(mb_addr).3;
        let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx4, by4, pw4);
        let term = |opt: Option<(usize, usize, usize)>| -> bool {
            let Some((m, x, y)) = opt else { return false };
            let slot = &self.mbs[m];
            let blk = y * 4 + x;
            let sub8 = (y / 2) * 2 + (x / 2);
            if slot.is_intra
                || slot.is_skipped
                || slot.is_direct
                || ((slot.direct_sub8_mask >> sub8) & 1) != 0
            {
                return false;
            }
            let raw = if list == 0 { slot.ref_l0[blk] } else { slot.ref_l1[blk] };
            if raw < 0 {
                return false;
            }
            if self.mbaff && !curr_field && slot.is_field {
                raw > 1
            } else {
                raw > 0
            }
        };
        (term(na), term(nb))
    }

    fn intra_avail_flags(&self, mb_addr: usize, bx4: usize, by4: usize, pw4: usize, constrained: bool) -> (bool, bool, bool, bool) {
        let (na, nb, ntr, ntl) = self.luma_neighbors(mb_addr, bx4, by4, pw4);
        let ok = |opt: Option<(usize, usize, usize)>| -> bool {
            opt.is_some_and(|(m, _, _)| m == mb_addr || !constrained || self.mbs[m].is_intra)
        };
        (ok(nb), ok(na), ok(ntl), ok(ntr))
    }

    fn mb_intra_avail_flags(&self, mb_addr: usize, curr_field: bool, constrained: bool) -> (bool, bool, bool) {
        let (na, nb, _, ntl) = self.luma_neighbors(mb_addr, 0, 0, 4);
        let _ = curr_field;
        let ok = |opt: Option<(usize, usize, usize)>| -> bool {
            opt.is_some_and(|(m, _, _)| !constrained || self.mbs[m].is_intra)
        };
        (ok(nb), ok(na), ok(ntl))
    }

    fn predicted_intra4_mode(&self, mb_addr: usize, bx4: usize, by4: usize, constrained: bool) -> u8 {
        let (na, nb, _, _) = self.luma_neighbors(mb_addr, bx4, by4, 1);
        let allow = |m: usize| -> bool { m == mb_addr || !constrained || self.mbs[m].is_intra };
        let Some((ma, xa, ya)) = na.filter(|&(m, _, _)| allow(m)) else {
            return 2;
        };
        let Some((mb_b, xb, yb)) = nb.filter(|&(m, _, _)| allow(m)) else {
            return 2;
        };
        let mode_a = if self.mbs[ma].is_intra && self.mbs[ma].is_i4x4 {
            self.mbs[ma].intra4_mode[ya * 4 + xa]
        } else {
            2
        };
        let mode_b = if self.mbs[mb_b].is_intra && self.mbs[mb_b].is_i4x4 {
            self.mbs[mb_b].intra4_mode[yb * 4 + xb]
        } else {
            2
        };
        mode_a.min(mode_b)
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_chroma_mb(
        &mut self,
        mb_addr: usize,
        pred_u: &[u8; 64],
        pred_v: &[u8; 64],
        u_dc_zz: &[i32; 4],
        v_dc_zz: &[i32; 4],
        u_ac_q: &[[i32; 16]; 4],
        v_ac_q: &[[i32; 16]; 4],
        sps: &SpsData,
        pps: &PpsData,
        is_intra: bool,
    ) {
        let (_, _, _, base_c, stride_c, _, _, _, bx_c, by_c) = self.mb_plane_geom(mb_addr);
        let transform_bypass = sps.qpprime_y_zero_transform_bypass && self.mbs[mb_addr].qp == 0;
        if transform_bypass {
            for by4 in 0..2 {
                for bx4 in 0..2 {
                    let bidx = by4 * 2 + bx4;
                    for dy in 0..4 {
                        let row = base_c + (by_c + by4 * 4 + dy) * stride_c;
                        for dx in 0..4 {
                            let col = bx_c + bx4 * 4 + dx;
                            let p_idx = (by4 * 4 + dy) * 8 + bx4 * 4 + dx;
                            let ru = if dy == 0 && dx == 0 {
                                u_dc_zz[bidx]
                            } else {
                                u_ac_q[bidx][dy * 4 + dx]
                            };
                            let rv = if dy == 0 && dx == 0 {
                                v_dc_zz[bidx]
                            } else {
                                v_ac_q[bidx][dy * 4 + dx]
                            };
                            self.u[row + col] = (i32::from(pred_u[p_idx]) + ru).clamp(0, 255) as u8;
                            self.v[row + col] = (i32::from(pred_v[p_idx]) + rv).clamp(0, 255) as u8;
                        }
                    }
                }
            }
            return;
        }
        let qp = i32::from(self.mbs[mb_addr].qp);
        let qpc_u = QPC_TABLE[(qp + pps.chroma_qp_offset_u).clamp(0, 51) as usize];
        let qpc_v = QPC_TABLE[(qp + pps.chroma_qp_offset_v).clamp(0, 51) as usize];
        let su = if is_intra { &pps.scale4x4[1] } else { &pps.scale4x4[4] };
        let sv = if is_intra { &pps.scale4x4[2] } else { &pps.scale4x4[5] };
        let u_dc = dequant_chroma_dc_scaled(u_dc_zz, qpc_u, su[0]);
        let v_dc = dequant_chroma_dc_scaled(v_dc_zz, qpc_v, sv[0]);
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let bidx = by4 * 2 + bx4;
                let mut du = dequant4x4_scaled(&u_ac_q[bidx], qpc_u, su);
                du[0] = u_dc[bidx];
                let iu = inverse_dct_4x4(&du);
                let mut dv = dequant4x4_scaled(&v_ac_q[bidx], qpc_v, sv);
                dv[0] = v_dc[bidx];
                let iv = inverse_dct_4x4(&dv);
                for dy in 0..4 {
                    let row = base_c + (by_c + by4 * 4 + dy) * stride_c;
                    for dx in 0..4 {
                        let col = bx_c + bx4 * 4 + dx;
                        let p_idx = (by4 * 4 + dy) * 8 + bx4 * 4 + dx;
                        self.u[row + col] =
                            (i32::from(pred_u[p_idx]) + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                        self.v[row + col] =
                            (i32::from(pred_v[p_idx]) + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_intra16_mb(
        &mut self,
        mb_addr: usize,
        pred_mode: u32,
        chroma_mode: u8,
        dc_q: &[i32; 16],
        ac_q: &[[i32; 16]; 16],
        u_dc_zz: &[i32; 4],
        v_dc_zz: &[i32; 4],
        u_ac_q: &[[i32; 16]; 4],
        v_ac_q: &[[i32; 16]; 4],
        sps: &SpsData,
        pps: &PpsData,
    ) {
        let curr_field = self.mb_coords(mb_addr).3;
        let (has_top, has_left, has_tl) =
            self.mb_intra_avail_flags(mb_addr, curr_field, pps.constrained_intra_pred);
        let (base_y, stride_y, _, base_c, stride_c, _, bx_y, by_y, bx_c, by_c) =
            self.mb_plane_geom(mb_addr);
        let pred = intra16_pred_strided(
            &self.y,
            base_y,
            stride_y,
            self.coded_w,
            bx_y,
            by_y,
            pred_mode,
            has_top,
            has_left,
            has_tl,
        );
        let qp = self.mbs[mb_addr].qp;
        let transform_bypass = sps.qpprime_y_zero_transform_bypass && qp == 0;
        if transform_bypass {
            for blk_y in 0..4 {
                for blk_x in 0..4 {
                    let bidx = blk_y * 4 + blk_x;
                    for dy in 0..4 {
                        let row = base_y + (by_y + blk_y * 4 + dy) * stride_y;
                        for dx in 0..4 {
                            let col = bx_y + blk_x * 4 + dx;
                            let p = i32::from(pred[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx]);
                            let r = if dy == 0 && dx == 0 {
                                dc_q[bidx]
                            } else {
                                ac_q[bidx][dy * 4 + dx]
                            };
                            self.y[row + col] = (p + r).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        } else {
            let s4 = &pps.scale4x4[0];
            let dq_dc = dequant_luma_dc_scaled(dc_q, qp, s4[0]);
            for blk_y in 0..4 {
                for blk_x in 0..4 {
                    let bidx = blk_y * 4 + blk_x;
                    let mut dq = dequant4x4_scaled(&ac_q[bidx], qp, s4);
                    dq[0] = dq_dc[bidx];
                    let idct = inverse_dct_4x4(&dq);
                    for dy in 0..4 {
                        let row = base_y + (by_y + blk_y * 4 + dy) * stride_y;
                        for dx in 0..4 {
                            let col = bx_y + blk_x * 4 + dx;
                            let p = i32::from(pred[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx]);
                            self.y[row + col] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
        if sps.chroma_format_idc != 0 {
            let cw = self.coded_w / 2;
            let pred_u = chroma8_pred_strided(
                &self.u,
                base_c,
                stride_c,
                cw,
                bx_c,
                by_c,
                u32::from(chroma_mode),
                has_top,
                has_left,
                has_tl,
            );
            let pred_v = chroma8_pred_strided(
                &self.v,
                base_c,
                stride_c,
                cw,
                bx_c,
                by_c,
                u32::from(chroma_mode),
                has_top,
                has_left,
                has_tl,
            );
            self.reconstruct_chroma_mb(
                mb_addr, &pred_u, &pred_v, u_dc_zz, v_dc_zz, u_ac_q, v_ac_q, sps, pps, true,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_inter_mb(
        &mut self,
        mb_addr: usize,
        use_8x8: bool,
        luma_4x4_q: &[[i32; 16]; 16],
        luma_8x8_q: &[[i32; 64]; 4],
        u_dc_zz: &[i32; 4],
        v_dc_zz: &[i32; 4],
        u_ac_q: &[[i32; 16]; 4],
        v_ac_q: &[[i32; 16]; 4],
        sh: &SliceHeader,
        sps: &SpsData,
        pps: &PpsData,
        curr_poc: i32,
        ref_l0: &[usize],
        ref_l1: &[usize],
        dpb: &[RefPic],
    ) {
        let (_, _, bot, is_field_mb) = self.mb_coords(mb_addr);
        let (base_y, stride_y, h_units_y, _, _, h_units_c, bx_y, by_y, bx_c, by_c) =
            self.mb_plane_geom(mb_addr);
        let cw = self.coded_w / 2;
        let curr_parity: Option<u8> = if self.field_pic {
            Some(u8::from(self.bottom_field))
        } else if self.mbaff && is_field_mb {
            Some(bot as u8)
        } else {
            None
        };

        let resolve_ref = |list_refs: &[usize], r_idx: i8| -> Option<(&RefPic, usize, usize, usize, usize, Option<u8>, usize)> {
            if r_idx < 0 || dpb.is_empty() {
                return None;
            }
            let r_u = r_idx as usize;
            if self.mbaff && is_field_mb {
                let frame_idx = r_u >> 1;
                let ref_bot = (r_u & 1) ^ bot;
                let &dpb_i = list_refs.get(frame_idx).or_else(|| list_refs.first())?;
                let pic = dpb.get(dpb_i)?;
                Some((
                    pic,
                    ref_bot * self.coded_w,
                    2 * self.coded_w,
                    ref_bot * cw,
                    2 * cw,
                    Some(ref_bot as u8),
                    frame_idx,
                ))
            } else if self.field_pic {
                let &entry = list_refs.get(r_u).or_else(|| list_refs.first())?;
                let dpb_i = entry >> 1;
                let ref_par = entry & 1;
                let pic = dpb.get(dpb_i)?;
                Some((
                    pic,
                    ref_par * self.coded_w,
                    2 * self.coded_w,
                    ref_par * cw,
                    2 * cw,
                    Some(ref_par as u8),
                    r_u,
                ))
            } else {
                let &dpb_i = list_refs.get(r_u).or_else(|| list_refs.first())?;
                let pic = dpb.get(dpb_i)?;
                Some((pic, 0, self.coded_w, 0, cw, None, r_u))
            }
        };

        let implicit_weights = |p0: &RefPic, p1: &RefPic| -> (i32, i32) {
            if p0.long_term_idx.is_some() || p1.long_term_idx.is_some() || p0.poc == p1.poc {
                return (32, 32);
            }
            let td = (p1.poc - p0.poc).clamp(-128, 127);
            if td == 0 {
                return (32, 32);
            }
            let tb = (curr_poc - p0.poc).clamp(-128, 127);
            let tx = (16384 + (td.abs() >> 1)) / td;
            let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
            let w1 = dsf >> 2;
            if !(-64..=128).contains(&w1) {
                (32, 32)
            } else {
                (64 - w1, w1)
            }
        };

        let mut pred_y = [128i32; 256];
        let mut pred_u = [128u8; 64];
        let mut pred_v = [128u8; 64];

        for blk_y in 0..4usize {
            for blk_x in 0..4usize {
                let sub = blk_y * 4 + blk_x;
                let r0 = self.mbs[mb_addr].ref_l0[sub];
                let r1 = self.mbs[mb_addr].ref_l1[sub];
                let mv0 = self.mbs[mb_addr].mv_l0[sub];
                let mv1 = self.mbs[mb_addr].mv_l1[sub];
                let info0 = resolve_ref(ref_l0, r0);
                let info1 = resolve_ref(ref_l1, r1);
                if let Some((p0, _, _, _, _, _, _)) = info0 {
                    self.mbs[mb_addr].ref_id_l0[sub] = p0.pic_id;
                }
                if let Some((p1, _, _, _, _, _, _)) = info1 {
                    self.mbs[mb_addr].ref_id_l1[sub] = p1.pic_id;
                }

                for dy in 0..4usize {
                    for dx in 0..4usize {
                        let lx = blk_x * 4 + dx;
                        let ly = blk_y * 4 + dy;
                        let px = (bx_y + lx) as i32;
                        let py = (by_y + ly) as i32;
                        let s0 = info0.map(|(pic, by_off, str_y, _, _, _, f_idx)| {
                            (
                                sample_luma_qpel_strided(
                                    &pic.y, by_off, str_y, self.coded_w, h_units_y, px, py, mv0.0,
                                    mv0.1,
                                ),
                                pic,
                                f_idx,
                            )
                        });
                        let s1 = info1.map(|(pic, by_off, str_y, _, _, _, f_idx)| {
                            (
                                sample_luma_qpel_strided(
                                    &pic.y, by_off, str_y, self.coded_w, h_units_y, px, py, mv1.0,
                                    mv1.1,
                                ),
                                pic,
                                f_idx,
                            )
                        });
                        let val = match (s0, s1) {
                            (Some((v0, p0, idx0)), Some((v1, p1, idx1))) => {
                                if sh.has_explicit_weights {
                                    let w0 = sh.weights_l0.get(idx0).copied();
                                    let w1 = sh.weights_l1.get(idx1).copied();
                                    if let (Some(e0), Some(e1)) = (w0, w1) {
                                        let wd = sh.luma_log2_wd;
                                        (((v0 * e0.luma_weight
                                            + v1 * e1.luma_weight
                                            + (1 << wd))
                                            >> (wd + 1))
                                            + ((e0.luma_offset + e1.luma_offset + 1) >> 1))
                                            .clamp(0, 255)
                                    } else {
                                        (v0 + v1 + 1) >> 1
                                    }
                                } else if sh.slice_type == 1 && pps.weighted_bipred_idc == 2 {
                                    let (w0, w1) = implicit_weights(p0, p1);
                                    ((v0 * w0 + v1 * w1 + 32) >> 6).clamp(0, 255)
                                } else {
                                    (v0 + v1 + 1) >> 1
                                }
                            }
                            (Some((v0, _, idx0)), None) => {
                                if sh.has_explicit_weights {
                                    if let Some(e0) = sh.weights_l0.get(idx0) {
                                        let wd = sh.luma_log2_wd;
                                        let scaled = if wd >= 1 {
                                            (v0 * e0.luma_weight + (1 << (wd - 1))) >> wd
                                        } else {
                                            v0 * e0.luma_weight
                                        };
                                        (scaled + e0.luma_offset).clamp(0, 255)
                                    } else {
                                        v0
                                    }
                                } else {
                                    v0
                                }
                            }
                            (None, Some((v1, _, idx1))) => {
                                if sh.has_explicit_weights {
                                    if let Some(e1) = sh.weights_l1.get(idx1) {
                                        let wd = sh.luma_log2_wd;
                                        let scaled = if wd >= 1 {
                                            (v1 * e1.luma_weight + (1 << (wd - 1))) >> wd
                                        } else {
                                            v1 * e1.luma_weight
                                        };
                                        (scaled + e1.luma_offset).clamp(0, 255)
                                    } else {
                                        v1
                                    }
                                } else {
                                    v1
                                }
                            }
                            (None, None) => 128,
                        };
                        pred_y[ly * 16 + lx] = val;
                    }
                }

                if sps.chroma_format_idc != 0 {
                    for cdy in 0..2usize {
                        for cdx in 0..2usize {
                            let clx = blk_x * 2 + cdx;
                            let cly = blk_y * 2 + cdy;
                            let cx = (bx_c + clx) as i32;
                            let cy = (by_c + cly) as i32;
                            for (c_plane, dst) in [(0usize, &mut pred_u), (1usize, &mut pred_v)] {
                                let c0 = info0.map(|(pic, _, _, bc_off, str_c, rpar, f_idx)| {
                                    let pl = if c_plane == 0 { &pic.u } else { &pic.v };
                                    (
                                        sample_chroma_mc_strided(
                                            pl, bc_off, str_c, cw, h_units_c, cx, cy, mv0.0,
                                            mv0.1, curr_parity, rpar,
                                        ),
                                        pic,
                                        f_idx,
                                    )
                                });
                                let c1 = info1.map(|(pic, _, _, bc_off, str_c, rpar, f_idx)| {
                                    let pl = if c_plane == 0 { &pic.u } else { &pic.v };
                                    (
                                        sample_chroma_mc_strided(
                                            pl, bc_off, str_c, cw, h_units_c, cx, cy, mv1.0,
                                            mv1.1, curr_parity, rpar,
                                        ),
                                        pic,
                                        f_idx,
                                    )
                                });
                                let cv = match (c0, c1) {
                                    (Some((v0, p0, idx0)), Some((v1, p1, idx1))) => {
                                        if sh.has_explicit_weights {
                                            if let (Some(e0), Some(e1)) = (
                                                sh.weights_l0.get(idx0),
                                                sh.weights_l1.get(idx1),
                                            ) {
                                                let wd = sh.chroma_log2_wd;
                                                (((v0 * e0.chroma_weight[c_plane]
                                                    + v1 * e1.chroma_weight[c_plane]
                                                    + (1 << wd))
                                                    >> (wd + 1))
                                                    + ((e0.chroma_offset[c_plane]
                                                        + e1.chroma_offset[c_plane]
                                                        + 1)
                                                        >> 1))
                                                    .clamp(0, 255)
                                            } else {
                                                (v0 + v1 + 1) >> 1
                                            }
                                        } else if sh.slice_type == 1 && pps.weighted_bipred_idc == 2
                                        {
                                            let (w0, w1) = implicit_weights(p0, p1);
                                            ((v0 * w0 + v1 * w1 + 32) >> 6).clamp(0, 255)
                                        } else {
                                            (v0 + v1 + 1) >> 1
                                        }
                                    }
                                    (Some((v0, _, idx0)), None) => {
                                        if sh.has_explicit_weights {
                                            if let Some(e0) = sh.weights_l0.get(idx0) {
                                                let wd = sh.chroma_log2_wd;
                                                let sc = if wd >= 1 {
                                                    (v0 * e0.chroma_weight[c_plane]
                                                        + (1 << (wd - 1)))
                                                        >> wd
                                                } else {
                                                    v0 * e0.chroma_weight[c_plane]
                                                };
                                                (sc + e0.chroma_offset[c_plane]).clamp(0, 255)
                                            } else {
                                                v0
                                            }
                                        } else {
                                            v0
                                        }
                                    }
                                    (None, Some((v1, _, idx1))) => {
                                        if sh.has_explicit_weights {
                                            if let Some(e1) = sh.weights_l1.get(idx1) {
                                                let wd = sh.chroma_log2_wd;
                                                let sc = if wd >= 1 {
                                                    (v1 * e1.chroma_weight[c_plane]
                                                        + (1 << (wd - 1)))
                                                        >> wd
                                                } else {
                                                    v1 * e1.chroma_weight[c_plane]
                                                };
                                                (sc + e1.chroma_offset[c_plane]).clamp(0, 255)
                                            } else {
                                                v1
                                            }
                                        } else {
                                            v1
                                        }
                                    }
                                    (None, None) => 128,
                                };
                                dst[cly * 8 + clx] = cv as u8;
                            }
                        }
                    }
                }
            }
        }

        let qp = self.mbs[mb_addr].qp;
        let transform_bypass = sps.qpprime_y_zero_transform_bypass && qp == 0;
        if transform_bypass {
            for blk_y in 0..4usize {
                for blk_x in 0..4usize {
                    let bidx = blk_y * 4 + blk_x;
                    for dy in 0..4usize {
                        let row = base_y + (by_y + blk_y * 4 + dy) * stride_y;
                        for dx in 0..4usize {
                            let col = bx_y + blk_x * 4 + dx;
                            self.y[row + col] = (pred_y
                                [(blk_y * 4 + dy) * 16 + blk_x * 4 + dx]
                                + luma_4x4_q[bidx][dy * 4 + dx])
                                .clamp(0, 255)
                                as u8;
                        }
                    }
                }
            }
        } else if use_8x8 {
            let s8 = &pps.scale8x8[1];
            for sub8 in 0..4usize {
                let sx = (sub8 % 2) * 8;
                let sy = (sub8 / 2) * 8;
                let idct = inverse_dct_8x8(&dequant8x8_scaled(&luma_8x8_q[sub8], qp, s8));
                for dy in 0..8usize {
                    let row = base_y + (by_y + sy + dy) * stride_y;
                    for dx in 0..8usize {
                        let col = bx_y + sx + dx;
                        self.y[row + col] =
                            (pred_y[(sy + dy) * 16 + sx + dx] + idct[dy * 8 + dx]).clamp(0, 255)
                                as u8;
                    }
                }
            }
        } else {
            let s4 = &pps.scale4x4[3];
            for blk_y in 0..4usize {
                for blk_x in 0..4usize {
                    let idct = inverse_dct_4x4(&dequant4x4_scaled(
                        &luma_4x4_q[blk_y * 4 + blk_x],
                        qp,
                        s4,
                    ));
                    for dy in 0..4usize {
                        let row = base_y + (by_y + blk_y * 4 + dy) * stride_y;
                        for dx in 0..4usize {
                            let col = bx_y + blk_x * 4 + dx;
                            self.y[row + col] = (pred_y
                                [(blk_y * 4 + dy) * 16 + blk_x * 4 + dx]
                                + idct[dy * 4 + dx])
                                .clamp(0, 255)
                                as u8;
                        }
                    }
                }
            }
        }

        if sps.chroma_format_idc != 0 {
            self.reconstruct_chroma_mb(
                mb_addr, &pred_u, &pred_v, u_dc_zz, v_dc_zz, u_ac_q, v_ac_q, sps, pps, false,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_skip_mb(
        &mut self,
        mb_addr: usize,
        cur_qp: u8,
        slice_id: u32,
        sh: &SliceHeader,
        sps: &SpsData,
        pps: &PpsData,
        curr_poc: i32,
        ref_l0: &[usize],
        ref_l1: &[usize],
        dpb: &[RefPic],
    ) {
        let is_f = if self.mbaff {
            self.mbs[2 * (mb_addr / 2)].is_field
        } else {
            self.field_pic
        };
        let mut slot = MbSlot::fresh();
        slot.decoded = true;
        slot.slice_id = slice_id;
        slot.is_field = is_f;
        slot.is_skipped = true;
        slot.is_direct = sh.slice_type == 1;
        slot.direct_sub8_mask = if sh.slice_type == 1 { 0x0F } else { 0 };
        slot.qp = cur_qp;
        slot.deblock_idc = sh.deblock_idc;
        slot.alpha_off = sh.alpha_off;
        slot.beta_off = sh.beta_off;
        slot.chroma_qp_off_u = pps.chroma_qp_offset_u;
        slot.chroma_qp_off_v = pps.chroma_qp_offset_v;
        self.mbs[mb_addr] = slot;

        if sh.slice_type == 0 {
            let mv = self.predict_mv(mb_addr, 0, 0, 4, 4, 0, 0, true);
            self.mbs[mb_addr].ref_l0.fill(0);
            self.mbs[mb_addr].mv_l0.fill(mv);
        } else {
            for sub8 in 0..4usize {
                let d4 = self.derive_b_direct_sub8(
                    mb_addr,
                    sub8,
                    sh.direct_spatial,
                    sps.direct_8x8_inference,
                    curr_poc,
                    ref_l0,
                    ref_l1,
                    dpb,
                );
                let sx = (sub8 % 2) * 2;
                let sy = (sub8 / 2) * 2;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let b = (sy + dy) * 4 + sx + dx;
                        let (r0, m0, r1, m1) = d4[dy * 2 + dx];
                        self.mbs[mb_addr].ref_l0[b] = r0;
                        self.mbs[mb_addr].mv_l0[b] = m0;
                        self.mbs[mb_addr].ref_l1[b] = r1;
                        self.mbs[mb_addr].mv_l1[b] = m1;
                    }
                }
            }
        }
        let z4 = [[0i32; 16]; 16];
        let z8 = [[0i32; 64]; 4];
        let zdc = [0i32; 4];
        let zac = [[0i32; 16]; 4];
        self.reconstruct_inter_mb(
            mb_addr, false, &z4, &z8, &zdc, &zdc, &zac, &zac, sh, sps, pps, curr_poc, ref_l0,
            ref_l1, dpb,
        );
    }

    fn infer_mbaff_pair_field(&self, pair: usize, slice_id: u32) -> bool {
        let px = pair % self.mb_w;
        let py = pair / self.mb_w;
        if px > 0 {
            let ltop = 2 * (pair - 1);
            if self.mbs[ltop].decoded && self.mbs[ltop].slice_id == slice_id {
                return self.mbs[ltop].is_field;
            }
        }
        if py > 0 {
            let ttop = 2 * (pair - self.mb_w);
            if self.mbs[ttop].decoded && self.mbs[ttop].slice_id == slice_id {
                return self.mbs[ttop].is_field;
            }
        }
        false
    }
}

/// Partition entry `(bx4, by4, pw4, ph4, dir_mask)` where `dir_mask`: bit 0 = L0, bit 1 = L1.
fn b_mb_partitions(mb_type: u32) -> &'static [(usize, usize, usize, usize, u8)] {
    match mb_type {
        1 => &[(0, 0, 4, 4, 1)],
        2 => &[(0, 0, 4, 4, 2)],
        3 => &[(0, 0, 4, 4, 3)],
        4 => &[(0, 0, 4, 2, 1), (0, 2, 4, 2, 1)],
        5 => &[(0, 0, 2, 4, 1), (2, 0, 2, 4, 1)],
        6 => &[(0, 0, 4, 2, 2), (0, 2, 4, 2, 2)],
        7 => &[(0, 0, 2, 4, 2), (2, 0, 2, 4, 2)],
        8 => &[(0, 0, 4, 2, 1), (0, 2, 4, 2, 2)],
        9 => &[(0, 0, 2, 4, 1), (2, 0, 2, 4, 2)],
        10 => &[(0, 0, 4, 2, 2), (0, 2, 4, 2, 1)],
        11 => &[(0, 0, 2, 4, 2), (2, 0, 2, 4, 1)],
        12 => &[(0, 0, 4, 2, 1), (0, 2, 4, 2, 3)],
        13 => &[(0, 0, 2, 4, 1), (2, 0, 2, 4, 3)],
        14 => &[(0, 0, 4, 2, 2), (0, 2, 4, 2, 3)],
        15 => &[(0, 0, 2, 4, 2), (2, 0, 2, 4, 3)],
        16 => &[(0, 0, 4, 2, 3), (0, 2, 4, 2, 1)],
        17 => &[(0, 0, 2, 4, 3), (2, 0, 2, 4, 1)],
        18 => &[(0, 0, 4, 2, 3), (0, 2, 4, 2, 2)],
        19 => &[(0, 0, 2, 4, 3), (2, 0, 2, 4, 2)],
        20 => &[(0, 0, 4, 2, 3), (0, 2, 4, 2, 3)],
        21 => &[(0, 0, 2, 4, 3), (2, 0, 2, 4, 3)],
        _ => &[],
    }
}

fn b_sub_mb_partitions(sub_type: u8) -> (u8, &'static [(usize, usize, usize, usize)]) {
    match sub_type {
        1 => (1, &[(0, 0, 2, 2)]),
        2 => (2, &[(0, 0, 2, 2)]),
        3 => (3, &[(0, 0, 2, 2)]),
        4 => (1, &[(0, 0, 2, 1), (0, 1, 2, 1)]),
        5 => (1, &[(0, 0, 1, 2), (1, 0, 1, 2)]),
        6 => (2, &[(0, 0, 2, 1), (0, 1, 2, 1)]),
        7 => (2, &[(0, 0, 1, 2), (1, 0, 1, 2)]),
        8 => (3, &[(0, 0, 2, 1), (0, 1, 2, 1)]),
        9 => (3, &[(0, 0, 1, 2), (1, 0, 1, 2)]),
        10 => (1, &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)]),
        11 => (2, &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)]),
        _ => (3, &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)]),
    }
}

fn p_mb_partitions(mb_type: u32) -> &'static [(usize, usize, usize, usize, u8)] {
    match mb_type {
        0 => &[(0, 0, 4, 4, 1)],
        1 => &[(0, 0, 4, 2, 1), (0, 2, 4, 2, 1)],
        2 => &[(0, 0, 2, 4, 1), (2, 0, 2, 4, 1)],
        _ => &[],
    }
}

fn p_sub_mb_partitions(sub_type: u8) -> &'static [(usize, usize, usize, usize)] {
    match sub_type {
        0 => &[(0, 0, 2, 2)],
        1 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
        2 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
        _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_cabac(
    buf: &mut PicWorkBuf,
    rbsp: &[u8],
    bit_pos: usize,
    slice_id: u32,
    sh: &SliceHeader,
    sps: &SpsData,
    pps: &PpsData,
    curr_poc: i32,
    ref_l0: &[usize],
    ref_l1: &[usize],
    dpb: &[RefPic],
) -> Result<(), String> {
    let byte_pos = (bit_pos + 7) / 8;
    let cabac_bytes = if byte_pos <= rbsp.len() {
        &rbsp[byte_pos..]
    } else {
        &[]
    };
    let mut cabac = CabacDecoder::new(cabac_bytes);
    let stype = match sh.slice_type {
        2 => CabacSliceType::I,
        1 => CabacSliceType::B,
        _ => CabacSliceType::P,
    };
    let mut ctx =
        init_cabac_contexts_with_idc(stype, u32::from(sh.cabac_init_idc), sh.slice_qp);
    let total_mbs = buf.mbs.len();
    let start_mb = if buf.mbaff {
        sh.first_mb.saturating_mul(2)
    } else {
        sh.first_mb
    };
    if start_mb >= total_mbs {
        return Err("H.264 first_mb_in_slice exceeds picture macroblocks".into());
    }

    let mut cur_qp = sh.slice_qp;
    let mut prev_qp_delta_nz = false;
    let mut pending_top_skip = false;

    for mb_addr in start_mb..total_mbs {
        let pair = mb_addr / 2;
        let bot = if buf.mbaff { mb_addr & 1 } else { 0 };
        buf.mbs[mb_addr] = MbSlot::fresh();
        buf.mbs[mb_addr].slice_id = slice_id;
        buf.mbs[mb_addr].qp = cur_qp;
        buf.mbs[mb_addr].deblock_idc = sh.deblock_idc;
        buf.mbs[mb_addr].alpha_off = sh.alpha_off;
        buf.mbs[mb_addr].beta_off = sh.beta_off;
        buf.mbs[mb_addr].chroma_qp_off_u = pps.chroma_qp_offset_u;
        buf.mbs[mb_addr].chroma_qp_off_v = pps.chroma_qp_offset_v;

        let is_p = sh.slice_type == 0;
        let is_b = sh.slice_type == 1;

        if buf.mbaff && bot == 0 {
            pending_top_skip = false;
            let inferred = buf.infer_mbaff_pair_field(pair, slice_id);
            buf.mbs[2 * pair].is_field = inferred;
            buf.mbs[2 * pair + 1].is_field = inferred;
        } else if buf.mbaff {
            buf.mbs[mb_addr].is_field = buf.mbs[2 * pair].is_field;
        } else {
            buf.mbs[mb_addr].is_field = buf.field_pic;
        }

        if is_p || is_b {
            let cf = buf.mbs[mb_addr].is_field;
            let left_not_skip = buf
                .mb_neighbor_a(mb_addr, cf)
                .is_some_and(|m| !buf.mbs[m].is_skipped);
            let top_not_skip = buf
                .mb_neighbor_b(mb_addr, cf)
                .is_some_and(|m| !buf.mbs[m].is_skipped);
            if cabac.decode_mb_skip_flag(&mut ctx, stype, left_not_skip, top_not_skip) {
                prev_qp_delta_nz = false;
                if buf.mbaff && bot == 0 {
                    pending_top_skip = true;
                    buf.mbs[mb_addr].decoded = true;
                    buf.mbs[mb_addr].is_skipped = true;
                    continue;
                }
                if buf.mbaff && bot == 1 && pending_top_skip {
                    let f = buf.infer_mbaff_pair_field(pair, slice_id);
                    buf.mbs[2 * pair].is_field = f;
                    buf.mbs[2 * pair + 1].is_field = f;
                    buf.apply_skip_mb(
                        2 * pair, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
                    );
                    pending_top_skip = false;
                }
                buf.apply_skip_mb(
                    mb_addr, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
                );
                if cabac.decode_terminate() != 0 {
                    break;
                }
                continue;
            }
        }

        if buf.mbaff && (bot == 0 || pending_top_skip) {
            let px = pair % buf.mb_w;
            let py = pair / buf.mb_w;
            let left_f = px > 0 && {
                let lt = 2 * (pair - 1);
                buf.mbs[lt].decoded && buf.mbs[lt].slice_id == slice_id && buf.mbs[lt].is_field
            };
            let top_f = py > 0 && {
                let tt = 2 * (pair - buf.mb_w);
                buf.mbs[tt].decoded && buf.mbs[tt].slice_id == slice_id && buf.mbs[tt].is_field
            };
            let pair_f = cabac.decode_mb_field_decoding_flag(&mut ctx, left_f, top_f);
            buf.mbs[2 * pair].is_field = pair_f;
            buf.mbs[2 * pair + 1].is_field = pair_f;
            if pending_top_skip {
                buf.apply_skip_mb(
                    2 * pair, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
                );
                pending_top_skip = false;
            }
        }

        let is_field_mb = buf.mbs[mb_addr].is_field;
        let scan4 = if is_field_mb { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
        let scan8 = if is_field_mb { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };

        let mb_type = if is_p {
            cabac.decode_mb_type_p(&mut ctx)?
        } else if is_b {
            let l_ok = buf
                .mb_neighbor_a(mb_addr, is_field_mb)
                .is_some_and(|m| !buf.mbs[m].is_skipped && !buf.mbs[m].is_direct);
            let t_ok = buf
                .mb_neighbor_b(mb_addr, is_field_mb)
                .is_some_and(|m| !buf.mbs[m].is_skipped && !buf.mbs[m].is_direct);
            cabac.decode_mb_type_b_full(&mut ctx, usize::from(l_ok) + usize::from(t_ok))
        } else {
            let l_not_i4 = buf
                .mb_neighbor_a(mb_addr, is_field_mb)
                .is_some_and(|m| !buf.mbs[m].is_i4x4);
            let t_not_i4 = buf
                .mb_neighbor_b(mb_addr, is_field_mb)
                .is_some_and(|m| !buf.mbs[m].is_i4x4);
            cabac.decode_mb_type_i(&mut ctx, l_not_i4, t_not_i4)
        };

        let is_ipcm = (!is_p && !is_b && mb_type == 25)
            || (is_p && mb_type == 30)
            || (is_b && mb_type == 48);
        let is_inxn = (!is_p && !is_b && mb_type == 0)
            || (is_p && mb_type == 5)
            || (is_b && mb_type == 23);
        let i16_base = if is_p {
            (6..=29).contains(&mb_type).then(|| mb_type - 6)
        } else if is_b {
            (24..=47).contains(&mb_type).then(|| mb_type - 24)
        } else {
            (1..=24).contains(&mb_type).then(|| mb_type - 1)
        };

        if is_ipcm {
            return Err("I_PCM macroblocks in CABAC stream are unsupported".into());
        } else if is_inxn {
            buf.mbs[mb_addr].is_intra = true;
            buf.mbs[mb_addr].is_i4x4 = true;
            let mut use_8x8 = false;
            if pps.transform_8x8_mode {
                let l8 = buf
                    .mb_neighbor_a(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].transform_8x8);
                let t8 = buf
                    .mb_neighbor_b(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].transform_8x8);
                use_8x8 = cabac.decode_transform_size_8x8_flag(&mut ctx, l8, t8);
            }
            buf.mbs[mb_addr].transform_8x8 = use_8x8;
            let mode_pos: &[(usize, usize)] = if use_8x8 {
                &[(0, 0), (2, 0), (0, 2), (2, 2)]
            } else {
                &LUMA_4X4_ZORDER
            };
            let mut modes = [2u8; 16];
            for &(dx, dy) in mode_pos {
                let predicted = buf.predicted_intra4_mode(mb_addr, dx, dy, pps.constrained_intra_pred);
                let mode = cabac.decode_intra4x4_pred_mode(&mut ctx, predicted);
                modes[dy * 4 + dx] = mode;
                for yy in 0..if use_8x8 { 2 } else { 1 } {
                    for xx in 0..if use_8x8 { 2 } else { 1 } {
                        buf.mbs[mb_addr].intra4_mode[(dy + yy) * 4 + dx + xx] = mode;
                    }
                }
            }
            let chroma_mode = if sps.chroma_format_idc != 0 {
                let l_cz = buf
                    .mb_neighbor_a(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].is_intra && !buf.mbs[m].is_ipcm && buf.mbs[m].chroma_pred_mode != 0);
                let t_cz = buf
                    .mb_neighbor_b(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].is_intra && !buf.mbs[m].is_ipcm && buf.mbs[m].chroma_pred_mode != 0);
                cabac.decode_intra_chroma_pred_mode(&mut ctx, l_cz, t_cz)
            } else {
                0
            };
            buf.mbs[mb_addr].chroma_pred_mode = chroma_mode;
            let (cc_a, cc_b) = buf.cabac_cbp_chroma_cond(mb_addr, is_field_mb);
            let (cbp_luma, cbp_chroma) = cabac.decode_cbp(
                &mut ctx,
                |i, cur| buf.cabac_cbp_luma_cond(mb_addr, i, cur),
                cc_a,
                cc_b,
            );
            buf.mbs[mb_addr].cbp_luma = cbp_luma;
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;
            if cbp_luma != 0 || cbp_chroma != 0 {
                let dqp = cabac.decode_mb_qp_delta(&mut ctx, prev_qp_delta_nz);
                prev_qp_delta_nz = dqp != 0;
                cur_qp = (i32::from(cur_qp) + dqp).rem_euclid(52) as u8;
            } else {
                prev_qp_delta_nz = false;
            }
            buf.mbs[mb_addr].qp = cur_qp;

            let (base_y, stride_y, _, base_c, stride_c, _, bx_y, by_y, bx_c, by_c) =
                buf.mb_plane_geom(mb_addr);
            if use_8x8 {
                let s8 = &pps.scale8x8[0];
                for (sub8, &(dx, dy)) in [(0usize, 0usize), (2, 0), (0, 2), (2, 2)].iter().enumerate() {
                    let mut q = [0i32; 64];
                    let has_nz = (cbp_luma & (1 << sub8)) != 0;
                    if has_nz {
                        let mut zz = [0i32; 64];
                        if is_field_mb {
                            cabac.decode_residual_block_8x8_mode(&mut ctx, &mut zz, true);
                        } else {
                            cabac.decode_residual_block_8x8(&mut ctx, &mut zz);
                        }
                        for z in 0..64 {
                            q[scan8[z]] = zz[z];
                        }
                    }
                    let res = inverse_dct_8x8(&dequant8x8_scaled(&q, cur_qp, s8));
                    let (ht, hl, htl, htr) =
                        buf.intra_avail_flags(mb_addr, dx, dy, 2, pps.constrained_intra_pred);
                    let pred = intra8_pred_strided(
                        &buf.y,
                        base_y,
                        stride_y,
                        buf.coded_w,
                        bx_y + dx * 4,
                        by_y + dy * 4,
                        modes[dy * 4 + dx],
                        ht,
                        hl,
                        htl,
                        htr,
                    );
                    for y in 0..8 {
                        let row = base_y + (by_y + dy * 4 + y) * stride_y;
                        for x in 0..8 {
                            let col = bx_y + dx * 4 + x;
                            buf.y[row + col] =
                                (i32::from(pred[y * 8 + x]) + res[y * 8 + x]).clamp(0, 255) as u8;
                        }
                    }
                    for yy in 0..2 {
                        for xx in 0..2 {
                            let bi = (dy + yy) * 4 + dx + xx;
                            buf.mbs[mb_addr].cbf_luma_4x4[bi] = u8::from(has_nz);
                            buf.mbs[mb_addr].nz_luma[bi] = u8::from(has_nz);
                        }
                    }
                }
            } else {
                let s4 = &pps.scale4x4[0];
                for &(dx, dy) in &LUMA_4X4_ZORDER {
                    let bi = dy * 4 + dx;
                    let mut q = [0i32; 16];
                    if (cbp_luma & (1 << ((dy / 2) * 2 + dx / 2))) != 0 {
                        let (ca, cb) =
                            buf.cabac_cbf_luma_cond(mb_addr, dx, dy, true, pps.constrained_intra_pred);
                        let mut zz = [0i32; 16];
                        let cbf = if is_field_mb {
                            cabac.decode_residual_block_mode(
                                &mut ctx, 2, &mut zz, ca, cb, true,
                            )
                        } else {
                            cabac.decode_residual_block(&mut ctx, 2, &mut zz, ca, cb)
                        };
                        buf.mbs[mb_addr].cbf_luma_4x4[bi] = u8::from(cbf);
                        buf.mbs[mb_addr].nz_luma[bi] = u8::from(cbf);
                        if cbf {
                            for z in 0..16 {
                                q[scan4[z]] = zz[z];
                            }
                        }
                    }
                    let res = inverse_dct_4x4(&dequant4x4_scaled(&q, cur_qp, s4));
                    let (ht, hl, htl, htr) =
                        buf.intra_avail_flags(mb_addr, dx, dy, 1, pps.constrained_intra_pred);
                    let pred = intra4_pred_strided(
                        &buf.y,
                        base_y,
                        stride_y,
                        buf.coded_w,
                        bx_y + dx * 4,
                        by_y + dy * 4,
                        modes[bi],
                        ht,
                        hl,
                        htl,
                        htr,
                    );
                    for y in 0..4 {
                        let row = base_y + (by_y + dy * 4 + y) * stride_y;
                        for x in 0..4 {
                            let col = bx_y + dx * 4 + x;
                            buf.y[row + col] =
                                (i32::from(pred[y * 4 + x]) + res[y * 4 + x]).clamp(0, 255) as u8;
                        }
                    }
                }
            }

            let mut u_dc = [0i32; 4];
            let mut v_dc = [0i32; 4];
            let mut u_ac = [[0i32; 16]; 4];
            let mut v_ac = [[0i32; 16]; 4];
            if sps.chroma_format_idc != 0 {
                if cbp_chroma > 0 {
                    for pl in 0..2 {
                        let (ca, cb) = buf.cabac_cbf_mb_cond(
                            mb_addr,
                            is_field_mb,
                            true,
                            pps.constrained_intra_pred,
                            3,
                            pl,
                        );
                        let dst = if pl == 0 { &mut u_dc } else { &mut v_dc };
                        let cbf =
                            cabac.decode_residual_block_mode(&mut ctx, 3, dst, ca, cb, is_field_mb);
                        buf.mbs[mb_addr].cbf_chroma_dc[pl] = u8::from(cbf);
                    }
                }
                if cbp_chroma == 2 {
                    for pl in 0..2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let (ca, cb) = buf.cabac_cbf_chroma_ac_cond(
                                    mb_addr,
                                    pl,
                                    bx4,
                                    by4,
                                    true,
                                    pps.constrained_intra_pred,
                                );
                                let mut zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block_mode(
                                    &mut ctx, 4, &mut zz, ca, cb, is_field_mb,
                                );
                                buf.mbs[mb_addr].cbf_chroma_ac[pl][by4 * 2 + bx4] = u8::from(cbf);
                                if cbf {
                                    let dst = if pl == 0 {
                                        &mut u_ac[by4 * 2 + bx4]
                                    } else {
                                        &mut v_ac[by4 * 2 + bx4]
                                    };
                                    for z in 1..16 {
                                        dst[scan4[z]] = zz[z - 1];
                                    }
                                }
                            }
                        }
                    }
                }
                let (ht, hl, htl) =
                    buf.mb_intra_avail_flags(mb_addr, is_field_mb, pps.constrained_intra_pred);
                let cw = buf.coded_w / 2;
                let pred_u = chroma8_pred_strided(
                    &buf.u,
                    base_c,
                    stride_c,
                    cw,
                    bx_c,
                    by_c,
                    u32::from(chroma_mode),
                    ht,
                    hl,
                    htl,
                );
                let pred_v = chroma8_pred_strided(
                    &buf.v,
                    base_c,
                    stride_c,
                    cw,
                    bx_c,
                    by_c,
                    u32::from(chroma_mode),
                    ht,
                    hl,
                    htl,
                );
                buf.reconstruct_chroma_mb(
                    mb_addr, &pred_u, &pred_v, &u_dc, &v_dc, &u_ac, &v_ac, sps, pps, true,
                );
            }
        } else if let Some(t) = i16_base {
            let pred_mode = t % 4;
            let cbp_chroma = ((t / 4) % 3) as u8;
            let has_luma_ac = t >= 12;
            buf.mbs[mb_addr].is_intra = true;
            buf.mbs[mb_addr].is_i4x4 = false;
            buf.mbs[mb_addr].cbp_luma = if has_luma_ac { 0x0F } else { 0 };
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;
            let chroma_mode = if sps.chroma_format_idc != 0 {
                let l_cz = buf
                    .mb_neighbor_a(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].is_intra && !buf.mbs[m].is_ipcm && buf.mbs[m].chroma_pred_mode != 0);
                let t_cz = buf
                    .mb_neighbor_b(mb_addr, is_field_mb)
                    .is_some_and(|m| buf.mbs[m].is_intra && !buf.mbs[m].is_ipcm && buf.mbs[m].chroma_pred_mode != 0);
                cabac.decode_intra_chroma_pred_mode(&mut ctx, l_cz, t_cz)
            } else {
                0
            };
            buf.mbs[mb_addr].chroma_pred_mode = chroma_mode;
            let dqp = cabac.decode_mb_qp_delta(&mut ctx, prev_qp_delta_nz);
            prev_qp_delta_nz = dqp != 0;
            cur_qp = (i32::from(cur_qp) + dqp).rem_euclid(52) as u8;
            buf.mbs[mb_addr].qp = cur_qp;

            let (ca, cb) = buf.cabac_cbf_mb_cond(
                mb_addr,
                is_field_mb,
                true,
                pps.constrained_intra_pred,
                0,
                0,
            );
            let mut dc_zz = [0i32; 16];
            let dc_cbf =
                cabac.decode_residual_block_mode(&mut ctx, 0, &mut dc_zz, ca, cb, is_field_mb);
            buf.mbs[mb_addr].cbf_luma_dc = u8::from(dc_cbf);
            let mut dc_q = [0i32; 16];
            for z in 0..16 {
                dc_q[scan4[z]] = dc_zz[z];
            }
            let mut ac_q = [[0i32; 16]; 16];
            if has_luma_ac {
                for &(bx4, by4) in &LUMA_4X4_ZORDER {
                    let bi = by4 * 4 + bx4;
                    let (ca, cb) = buf.cabac_cbf_luma_cond(
                        mb_addr,
                        bx4,
                        by4,
                        true,
                        pps.constrained_intra_pred,
                    );
                    let mut zz = [0i32; 15];
                    let cbf = cabac.decode_residual_block_mode(
                        &mut ctx, 1, &mut zz, ca, cb, is_field_mb,
                    );
                    buf.mbs[mb_addr].cbf_luma_4x4[bi] = u8::from(cbf);
                    buf.mbs[mb_addr].nz_luma[bi] = u8::from(cbf);
                    if cbf {
                        for z in 1..16 {
                            ac_q[bi][scan4[z]] = zz[z - 1];
                        }
                    }
                }
            }
            let mut u_dc = [0i32; 4];
            let mut v_dc = [0i32; 4];
            let mut u_ac = [[0i32; 16]; 4];
            let mut v_ac = [[0i32; 16]; 4];
            if sps.chroma_format_idc != 0 {
                if cbp_chroma >= 1 {
                    for pl in 0..2 {
                        let (ca, cb) = buf.cabac_cbf_mb_cond(
                            mb_addr,
                            is_field_mb,
                            true,
                            pps.constrained_intra_pred,
                            3,
                            pl,
                        );
                        let dst = if pl == 0 { &mut u_dc } else { &mut v_dc };
                        let cbf =
                            cabac.decode_residual_block_mode(&mut ctx, 3, dst, ca, cb, is_field_mb);
                        buf.mbs[mb_addr].cbf_chroma_dc[pl] = u8::from(cbf);
                    }
                }
                if cbp_chroma == 2 {
                    for pl in 0..2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let (ca, cb) = buf.cabac_cbf_chroma_ac_cond(
                                    mb_addr,
                                    pl,
                                    bx4,
                                    by4,
                                    true,
                                    pps.constrained_intra_pred,
                                );
                                let mut zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block_mode(
                                    &mut ctx, 4, &mut zz, ca, cb, is_field_mb,
                                );
                                buf.mbs[mb_addr].cbf_chroma_ac[pl][by4 * 2 + bx4] = u8::from(cbf);
                                if cbf {
                                    let dst = if pl == 0 {
                                        &mut u_ac[by4 * 2 + bx4]
                                    } else {
                                        &mut v_ac[by4 * 2 + bx4]
                                    };
                                    for z in 1..16 {
                                        dst[scan4[z]] = zz[z - 1];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            buf.reconstruct_intra16_mb(
                mb_addr, pred_mode, chroma_mode, &dc_q, &ac_q, &u_dc, &v_dc, &u_ac, &v_ac, sps, pps,
            );
        } else {
            // Inter macroblock (P or B)
            let eff_l0 = if buf.mbaff && is_field_mb {
                sh.num_ref_l0 * 2
            } else {
                sh.num_ref_l0
            };
            let eff_l1 = if buf.mbaff && is_field_mb {
                sh.num_ref_l1 * 2
            } else {
                sh.num_ref_l1
            };
            let mut no_sub_lt_8x8 = true;

            if is_b && mb_type == 0 {
                // B_Direct_16x16
                buf.mbs[mb_addr].is_direct = true;
                buf.mbs[mb_addr].direct_sub8_mask = 0x0F;
                no_sub_lt_8x8 = sps.direct_8x8_inference;
                for sub8 in 0..4usize {
                    let d4 = buf.derive_b_direct_sub8(
                        mb_addr,
                        sub8,
                        sh.direct_spatial,
                        sps.direct_8x8_inference,
                        curr_poc,
                        ref_l0,
                        ref_l1,
                        dpb,
                    );
                    let sx = (sub8 % 2) * 2;
                    let sy = (sub8 / 2) * 2;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let b = (sy + dy) * 4 + sx + dx;
                            let (r0, m0, r1, m1) = d4[dy * 2 + dx];
                            buf.mbs[mb_addr].ref_l0[b] = r0;
                            buf.mbs[mb_addr].mv_l0[b] = m0;
                            buf.mbs[mb_addr].ref_l1[b] = r1;
                            buf.mbs[mb_addr].mv_l1[b] = m1;
                        }
                    }
                }
            } else if (is_p && (mb_type == 3 || mb_type == 4)) || (is_b && mb_type == 22) {
                // P_8x8 or B_8x8
                let mut sub_types = [0u8; 4];
                for st in &mut sub_types {
                    *st = if is_b {
                        cabac.decode_sub_mb_type_b(&mut ctx)
                    } else {
                        cabac.decode_sub_mb_type_p(&mut ctx)
                    };
                }
                let mut sub_dir = [0u8; 4];
                for s in 0..4 {
                    if is_b {
                        if sub_types[s] == 0 {
                            sub_dir[s] = 0;
                            buf.mbs[mb_addr].direct_sub8_mask |= 1 << s;
                            if !sps.direct_8x8_inference {
                                no_sub_lt_8x8 = false;
                            }
                        } else {
                            let (d, parts) = b_sub_mb_partitions(sub_types[s]);
                            sub_dir[s] = d;
                            if parts.len() > 1 {
                                no_sub_lt_8x8 = false;
                            }
                        }
                    } else {
                        sub_dir[s] = 1;
                        if sub_types[s] != 0 {
                            no_sub_lt_8x8 = false;
                        }
                    }
                }
                // ref_idx_l0 for non-direct sub-MBs
                for s in 0..4 {
                    if (sub_dir[s] & 1) != 0 {
                        let sx = (s % 2) * 2;
                        let sy = (s / 2) * 2;
                        let r = if eff_l0 > 1 && !(is_p && mb_type == 4) {
                            let (la, ta) = buf.cabac_ref_idx_cond(mb_addr, sx, sy, 2, 0);
                            cabac.decode_ref_idx_l0(&mut ctx, la, ta).min((eff_l0 - 1) as u8) as i8
                        } else {
                            0
                        };
                        for dy in 0..2 {
                            for dx in 0..2 {
                                buf.mbs[mb_addr].ref_l0[(sy + dy) * 4 + sx + dx] = r;
                            }
                        }
                    }
                }
                // ref_idx_l1 for non-direct sub-MBs
                if is_b {
                    for s in 0..4 {
                        if (sub_dir[s] & 2) != 0 {
                            let sx = (s % 2) * 2;
                            let sy = (s / 2) * 2;
                            let r = if eff_l1 > 1 {
                                let (la, ta) = buf.cabac_ref_idx_cond(mb_addr, sx, sy, 2, 1);
                                cabac.decode_ref_idx_l0(&mut ctx, la, ta).min((eff_l1 - 1) as u8)
                                    as i8
                            } else {
                                0
                            };
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    buf.mbs[mb_addr].ref_l1[(sy + dy) * 4 + sx + dx] = r;
                                }
                            }
                        }
                    }
                    for s in 0..4 {
                        if sub_types[s] == 0 {
                            let d4 = buf.derive_b_direct_sub8(
                                mb_addr,
                                s,
                                sh.direct_spatial,
                                sps.direct_8x8_inference,
                                curr_poc,
                                ref_l0,
                                ref_l1,
                                dpb,
                            );
                            let sx = (s % 2) * 2;
                            let sy = (s / 2) * 2;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let b = (sy + dy) * 4 + sx + dx;
                                    let (r0, m0, r1, m1) = d4[dy * 2 + dx];
                                    buf.mbs[mb_addr].ref_l0[b] = r0;
                                    buf.mbs[mb_addr].mv_l0[b] = m0;
                                    buf.mbs[mb_addr].ref_l1[b] = r1;
                                    buf.mbs[mb_addr].mv_l1[b] = m1;
                                }
                            }
                        }
                    }
                }
                // mvd_l0 then mvd_l1
                for list in 0..if is_b { 2usize } else { 1usize } {
                    let bit = 1u8 << list;
                    for s in 0..4 {
                        if (sub_dir[s] & bit) == 0 {
                            continue;
                        }
                        let sx = (s % 2) * 2;
                        let sy = (s / 2) * 2;
                        let parts = if is_b {
                            b_sub_mb_partitions(sub_types[s]).1
                        } else {
                            p_sub_mb_partitions(sub_types[s])
                        };
                        let r = if list == 0 {
                            buf.mbs[mb_addr].ref_l0[sy * 4 + sx]
                        } else {
                            buf.mbs[mb_addr].ref_l1[sy * 4 + sx]
                        };
                        for &(ox, oy, pw, ph) in parts {
                            let bx = sx + ox;
                            let by = sy + oy;
                            let ax = buf.cabac_amvd(mb_addr, bx, by, pw, 0, list);
                            let ay = buf.cabac_amvd(mb_addr, bx, by, pw, 1, list);
                            let dx = cabac.decode_mvd(&mut ctx, 0, ax);
                            let dy = cabac.decode_mvd(&mut ctx, 1, ay);
                            let mvp = buf.predict_mv(mb_addr, bx, by, pw, ph, list, r, false);
                            let mv = (mvp.0 + dx, mvp.1 + dy);
                            for yy in 0..ph {
                                for xx in 0..pw {
                                    let bi = (by + yy) * 4 + bx + xx;
                                    if list == 0 {
                                        buf.mbs[mb_addr].mv_l0[bi] = mv;
                                        buf.mbs[mb_addr].mvd_l0[bi] = (dx, dy);
                                    } else {
                                        buf.mbs[mb_addr].mv_l1[bi] = mv;
                                        buf.mbs[mb_addr].mvd_l1[bi] = (dx, dy);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let parts = if is_b {
                    b_mb_partitions(mb_type)
                } else {
                    p_mb_partitions(mb_type)
                };
                if parts.is_empty() {
                    return Err(format!(
                        "unsupported CABAC mb_type {mb_type} (slice_type={}, macroblock={mb_addr})",
                        sh.slice_type
                    ));
                }
                for &(bx, by, pw, ph, dir) in parts {
                    if (dir & 1) != 0 {
                        let r = if eff_l0 > 1 {
                            let (la, ta) = buf.cabac_ref_idx_cond(mb_addr, bx, by, pw, 0);
                            cabac.decode_ref_idx_l0(&mut ctx, la, ta).min((eff_l0 - 1) as u8) as i8
                        } else {
                            0
                        };
                        for yy in 0..ph {
                            for xx in 0..pw {
                                buf.mbs[mb_addr].ref_l0[(by + yy) * 4 + bx + xx] = r;
                            }
                        }
                    }
                }
                if is_b {
                    for &(bx, by, pw, ph, dir) in parts {
                        if (dir & 2) != 0 {
                            let r = if eff_l1 > 1 {
                                let (la, ta) = buf.cabac_ref_idx_cond(mb_addr, bx, by, pw, 1);
                                cabac.decode_ref_idx_l0(&mut ctx, la, ta).min((eff_l1 - 1) as u8)
                                    as i8
                            } else {
                                0
                            };
                            for yy in 0..ph {
                                for xx in 0..pw {
                                    buf.mbs[mb_addr].ref_l1[(by + yy) * 4 + bx + xx] = r;
                                }
                            }
                        }
                    }
                }
                for list in 0..if is_b { 2usize } else { 1usize } {
                    let bit = 1u8 << list;
                    for &(bx, by, pw, ph, dir) in parts {
                        if (dir & bit) == 0 {
                            continue;
                        }
                        let r = if list == 0 {
                            buf.mbs[mb_addr].ref_l0[by * 4 + bx]
                        } else {
                            buf.mbs[mb_addr].ref_l1[by * 4 + bx]
                        };
                        let ax = buf.cabac_amvd(mb_addr, bx, by, pw, 0, list);
                        let ay = buf.cabac_amvd(mb_addr, bx, by, pw, 1, list);
                        let dx = cabac.decode_mvd(&mut ctx, 0, ax);
                        let dy = cabac.decode_mvd(&mut ctx, 1, ay);
                        let mvp = buf.predict_mv(mb_addr, bx, by, pw, ph, list, r, false);
                        let mv = (mvp.0 + dx, mvp.1 + dy);
                        for yy in 0..ph {
                            for xx in 0..pw {
                                let bi = (by + yy) * 4 + bx + xx;
                                if list == 0 {
                                    buf.mbs[mb_addr].mv_l0[bi] = mv;
                                    buf.mbs[mb_addr].mvd_l0[bi] = (dx, dy);
                                } else {
                                    buf.mbs[mb_addr].mv_l1[bi] = mv;
                                    buf.mbs[mb_addr].mvd_l1[bi] = (dx, dy);
                                }
                            }
                        }
                    }
                }
            }

            let (cc_a, cc_b) = buf.cabac_cbp_chroma_cond(mb_addr, is_field_mb);
            let (cbp_luma, cbp_chroma) = cabac.decode_cbp(
                &mut ctx,
                |i, cur| buf.cabac_cbp_luma_cond(mb_addr, i, cur),
                cc_a,
                cc_b,
            );
            buf.mbs[mb_addr].cbp_luma = cbp_luma;
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;

            let use_8x8 = if cbp_luma != 0 && pps.transform_8x8_mode && no_sub_lt_8x8 {
                let l8 = buf
                    .mb_neighbor_a(mb_addr, is_field_mb)
                    .is_some_and(|m| !buf.mbs[m].is_skipped && buf.mbs[m].transform_8x8);
                let t8 = buf
                    .mb_neighbor_b(mb_addr, is_field_mb)
                    .is_some_and(|m| !buf.mbs[m].is_skipped && buf.mbs[m].transform_8x8);
                cabac.decode_transform_size_8x8_flag(&mut ctx, l8, t8)
            } else {
                false
            };
            buf.mbs[mb_addr].transform_8x8 = use_8x8;

            let mut luma_4x4_q = [[0i32; 16]; 16];
            let mut luma_8x8_q = [[0i32; 64]; 4];
            let mut u_dc = [0i32; 4];
            let mut v_dc = [0i32; 4];
            let mut u_ac = [[0i32; 16]; 4];
            let mut v_ac = [[0i32; 16]; 4];

            if cbp_luma != 0 || cbp_chroma != 0 {
                let dqp = cabac.decode_mb_qp_delta(&mut ctx, prev_qp_delta_nz);
                prev_qp_delta_nz = dqp != 0;
                cur_qp = (i32::from(cur_qp) + dqp).rem_euclid(52) as u8;
                buf.mbs[mb_addr].qp = cur_qp;

                if use_8x8 {
                    for sub8 in 0..4usize {
                        let nz = (cbp_luma & (1 << sub8)) != 0;
                        if nz {
                            let mut zz = [0i32; 64];
                            cabac.decode_residual_block_8x8_mode(&mut ctx, &mut zz, is_field_mb);
                            for z in 0..64 {
                                luma_8x8_q[sub8][scan8[z]] = zz[z];
                            }
                        }
                        let sx = (sub8 % 2) * 2;
                        let sy = (sub8 / 2) * 2;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let bi = (sy + dy) * 4 + sx + dx;
                                buf.mbs[mb_addr].cbf_luma_4x4[bi] = u8::from(nz);
                                buf.mbs[mb_addr].nz_luma[bi] = u8::from(nz);
                            }
                        }
                    }
                } else {
                    for (z_idx, &(bx4, by4)) in LUMA_4X4_ZORDER.iter().enumerate() {
                        let sub8 = z_idx / 4;
                        let bi = by4 * 4 + bx4;
                        if (cbp_luma & (1 << sub8)) != 0 {
                            let (ca, cb) = buf.cabac_cbf_luma_cond(mb_addr, bx4, by4, false, false);
                            let mut zz = [0i32; 16];
                            let cbf = cabac.decode_residual_block_mode(
                                &mut ctx, 2, &mut zz, ca, cb, is_field_mb,
                            );
                            buf.mbs[mb_addr].cbf_luma_4x4[bi] = u8::from(cbf);
                            buf.mbs[mb_addr].nz_luma[bi] = u8::from(cbf);
                            if cbf {
                                for z in 0..16 {
                                    luma_4x4_q[bi][scan4[z]] = zz[z];
                                }
                            }
                        }
                    }
                }

                if sps.chroma_format_idc != 0 {
                    if cbp_chroma >= 1 {
                        for pl in 0..2 {
                            let (ca, cb) =
                                buf.cabac_cbf_mb_cond(mb_addr, is_field_mb, false, false, 3, pl);
                            let dst = if pl == 0 { &mut u_dc } else { &mut v_dc };
                            let cbf = cabac.decode_residual_block_mode(
                                &mut ctx, 3, dst, ca, cb, is_field_mb,
                            );
                            buf.mbs[mb_addr].cbf_chroma_dc[pl] = u8::from(cbf);
                        }
                    }
                    if cbp_chroma == 2 {
                        for pl in 0..2 {
                            for by4 in 0..2 {
                                for bx4 in 0..2 {
                                    let (ca, cb) = buf.cabac_cbf_chroma_ac_cond(
                                        mb_addr, pl, bx4, by4, false, false,
                                    );
                                    let mut zz = [0i32; 15];
                                    let cbf = cabac.decode_residual_block_mode(
                                        &mut ctx, 4, &mut zz, ca, cb, is_field_mb,
                                    );
                                    buf.mbs[mb_addr].cbf_chroma_ac[pl][by4 * 2 + bx4] =
                                        u8::from(cbf);
                                    if cbf {
                                        let dst = if pl == 0 {
                                            &mut u_ac[by4 * 2 + bx4]
                                        } else {
                                            &mut v_ac[by4 * 2 + bx4]
                                        };
                                        for z in 1..16 {
                                            dst[scan4[z]] = zz[z - 1];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                prev_qp_delta_nz = false;
                buf.mbs[mb_addr].qp = cur_qp;
            }

            buf.reconstruct_inter_mb(
                mb_addr,
                use_8x8,
                &luma_4x4_q,
                &luma_8x8_q,
                &u_dc,
                &v_dc,
                &u_ac,
                &v_ac,
                sh,
                sps,
                pps,
                curr_poc,
                ref_l0,
                ref_l1,
                dpb,
            );
        }

        buf.mbs[mb_addr].decoded = true;
        if !buf.mbaff || bot == 1 {
            if cabac.decode_terminate() != 0 {
                break;
            }
        }
    }

    if buf.mbaff && pending_top_skip {
        let last_pair = (total_mbs.saturating_sub(1)) / 2;
        let f = buf.infer_mbaff_pair_field(last_pair, slice_id);
        buf.mbs[2 * last_pair].is_field = f;
        buf.apply_skip_mb(
            2 * last_pair,
            cur_qp,
            slice_id,
            sh,
            sps,
            pps,
            curr_poc,
            ref_l0,
            ref_l1,
            dpb,
        );
    }
    Ok(())
}


#[allow(clippy::too_many_arguments)]
fn decode_slice_cavlc(
    buf: &mut PicWorkBuf,
    br: &mut BitReader<'_>,
    rbsp: &[u8],
    slice_id: u32,
    sh: &SliceHeader,
    sps: &SpsData,
    pps: &PpsData,
    curr_poc: i32,
    ref_l0: &[usize],
    ref_l1: &[usize],
    dpb: &[RefPic],
) -> Result<(), String> {
    let stop_bit = rbsp_stop_bit(rbsp);
    let total_mbs = buf.mbs.len();
    let mut mb_addr = if buf.mbaff {
        sh.first_mb.saturating_mul(2)
    } else {
        sh.first_mb
    };
    if mb_addr >= total_mbs {
        return Err("H.264 first_mb_in_slice exceeds picture macroblocks".into());
    }
    let is_p = sh.slice_type == 0;
    let is_b = sh.slice_type == 1;
    let mut cur_qp = sh.slice_qp;
    let mut pending_top_skip = false;

    while mb_addr < total_mbs && br.bit_pos < stop_bit {
        if is_p || is_b {
            let skip_run = br.read_ue()? as usize;
            if mb_addr.saturating_add(skip_run) > total_mbs {
                return Err("H.264 mb_skip_run exceeds picture macroblocks".into());
            }
            for _ in 0..skip_run {
                let pair = mb_addr / 2;
                let bot = if buf.mbaff { mb_addr & 1 } else { 0 };
                if buf.mbaff && bot == 0 {
                    pending_top_skip = true;
                    buf.mbs[mb_addr] = MbSlot::fresh();
                    buf.mbs[mb_addr].decoded = true;
                    buf.mbs[mb_addr].slice_id = slice_id;
                    buf.mbs[mb_addr].is_skipped = true;
                } else {
                    if buf.mbaff && bot == 1 && pending_top_skip {
                        let f = buf.infer_mbaff_pair_field(pair, slice_id);
                        buf.mbs[2 * pair].is_field = f;
                        buf.mbs[2 * pair + 1].is_field = f;
                        buf.apply_skip_mb(
                            2 * pair, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1,
                            dpb,
                        );
                        pending_top_skip = false;
                    } else if buf.mbaff {
                        buf.mbs[mb_addr].is_field = buf.mbs[2 * pair].is_field;
                    }
                    buf.apply_skip_mb(
                        mb_addr, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
                    );
                }
                mb_addr += 1;
            }
            if mb_addr >= total_mbs || br.bit_pos >= stop_bit {
                break;
            }
        }

        let pair = mb_addr / 2;
        let bot = if buf.mbaff { mb_addr & 1 } else { 0 };
        buf.mbs[mb_addr] = MbSlot::fresh();
        buf.mbs[mb_addr].slice_id = slice_id;
        buf.mbs[mb_addr].qp = cur_qp;
        buf.mbs[mb_addr].deblock_idc = sh.deblock_idc;
        buf.mbs[mb_addr].alpha_off = sh.alpha_off;
        buf.mbs[mb_addr].beta_off = sh.beta_off;
        buf.mbs[mb_addr].chroma_qp_off_u = pps.chroma_qp_offset_u;
        buf.mbs[mb_addr].chroma_qp_off_v = pps.chroma_qp_offset_v;

        if buf.mbaff && (bot == 0 || pending_top_skip) {
            let pair_f = br.read_bit()? != 0;
            buf.mbs[2 * pair].is_field = pair_f;
            buf.mbs[2 * pair + 1].is_field = pair_f;
            if pending_top_skip {
                buf.apply_skip_mb(
                    2 * pair, cur_qp, slice_id, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
                );
                pending_top_skip = false;
            }
        } else if buf.mbaff {
            buf.mbs[mb_addr].is_field = buf.mbs[2 * pair].is_field;
        } else {
            buf.mbs[mb_addr].is_field = buf.field_pic;
        }

        let is_field_mb = buf.mbs[mb_addr].is_field;
        let scan4 = if is_field_mb { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
        let scan8 = if is_field_mb { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };

        let mb_type = br.read_ue()?;
        let is_ipcm = (!is_p && !is_b && mb_type == 25)
            || (is_p && mb_type == 30)
            || (is_b && mb_type == 48);
        let is_inxn = (!is_p && !is_b && mb_type == 0)
            || (is_p && mb_type == 5)
            || (is_b && mb_type == 23);
        let i16_base = if is_p {
            (6..=29).contains(&mb_type).then(|| mb_type - 6)
        } else if is_b {
            (24..=47).contains(&mb_type).then(|| mb_type - 24)
        } else {
            (1..=24).contains(&mb_type).then(|| mb_type - 1)
        };

        if is_ipcm {
            while (br.bit_pos & 7) != 0 {
                let _ = br.read_bit()?;
            }
            buf.mbs[mb_addr].is_intra = true;
            buf.mbs[mb_addr].is_ipcm = true;
            buf.mbs[mb_addr].qp = 0;
            buf.mbs[mb_addr].nz_luma.fill(16);
            let (base_y, stride_y, _, base_c, stride_c, _, bx_y, by_y, bx_c, by_c) =
                buf.mb_plane_geom(mb_addr);
            for dy in 0..16 {
                let row = base_y + (by_y + dy) * stride_y;
                for dx in 0..16 {
                    buf.y[row + bx_y + dx] = br.read_bits(8)? as u8;
                }
            }
            if sps.chroma_format_idc != 0 {
                buf.mbs[mb_addr].nz_chroma[0].fill(16);
                buf.mbs[mb_addr].nz_chroma[1].fill(16);
                for dy in 0..8 {
                    let row = base_c + (by_c + dy) * stride_c;
                    for dx in 0..8 {
                        buf.u[row + bx_c + dx] = br.read_bits(8)? as u8;
                    }
                }
                for dy in 0..8 {
                    let row = base_c + (by_c + dy) * stride_c;
                    for dx in 0..8 {
                        buf.v[row + bx_c + dx] = br.read_bits(8)? as u8;
                    }
                }
            }
            buf.mbs[mb_addr].decoded = true;
            mb_addr += 1;
            continue;
        }

        let read_cavlc_chroma = |buf: &mut PicWorkBuf,
                                 br: &mut BitReader<'_>,
                                 cbp_chroma: u8,
                                 is_intra: bool|
         -> Result<([i32; 4], [i32; 4], [[i32; 16]; 4], [[i32; 16]; 4]), String> {
            let mut u_dc = [0i32; 4];
            let mut v_dc = [0i32; 4];
            let mut u_ac = [[0i32; 16]; 4];
            let mut v_ac = [[0i32; 16]; 4];
            if sps.chroma_format_idc == 0 {
                return Ok((u_dc, v_dc, u_ac, v_ac));
            }
            if cbp_chroma >= 1 {
                read_cavlc_block(br, -1, &mut u_dc)?;
                read_cavlc_block(br, -1, &mut v_dc)?;
            }
            if cbp_chroma == 2 {
                for pl in 0..2 {
                    for by4 in 0..2 {
                        for bx4 in 0..2 {
                            let nc = buf.compute_nc_block(
                                mb_addr,
                                bx4,
                                by4,
                                Some(pl),
                                pps.constrained_intra_pred,
                                is_intra,
                            );
                            let mut zz = [0i32; 15];
                            let tc = read_cavlc_block(br, nc, &mut zz)?;
                            buf.mbs[mb_addr].nz_chroma[pl][by4 * 2 + bx4] = tc as u8;
                            if tc > 0 {
                                let dst = if pl == 0 {
                                    &mut u_ac[by4 * 2 + bx4]
                                } else {
                                    &mut v_ac[by4 * 2 + bx4]
                                };
                                for z in 1..16 {
                                    dst[scan4[z]] = zz[z - 1];
                                }
                            }
                        }
                    }
                }
            }
            Ok((u_dc, v_dc, u_ac, v_ac))
        };

        if is_inxn {
            buf.mbs[mb_addr].is_intra = true;
            buf.mbs[mb_addr].is_i4x4 = true;
            let use_8x8 = if pps.transform_8x8_mode {
                br.read_bit()? != 0
            } else {
                false
            };
            buf.mbs[mb_addr].transform_8x8 = use_8x8;
            let mode_pos: &[(usize, usize)] = if use_8x8 {
                &[(0, 0), (2, 0), (0, 2), (2, 2)]
            } else {
                &LUMA_4X4_ZORDER
            };
            let mut modes = [2u8; 16];
            for &(dx, dy) in mode_pos {
                let predicted =
                    buf.predicted_intra4_mode(mb_addr, dx, dy, pps.constrained_intra_pred);
                let mode = if br.read_bit()? != 0 {
                    predicted
                } else {
                    let rem = br.read_bits(3)? as u8;
                    rem + u8::from(rem >= predicted)
                };
                modes[dy * 4 + dx] = mode;
                for yy in 0..if use_8x8 { 2 } else { 1 } {
                    for xx in 0..if use_8x8 { 2 } else { 1 } {
                        buf.mbs[mb_addr].intra4_mode[(dy + yy) * 4 + dx + xx] = mode;
                    }
                }
            }
            let chroma_mode = if sps.chroma_format_idc != 0 {
                let cm = br.read_ue()?;
                if cm > 3 {
                    return Err(format!("invalid H.264 intra_chroma_pred_mode {cm}"));
                }
                cm as u8
            } else {
                0
            };
            buf.mbs[mb_addr].chroma_pred_mode = chroma_mode;
            let cbp_code = br.read_ue()? as usize;
            let cbp = *INTRA_CODENUM_TO_CBP
                .get(cbp_code)
                .ok_or_else(|| format!("invalid intra CBP codeNum {cbp_code}"))?;
            let cbp_luma = cbp & 0x0F;
            let cbp_chroma = cbp >> 4;
            buf.mbs[mb_addr].cbp_luma = cbp_luma;
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;
            if cbp != 0 {
                cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
            }
            buf.mbs[mb_addr].qp = cur_qp;

            let (base_y, stride_y, _, base_c, stride_c, _, bx_y, by_y, bx_c, by_c) =
                buf.mb_plane_geom(mb_addr);
            if use_8x8 {
                let s8 = &pps.scale8x8[0];
                for (sub8, &(dx, dy)) in [(0usize, 0usize), (2, 0), (0, 2), (2, 2)]
                    .iter()
                    .enumerate()
                {
                    let mut q64 = [0i32; 64];
                    if (cbp_luma & (1 << sub8)) != 0 {
                        let mut zz64 = [0i32; 64];
                        for b4 in 0..4usize {
                            let sbx = dx + (b4 & 1);
                            let sby = dy + (b4 >> 1);
                            let nc = buf.compute_nc_block(
                                mb_addr,
                                sbx,
                                sby,
                                None,
                                pps.constrained_intra_pred,
                                true,
                            );
                            let mut sub_zz = [0i32; 16];
                            let tc = read_cavlc_block(br, nc, &mut sub_zz)?;
                            buf.mbs[mb_addr].nz_luma[sby * 4 + sbx] = tc as u8;
                            for k in 0..16 {
                                zz64[4 * k + b4] = sub_zz[k];
                            }
                        }
                        for z in 0..64 {
                            q64[scan8[z]] = zz64[z];
                        }
                    }
                    let res = inverse_dct_8x8(&dequant8x8_scaled(&q64, cur_qp, s8));
                    let (ht, hl, htl, htr) =
                        buf.intra_avail_flags(mb_addr, dx, dy, 2, pps.constrained_intra_pred);
                    let pred = intra8_pred_strided(
                        &buf.y,
                        base_y,
                        stride_y,
                        buf.coded_w,
                        bx_y + dx * 4,
                        by_y + dy * 4,
                        modes[dy * 4 + dx],
                        ht,
                        hl,
                        htl,
                        htr,
                    );
                    for y in 0..8 {
                        let row = base_y + (by_y + dy * 4 + y) * stride_y;
                        for x in 0..8 {
                            buf.y[row + bx_y + dx * 4 + x] =
                                (i32::from(pred[y * 8 + x]) + res[y * 8 + x]).clamp(0, 255) as u8;
                        }
                    }
                }
            } else {
                let s4 = &pps.scale4x4[0];
                for &(dx, dy) in &LUMA_4X4_ZORDER {
                    let bi = dy * 4 + dx;
                    let mut q = [0i32; 16];
                    if (cbp_luma & (1 << ((dy / 2) * 2 + dx / 2))) != 0 {
                        let nc = buf.compute_nc_block(
                            mb_addr,
                            dx,
                            dy,
                            None,
                            pps.constrained_intra_pred,
                            true,
                        );
                        let mut zz = [0i32; 16];
                        let tc = read_cavlc_block(br, nc, &mut zz)?;
                        buf.mbs[mb_addr].nz_luma[bi] = tc as u8;
                        for z in 0..16 {
                            q[scan4[z]] = zz[z];
                        }
                    }
                    let res = inverse_dct_4x4(&dequant4x4_scaled(&q, cur_qp, s4));
                    let (ht, hl, htl, htr) =
                        buf.intra_avail_flags(mb_addr, dx, dy, 1, pps.constrained_intra_pred);
                    let pred = intra4_pred_strided(
                        &buf.y,
                        base_y,
                        stride_y,
                        buf.coded_w,
                        bx_y + dx * 4,
                        by_y + dy * 4,
                        modes[bi],
                        ht,
                        hl,
                        htl,
                        htr,
                    );
                    for y in 0..4 {
                        let row = base_y + (by_y + dy * 4 + y) * stride_y;
                        for x in 0..4 {
                            buf.y[row + bx_y + dx * 4 + x] =
                                (i32::from(pred[y * 4 + x]) + res[y * 4 + x]).clamp(0, 255) as u8;
                        }
                    }
                }
            }

            if sps.chroma_format_idc != 0 {
                let (u_dc, v_dc, u_ac, v_ac) = read_cavlc_chroma(buf, br, cbp_chroma, true)?;
                let (ht, hl, htl) =
                    buf.mb_intra_avail_flags(mb_addr, is_field_mb, pps.constrained_intra_pred);
                let cw = buf.coded_w / 2;
                let pred_u = chroma8_pred_strided(
                    &buf.u,
                    base_c,
                    stride_c,
                    cw,
                    bx_c,
                    by_c,
                    u32::from(chroma_mode),
                    ht,
                    hl,
                    htl,
                );
                let pred_v = chroma8_pred_strided(
                    &buf.v,
                    base_c,
                    stride_c,
                    cw,
                    bx_c,
                    by_c,
                    u32::from(chroma_mode),
                    ht,
                    hl,
                    htl,
                );
                buf.reconstruct_chroma_mb(
                    mb_addr, &pred_u, &pred_v, &u_dc, &v_dc, &u_ac, &v_ac, sps, pps, true,
                );
            }
        } else if let Some(t) = i16_base {
            let pred_mode = t % 4;
            let cbp_chroma = ((t / 4) % 3) as u8;
            let has_luma_ac = t >= 12;
            buf.mbs[mb_addr].is_intra = true;
            buf.mbs[mb_addr].cbp_luma = if has_luma_ac { 0x0F } else { 0 };
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;
            let chroma_mode = if sps.chroma_format_idc != 0 {
                let cm = br.read_ue()?;
                if cm > 3 {
                    return Err(format!("invalid H.264 intra_chroma_pred_mode {cm}"));
                }
                cm as u8
            } else {
                0
            };
            buf.mbs[mb_addr].chroma_pred_mode = chroma_mode;
            cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
            buf.mbs[mb_addr].qp = cur_qp;

            let dc_nc = buf.compute_nc_block(
                mb_addr,
                0,
                0,
                None,
                pps.constrained_intra_pred,
                true,
            );
            let mut dc_zz = [0i32; 16];
            read_cavlc_block(br, dc_nc, &mut dc_zz)?;
            let mut dc_q = [0i32; 16];
            for z in 0..16 {
                dc_q[scan4[z]] = dc_zz[z];
            }
            let mut ac_q = [[0i32; 16]; 16];
            if has_luma_ac {
                for &(bx4, by4) in &LUMA_4X4_ZORDER {
                    let bi = by4 * 4 + bx4;
                    let nc = buf.compute_nc_block(
                        mb_addr,
                        bx4,
                        by4,
                        None,
                        pps.constrained_intra_pred,
                        true,
                    );
                    let mut zz = [0i32; 15];
                    let tc = read_cavlc_block(br, nc, &mut zz)?;
                    buf.mbs[mb_addr].nz_luma[bi] = tc as u8;
                    if tc > 0 {
                        for z in 1..16 {
                            ac_q[bi][scan4[z]] = zz[z - 1];
                        }
                    }
                }
            }
            let (u_dc, v_dc, u_ac, v_ac) = read_cavlc_chroma(buf, br, cbp_chroma, true)?;
            buf.reconstruct_intra16_mb(
                mb_addr, pred_mode, chroma_mode, &dc_q, &ac_q, &u_dc, &v_dc, &u_ac, &v_ac, sps, pps,
            );
        } else if is_p || is_b {
            let eff_l0 = if buf.mbaff && is_field_mb {
                sh.num_ref_l0 * 2
            } else {
                sh.num_ref_l0
            };
            let eff_l1 = if buf.mbaff && is_field_mb {
                sh.num_ref_l1 * 2
            } else {
                sh.num_ref_l1
            };
            let mut no_sub_lt_8x8 = true;

            if is_b && mb_type == 0 {
                buf.mbs[mb_addr].is_direct = true;
                no_sub_lt_8x8 = sps.direct_8x8_inference;
                for sub8 in 0..4usize {
                    let d4 = buf.derive_b_direct_sub8(
                        mb_addr,
                        sub8,
                        sh.direct_spatial,
                        sps.direct_8x8_inference,
                        curr_poc,
                        ref_l0,
                        ref_l1,
                        dpb,
                    );
                    let sx = (sub8 % 2) * 2;
                    let sy = (sub8 / 2) * 2;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let b = (sy + dy) * 4 + sx + dx;
                            let (r0, m0, r1, m1) = d4[dy * 2 + dx];
                            buf.mbs[mb_addr].ref_l0[b] = r0;
                            buf.mbs[mb_addr].mv_l0[b] = m0;
                            buf.mbs[mb_addr].ref_l1[b] = r1;
                            buf.mbs[mb_addr].mv_l1[b] = m1;
                        }
                    }
                }
            } else if (is_p && (mb_type == 3 || mb_type == 4)) || (is_b && mb_type == 22) {
                let mut sub_types = [0u8; 4];
                for st in &mut sub_types {
                    let v = br.read_ue()?;
                    if (is_p && v > 3) || (is_b && v > 12) {
                        return Err(format!("invalid sub_mb_type {v}"));
                    }
                    *st = v as u8;
                }
                let mut sub_dir = [0u8; 4];
                for s in 0..4 {
                    if is_b {
                        if sub_types[s] == 0 {
                            sub_dir[s] = 0;
                            buf.mbs[mb_addr].direct_sub8_mask |= 1 << s;
                            if !sps.direct_8x8_inference {
                                no_sub_lt_8x8 = false;
                            }
                        } else {
                            let (d, parts) = b_sub_mb_partitions(sub_types[s]);
                            sub_dir[s] = d;
                            if parts.len() > 1 {
                                no_sub_lt_8x8 = false;
                            }
                        }
                    } else {
                        sub_dir[s] = 1;
                        if sub_types[s] != 0 {
                            no_sub_lt_8x8 = false;
                        }
                    }
                }
                for s in 0..4 {
                    if (sub_dir[s] & 1) != 0 {
                        let r = if eff_l0 > 1 && !(is_p && mb_type == 4) {
                            read_ref_index(br, (eff_l0 - 1) as u32)? as i8
                        } else {
                            0
                        };
                        let sx = (s % 2) * 2;
                        let sy = (s / 2) * 2;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                buf.mbs[mb_addr].ref_l0[(sy + dy) * 4 + sx + dx] = r;
                            }
                        }
                    }
                }
                if is_b {
                    for s in 0..4 {
                        if (sub_dir[s] & 2) != 0 {
                            let r = if eff_l1 > 1 {
                                read_ref_index(br, (eff_l1 - 1) as u32)? as i8
                            } else {
                                0
                            };
                            let sx = (s % 2) * 2;
                            let sy = (s / 2) * 2;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    buf.mbs[mb_addr].ref_l1[(sy + dy) * 4 + sx + dx] = r;
                                }
                            }
                        }
                    }
                    for s in 0..4 {
                        if sub_types[s] == 0 {
                            let d4 = buf.derive_b_direct_sub8(
                                mb_addr,
                                s,
                                sh.direct_spatial,
                                sps.direct_8x8_inference,
                                curr_poc,
                                ref_l0,
                                ref_l1,
                                dpb,
                            );
                            let sx = (s % 2) * 2;
                            let sy = (s / 2) * 2;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let b = (sy + dy) * 4 + sx + dx;
                                    let (r0, m0, r1, m1) = d4[dy * 2 + dx];
                                    buf.mbs[mb_addr].ref_l0[b] = r0;
                                    buf.mbs[mb_addr].mv_l0[b] = m0;
                                    buf.mbs[mb_addr].ref_l1[b] = r1;
                                    buf.mbs[mb_addr].mv_l1[b] = m1;
                                }
                            }
                        }
                    }
                }
                for list in 0..if is_b { 2usize } else { 1usize } {
                    let bit = 1u8 << list;
                    for s in 0..4 {
                        if (sub_dir[s] & bit) == 0 {
                            continue;
                        }
                        let sx = (s % 2) * 2;
                        let sy = (s / 2) * 2;
                        let parts = if is_b {
                            b_sub_mb_partitions(sub_types[s]).1
                        } else {
                            p_sub_mb_partitions(sub_types[s])
                        };
                        let r = if list == 0 {
                            buf.mbs[mb_addr].ref_l0[sy * 4 + sx]
                        } else {
                            buf.mbs[mb_addr].ref_l1[sy * 4 + sx]
                        };
                        for &(ox, oy, pw, ph) in parts {
                            let bx = sx + ox;
                            let by = sy + oy;
                            let dx = br.read_se()?;
                            let dy = br.read_se()?;
                            let mvp = buf.predict_mv(mb_addr, bx, by, pw, ph, list, r, false);
                            let mv = (mvp.0 + dx, mvp.1 + dy);
                            for yy in 0..ph {
                                for xx in 0..pw {
                                    let bi = (by + yy) * 4 + bx + xx;
                                    if list == 0 {
                                        buf.mbs[mb_addr].mv_l0[bi] = mv;
                                    } else {
                                        buf.mbs[mb_addr].mv_l1[bi] = mv;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let parts = if is_b {
                    b_mb_partitions(mb_type)
                } else {
                    p_mb_partitions(mb_type)
                };
                if parts.is_empty() {
                    return Err(format!("unsupported inter mb_type {mb_type}"));
                }
                for &(bx, by, pw, ph, dir) in parts {
                    if (dir & 1) != 0 {
                        let r = if eff_l0 > 1 {
                            read_ref_index(br, (eff_l0 - 1) as u32)? as i8
                        } else {
                            0
                        };
                        for yy in 0..ph {
                            for xx in 0..pw {
                                buf.mbs[mb_addr].ref_l0[(by + yy) * 4 + bx + xx] = r;
                            }
                        }
                    }
                }
                if is_b {
                    for &(bx, by, pw, ph, dir) in parts {
                        if (dir & 2) != 0 {
                            let r = if eff_l1 > 1 {
                                read_ref_index(br, (eff_l1 - 1) as u32)? as i8
                            } else {
                                0
                            };
                            for yy in 0..ph {
                                for xx in 0..pw {
                                    buf.mbs[mb_addr].ref_l1[(by + yy) * 4 + bx + xx] = r;
                                }
                            }
                        }
                    }
                }
                for list in 0..if is_b { 2usize } else { 1usize } {
                    let bit = 1u8 << list;
                    for &(bx, by, pw, ph, dir) in parts {
                        if (dir & bit) == 0 {
                            continue;
                        }
                        let r = if list == 0 {
                            buf.mbs[mb_addr].ref_l0[by * 4 + bx]
                        } else {
                            buf.mbs[mb_addr].ref_l1[by * 4 + bx]
                        };
                        let dx = br.read_se()?;
                        let dy = br.read_se()?;
                        let mvp = buf.predict_mv(mb_addr, bx, by, pw, ph, list, r, false);
                        let mv = (mvp.0 + dx, mvp.1 + dy);
                        for yy in 0..ph {
                            for xx in 0..pw {
                                let bi = (by + yy) * 4 + bx + xx;
                                if list == 0 {
                                    buf.mbs[mb_addr].mv_l0[bi] = mv;
                                } else {
                                    buf.mbs[mb_addr].mv_l1[bi] = mv;
                                }
                            }
                        }
                    }
                }
            }

            let cbp_code = br.read_ue()? as usize;
            let cbp = *INTER_CODENUM_TO_CBP
                .get(cbp_code)
                .ok_or_else(|| format!("invalid inter CBP codeNum {cbp_code}"))?;
            let cbp_luma = cbp & 0x0F;
            let cbp_chroma = cbp >> 4;
            buf.mbs[mb_addr].cbp_luma = cbp_luma;
            buf.mbs[mb_addr].cbp_chroma = cbp_chroma;

            let use_8x8 = if cbp_luma != 0 && pps.transform_8x8_mode && no_sub_lt_8x8 {
                br.read_bit()? != 0
            } else {
                false
            };
            buf.mbs[mb_addr].transform_8x8 = use_8x8;

            let mut luma_4x4_q = [[0i32; 16]; 16];
            let mut luma_8x8_q = [[0i32; 64]; 4];
            let mut u_dc = [0i32; 4];
            let mut v_dc = [0i32; 4];
            let mut u_ac = [[0i32; 16]; 4];
            let mut v_ac = [[0i32; 16]; 4];

            if cbp != 0 {
                cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
                buf.mbs[mb_addr].qp = cur_qp;
                if use_8x8 {
                    for sub8 in 0..4usize {
                        if (cbp_luma & (1 << sub8)) != 0 {
                            let sx = (sub8 % 2) * 2;
                            let sy = (sub8 / 2) * 2;
                            let mut zz64 = [0i32; 64];
                            for b4 in 0..4usize {
                                let sbx = sx + (b4 & 1);
                                let sby = sy + (b4 >> 1);
                                let nc =
                                    buf.compute_nc_block(mb_addr, sbx, sby, None, false, false);
                                let mut sub_zz = [0i32; 16];
                                let tc = read_cavlc_block(br, nc, &mut sub_zz)?;
                                buf.mbs[mb_addr].nz_luma[sby * 4 + sbx] = tc as u8;
                                for k in 0..16 {
                                    zz64[4 * k + b4] = sub_zz[k];
                                }
                            }
                            for z in 0..64 {
                                luma_8x8_q[sub8][scan8[z]] = zz64[z];
                            }
                        }
                    }
                } else {
                    for (z_idx, &(bx4, by4)) in LUMA_4X4_ZORDER.iter().enumerate() {
                        let sub8 = z_idx / 4;
                        let bi = by4 * 4 + bx4;
                        if (cbp_luma & (1 << sub8)) != 0 {
                            let nc = buf.compute_nc_block(mb_addr, bx4, by4, None, false, false);
                            let mut zz = [0i32; 16];
                            let tc = read_cavlc_block(br, nc, &mut zz)?;
                            buf.mbs[mb_addr].nz_luma[bi] = tc as u8;
                            if tc > 0 {
                                for z in 0..16 {
                                    luma_4x4_q[bi][scan4[z]] = zz[z];
                                }
                            }
                        }
                    }
                }
                let (ud, vd, ua, va) = read_cavlc_chroma(buf, br, cbp_chroma, false)?;
                u_dc = ud;
                v_dc = vd;
                u_ac = ua;
                v_ac = va;
            }

            buf.reconstruct_inter_mb(
                mb_addr,
                use_8x8,
                &luma_4x4_q,
                &luma_8x8_q,
                &u_dc,
                &v_dc,
                &u_ac,
                &v_ac,
                sh,
                sps,
                pps,
                curr_poc,
                ref_l0,
                ref_l1,
                dpb,
            );
        } else {
            return Err(format!("unsupported intra mb_type {mb_type}"));
        }

        buf.mbs[mb_addr].decoded = true;
        mb_addr += 1;
    }

    if buf.mbaff && pending_top_skip {
        let last_pair = (total_mbs.saturating_sub(1)) / 2;
        let f = buf.infer_mbaff_pair_field(last_pair, slice_id);
        buf.mbs[2 * last_pair].is_field = f;
        buf.apply_skip_mb(
            2 * last_pair,
            cur_qp,
            slice_id,
            sh,
            sps,
            pps,
            curr_poc,
            ref_l0,
            ref_l1,
            dpb,
        );
    }
    Ok(())
}

fn build_intra16_pred(
    recon_y: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mode: u32,
    slice_top: usize,
) -> [u8; 256] {
    let bx = mbx * 16;
    let by = mby * 16;
    let mut pred = [128u8; 256];
    match mode {
        0 => {
            if mby > slice_top {
                let trow = (by - 1).min(h - 1) * w;
                for dy in 0..16 {
                    for dx in 0..16 {
                        pred[dy * 16 + dx] = recon_y[trow + (bx + dx).min(w - 1)];
                    }
                }
            }
        }
        1 => {
            if mbx > 0 {
                for dy in 0..16 {
                    let lv = recon_y[(by + dy).min(h - 1) * w + (bx - 1)];
                    pred[dy * 16..dy * 16 + 16].fill(lv);
                }
            }
        }
        3 => {
            if mbx > 0 && mby > slice_top {
                return build_intra16_plane_pred(recon_y, w, h, mbx, mby);
            }
        }
        _ => {
            let mut sum = 0u32;
            let mut cnt = 0u32;
            if mby > slice_top {
                let trow = (by - 1).min(h - 1) * w;
                for dx in 0..16 {
                    sum += u32::from(recon_y[trow + (bx + dx).min(w - 1)]);
                }
                cnt += 16;
            }
            if mbx > 0 {
                for dy in 0..16 {
                    sum += u32::from(recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
                }
                cnt += 16;
            }
            let dc = if cnt == 32 {
                ((sum + 16) >> 5) as u8
            } else if cnt == 16 {
                ((sum + 8) >> 4) as u8
            } else {
                128
            };
            pred.fill(dc);
        }
    }
    pred
}

fn split_annexb_nals(data: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        let sc = if data[i..].starts_with(&[0, 0, 0, 1]) {
            4
        } else if data[i..].starts_with(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let start = i + sc;
        let mut end = data.len();
        let mut j = start;
        while j + 3 <= data.len() {
            if data[j..].starts_with(&[0, 0, 0, 1]) || data[j..].starts_with(&[0, 0, 1]) {
                end = j;
                break;
            }
            j += 1;
        }
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if end > start {
            out.try_reserve(1).map_err(|_| "Cannot allocate AVC framing index")?;
            out.push(&data[start..end]);
        }
        i = end;
    }
    Ok(out)
}

pub struct BaselineH264Decoder {
    width: usize,
    height: usize,
    nal_length_size: usize,
    sps_list: Vec<Option<SpsData>>,
    pps_list: Vec<Option<PpsData>>,
    active_sps_id: usize,
    dpb: Vec<RefPic>,
    next_pic_id: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: i32,
    prev_frame_num_offset: i32,
    pending_field_frame: Option<(i32, bool, Vec<u8>, Vec<u8>, Vec<u8>, bool)>,
}

impl BaselineH264Decoder {
    /// Parameter arrays and the maximum permitted picture-order cycle entries.
    pub fn parameter_bytes() -> u64 {
        (32 * (std::mem::size_of::<Option<SpsData>>() + 256 * std::mem::size_of::<i32>())
            + 256 * std::mem::size_of::<Option<PpsData>>()) as u64
    }

    pub fn resident_bytes(&self) -> u64 {
        let mut bytes = Self::parameter_bytes() + (self.dpb.capacity() * std::mem::size_of::<RefPic>()) as u64;
        for pic in &self.dpb {
            bytes += (pic.y.capacity() + pic.u.capacity() + pic.v.capacity()
                + pic.col_grid.capacity() * std::mem::size_of::<ColSubBlock>()) as u64;
        }
        if let Some((_, _, y, u, v, _)) = &self.pending_field_frame {
            bytes += (y.capacity() + u.capacity() + v.capacity()) as u64;
        }
        bytes
    }

    /// Return the VUI colour metadata signalled by the active SPS:
    /// `(colour_primaries, transfer_characteristics, matrix_coefficients, full_range)`.
    pub fn active_color(&self) -> (Option<u8>, Option<u8>, Option<u8>, bool) {
        if let Some(Some(sps)) = self.sps_list.get(self.active_sps_id) {
            return (
                sps.color_primaries,
                sps.transfer_characteristics,
                sps.matrix_coefficients,
                sps.full_range,
            );
        }
        if let Some(sps) = self.sps_list.iter().flatten().next() {
            return (
                sps.color_primaries,
                sps.transfer_characteristics,
                sps.matrix_coefficients,
                sps.full_range,
            );
        }
        (None, None, None, false)
    }

    /// Called before constructing the first picture workspace, including
    /// replacement parameter sets carried in-band by avc3 and Annex B.
    pub fn decode_admitted(
        &mut self,
        sample: &[u8],
        annex_b: bool,
        mut admit: impl FnMut(u64) -> Result<(), String>,
    ) -> Result<(DecodedYuvFrame, i32, bool, bool), String> {
        let ls = self.nal_length_size;
        let mut at = 0usize;
        let mut count = 0usize;
        if !annex_b {
            while let Some(size) = sample.get(at..at + ls) {
                let len = size.iter().fold(0usize, |n, b| (n << 8) | usize::from(*b));
                if len == 0 || len > sample.len() - at - ls { break; }
                count += 1;
                at += ls + len;
            }
        }
        if at != sample.len() {
            count += sample.windows(3).filter(|b| *b == [0, 0, 1]).count();
        }
        // The framing list, slice and SEI views and unescaped slice data
        // coexist with the decoded reference pictures.
        let scratch = (count.max(4) as u64).saturating_mul(6 * std::mem::size_of::<&[u8]>() as u64)
            .saturating_add((sample.len() as u64).saturating_mul(2))
            .saturating_add(16 * 1024);
        let base = self.resident_bytes().saturating_add(scratch);
        admit(base)?;
        let nals = if annex_b { split_annexb_nals(sample)? } else { self.sample_nals(sample)? };
        for &nal in &nals {
            if nal.first().is_some_and(|v| matches!(v & 31, 7 | 8)) {
                self.ingest_param_nal(nal)?;
            }
        }
        let blocks = self.sps_list.iter().flatten().map(|s| s.mb_w * s.frame_mb_h)
            .max().ok_or("No AVC sequence parameters")?;
        // Current/paired fields, cropped output, motion grid, deblocking
        // metadata, temporary copies and the display conversion. Measure DPB
        // separately so long movies do not reserve a frame for every sample.
        let block_bytes = 2 * (std::mem::size_of::<MbSlot>() + std::mem::size_of::<DecodedMbDeblock>()
            + 16 * std::mem::size_of::<ColSubBlock>()) + 12 * 256;
        admit(base.saturating_add((blocks as u64).saturating_mul(block_bytes as u64)))?;
        self.dpb.try_reserve_exact(2).map_err(|_| "Cannot allocate AVC reference index")?;
        let (frame, poc, idr) = self.decode_nal_list(&nals)?;
        Ok((frame, poc, idr, self.pending_field_frame.is_some()))
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn is_interlaced_sps(&self) -> bool {
        self.sps_list
            .get(self.active_sps_id)
            .and_then(|s| s.as_ref())
            .is_some_and(|sps| !sps.frame_mbs_only)
            || self
                .sps_list
                .iter()
                .flatten()
                .any(|sps| !sps.frame_mbs_only)
    }

    fn empty() -> Result<Self, String> {
        Ok(Self {
            width: 0,
            height: 0,
            nal_length_size: 4,
            sps_list: picture_array(None, 32)?,
            pps_list: picture_array(None, 256)?,
            active_sps_id: 0,
            dpb: Vec::new(),
            next_pic_id: 1,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            pending_field_frame: None,
        })
    }

    fn ingest_param_nal(&mut self, nal: &[u8]) -> Result<(), String> {
        if nal.is_empty() {
            return Ok(());
        }
        match nal[0] & 0x1F {
            7 => {
                let rbsp = ebsp_to_rbsp(nal)?;
                let sps = parse_sps_rbsp(&rbsp)?;
                let sps_id = sps.sps_id;
                self.width = sps.width;
                self.height = sps.height;
                self.active_sps_id = sps_id;
                self.sps_list[sps_id] = Some(sps);
            }
            8 => {
                let rbsp = ebsp_to_rbsp(nal)?;
                let pps = parse_pps_rbsp(&rbsp, &self.sps_list)?;
                let pps_id = pps.pps_id;
                self.pps_list[pps_id] = Some(pps);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn from_annexb(data: &[u8]) -> Result<Self, String> {
        let mut dec = Self::empty()?;
        for nal in split_annexb_nals(data)? {
            if matches!(nal[0] & 0x1F, 7 | 8) {
                dec.ingest_param_nal(nal)?;
            }
        }
        if dec.width == 0 || dec.height == 0 {
            return Err("no H.264 SPS found in Annex-B stream".into());
        }
        Ok(dec)
    }

    pub fn from_avcc(avcc: &[u8]) -> Result<Self, String> {
        if avcc.starts_with(&[0, 0, 0, 1]) || avcc.starts_with(&[0, 0, 1]) {
            return Self::from_annexb(avcc);
        }
        if avcc.len() < 7 {
            return Err("avcc too short".into());
        }
        let mut dec = Self::empty()?;
        dec.nal_length_size = usize::from(avcc[4] & 0x03) + 1;
        let num_sps = usize::from(avcc[5] & 0x1F);
        let mut pos = 6usize;
        for _ in 0..num_sps {
            if pos + 2 > avcc.len() {
                return Err("avcc sps header truncated".into());
            }
            let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
            pos += 2;
            if pos + len > avcc.len() {
                return Err("avcc sps truncated".into());
            }
            dec.ingest_param_nal(&avcc[pos..pos + len])?;
            pos += len;
        }
        if pos < avcc.len() {
            let num_pps = usize::from(avcc[pos]);
            pos += 1;
            for _ in 0..num_pps {
                if pos + 2 > avcc.len() {
                    break;
                }
                let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
                pos += 2;
                if pos + len > avcc.len() {
                    break;
                }
                dec.ingest_param_nal(&avcc[pos..pos + len])?;
                pos += len;
            }
        }
        if dec.width == 0 || dec.height == 0 {
            return Err("avcc contains no valid SPS".into());
        }
        Ok(dec)
    }

    fn compute_poc(&mut self, sh: &SliceHeader, sps: &SpsData) -> (i32, i32, i32) {
        let max_fn = 1i32 << sps.frame_num_bits;
        let has_mmco5 = sh.mmco.iter().any(|m| matches!(m, MmcoOp::ClearAll));
        if sh.is_idr {
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
        }
        let (top_poc, bottom_poc) = match sps.poc_type {
            0 => {
                let max_lsb = 1i32 << sps.poc_lsb_bits;
                let lsb = sh.poc_lsb as i32;
                let msb = if lsb < self.prev_poc_lsb && (self.prev_poc_lsb - lsb) >= (max_lsb / 2) {
                    self.prev_poc_msb + max_lsb
                } else if lsb > self.prev_poc_lsb && (lsb - self.prev_poc_lsb) > (max_lsb / 2) {
                    self.prev_poc_msb - max_lsb
                } else {
                    self.prev_poc_msb
                };
                let tp = msb + lsb;
                let bp = if sh.field_pic {
                    tp
                } else {
                    tp + sh.delta_poc_bottom
                };
                if sh.nal_ref_idc != 0 {
                    if has_mmco5 {
                        self.prev_poc_msb = 0;
                        self.prev_poc_lsb = if sh.field_pic && sh.bottom_field { 0 } else { tp };
                    } else {
                        self.prev_poc_msb = msb;
                        self.prev_poc_lsb = lsb;
                    }
                }
                (tp, bp)
            }
            1 => {
                let fn_off = if sh.is_idr {
                    0
                } else if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset + max_fn
                } else {
                    self.prev_frame_num_offset
                };
                let cycle_len = sps.poc_cycle_offsets.len() as i32;
                let mut abs_fn = if cycle_len != 0 {
                    fn_off + sh.frame_num
                } else {
                    0
                };
                if sh.nal_ref_idc == 0 && abs_fn > 0 {
                    abs_fn -= 1;
                }
                let expected = if abs_fn > 0 && cycle_len > 0 {
                    let per_cycle: i32 = sps.poc_cycle_offsets.iter().sum();
                    let cyc = (abs_fn - 1) / cycle_len;
                    let rem = ((abs_fn - 1) % cycle_len) as usize;
                    cyc * per_cycle + sps.poc_cycle_offsets[..=rem].iter().sum::<i32>()
                } else {
                    0
                } + if sh.nal_ref_idc == 0 {
                    sps.offset_for_non_ref_pic
                } else {
                    0
                };
                let tp = expected + sh.delta_poc[0];
                let bp = tp + sps.offset_for_top_to_bottom_field + sh.delta_poc[1];
                self.prev_frame_num = if has_mmco5 { 0 } else { sh.frame_num };
                self.prev_frame_num_offset = if has_mmco5 { 0 } else { fn_off };
                if sh.field_pic {
                    if sh.bottom_field {
                        (bp, bp)
                    } else {
                        (tp, tp)
                    }
                } else {
                    (tp, bp)
                }
            }
            _ => {
                let fn_off = if sh.is_idr {
                    0
                } else if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset + max_fn
                } else {
                    self.prev_frame_num_offset
                };
                let temp = if sh.is_idr {
                    0
                } else if sh.nal_ref_idc == 0 {
                    2 * (fn_off + sh.frame_num) - 1
                } else {
                    2 * (fn_off + sh.frame_num)
                };
                self.prev_frame_num = if has_mmco5 { 0 } else { sh.frame_num };
                self.prev_frame_num_offset = if has_mmco5 { 0 } else { fn_off };
                (temp, temp)
            }
        };
        let poc = if sh.field_pic {
            if sh.bottom_field { bottom_poc } else { top_poc }
        } else {
            top_poc.min(bottom_poc)
        };
        (poc, top_poc, bottom_poc)
    }

    fn build_ref_lists(&self, sh: &SliceHeader, sps: &SpsData, curr_poc: i32) -> (Vec<usize>, Vec<usize>) {
        if sh.slice_type == 2 || self.dpb.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let max_fn = 1i32 << sps.frame_num_bits;
        let pic_num_of = |p: &RefPic| -> i32 {
            if p.frame_num > sh.frame_num {
                p.frame_num - max_fn
            } else {
                p.frame_num
            }
        };

        let mut short_indices: Vec<usize> = self
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, p)| p.long_term_idx.is_none())
            .map(|(i, _)| i)
            .collect();
        let mut long_indices: Vec<usize> = self
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, p)| p.long_term_idx.is_some())
            .map(|(i, _)| i)
            .collect();
        long_indices.sort_by_key(|&i| self.dpb[i].long_term_idx.unwrap_or(0));

        let interleave_fields = |frames: &[usize]| -> Vec<usize> {
            let curr_par = usize::from(sh.bottom_field);
            let opp_par = 1 - curr_par;
            let has_par = |p: &RefPic, par: usize| {
                if par == 0 { p.has_top_field } else { p.has_bottom_field }
            };
            let same: Vec<usize> = frames
                .iter()
                .copied()
                .filter(|&i| has_par(&self.dpb[i], curr_par))
                .map(|i| (i << 1) | curr_par)
                .collect();
            let opp: Vec<usize> = frames
                .iter()
                .copied()
                .filter(|&i| has_par(&self.dpb[i], opp_par))
                .map(|i| (i << 1) | opp_par)
                .collect();
            let mut out = Vec::with_capacity(same.len() + opp.len());
            let common = same.len().min(opp.len());
            for k in 0..common {
                out.push(same[k]);
                out.push(opp[k]);
            }
            out.extend_from_slice(&same[common..]);
            out.extend_from_slice(&opp[common..]);
            out
        };

        let mut l0 = Vec::new();
        let mut l1 = Vec::new();
        if sh.slice_type == 0 {
            short_indices.sort_by(|&a, &b| pic_num_of(&self.dpb[b]).cmp(&pic_num_of(&self.dpb[a])));
            if sh.field_pic {
                l0.extend(interleave_fields(&short_indices));
                l0.extend(interleave_fields(&long_indices));
            } else {
                l0.extend_from_slice(&short_indices);
                l0.extend_from_slice(&long_indices);
            }
        } else {
            let mut before: Vec<usize> = short_indices
                .iter()
                .copied()
                .filter(|&i| self.dpb[i].poc < curr_poc)
                .collect();
            let mut after: Vec<usize> = short_indices
                .iter()
                .copied()
                .filter(|&i| self.dpb[i].poc >= curr_poc)
                .collect();
            before.sort_by(|&a, &b| self.dpb[b].poc.cmp(&self.dpb[a].poc));
            after.sort_by(|&a, &b| self.dpb[a].poc.cmp(&self.dpb[b].poc));
            if sh.field_pic {
                let mut short0 = before;
                short0.extend_from_slice(&after);
                l0.extend(interleave_fields(&short0));
                l0.extend(interleave_fields(&long_indices));
            } else {
                l0.extend_from_slice(&before);
                l0.extend_from_slice(&after);
                l0.extend_from_slice(&long_indices);
            }

            let mut after1: Vec<usize> = short_indices
                .iter()
                .copied()
                .filter(|&i| self.dpb[i].poc > curr_poc)
                .collect();
            let mut before1: Vec<usize> = short_indices
                .iter()
                .copied()
                .filter(|&i| self.dpb[i].poc <= curr_poc)
                .collect();
            after1.sort_by(|&a, &b| self.dpb[a].poc.cmp(&self.dpb[b].poc));
            before1.sort_by(|&a, &b| self.dpb[b].poc.cmp(&self.dpb[a].poc));
            if sh.field_pic {
                let mut short1 = after1;
                short1.extend_from_slice(&before1);
                l1.extend(interleave_fields(&short1));
                l1.extend(interleave_fields(&long_indices));
            } else {
                l1.extend_from_slice(&after1);
                l1.extend_from_slice(&before1);
                l1.extend_from_slice(&long_indices);
            }
            if l1.len() > 1 && l1 == l0 {
                l1.swap(0, 1);
            }
        }

        let apply_rplm = |list: &mut Vec<usize>, ops: &[RplmOp], active: usize| {
            if list.is_empty() {
                return;
            }
            while list.len() < active {
                let fill = list[0];
                list.push(fill);
            }
            if sh.field_pic {
                let curr_par = usize::from(sh.bottom_field);
                let max_pic_num = 2 * max_fn;
                let curr_pic_num = 2 * sh.frame_num + 1;
                let mut pred_pn = curr_pic_num;
                let mut ref_idx = 0usize;
                let find_short_field = |target: i32| -> Option<usize> {
                    for (di, p) in self.dpb.iter().enumerate() {
                        if p.long_term_idx.is_some() {
                            continue;
                        }
                        let fw = pic_num_of(p);
                        for f_par in 0..2usize {
                            let present = if f_par == 0 { p.has_top_field } else { p.has_bottom_field };
                            if !present {
                                continue;
                            }
                            let fpn = 2 * fw + i32::from(f_par == curr_par);
                            if fpn == target {
                                return Some((di << 1) | f_par);
                            }
                        }
                    }
                    None
                };
                for &op in ops {
                    if ref_idx >= active {
                        break;
                    }
                    let found = match op {
                        RplmOp::SubDiff(d) => {
                            let pn = (pred_pn - (d as i32)).rem_euclid(max_pic_num);
                            pred_pn = pn;
                            let target = if pn > curr_pic_num { pn - max_pic_num } else { pn };
                            find_short_field(target)
                        }
                        RplmOp::AddDiff(d) => {
                            let pn = (pred_pn + (d as i32)).rem_euclid(max_pic_num);
                            pred_pn = pn;
                            let target = if pn > curr_pic_num { pn - max_pic_num } else { pn };
                            find_short_field(target)
                        }
                        RplmOp::LongTerm(lt_field) => {
                            let lt_idx = lt_field >> 1;
                            let f_par = if (lt_field & 1) == 0 { curr_par } else { 1 - curr_par };
                            self.dpb
                                .iter()
                                .position(|p| {
                                    p.long_term_idx == Some(lt_idx)
                                        && if f_par == 0 { p.has_top_field } else { p.has_bottom_field }
                                })
                                .map(|di| (di << 1) | f_par)
                        }
                    };
                    if let Some(entry) = found {
                        list.insert(ref_idx, entry);
                        let mut k = ref_idx + 1;
                        while k < list.len() {
                            if list[k] == entry {
                                list.remove(k);
                                break;
                            }
                            k += 1;
                        }
                        ref_idx += 1;
                    }
                }
                list.truncate(active);
                return;
            }
            let mut pred_pn = sh.frame_num;
            let mut ref_idx = 0usize;
            for &op in ops {
                if ref_idx >= active {
                    break;
                }
                let found = match op {
                    RplmOp::SubDiff(d) => {
                        let mut pn = pred_pn - (d as i32);
                        if pn < 0 {
                            pn += max_fn;
                        }
                        pred_pn = pn;
                        let target = if pn > sh.frame_num { pn - max_fn } else { pn };
                        self.dpb
                            .iter()
                            .position(|p| p.long_term_idx.is_none() && pic_num_of(p) == target)
                    }
                    RplmOp::AddDiff(d) => {
                        let mut pn = pred_pn + (d as i32);
                        if pn >= max_fn {
                            pn -= max_fn;
                        }
                        pred_pn = pn;
                        let target = if pn > sh.frame_num { pn - max_fn } else { pn };
                        self.dpb
                            .iter()
                            .position(|p| p.long_term_idx.is_none() && pic_num_of(p) == target)
                    }
                    RplmOp::LongTerm(lt) => self
                        .dpb
                        .iter()
                        .position(|p| p.long_term_idx == Some(lt)),
                };
                if let Some(dpb_idx) = found {
                    list.insert(ref_idx, dpb_idx);
                    let mut k = ref_idx + 1;
                    while k < list.len() {
                        if list[k] == dpb_idx {
                            list.remove(k);
                            break;
                        }
                        k += 1;
                    }
                    ref_idx += 1;
                }
            }
            list.truncate(active);
        };

        apply_rplm(&mut l0, &sh.rplm_l0, sh.num_ref_l0);
        if sh.slice_type == 1 {
            apply_rplm(&mut l1, &sh.rplm_l1, sh.num_ref_l1);
        }
        (l0, l1)
    }

    fn deblock_picture(&self, buf: &mut PicWorkBuf) -> Result<(), String> {
        let mut infos = Vec::new();
        infos.try_reserve_exact(buf.mbs.len()).map_err(|_| "Cannot allocate AVC deblocking index")?;
        for slot in &buf.mbs {
            let mut nz_mask = 0u16;
            for (i, &nz) in slot.nz_luma.iter().enumerate() {
                if nz != 0 {
                    nz_mask |= 1 << i;
                }
            }
            if slot.transform_8x8 {
                for sub8 in 0..4usize {
                    let sx = (sub8 % 2) * 2;
                    let sy = (sub8 / 2) * 2;
                    let quad_mask = (3u16 << (sy * 4 + sx)) | (3u16 << ((sy + 1) * 4 + sx));
                    if (nz_mask & quad_mask) != 0 {
                        nz_mask |= quad_mask;
                    }
                }
            }
            let mut mv0 = [(0i16, 0i16); 16];
            let mut mv1 = [(0i16, 0i16); 16];
            for i in 0..16 {
                mv0[i] = (
                    slot.mv_l0[i].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    slot.mv_l0[i].1.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                );
                mv1[i] = (
                    slot.mv_l1[i].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    slot.mv_l1[i].1.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                );
            }
            infos.push(DecodedMbDeblock {
                is_intra: slot.is_intra,
                is_field: slot.is_field,
                qp: slot.qp,
                chroma_qp_offset_u: slot.chroma_qp_off_u,
                chroma_qp_offset_v: slot.chroma_qp_off_v,
                disable_deblock: slot.deblock_idc,
                alpha_offset: slot.alpha_off,
                beta_offset: slot.beta_off,
                slice_id: slot.slice_id,
                transform_8x8: slot.transform_8x8,
                nz_luma_mask: nz_mask,
                mv_l0: mv0,
                ref_id_l0: slot.ref_id_l0,
                mv_l1: mv1,
                ref_id_l1: slot.ref_id_l1,
            });
        }
        if buf.field_pic {
            let fh = buf.coded_h / 2;
            let cw = buf.coded_w / 2;
            let fch = fh / 2;
            let par = usize::from(buf.bottom_field);
            let mut fy = picture_array(128u8, buf.coded_w * fh)?;
            let mut fu = picture_array(128u8, cw * fch)?;
            let mut fv = picture_array(128u8, cw * fch)?;
            for r in 0..fh {
                let src = (2 * r + par) * buf.coded_w;
                fy[r * buf.coded_w..(r + 1) * buf.coded_w]
                    .copy_from_slice(&buf.y[src..src + buf.coded_w]);
            }
            for r in 0..fch {
                let src = (2 * r + par) * cw;
                fu[r * cw..(r + 1) * cw].copy_from_slice(&buf.u[src..src + cw]);
                fv[r * cw..(r + 1) * cw].copy_from_slice(&buf.v[src..src + cw]);
            }
            deblock_decoded_picture(&mut fy, &mut fu, &mut fv, buf.coded_w, fh, &infos, false, true);
            for r in 0..fh {
                let dst = (2 * r + par) * buf.coded_w;
                buf.y[dst..dst + buf.coded_w]
                    .copy_from_slice(&fy[r * buf.coded_w..(r + 1) * buf.coded_w]);
            }
            for r in 0..fch {
                let dst = (2 * r + par) * cw;
                buf.u[dst..dst + cw].copy_from_slice(&fu[r * cw..(r + 1) * cw]);
                buf.v[dst..dst + cw].copy_from_slice(&fv[r * cw..(r + 1) * cw]);
            }
        } else {
            deblock_decoded_picture(
                &mut buf.y,
                &mut buf.u,
                &mut buf.v,
                buf.coded_w,
                buf.coded_h,
                &infos,
                buf.mbaff,
                false,
            );
        }
        Ok(())
    }

    fn build_col_grid(&self, buf: &PicWorkBuf) -> Result<Vec<ColSubBlock>, String> {
        let w4 = buf.mb_w * 4;
        let h4 = buf.coded_h / 4;
        let mut grid = picture_array(ColSubBlock::default(), w4 * h4)?;
        for (mb_addr, slot) in buf.mbs.iter().enumerate() {
            for by4 in 0..4usize {
                for bx4 in 0..4usize {
                    let b = by4 * 4 + bx4;
                    let cs = ColSubBlock {
                        is_intra: slot.is_intra,
                        ref_idx_l0: if buf.mbaff && slot.is_field && slot.ref_l0[b] >= 0 {
                            slot.ref_l0[b] >> 1
                        } else {
                            slot.ref_l0[b]
                        },
                        ref_id_l0: slot.ref_id_l0[b],
                        mv_l0: (
                            slot.mv_l0[b].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            (if buf.mbaff && slot.is_field {
                                slot.mv_l0[b].1 * 2
                            } else {
                                slot.mv_l0[b].1
                            })
                            .clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        ),
                        ref_idx_l1: if buf.mbaff && slot.is_field && slot.ref_l1[b] >= 0 {
                            slot.ref_l1[b] >> 1
                        } else {
                            slot.ref_l1[b]
                        },
                        ref_id_l1: slot.ref_id_l1[b],
                        mv_l1: (
                            slot.mv_l1[b].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            (if buf.mbaff && slot.is_field {
                                slot.mv_l1[b].1 * 2
                            } else {
                                slot.mv_l1[b].1
                            })
                            .clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        ),
                    };
                    let (fx, fy, _) = buf.luma_subblock_origin(mb_addr, bx4, by4);
                    let gx = (fx as usize / 4).min(w4.saturating_sub(1));
                    let gy = if buf.field_pic {
                        ((fy as usize / 4) * 2 + usize::from(buf.bottom_field))
                            .min(h4.saturating_sub(1))
                    } else {
                        (fy as usize / 4).min(h4.saturating_sub(1))
                    };
                    grid[gy * w4 + gx] = cs;
                }
            }
        }
        Ok(grid)
    }

    fn store_in_dpb(
        &mut self,
        sh: &SliceHeader,
        sps: &SpsData,
        poc: i32,
        top_poc: i32,
        bottom_poc: i32,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        col_grid: Vec<ColSubBlock>,
    ) {
        if sh.nal_ref_idc == 0 {
            return;
        }
        let pic_id = self.next_pic_id;
        self.next_pic_id = self.next_pic_id.wrapping_add(1).max(1);
        let max_fn = 1i32 << sps.frame_num_bits;
        let pic_num_of = |fn_v: i32| -> i32 {
            if fn_v > sh.frame_num {
                fn_v - max_fn
            } else {
                fn_v
            }
        };

        if sh.is_idr {
            self.dpb.clear();
            self.dpb.push(RefPic {
                pic_id,
                frame_num: sh.frame_num,
                long_term_idx: if sh.long_term_idr { Some(0) } else { None },
                poc,
                top_poc,
                bottom_poc,
                has_top_field: !sh.field_pic || !sh.bottom_field,
                has_bottom_field: !sh.field_pic || sh.bottom_field,
                y,
                u,
                v,
                col_grid,
            });
            return;
        }

        if sh.field_pic {
            let coded_w = sps.mb_w * 16;
            let coded_h = sps.frame_mb_h * 16;
            let cw = coded_w / 2;
            let fh = coded_h / 2;
            let fch = fh / 2;
            let par = usize::from(sh.bottom_field);
            if let Some(last) = self.dpb.last_mut() {
                let complements = last.frame_num == sh.frame_num
                    && ((sh.bottom_field && !last.has_bottom_field)
                        || (!sh.bottom_field && !last.has_top_field));
                if complements && last.y.len() == y.len() {
                    for r in 0..fh {
                        let off = (2 * r + par) * coded_w;
                        last.y[off..off + coded_w].copy_from_slice(&y[off..off + coded_w]);
                    }
                    for r in 0..fch {
                        let off = (2 * r + par) * cw;
                        last.u[off..off + cw].copy_from_slice(&u[off..off + cw]);
                        last.v[off..off + cw].copy_from_slice(&v[off..off + cw]);
                    }
                    let w4 = sps.mb_w * 4;
                    let h4 = coded_h / 4;
                    for gy in 0..h4 {
                        if (gy & 1) == par && (gy + 1) * w4 <= last.col_grid.len() && (gy + 1) * w4 <= col_grid.len() {
                            last.col_grid[gy * w4..(gy + 1) * w4]
                                .copy_from_slice(&col_grid[gy * w4..(gy + 1) * w4]);
                        }
                    }
                    if sh.bottom_field {
                        last.bottom_poc = bottom_poc;
                        last.has_bottom_field = true;
                    } else {
                        last.top_poc = top_poc;
                        last.has_top_field = true;
                    }
                    last.poc = last.top_poc.min(last.bottom_poc);
                    return;
                }
            }
        }

        let mut curr_lt: Option<u32> = None;
        if !sh.mmco.is_empty() {
            for &op in &sh.mmco {
                match op {
                    MmcoOp::UnmarkShort(diff_m1) => {
                        let target = sh.frame_num - (diff_m1 as i32 + 1);
                        self.dpb.retain(|p| {
                            !(p.long_term_idx.is_none() && pic_num_of(p.frame_num) == target)
                        });
                    }
                    MmcoOp::UnmarkLong(lt) => {
                        self.dpb.retain(|p| p.long_term_idx != Some(lt));
                    }
                    MmcoOp::AssignLong { diff_minus1, lt_idx } => {
                        self.dpb.retain(|p| p.long_term_idx != Some(lt_idx));
                        let target = sh.frame_num - (diff_minus1 as i32 + 1);
                        if let Some(p) = self.dpb.iter_mut().find(|p| {
                            p.long_term_idx.is_none() && pic_num_of(p.frame_num) == target
                        }) {
                            p.long_term_idx = Some(lt_idx);
                        }
                    }
                    MmcoOp::MaxLongIdxPlus1(max_p1) => {
                        self.dpb.retain(|p| match p.long_term_idx {
                            Some(lt) => lt < max_p1,
                            None => true,
                        });
                    }
                    MmcoOp::ClearAll => {
                        self.dpb.clear();
                    }
                    MmcoOp::CurrentToLong(lt) => {
                        self.dpb.retain(|p| p.long_term_idx != Some(lt));
                        curr_lt = Some(lt);
                    }
                }
            }
        } else {
            let max_refs = sps.max_num_ref_frames.max(1);
            if self.dpb.len() >= max_refs {
                if let Some((rm_idx, _)) = self
                    .dpb
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.long_term_idx.is_none())
                    .min_by_key(|(_, p)| pic_num_of(p.frame_num))
                {
                    self.dpb.remove(rm_idx);
                } else {
                    self.dpb.remove(0);
                }
            }
        }

        self.dpb.push(RefPic {
            pic_id,
            frame_num: sh.frame_num,
            long_term_idx: curr_lt,
            poc,
            top_poc,
            bottom_poc,
            has_top_field: !sh.field_pic || !sh.bottom_field,
            has_bottom_field: !sh.field_pic || sh.bottom_field,
            y,
            u,
            v,
            col_grid,
        });
    }

    fn crop_frame(&self, sps: &SpsData, y: &[u8], u: &[u8], v: &[u8]) -> Result<DecodedYuvFrame, String> {
        let coded_w = sps.mb_w * 16;
        let coded_h = sps.frame_mb_h * 16;
        if sps.crop_x == 0 && sps.crop_y == 0 && sps.width == coded_w && sps.height == coded_h {
            return Ok(DecodedYuvFrame {
                width: sps.width,
                height: sps.height,
                y: copy_plane(y)?,
                u: copy_plane(u)?,
                v: copy_plane(v)?,
                field_order: H264FieldOrder::Unknown,
            });
        }
        let w = sps.width;
        let h = sps.height;
        let cw = w / 2;
        let ch = h / 2;
        let coded_cw = coded_w / 2;
        let cx0 = sps.crop_x / 2;
        let cy0 = sps.crop_y / 2;
        let mut out_y = picture_array(128u8, w * h)?;
        let mut out_u = picture_array(128u8, cw * ch)?;
        let mut out_v = picture_array(128u8, cw * ch)?;
        for r in 0..h {
            let src = (sps.crop_y + r) * coded_w + sps.crop_x;
            out_y[r * w..(r + 1) * w].copy_from_slice(&y[src..src + w]);
        }
        for r in 0..ch {
            let src = (cy0 + r) * coded_cw + cx0;
            out_u[r * cw..(r + 1) * cw].copy_from_slice(&u[src..src + cw]);
            out_v[r * cw..(r + 1) * cw].copy_from_slice(&v[src..src + cw]);
        }
        Ok(DecodedYuvFrame {
            width: w,
            height: h,
            y: out_y,
            u: out_u,
            v: out_v,
            field_order: H264FieldOrder::Unknown,
        })
    }

    fn decode_nal_list_impl(
        &mut self,
        nals: &[&[u8]],
        materialize: bool,
    ) -> Result<(Option<DecodedYuvFrame>, i32, bool), String> {
        let mut slice_nals = Vec::new();
        let mut sei_nals = Vec::new();
        for &nal in nals {
            if nal.is_empty() {
                continue;
            }
            let nt = nal[0] & 0x1F;
            match nt {
                7 | 8 => self.ingest_param_nal(nal)?,
                6 => {
                    sei_nals
                        .try_reserve(1)
                        .map_err(|_| "Cannot allocate AVC supplemental unit index")?;
                    sei_nals.push(nal);
                }
                1 | 5 => {
                    slice_nals.try_reserve(1).map_err(|_| "Cannot allocate AVC slice index")?;
                    slice_nals.push(nal);
                }
                _ => {}
            }
        }
        if slice_nals.is_empty() {
            return Err("no slice NAL in H.264 sample".into());
        }

        let mut work_buf: Option<PicWorkBuf> = None;
        let mut last_sh: Option<SliceHeader> = None;
        let mut last_sps_id = self.active_sps_id;
        let mut curr_poc = 0i32;
        let mut top_poc = 0i32;
        let mut bottom_poc = 0i32;
        let mut slice_id = 0u32;
        let mut two_fields_in_sample = false;
        let mut first_field_poc = 0i32;
        let mut first_field_idr = false;
        let mut first_field_bottom = false;

        for nal in slice_nals {
            let is_idr = (nal[0] & 0x1F) == 5;
            let nal_ref_idc = nal[0] >> 5;
            let rbsp = ebsp_to_rbsp(nal)?;
            let (sh, mut br) =
                match parse_slice_header(&rbsp, is_idr, nal_ref_idc, &self.pps_list, &self.sps_list)
                {
                    Ok(v) => v,
                    Err(e) if e == "redundant slice skipped" => continue,
                    Err(e) => return Err(e),
                };
            let pps = self.pps_list[sh.pps_id]
                .as_ref()
                .ok_or("missing active PPS")?
                .clone();
            let sps = self.sps_list[pps.sps_id]
                .as_ref()
                .ok_or("missing active SPS")?
                .clone();
            last_sps_id = sps.sps_id;
            self.width = sps.width;
            self.height = sps.height;

            // If this slice starts a second opposite-parity PAFF field in the same sample, finalize the first field.
            let is_new_field = work_buf.as_ref().is_some_and(|b| {
                b.field_pic && sh.field_pic && b.bottom_field != sh.bottom_field
            });
            if is_new_field {
                if let (Some(mut b0), Some(sh0)) = (work_buf.take(), last_sh.take()) {
                    two_fields_in_sample = true;
                    first_field_poc = curr_poc;
                    first_field_idr = sh0.is_idr;
                    first_field_bottom = b0.bottom_field;
                    self.deblock_picture(&mut b0)?;
                    let cg0 = self.build_col_grid(&b0)?;
                    let y_copy = copy_plane(&b0.y)?;
                    let u_copy = copy_plane(&b0.u)?;
                    let v_copy = copy_plane(&b0.v)?;
                    self.store_in_dpb(
                        &sh0, &sps, curr_poc, top_poc, bottom_poc, b0.y, b0.u, b0.v, cg0,
                    );
                    let slice_mb_h = sps.frame_mb_h / 2;
                    let mut b1 = PicWorkBuf::new(
                        sps.mb_w,
                        slice_mb_h,
                        sps.mb_w * 16,
                        sps.frame_mb_h * 16,
                        false,
                        true,
                        sh.bottom_field,
                    )?;
                    b1.y = y_copy;
                    b1.u = u_copy;
                    b1.v = v_copy;
                    work_buf = Some(b1);
                }
            }

            if work_buf.is_none() {
                let (p, tp, bp) = self.compute_poc(&sh, &sps);
                curr_poc = p;
                top_poc = tp;
                bottom_poc = bp;
                let mbaff = sps.mbaff && !sh.field_pic;
                let slice_mb_h = if sh.field_pic {
                    sps.frame_mb_h / 2
                } else {
                    sps.frame_mb_h
                };
                let mut b = PicWorkBuf::new(
                    sps.mb_w,
                    slice_mb_h,
                    sps.mb_w * 16,
                    sps.frame_mb_h * 16,
                    mbaff,
                    sh.field_pic,
                    sh.bottom_field,
                )?;
                if sh.field_pic {
                    if let Some((_, _, ref py, ref pu, ref pv, prev_bot)) = self.pending_field_frame {
                        if prev_bot != sh.bottom_field && py.len() == b.y.len() {
                            b.y.copy_from_slice(py);
                            b.u.copy_from_slice(pu);
                            b.v.copy_from_slice(pv);
                        }
                    }
                }
                work_buf = Some(b);
            } else if is_new_field {
                let (p, tp, bp) = self.compute_poc(&sh, &sps);
                curr_poc = p;
                top_poc = tp;
                bottom_poc = bp;
            }

            let (ref_l0, ref_l1) = self.build_ref_lists(&sh, &sps, curr_poc);
            let buf = work_buf.as_mut().ok_or("missing H.264 work buffer")?;
            if pps.entropy_coding_mode {
                decode_slice_cabac(
                    buf, &rbsp, br.bit_pos, slice_id, &sh, &sps, &pps, curr_poc, &ref_l0, &ref_l1,
                    &self.dpb,
                )?;
            } else {
                decode_slice_cavlc(
                    buf, &mut br, &rbsp, slice_id, &sh, &sps, &pps, curr_poc, &ref_l0, &ref_l1,
                    &self.dpb,
                )?;
            }
            slice_id += 1;
            last_sh = Some(sh);
        }

        let mut buf = work_buf.ok_or("no decodable H.264 slice")?;
        let sh = last_sh.ok_or("no decodable H.264 slice header")?;
        let sps = self.sps_list[last_sps_id]
            .as_ref()
            .ok_or("missing active SPS")?
            .clone();
        self.deblock_picture(&mut buf)?;
        let mut sei_pic_struct = None;
        for sei_nal in sei_nals {
            let sei_rbsp = ebsp_to_rbsp(sei_nal)?;
            if let Some(ps) = parse_sei_pic_struct(&sei_rbsp, &sps) {
                sei_pic_struct = Some(ps);
            }
        }
        let mut paired_prev_field: Option<(i32, bool)> = None;
        let mut out_poc = curr_poc;
        let mut out_idr = sh.is_idr;
        if two_fields_in_sample {
            self.pending_field_frame = None;
            out_poc = first_field_poc.min(curr_poc);
            out_idr = first_field_idr || sh.is_idr;
        } else if buf.field_pic {
            if let Some((prev_poc, prev_idr, _, _, _, prev_bot)) = self.pending_field_frame {
                if prev_bot != buf.bottom_field {
                    paired_prev_field = Some((prev_poc, prev_bot));
                    self.pending_field_frame = None;
                    out_poc = prev_poc.min(curr_poc);
                    out_idr = prev_idr || sh.is_idr;
                } else {
                    self.pending_field_frame = Some((
                        curr_poc,
                        sh.is_idr,
                        copy_plane(&buf.y)?,
                        copy_plane(&buf.u)?,
                        copy_plane(&buf.v)?,
                        buf.bottom_field,
                    ));
                }
            } else {
                self.pending_field_frame = Some((
                    curr_poc,
                    sh.is_idr,
                    copy_plane(&buf.y)?,
                    copy_plane(&buf.u)?,
                    copy_plane(&buf.v)?,
                    buf.bottom_field,
                ));
            }
        } else {
            self.pending_field_frame = None;
        }
        let sei_order = match sei_pic_struct {
            Some(3 | 5) => Some(H264FieldOrder::TopFieldFirst),
            Some(4 | 6) => Some(H264FieldOrder::BottomFieldFirst),
            Some(1 | 2) => Some(H264FieldOrder::Unknown),
            Some(0 | 7 | 8) if sps.frame_mbs_only => Some(H264FieldOrder::Progressive),
            _ => None,
        };
        let frame_field_order = if let Some(order) = sei_order {
            order
        } else if two_fields_in_sample {
            let (tp, bp) = if first_field_bottom {
                (curr_poc, first_field_poc)
            } else {
                (first_field_poc, curr_poc)
            };
            if tp < bp || (tp == bp && !first_field_bottom) {
                H264FieldOrder::TopFieldFirst
            } else {
                H264FieldOrder::BottomFieldFirst
            }
        } else if buf.field_pic {
            if let Some((prev_poc, prev_bot)) = paired_prev_field {
                let (tp, bp) = if prev_bot {
                    (curr_poc, prev_poc)
                } else {
                    (prev_poc, curr_poc)
                };
                if tp < bp || (tp == bp && !prev_bot) {
                    H264FieldOrder::TopFieldFirst
                } else {
                    H264FieldOrder::BottomFieldFirst
                }
            } else {
                H264FieldOrder::Unknown
            }
        } else if !sps.frame_mbs_only {
            if top_poc < bottom_poc {
                H264FieldOrder::TopFieldFirst
            } else if bottom_poc < top_poc {
                H264FieldOrder::BottomFieldFirst
            } else {
                H264FieldOrder::Unknown
            }
        } else {
            H264FieldOrder::Progressive
        };
        let cropped = if materialize {
            let mut cropped = self.crop_frame(&sps, &buf.y, &buf.u, &buf.v)?;
            cropped.field_order = frame_field_order;
            Some(cropped)
        } else {
            None
        };
        let col_grid = self.build_col_grid(&buf)?;
        self.store_in_dpb(
            &sh,
            &sps,
            curr_poc,
            top_poc,
            bottom_poc,
            buf.y,
            buf.u,
            buf.v,
            col_grid,
        );
        Ok((cropped, out_poc, out_idr))
    }

    fn decode_nal_list(&mut self, nals: &[&[u8]]) -> Result<(DecodedYuvFrame, i32, bool), String> {
        let (frame, poc, idr) = self.decode_nal_list_impl(nals, true)?;
        let frame = frame.ok_or("H.264 decode produced no picture")?;
        Ok((frame, poc, idr))
    }

    fn sample_nals<'a>(&self, sample: &'a [u8]) -> Result<Vec<&'a [u8]>, String> {
        let mut nals = Vec::new();
        let ls = self.nal_length_size;
        let mut pos = 0usize;
        let mut valid_len_framing = ls >= 1 && ls <= 4 && !sample.is_empty();
        while valid_len_framing && pos < sample.len() {
            if pos + ls > sample.len() {
                valid_len_framing = false;
                break;
            }
            let mut nlen = 0usize;
            for k in 0..ls {
                nlen = (nlen << 8) | usize::from(sample[pos + k]);
            }
            if nlen == 0 || pos + ls + nlen > sample.len() {
                valid_len_framing = false;
                break;
            }
            nals.try_reserve(1).map_err(|_| "Cannot allocate AVC framing index")?;
            nals.push(&sample[pos + ls..pos + ls + nlen]);
            pos += ls + nlen;
        }
        if !valid_len_framing || nals.is_empty() {
            nals = split_annexb_nals(sample)?;
            if nals.is_empty() {
                return Err("avcc sample truncated".into());
            }
        }
        Ok(nals)
    }

    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        let nals = self.sample_nals(sample)?;
        self.decode_nal_list(&nals).map(|(f, _, _)| f)
    }

    /// Decode a sample and check every syntax and reconstruction step while
    /// discarding the display frame. Verification only needs to prove that
    /// every picture decodes, so skipping the cropped output copy avoids
    /// moving megabytes per frame without changing decode work or errors.
    pub fn decode_avcc_sample_checked(&mut self, sample: &[u8]) -> Result<(), String> {
        let nals = self.sample_nals(sample)?;
        self.decode_nal_list_impl(&nals, false).map(|_| ())
    }

    /// Decode an entire Annex-B elementary stream (such as H.264 in MPEG-TS) and return frames in display order.
    pub fn decode_annexb_stream(&mut self, stream: &[u8]) -> Result<Vec<DecodedYuvFrame>, String> {
        let all_nals = split_annexb_nals(stream)?;
        let mut gop: Vec<(i32, usize, DecodedYuvFrame)> = Vec::new();
        let mut out = Vec::new();
        let mut cur_au: Vec<&[u8]> = Vec::new();
        let mut cur_has_vcl = false;
        let mut held_half_field: Option<(DecodedYuvFrame, i32, bool)> = None;

        let flush_gop = |gop: &mut Vec<(i32, usize, DecodedYuvFrame)>, out: &mut Vec<DecodedYuvFrame>| {
            gop.sort_by_key(|(poc, idx, _)| (*poc, *idx));
            for (_, _, f) in gop.drain(..) {
                out.push(f);
            }
        };

        for nal in all_nals {
            if nal.is_empty() {
                continue;
            }
            let nt = nal[0] & 0x1F;
            let starts_new_au = match nt {
                6 | 7 | 8 | 9 => cur_has_vcl,
                1 | 5 => {
                    if !cur_has_vcl {
                        false
                    } else {
                        let rbsp = ebsp_to_rbsp(&nal[..nal.len().min(16)])?;
                        let mut br = BitReader::new(&rbsp);
                        br.read_ue().unwrap_or(1) == 0
                    }
                }
                _ => false,
            };
            if starts_new_au {
                let (frame, poc, is_idr) = self.decode_nal_list(&cur_au)?;
                if self.pending_field_frame.is_some() {
                    if let Some((hf, hpoc, hidr)) = held_half_field.replace((frame, poc, is_idr)) {
                        if hidr && !gop.is_empty() {
                            flush_gop(&mut gop, &mut out);
                        }
                        let seq = gop.len();
                        gop.push((hpoc, seq, hf));
                    }
                } else {
                    held_half_field = None;
                    if is_idr && !gop.is_empty() {
                        flush_gop(&mut gop, &mut out);
                    }
                    let seq = gop.len();
                    gop.push((poc, seq, frame));
                }
                cur_au.clear();
                cur_has_vcl = false;
            }
            if matches!(nt, 1 | 5) {
                cur_has_vcl = true;
            }
            if matches!(nt, 1 | 5 | 6 | 7 | 8) {
                cur_au.push(nal);
            }
        }
        if cur_has_vcl {
            let (frame, poc, is_idr) = self.decode_nal_list(&cur_au)?;
            if self.pending_field_frame.is_some() {
                if let Some((hf, hpoc, hidr)) = held_half_field.replace((frame, poc, is_idr)) {
                    if hidr && !gop.is_empty() {
                        flush_gop(&mut gop, &mut out);
                    }
                    let seq = gop.len();
                    gop.push((hpoc, seq, hf));
                }
            } else {
                held_half_field = None;
                if is_idr && !gop.is_empty() {
                    flush_gop(&mut gop, &mut out);
                }
                let seq = gop.len();
                gop.push((poc, seq, frame));
            }
        }
        if let Some((hf, hpoc, hidr)) = held_half_field.take() {
            if hidr && !gop.is_empty() {
                flush_gop(&mut gop, &mut out);
            }
            let seq = gop.len();
            gop.push((hpoc, seq, hf));
        }
        flush_gop(&mut gop, &mut out);
        Ok(out)
    }
}

/// Compute Peak Signal-to-Noise Ratio (dB) between two 8-bit planes.
pub fn compute_psnr_db(orig: &[u8], recon: &[u8]) -> f64 {
    assert_eq!(orig.len(), recon.len());
    if orig.is_empty() {
        return 100.0;
    }
    let mse: f64 = orig
        .iter()
        .zip(recon.iter())
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / (orig.len() as f64);
    if mse <= 1e-12 {
        99.9
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    /// Build one SEI NAL unit that carries a single message.
    fn build_sei_nal(payload_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut rbsp = Vec::new();
        rbsp.push(payload_type);
        rbsp.push(payload.len() as u8);
        rbsp.extend_from_slice(payload);
        rbsp.push(0x80); // the rbsp trailing bits
        rbsp_to_ebsp(0x06, &rbsp)
    }

    /// Build an AVCC sample that holds the given NAL units.
    fn build_avcc_sample(nals: &[Vec<u8>]) -> Vec<u8> {
        let mut sample = Vec::new();
        for nal in nals {
            sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            sample.extend_from_slice(nal);
        }
        sample
    }

    #[test]
    fn a_neighbour_that_uses_the_other_reference_list_does_not_count() {
        // ITU-T H.264 clause 9.3.3.1.1.7 zeroes the motion vector
        // difference of a neighbour whose prediction mode is not the one of
        // the current macroblock, so a neighbour of a B picture that takes
        // its prediction from the other list does not count.
        let mut st = CabacSliceState::new(2, 2);
        let left = st.mb_idx(0, 1);
        let top = st.mb_idx(1, 0);
        st.mb_mvd[left] = (5, 9);
        st.mb_mvd[top] = (7, 2);
        st.mb_pred_list[left] = 0;
        st.mb_pred_list[top] = 0;

        assert_eq!(st.amvd_neighbors(1, 1, 0, 0), 12);
        assert_eq!(st.amvd_neighbors(1, 1, 1, 0), 11);
        assert_eq!(st.amvd_neighbors(1, 1, 0, 1), 0);
        assert_eq!(st.amvd_neighbors(1, 1, 1, 1), 0);

        // A neighbour that was skipped or coded as an intra macroblock never
        // counts either.
        st.mb_skipped[left] = true;
        assert_eq!(st.amvd_neighbors(1, 1, 0, 0), 7);
        st.mb_skipped[left] = false;
        st.mb_is_intra[top] = true;
        assert_eq!(st.amvd_neighbors(1, 1, 0, 0), 5);
    }

    #[test]
    fn an_encoder_signature_never_reaches_a_production_sample() {
        let idr = rbsp_to_ebsp(0x65, &[0x80]);
        let signature = build_sei_nal(5, b"DISCLIB-STATS-01\x01\x02");
        let timing = build_sei_nal(1, &[0x11, 0x22]);
        let sample = build_avcc_sample(&[idr, signature, timing]);

        let err = verify_avcc_sample_clean(&sample).unwrap_err();
        assert!(err.contains("supplemental"), "{err}");

        let clean = strip_non_playback_sei(&sample);
        verify_avcc_sample_clean(&clean).expect("the stripped sample is clean");
        assert!(
            !clean.windows(15).any(|w| w == b"DISCLIB-STATS-01"),
            "the encoder signature survived"
        );
        assert!(
            clean.windows(2).any(|w| w == &[0x11u8, 0x22]),
            "the picture timing message was dropped"
        );
    }

    #[test]
    fn a_nal_unit_that_is_not_playback_information_is_refused() {
        let filler = rbsp_to_ebsp(0x0C, &[0x80]); // filler data
        let sample = build_avcc_sample(&[filler]);
        let err = verify_avcc_sample_clean(&sample).unwrap_err();
        assert!(err.contains("NAL"), "{err}");
    }

    /// Build one source picture of a pattern that moves across the frame.
    fn moving_picture(w: usize, h: usize, step: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; (w / 2) * (h / 2)];
        let mut v = vec![0u8; (w / 2) * (h / 2)];
        for py in 0..h {
            for px in 0..w {
                let sx = (px + step * 4) % w;
                let sy = (py + step * 2) % h;
                let base = 40 + ((sx * 140) / w) + ((sy * 50) / h);
                let patch = if (40..72).contains(&sx) && (32..64).contains(&sy) {
                    ((sx * 7 + sy * 5) & 63) as usize
                } else {
                    0
                };
                y[py * w + px] = (base + patch).min(240) as u8;
            }
        }
        for py in 0..h / 2 {
            for px in 0..w / 2 {
                u[py * (w / 2) + px] = (100 + ((px * 3 + step * 4) % 60)) as u8;
                v[py * (w / 2) + px] = (150 - ((py * 2 + step * 3) % 50)) as u8;
            }
        }
        (y, u, v)
    }

    #[test]
    fn a_picture_that_waits_for_a_later_one_is_coded_and_shown_in_the_right_order() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (160usize, 128usize);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 24 },
            b_frames: 1,
            ..H264EncoderConfig::new(w, h, 25, 4_000)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).expect("parse avcc");

        let count = 7usize;
        let sources: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
            (0..count).map(|f| moving_picture(w, h, f)).collect();

        let mut coded: Vec<CompressedFrame> = Vec::new();
        for (index, (y, u, v)) in sources.iter().enumerate() {
            let frames = enc.encode_picture(
                &topo,
                y,
                u,
                v,
                index as u64 * 40_000,
                index == 0,
            );
            for (frame, _) in frames {
                coded.push(frame);
            }
        }
        for (frame, _) in enc.flush_pictures(&topo) {
            coded.push(frame);
        }

        assert_eq!(coded.len(), count, "every picture must be coded once");
        assert!(coded[0].keyframe, "the first picture starts the sequence");
        assert!(
            !coded[1].keyframe,
            "a picture that waits is not a key picture"
        );

        // The pictures are coded in the order 0, 2, 1, 4, 3, 6, 5 and the
        // offset says how many frames after the moment it is decoded each one
        // is shown.
        let offsets: Vec<i32> = coded.iter().map(|f| f.composition_offset_frames).collect();
        assert_eq!(offsets, vec![0, 1, -1, 1, -1, 1, -1]);

        let mut shown: Vec<usize> = (0..count).collect();
        shown.sort_by_key(|i| *i as i64 + offsets[*i] as i64);
        assert_eq!(shown, vec![0, 2, 1, 4, 3, 6, 5]);

        // Every coded picture must decode to the picture it was coded from.
        for (index, frame) in coded.iter().enumerate() {
            let decoded = dec
                .decode_avcc_sample(&frame.avcc_sample)
                .expect("the picture decodes");
            let source = &sources[shown[index]];
            let psnr = compute_psnr_db(&source.0, &decoded.y);
            assert!(psnr > 28.0, "picture {index} is only {psnr:.1} dB");
        }
    }

    #[test]
    fn a_picture_that_waits_is_not_kept_as_a_reference() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 26 },
            b_frames: 1,
            ..H264EncoderConfig::new(w, h, 25, 4_000)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut coded: Vec<CompressedFrame> = Vec::new();
        for index in 0..5usize {
            let (y, u, v) = moving_picture(w, h, index);
            for (frame, _) in enc.encode_picture(&topo, &y, &u, &v, index as u64 * 40_000, index == 0) {
                coded.push(frame);
            }
        }
        for (frame, _) in enc.flush_pictures(&topo) {
            coded.push(frame);
        }
        // The pictures that wait carry a header that says they are not a
        // reference, so the buffer of the player keeps the pictures that are.
        let waiting: Vec<&CompressedFrame> = coded
            .iter()
            .filter(|f| f.composition_offset_frames < 0)
            .collect();
        assert_eq!(waiting.len(), 2);
        for frame in waiting {
            let length = u32::from_be_bytes([
                frame.avcc_sample[0],
                frame.avcc_sample[1],
                frame.avcc_sample[2],
                frame.avcc_sample[3],
            ]) as usize;
            let header = frame.avcc_sample[4];
            assert_eq!(header >> 5, 0, "the picture that waits must not be a reference");
            assert_eq!(header & 0x1F, 1, "the picture must be a plain slice");
            assert!(4 + length <= frame.avcc_sample.len());
        }
    }

    #[test]
    fn h264_encode_decode_roundtrip_and_psnr_above_30db() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (160usize, 128usize);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 24 },
            ..H264EncoderConfig::new(w, h, 30, 4_000)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).expect("parse avcc");

        let mut min_y_psnr = f64::MAX;
        let mut min_u_psnr = f64::MAX;
        let mut min_v_psnr = f64::MAX;

        for f in 0..8usize {
            let mut y = vec![0u8; w * h];
            let mut u = vec![0u8; (w / 2) * (h / 2)];
            let mut v = vec![0u8; (w / 2) * (h / 2)];
            for py in 0..h {
                for px in 0..w {
                    let sx = (px + f * 3) % w;
                    let sy = (py + f * 2) % h;
                    // Smooth gradient + moving high-contrast patch to exercise all CAVLC tables + escape codes
                    let base = 40 + ((sx * 140) / w) + ((sy * 50) / h);
                    let patch = if (40..72).contains(&sx) && (32..64).contains(&sy) {
                        ((sx * 7 + sy * 5) & 63) as usize
                    } else {
                        0
                    };
                    y[py * w + px] = (base + patch).min(240) as u8;
                }
            }
            for py in 0..(h / 2) {
                for px in 0..(w / 2) {
                    u[py * (w / 2) + px] = (80 + ((px + f * 2) % 90)) as u8;
                    v[py * (w / 2) + px] = (100 + ((py + f) % 80)) as u8;
                }
            }

            let pts = (f as u64 * 1_000_000) / 30;
            let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts, f == 0);
            let decoded = dec.decode_avcc_sample(&cf.avcc_sample).expect("decode frame");

            // Encoder local reconstruction and decoder output must be bit-exact!
            let (ry, ru, rv) = enc.recon_planes();
            assert_eq!(decoded.y, ry, "Y recon mismatch at frame {f}");
            assert_eq!(decoded.u, ru, "U recon mismatch at frame {f}");
            assert_eq!(decoded.v, rv, "V recon mismatch at frame {f}");

            let y_psnr = compute_psnr_db(&y, &decoded.y);
            let u_psnr = compute_psnr_db(&u, &decoded.u);
            let v_psnr = compute_psnr_db(&v, &decoded.v);
            min_y_psnr = min_y_psnr.min(y_psnr);
            min_u_psnr = min_u_psnr.min(u_psnr);
            min_v_psnr = min_v_psnr.min(v_psnr);
        }

        eprintln!("H264_ROUNDTRIP_PSNR min_y={min_y_psnr:.2}dB min_u={min_u_psnr:.2}dB min_v={min_v_psnr:.2}dB");
        assert!(
            min_y_psnr >= 30.0,
            "Y PSNR {min_y_psnr:.2} dB is below 30 dB floor"
        );
        assert!(
            min_u_psnr >= 30.0,
            "U PSNR {min_u_psnr:.2} dB is below 30 dB floor"
        );
        assert!(
            min_v_psnr >= 30.0,
            "V PSNR {min_v_psnr:.2} dB is below 30 dB floor"
        );
    }

    #[test]
    fn bitrate_preset_table_matches_0441() {
        assert_eq!(BitratePreset::Normal.bitrate_kbps(480, false), 5_500);
        assert_eq!(BitratePreset::High.bitrate_kbps(720, false), 8_000);
        assert_eq!(BitratePreset::Maximum.bitrate_kbps(720, false), 12_000);
        assert_eq!(BitratePreset::Normal.bitrate_kbps(1080, false), 10_000);
        assert_eq!(BitratePreset::High.bitrate_kbps(1080, false), 14_000);
        assert_eq!(BitratePreset::Maximum.bitrate_kbps(1080, false), 20_000);
        assert_eq!(BitratePreset::Normal.bitrate_kbps(1080, true), 5_900);
        assert_eq!(BitratePreset::Normal.bitrate_kbps(2160, false), 32_000);
        assert_eq!(BitratePreset::High.bitrate_kbps(2160, false), 45_000);
        assert_eq!(BitratePreset::Maximum.bitrate_kbps(2160, false), 60_000);
    }

    #[test]
    fn encoder_config_bitrate_has_no_silent_floor() {
        // The old config silently raised any bitrate below 200 kbps to 200.
        let cfg = H264EncoderConfig::new(640, 480, 30, 50);
        assert_eq!(cfg.bitrate_kbps, 50);
        // Any positive bitrate is honoured.
        let cfg = H264EncoderConfig::new(640, 480, 30, 1);
        assert_eq!(cfg.bitrate_kbps, 1);
    }

    #[test]
    fn rate_controller_has_no_silent_bitrate_floor() {
        // The rate controller re-applied the same artificial 200 kbps floor.
        let rc = RateController::with_mode(50, None, 30, RateControlMode::Vbr, 4, 46);
        assert_eq!(rc.target_bitrate_kbps, 50);
        let rc = RateController::with_mode(1, None, 30, RateControlMode::Vbr, 4, 46);
        assert_eq!(rc.target_bitrate_kbps, 1);
    }

    fn write_compute_settings(dir: &std::path::Path, row: &str) {
        std::fs::write(
            dir.join("settings"),
            format!(
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\ncpu\nfalse\nnormal\noff\n{row}"
            ),
        )
        .unwrap();
    }

    #[test]
    fn mv_track_threads_come_from_compute_threads() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        std::env::remove_var("DISC_COMPUTE_THREADS");
        let data = crate::overrides::TestDataDir::new("h264-threads");

        // The default is the measured core count; the old cap of eight is gone.
        let enc = RealH264Encoder::new(640, 480, 30, 4000);
        assert_eq!(
            enc.mv_track_threads,
            crate::overrides::measured_core_count() as usize
        );

        // A saved value is honoured - including above the old cap of eight.
        write_compute_settings(&data.path, "compute.threads=32\n");
        let enc = RealH264Encoder::new(640, 480, 30, 4000);
        assert_eq!(enc.mv_track_threads, 32);

        // The genuine floor: one thread.
        write_compute_settings(&data.path, "compute.threads=0\n");
        let enc = RealH264Encoder::new(640, 480, 30, 4000);
        assert_eq!(enc.mv_track_threads, 1);
    }

    #[test]
    fn sad16_block_and_avg_match_scalar_exactly_without_adjacent_overread() {
        let stride = 32usize;
        let mut a = vec![0u8; stride * 16];
        let mut b = vec![0u8; stride * 16];
        let mut c = vec![0u8; stride * 16];
        for r in 0..16 {
            for x in 0..stride {
                let idx = r * stride + x;
                // Put wildly different garbage in columns 16..32 to catch any
                // overread past the 16-pixel macroblock width!
                if x < 16 {
                    a[idx] = ((r * 13 + x * 7) % 251) as u8;
                    b[idx] = ((r * 5 + x * 11 + 30) % 251) as u8;
                    c[idx] = ((r * 9 + x * 3 + 70) % 251) as u8;
                } else {
                    a[idx] = 0;
                    b[idx] = 255;
                    c[idx] = 255;
                }
            }
        }
        let mut scalar_sad = 0u32;
        let mut scalar_avg = 0u32;
        for r in 0..16 {
            for x in 0..16 {
                let idx = r * stride + x;
                scalar_sad += u32::from(a[idx].abs_diff(b[idx]));
                let avg = ((u32::from(b[idx]) + u32::from(c[idx]) + 1) >> 1) as u8;
                scalar_avg += u32::from(a[idx].abs_diff(avg));
            }
        }
        let got_sad = unsafe { sad16_block(a.as_ptr(), b.as_ptr(), stride, stride) };
        let got_avg =
            unsafe { sad16_avg_block(a.as_ptr(), b.as_ptr(), c.as_ptr(), stride, stride, stride) };
        assert_eq!(got_sad, scalar_sad, "sad16_block must match exact 16x16 scalar SAD");
        assert_eq!(got_avg, scalar_avg, "sad16_avg_block must match exact 16x16 scalar avg SAD");
    }

    #[test]
    fn parallel_cabac_p_frame_with_motion_and_intra_in_p_roundtrips_cleanly() {
        let (w, h) = (320usize, 256usize); // 20x16 MBs -> 2 parallel slices
        let mut cfg = H264EncoderConfig::new(w, h, 24, 8000);
        cfg.use_cabac = true;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);

        let mut y0 = vec![24u8; w * h];
        let u0 = vec![128u8; (w / 2) * (h / 2)];
        let v0 = vec![128u8; (w / 2) * (h / 2)];
        for r in 32..160 {
            for x in 40..120 {
                y0[r * w + x] = (60 + ((r + x) % 60)) as u8;
            }
        }
        // Frame 1: translate object + inject a high-contrast flash box (triggers Intra-in-P!)
        let mut y1 = vec![24u8; w * h];
        for r in 36..164 {
            for x in 46..126 {
                y1[r * w + x] = (60 + (((r - 4) + (x - 6)) % 60)) as u8;
            }
        }
        for r in 160..224 {
            for x in 160..256 {
                y1[r * w + x] = if ((r / 4) + (x / 4)) % 2 == 0 { 220 } else { 40 };
            }
        }
        let (f0, _) = enc.encode_yuv420p(&topo, &y0, &u0, &v0, 0, true);
        let d0 = dec.decode_avcc_sample(&f0.avcc_sample).unwrap();
        assert_eq!(d0.y.len(), y0.len());
        let (f1, _) = enc.encode_yuv420p(&topo, &y1, &u0, &v0, 41_667, false);
        let d1 = dec.decode_avcc_sample(&f1.avcc_sample).unwrap();
        let mse: f64 = y1
            .iter()
            .zip(d1.y.iter())
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            / y1.len() as f64;
        let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
        assert!(
            psnr > 36.0,
            "parallel CABAC P-frame with motion + Intra-in-P PSNR too low: {psnr:.2} dB (intra={})",
            f1.intra_macroblocks
        );
    }

    #[test]
    fn crf_adapts_qp_by_frame_complexity_unlike_fixed_cqp() {
        let mut crf_rc = RateController::with_mode(
            4000,
            None,
            30,
            RateControlMode::Crf { crf: 22 },
            4,
            46,
        );
        let mut cqp_rc = RateController::with_mode(
            4000,
            None,
            30,
            RateControlMode::Cqp { qp: 22 },
            4,
            46,
        );
        let crf_calm = crf_rc.select_qp_for_frame(false, 4.0);
        let crf_busy = crf_rc.select_qp_for_frame(false, 90.0);
        let cqp_calm = cqp_rc.select_qp_for_frame(false, 4.0);
        let cqp_busy = cqp_rc.select_qp_for_frame(false, 90.0);
        assert_eq!(cqp_calm, 22);
        assert_eq!(cqp_busy, 22);
        assert!(
            crf_calm < crf_busy,
            "CRF must raise QP on busy scenes relative to calm scenes: calm={crf_calm}, busy={crf_busy}"
        );
    }

    #[test]
    fn max_bitrate_ceiling_raises_qp_under_peak_burst() {
        let mut rc = RateController::with_mode(
            2000,
            Some(3000),
            30,
            RateControlMode::Vbr,
            4,
            46,
        );
        let initial = rc.select_qp_for_frame(false, 20.0);
        // Simulate several consecutive 400 kbit frames (12 Mbps >> 3 Mbps max ceiling).
        for _ in 0..10 {
            rc.update_after_frame(400_000);
        }
        let capped = rc.select_qp_for_frame(false, 20.0);
        assert!(
            capped > initial,
            "max_bitrate_kbps ceiling must raise QP after peak burst: initial={initial}, capped={capped}"
        );
    }

    #[test]
    fn two_pass_plan_allocates_more_bits_to_complex_frames_and_hits_budget() {
        let stats = vec![
            Pass1FrameStats { frame_index: 0, complexity: 6.0, first_pass_bits: 12_000, first_pass_qp: 20, is_idr: true, duration_us: 40_000 },
            Pass1FrameStats { frame_index: 1, complexity: 4.0, first_pass_bits: 4_000, first_pass_qp: 20, is_idr: false, duration_us: 40_000 },
            Pass1FrameStats { frame_index: 2, complexity: 70.0, first_pass_bits: 80_000, first_pass_qp: 20, is_idr: false, duration_us: 40_000 },
            Pass1FrameStats { frame_index: 3, complexity: 5.0, first_pass_bits: 5_000, first_pass_qp: 20, is_idr: false, duration_us: 40_000 },
        ];
        let plan = plan_two_pass_rate_control(&stats, 2000, Some(3000), (25, 1), 10, 46);
        assert_eq!(plan.len(), 4);
        assert!(
            plan[2].target_bits > plan[1].target_bits,
            "two-pass must allocate more bits to complex frame 2 ({}) than calm frame 1 ({})",
            plan[2].target_bits,
            plan[1].target_bits
        );
        let sum_bits: u64 = plan.iter().map(|p| p.target_bits).sum();
        let expected_bits = 2000u64 * 160; // 4 frames @ 40ms = 0.16s * 2_000_000 bps = 320_000 bits
        let diff = sum_bits.abs_diff(expected_bits);
        assert!(
            diff <= expected_bits / 10,
            "two-pass total budget {sum_bits} drifted too far from target {expected_bits}"
        );
    }

    #[test]
    fn h264_lossless_transform_bypass_decodes_bit_exact_yuv420p() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        for (w, h) in [(64usize, 48usize), (48usize, 40usize)] {
            let mut cfg = H264EncoderConfig::new(w, h, 25, 6000);
            cfg.rate_control = RateControlMode::Lossless;
            let mut enc = RealH264Encoder::with_config(cfg);
            assert_eq!(enc.profile(), H264Profile::High444Predictive);
            assert_eq!(enc.sps_nal().get(1).copied(), Some(244));
            let sps_rbsp = ebsp_to_rbsp(enc.sps_nal()).unwrap();
            let sps = parse_sps_rbsp(&sps_rbsp).unwrap();
            assert!(
                sps.qpprime_y_zero_transform_bypass,
                "lossless SPS must set qpprime_y_zero_transform_bypass_flag=1"
            );

            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
            let cw = w / 2;
            let ch = h / 2;
            for f in 0..4usize {
                let mut y = vec![0u8; w * h];
                let mut u = vec![0u8; cw * ch];
                let mut v = vec![0u8; cw * ch];
                for r in 0..h {
                    for c in 0..w {
                        y[r * w + c] =
                            ((r * 11 + c * 7 + f * 19 + ((r ^ c) & 31)) % 256) as u8;
                    }
                }
                for r in 0..ch {
                    for c in 0..cw {
                        u[r * cw + c] = ((r * 13 + c * 5 + f * 23) % 256) as u8;
                        v[r * cw + c] = ((r * 3 + c * 17 + f * 29) % 256) as u8;
                    }
                }
                let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, (f as u64) * 40_000, f == 0);
                assert_eq!(coded.qp_used, 0, "lossless frame {f} must use QP=0");
                let decoded = dec.decode_avcc_sample(&coded.avcc_sample).unwrap();
                assert_eq!(decoded.y, y, "lossless luma mismatch on {w}x{h} frame {f}");
                assert_eq!(decoded.u, u, "lossless Cb mismatch on {w}x{h} frame {f}");
                assert_eq!(decoded.v, v, "lossless Cr mismatch on {w}x{h} frame {f}");
            }
        }
    }

    #[test]
    fn h264_profiles_emit_matching_sps_pps_and_decode_cleanly() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut y0 = vec![0u8; w * h];
        let mut y1 = vec![0u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                y0[r * w + c] = (30 + (r * 3 + c * 2) % 180) as u8;
                y1[r * w + c] = (30 + ((r + 2) * 3 + (c + 3) * 2) % 180) as u8;
            }
        }

        for (profile, exp_idc, exp_cabac, exp_8x8) in [
            (H264Profile::Baseline, 66u8, false, false),
            (H264Profile::Main, 77u8, true, false),
            (H264Profile::High, 100u8, true, true),
        ] {
            let mut cfg = H264EncoderConfig::new(w, h, 25, 4000);
            cfg.profile = Some(profile);
            cfg.rate_control = RateControlMode::Cqp { qp: 18 };
            let mut enc = RealH264Encoder::with_config(cfg);
            assert_eq!(enc.sps_nal()[1], exp_idc, "{profile:?} SPS profile_idc");
            let sps = parse_sps_rbsp(&ebsp_to_rbsp(enc.sps_nal()).unwrap()).unwrap();
            let sps_list = vec![Some(sps)];
            let pps = parse_pps_rbsp(&ebsp_to_rbsp(enc.pps_nal()).unwrap(), &sps_list).unwrap();
            assert_eq!(pps.entropy_coding_mode, exp_cabac, "{profile:?} CABAC flag");
            assert_eq!(pps.transform_8x8_mode, exp_8x8, "{profile:?} 8x8 transform flag");

            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
            let (f0, _) = enc.encode_yuv420p(&topo, &y0, &u, &v, 0, true);
            let (f1, _) = enc.encode_yuv420p(&topo, &y1, &u, &v, 40_000, false);
            let d0 = dec.decode_avcc_sample(&f0.avcc_sample).unwrap();
            let d1 = dec.decode_avcc_sample(&f1.avcc_sample).unwrap();
            assert_eq!(d0.y.len(), y0.len());
            let mse: f64 = y1
                .iter()
                .zip(d1.y.iter())
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / y1.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
            assert!(psnr > 34.0, "{profile:?} P-frame PSNR too low: {psnr:.2} dB");
        }
    }

    #[test]
    fn h264_abr_is_distinct_from_vbr_and_tracks_cumulative_bitrate() {
        let mut abr = RateController::with_mode(1500, None, 25, RateControlMode::Abr, 10, 46);
        let mut vbr = RateController::with_mode(1500, None, 25, RateControlMode::Vbr, 10, 46);
        // Feed identical calm-then-busy complexity and bit sizes; ABR adapts QP directly
        // to frame complexity AND cumulative bitrate ratio, diverging from VBR.
        let mut abr_qps = Vec::new();
        let mut vbr_qps = Vec::new();
        for i in 0..20usize {
            let comp = if i % 2 == 0 { 6.0 } else { 85.0 };
            let aq = abr.select_qp_for_frame(i == 0, comp);
            let vq = vbr.select_qp_for_frame(i == 0, comp);
            abr_qps.push(aq);
            vbr_qps.push(vq);
            // Overshoot target (60 kbits/frame) so cumulative ABR feedback kicks in.
            let frame_bits = if i % 2 == 0 { 50_000 } else { 140_000 };
            abr.update_after_frame(frame_bits);
            vbr.update_after_frame(frame_bits);
        }
        assert_ne!(
            abr_qps, vbr_qps,
            "ABR must produce distinct rate-control QP trajectory from VBR"
        );
        // ABR must raise QP on busy frames relative to calm frames and respond to cumulative overshoot.
        assert!(
            abr_qps[19] > abr_qps[1],
            "ABR must raise QP under sustained bitrate overshoot: start={}, end={}",
            abr_qps[1],
            abr_qps[19]
        );
    }

    #[test]
    fn h264_all_six_presets_are_distinct_and_max_quality_8x8_decodes_cleanly() {
        let presets = [
            "ultrafast",
            "fast",
            "balanced",
            "quality",
            "max_quality",
            "low_latency",
        ];
        for psycho in [false, true] {
            let mut signatures = Vec::new();
            for preset in presets {
                let mut cfg = H264EncoderConfig::new(128, 96, 25, 4000);
                cfg.b_frames = 2;
                cfg.apply_preset(preset, psycho).unwrap();
                let sig = (
                    cfg.me_search_range,
                    cfg.subpel_refine,
                    cfg.max_ref_frames,
                    cfg.enable_vaq,
                    cfg.enable_8x8_rdo,
                    cfg.intra_in_p_rdo,
                    cfg.zero_latency,
                    cfg.b_frames,
                    cfg.texture_cleanup,
                    cfg.enhancement_mode,
                );
                assert!(
                    !signatures.contains(&sig),
                    "preset {preset} (psycho={psycho}) collapsed onto another preset's config: {sig:?}"
                );
                signatures.push(sig);
            }
        }
        assert!(H264EncoderConfig::new(64, 48, 25, 2000)
            .apply_preset("nonexistent", true)
            .is_err());

        // Exercise max_quality (with 8x8 inter DCT RDO + 2-ref DPB + ±24 ME) end-to-end.
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let (w, h) = (96usize, 64usize);
        let mut cfg = H264EncoderConfig::new(w, h, 25, 4000);
        cfg.apply_preset("max_quality", true).unwrap();
        cfg.rate_control = RateControlMode::Cqp { qp: 20 };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for f in 0..4usize {
            let mut y = vec![0u8; w * h];
            for r in 0..h {
                for c in 0..w {
                    y[r * w + c] = ((r * 3 + (c + f * 5) * 4) % 240 + 8) as u8;
                }
            }
            let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, (f as u64) * 40_000, f == 0);
            let decoded = dec.decode_avcc_sample(&coded.avcc_sample).unwrap();
            let mse: f64 = y
                .iter()
                .zip(decoded.y.iter())
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / y.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
            assert!(psnr > 34.0, "max_quality frame {f} PSNR too low: {psnr:.2} dB");
        }
    }

    #[test]
    fn sliding_window_max_bitrate_cap_enforces_actual_encoded_window_bytes() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let (w, h) = (160usize, 112usize);
        let fps = 24u32;
        let max_kbps = 480u32;
        let max_window_bytes = (u64::from(max_kbps) * 1_000) / 8; // 60_000 bytes / 1s window

        let mut cfg = H264EncoderConfig::new(w, h, fps, 300);
        cfg.max_bitrate_kbps = Some(max_kbps);
        cfg.rate_control = RateControlMode::Vbr;
        cfg.keyframe_interval = 24;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();

        let cw = w / 2;
        let ch = h / 2;
        let mut actual_bytes: Vec<u64> = Vec::with_capacity(48);
        for f in 0..48usize {
            let mut y = vec![0u8; w * h];
            let mut u = vec![128u8; cw * ch];
            let mut v = vec![128u8; cw * ch];
            // High-detail shifting pattern + sharp mid-clip scene cut to stress peak rate.
            let seed = if f >= 20 && f < 30 { f * 73 + 11 } else { f * 17 };
            for r in 0..h {
                for c in 0..w {
                    let v1 = ((r.wrapping_mul(29) ^ c.wrapping_mul(43)).wrapping_add(seed)) % 220;
                    y[r * w + c] = (16 + v1) as u8;
                }
            }
            for r in 0..ch {
                for c in 0..cw {
                    u[r * cw + c] = (64 + ((r * 7 + c * 5 + seed) % 128)) as u8;
                    v[r * cw + c] = (64 + ((r * 5 + c * 9 + seed) % 128)) as u8;
                }
            }
            let (coded, _) =
                enc.encode_yuv420p(&topo, &y, &u, &v, (f as u64) * 41_666, f == 0 || f == 24);
            let len = coded.avcc_sample.len() as u64;
            actual_bytes.push(len);
            // Every encoded frame must decode cleanly.
            let decoded = dec.decode_avcc_sample(&coded.avcc_sample).unwrap();
            assert_eq!(decoded.y.len(), y.len());
            assert!(
                enc.rate_ctrl.trailing_window_bytes() <= max_window_bytes,
                "frame {f}: trailing 1s window {} B exceeded ceiling {} B",
                enc.rate_ctrl.trailing_window_bytes(),
                max_window_bytes
            );
        }

        let win = fps as usize;
        for start in 0..=actual_bytes.len() - win {
            let sum_bytes: u64 = actual_bytes[start..start + win].iter().sum();
            assert!(
                sum_bytes <= max_window_bytes,
                "1s sliding window [{start}..{}] actual bytes {sum_bytes} exceeded max_bitrate_kbps cap {max_window_bytes} B",
                start + win
            );
        }

        // Also verify plan_two_pass_rate_control enforces EVERY 1-second sliding window.
        let mut stats = Vec::with_capacity(48);
        for i in 0..48usize {
            let burst = (12..36).contains(&i);
            stats.push(Pass1FrameStats {
                frame_index: i,
                complexity: if burst { 95.0 } else { 8.0 },
                first_pass_bits: if burst { 120_000 } else { 8_000 },
                first_pass_qp: 20,
                is_idr: i % 24 == 0,
                duration_us: 41_666,
            });
        }
        let plan = plan_two_pass_rate_control(&stats, 400, Some(600), (24, 1), 10, 46);
        let max_plan_bits = 600u64 * 1_000;
        for start in 0..=plan.len() - 24 {
            let sum_bits: u64 = plan[start..start + 24].iter().map(|p| p.target_bits).sum();
            assert!(
                sum_bits <= max_plan_bits + 24,
                "2-pass 1s window [{start}..{}] planned bits {sum_bits} exceeded ceiling {max_plan_bits}",
                start + 24
            );
        }
    }
}
