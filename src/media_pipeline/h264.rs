//! Owned H.264/AVC Baseline Profile encoder & decoder with ITU-T H.264
//! Intra 16x16 + Inter P_16x16 motion estimation, 4x4 integer DCT + Hadamard DC
//! transform, QP quantization, drift-free local reconstruction, full CAVLC entropy
//! coding (Tables 9-4, 9-5, 9-7, 9-8, 9-9, 9-10), and configurable VBR/CBR/CQP rate control.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use super::h264_deblock::{deblock_frame_yuv420p, deblock_frame_yuv420p_with_chroma_offsets, MbDeblockInfo};
use super::h264_cabac::{init_cabac_contexts, CabacCtx, CabacDecoder, CabacEncoder, CabacSliceType};
use super::compute::{parallel_map, ComputeTopology};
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
    /// Variable bitrate with 1-second VBV window.
    Vbr,
    /// Constant bitrate with tighter VBV window.
    Cbr,
    /// Constant quantizer (fixed QP 0..=51; IDR uses qp.saturating_sub(2)).
    Cqp { qp: u8 },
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
    /// Maximum active L0 reference frames (1 = default single-ref for best speed/RD; 2 = 2-ref DPB).
    pub max_ref_frames: u8,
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
            qp_min: 4,
            qp_max: 46,
            texture_cleanup: TextureCleanup::Off,
            enhancement_mode: EnhancementMode::Standard,
            encoder_preference: EncoderPreference::PreferHardware,
            use_cabac: true,
            max_ref_frames: 1,
            b_frames: 0,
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
    fn idct1d(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
        let wrap = |v: i32| i32::from(v as i16);
        let z0 = wrap(x0 + x2);
        let z1 = wrap(x0 - x2);
        let z2 = wrap((x1 >> 1) - x3);
        let z3 = wrap(x1 + (x3 >> 1));
        [wrap(z0 + z3), wrap(z1 + z2), wrap(z1 - z2), wrap(z0 - z3)]
    }
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let [r0, r1, r2, r3] = idct1d(coeff[c], coeff[4 + c], coeff[8 + c], coeff[12 + c]);
        tmp[c] = r0;
        tmp[4 + c] = r1;
        tmp[8 + c] = r2;
        tmp[12 + c] = r3;
    }
    for r in 0..4 {
        tmp[r * 4] = i32::from((tmp[r * 4] + 32) as i16);
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let [c0, c1, c2, c3] = idct1d(tmp[r * 4], tmp[r * 4 + 1], tmp[r * 4 + 2], tmp[r * 4 + 3]);
        out[r * 4] = c0 >> 6;
        out[r * 4 + 1] = c1 >> 6;
        out[r * 4 + 2] = c2 >> 6;
        out[r * 4 + 3] = c3 >> 6;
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
    let mf_row = &MF_TABLE[qp_clamped % 6];
    let f = if intra { (1 << qbits) / 3 } else { (1 << qbits) / 6 };
    let mut q = [0i32; 16];
    for i in 0..16 {
        let val = dct[i];
        let sign = if val < 0 { -1 } else { 1 };
        let mag = (val.abs().saturating_mul(mf_row[pos_class(i)]) + f) >> qbits;
        q[i] = (sign * mag).clamp(-2047, 2047);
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
    fn wrap(v: i32) -> i32 {
        i32::from(v as i16)
    }
    fn idct1d(x: [i32; 8]) -> [i32; 8] {
        let a0 = wrap(x[0] + x[4]);
        let a2 = wrap(x[0] - x[4]);
        let a4 = wrap((x[2] >> 1) - x[6]);
        let a6 = wrap((x[6] >> 1) + x[2]);
        let b0 = wrap(a0 + a6);
        let b2 = wrap(a2 + a4);
        let b4 = wrap(a2 - a4);
        let b6 = wrap(a0 - a6);
        let a1 = wrap(-x[3] + x[5] - x[7] - (x[7] >> 1));
        let a3 = wrap(x[1] + x[7] - x[3] - (x[3] >> 1));
        let a5 = wrap(-x[1] + x[7] + x[5] + (x[5] >> 1));
        let a7 = wrap(x[3] + x[5] + x[1] + (x[1] >> 1));
        let b1 = wrap((a7 >> 2) + a1);
        let b3 = wrap(a3 + (a5 >> 2));
        let b5 = wrap((a3 >> 2) - a5);
        let b7 = wrap(a7 - (a1 >> 2));
        [
            wrap(b0 + b7),
            wrap(b2 + b5),
            wrap(b4 + b3),
            wrap(b6 + b1),
            wrap(b6 - b1),
            wrap(b4 - b3),
            wrap(b2 - b5),
            wrap(b0 - b7),
        ]
    }
    let mut tmp = [0i32; 64];
    for c in 0..8 {
        let column = idct1d([
            wrap(coeff[c]), wrap(coeff[8 + c]), wrap(coeff[16 + c]), wrap(coeff[24 + c]),
            wrap(coeff[32 + c]), wrap(coeff[40 + c]), wrap(coeff[48 + c]), wrap(coeff[56 + c]),
        ]);
        for r in 0..8 {
            tmp[r * 8 + c] = column[r];
        }
    }
    for r in 0..8 {
        tmp[r * 8] = wrap(tmp[r * 8] + 32);
    }
    let mut out = [0i32; 64];
    for r in 0..8 {
        let row = idct1d([
            tmp[r * 8], tmp[r * 8 + 1], tmp[r * 8 + 2], tmp[r * 8 + 3],
            tmp[r * 8 + 4], tmp[r * 8 + 5], tmp[r * 8 + 6], tmp[r * 8 + 7],
        ]);
        for c in 0..8 {
            out[r * 8 + c] = row[c] >> 6;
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
    let v_row = &V_TABLE[qp_clamped % 6];
    let mut dq = [0i32; 16];
    for i in 0..16 {
        dq[i] = (q[i] * v_row[pos_class(i)]) << shift;
    }
    dq
}

fn default_scaling4(inter: bool) -> [i32; 16] {
    if inter {
        [10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34]
    } else {
        [6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42]
    }
}

fn default_scaling8(inter: bool) -> [i32; 64] {
    if inter {
        [
            10, 14, 18, 22, 24, 29, 31, 33,
            14, 17, 20, 24, 27, 31, 34, 36,
            18, 20, 24, 27, 30, 34, 36, 38,
            22, 24, 27, 30, 33, 36, 38, 40,
            24, 27, 30, 33, 35, 38, 40, 42,
            29, 31, 34, 36, 38, 40, 42, 44,
            31, 34, 36, 38, 40, 42, 44, 46,
            33, 36, 38, 40, 42, 44, 46, 48,
        ]
    } else {
        [
            6, 10, 13, 16, 18, 23, 25, 27,
            10, 11, 13, 16, 18, 23, 25, 27,
            13, 13, 15, 18, 21, 24, 27, 29,
            16, 16, 18, 21, 24, 27, 29, 31,
            18, 18, 21, 24, 25, 28, 31, 33,
            23, 23, 24, 27, 28, 31, 33, 35,
            25, 25, 27, 29, 31, 33, 35, 37,
            27, 27, 29, 31, 33, 35, 37, 39,
        ]
    }
}

fn read_scaling_matrix(
    br: &mut BitReader<'_>,
    size: usize,
    default: &[i32],
    out: &mut [i32],
) -> Result<(), String> {
    let mut list = [16i32; 64];
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut use_default = false;
    for j in 0..size {
        if next_scale != 0 {
            let delta = br.read_se()?;
            next_scale = (last_scale + delta + 512) % 256;
            if j == 0 && next_scale == 0 {
                use_default = true;
            }
        }
        let value = if next_scale == 0 { last_scale } else { next_scale };
        list[j] = value;
        last_scale = value;
    }
    if use_default {
        out[..size].copy_from_slice(&default[..size]);
    } else if size == 16 {
        for z in 0..16 {
            out[ZIGZAG_4X4[z]] = list[z];
        }
    } else {
        for z in 0..64 {
            out[ZIGZAG_8X8[z]] = list[z];
        }
    }
    Ok(())
}

fn dequantize_8x8_scaled(q: &[i32; 64], qp: u8, scaling: &[i32; 64]) -> [i32; 64] {
    let qper = (qp / 6) as i32;
    let qrem = (qp % 6) as usize;
    let mut out = [0i32; 64];
    for i in 0..64 {
        let pc = pos_class_8x8(i / 8, i % 8);
        let scaled = q[i] * V8X8[qrem][pc] * scaling[i];
        out[i] = if qper >= 6 {
            scaled << (qper - 6)
        } else {
            (scaled + (1 << (5 - qper))) >> (6 - qper)
        };
    }
    out
}

fn dequantize_4x4_scaled(q: &[i32; 16], qp: u8, scaling: &[i32; 16]) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let qper = qp_clamped / 6;
    let v_row = &V_TABLE[qp_clamped % 6];
    let mut dq = [0i32; 16];
    for i in 0..16 {
        let scaled = q[i] * v_row[pos_class(i)] * scaling[i];
        dq[i] = if qper >= 4 {
            scaled << (qper - 4)
        } else {
            (scaled + (1 << (3 - qper))) >> (4 - qper)
        };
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

/// Dequantize & inverse-Hadamard Intra16x16 LumaDC coefficients with scaling.
fn dequantize_luma_dc_4x4_scaled(dc_q: &[i32; 16], qp: u8, scaling: i32) -> [i32; 16] {
    let qp_clamped = usize::from(qp.min(51));
    let v = V_TABLE[qp_clamped % 6][0];
    let qp_div6 = qp_clamped / 6;
    let inv = inv_hadamard_4x4(dc_q);
    let mut out = [0i32; 16];
    for i in 0..16 {
        let scaled = inv[i] * v * scaling;
        out[i] = if qp_div6 >= 2 {
            (scaled << (qp_div6 - 2)) >> 4
        } else {
            let shift = 6 - qp_div6;
            (scaled + (1 << (shift - 1))) >> shift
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
fn dequantize_chroma_dc_2x2_scaled(cdc_q: &[i32; 4], qpc: u8, scaling: i32) -> [i32; 4] {
    let ih = [
        cdc_q[0] + cdc_q[1] + cdc_q[2] + cdc_q[3],
        cdc_q[0] - cdc_q[1] + cdc_q[2] - cdc_q[3],
        cdc_q[0] + cdc_q[1] - cdc_q[2] - cdc_q[3],
        cdc_q[0] - cdc_q[1] - cdc_q[2] + cdc_q[3],
    ];
    let qp_clamped = usize::from(qpc.min(51));
    let v = V_TABLE[qp_clamped % 6][0];
    let qper = qp_clamped / 6;
    let mut out = [0i32; 4];
    for i in 0..4 {
        let scaled = ih[i] * v * scaling;
        let dq = if qper >= 4 {
            scaled << (qper - 4)
        } else {
            (scaled + (1 << (3 - qper))) >> (4 - qper)
        };
        out[i] = dq >> 1;
    }
    out
}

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

fn ebsp_to_rbsp(nal: &[u8]) -> Vec<u8> {
    if nal.is_empty() {
        return Vec::new();
    }
    let body = &nal[1..];
    let mut out = Vec::with_capacity(body.len());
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
    out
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

/// VBV-style rate controller choosing slice QP to hit target bitrate_kbps at fps
/// (or fixed QP when RateControlMode::Cqp is selected).
#[derive(Debug, Clone)]
pub struct RateController {
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub fps: u32,
    pub mode: RateControlMode,
    pub qp_min: u8,
    pub qp_max: u8,
    pub current_qp: u8,
    avg_qp_f64: f64,
    vbv_buffer_bits: i64,
    vbv_max_bits: i64,
    total_bits: u64,
    total_frames: u64,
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
        // The configured bitrate passes through: the 200 kbps floor was
        // artificial and silently rewrote every lower choice.
        let kbps = target_bitrate_kbps;
        let f = fps.max(1);
        let qmin = qp_min.min(51);
        let qmax = qp_max.clamp(qmin, 51);
        let vbv_max = match mode {
            RateControlMode::Cbr => i64::from(kbps) * 1000, // 1.0-second CBR VBV window
            _ => i64::from(kbps) * 4000,                    // 4.0-second VBR VBV window (absorbs scene cuts without QP spikes)
        };
        let initial_qp = match mode {
            RateControlMode::Cqp { qp } => qp.min(51),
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
            avg_qp_f64: f64::from(initial_qp),
            vbv_buffer_bits: vbv_max / 2,
            vbv_max_bits: vbv_max,
            total_bits: 0,
            total_frames: 0,
        }
    }

    pub fn select_qp(&self, is_idr: bool) -> u8 {
        match self.mode {
            RateControlMode::Cqp { qp } => {
                if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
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

    pub fn update_after_frame(&mut self, frame_bits: u64) {
        self.total_bits += frame_bits;
        self.total_frames += 1;
        if matches!(self.mode, RateControlMode::Cqp { .. }) {
            return;
        }
        let target_frame_bits = (i64::from(self.target_bitrate_kbps) * 1000) / i64::from(self.fps);
        self.vbv_buffer_bits = (self.vbv_buffer_bits + frame_bits as i64 - target_frame_bits)
            .clamp(0, self.vbv_max_bits);

        // Smooth ABR/VBR controller with anti-windup: prevents dark/fade scenes from slamming QP to qp_min
        // and prevents single scene cuts from spiking QP to 48-51 (which wrecks MSE-weighted PSNR).
        let fill_pct = (self.vbv_buffer_bits * 100) / self.vbv_max_bits.max(1);
        let ratio = (frame_bits as f64) / (target_frame_bits.max(1) as f64);
        let avg_ratio = if self.total_frames > 4 {
            let avg_b = (self.total_bits as f64) / (self.total_frames as f64);
            avg_b / (target_frame_bits.max(1) as f64)
        } else {
            ratio
        };
        if ratio >= 0.30 && ratio <= 3.0 {
            self.avg_qp_f64 = self.avg_qp_f64 * 0.92 + f64::from(self.current_qp) * 0.08;
        }
        let mut dqp = 0i32;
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
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let max_refs = config.max_ref_frames.clamp(1, 2);
        config.max_ref_frames = max_refs;
        // A picture that waits for a later picture is predicted from the
        // picture before it and from the picture after it, so the buffer the
        // sequence declares has to hold both of them.
        let sps_refs = if config.b_frames > 0 { 2 } else { max_refs };
        let sps_nal = build_sps_nal(w, h, mb_w, mb_h, fps, config.use_cabac, sps_refs);
        let pps_nal = build_pps_nal(config.use_cabac);
        let rate_ctrl = RateController::with_mode(
            config.bitrate_kbps,
            config.max_bitrate_kbps,
            fps,
            config.rate_control,
            config.qp_min,
            config.qp_max,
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

    /// True when the picture that is about to be coded starts a new sequence.
    fn picture_is_idr(&self, y: &[u8], force_keyframe: bool) -> bool {
        let temporal_mad = self.compute_temporal_mad(y);
        let scene_cut = self.has_ref && self.frames_since_idr >= 12 && temporal_mad > 45.0;
        force_keyframe
            || !self.has_ref
            || scene_cut
            || (self.frames_since_idr >= self.keyframe_interval)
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
        let start = Instant::now();
        let qp = self.rate_ctrl.select_qp(is_idr);
        let qp_delta = i32::from(qp) - 26;
        let raw_yuv_bytes = y.len() + u.len() + v.len();

        let mut bw = BitWriter::new();
        let mut next_recon_y = vec![128u8; self.width * self.height];
        let mut next_recon_u = vec![128u8; (self.width / 2) * (self.height / 2)];
        let mut next_recon_v = vec![128u8; (self.width / 2) * (self.height / 2)];

        let w4 = self.mb_w * 4;
        let h4 = self.mb_h * 4;
        let w2 = self.mb_w * 2;
        let h2 = self.mb_h * 2;
        let mut nz_luma = vec![0u8; w4 * h4];
        let mut nz_u = vec![0u8; w2 * h2];
        let mut nz_v = vec![0u8; w2 * h2];
        let mut mb_is_intra = vec![is_idr; self.mb_w * self.mb_h];
        let mut mb_is_8x8 = vec![false; self.mb_w * self.mb_h];
        let mut mb_qps = vec![qp; self.mb_w * self.mb_h];
        let mut mb_refs = vec![if is_idr { -1i8 } else { 0i8 }; self.mb_w * self.mb_h];
        let frame_vaq_qps = compute_frame_vaq_qps(y, self.width, self.height, self.mb_w, self.mb_h, qp, self.rate_ctrl.qp_min);
        let mut frame_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];

        let mut skipped_mbs = 0usize;
        let mut intra_mbs = 0usize;
        let mut inter_mbs = 0usize;
        let mut used_threads = 1usize;

        if is_idr {
            self.frame_num = 0;
            bw.write_ue(0); // first_mb_in_slice
            bw.write_ue(7); // slice_type = I (all I)
            bw.write_ue(0); // pic_parameter_set_id
            bw.write_bits(0, 4); // frame_num (4 bits)
            bw.write_ue(self.idr_pic_id % 65535); // idr_pic_id
            bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
            bw.write_bit(false); // no_output_of_prior_pics_flag
            bw.write_bit(false); // long_term_reference_flag
            bw.write_se(qp_delta); // slice_qp_delta
            bw.write_ue(0); // disable_deblocking_filter_idc = 0 (in-loop §8.7 deblocking enabled)
            bw.write_se(0); // slice_alpha_c0_offset_div2
            bw.write_se(0); // slice_beta_offset_div2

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
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
        } else {
            // Multicore diamond motion estimation for all macroblocks
            let mb_coords: Vec<(usize, usize)> = (0..self.mb_h)
                .flat_map(|mby| (0..self.mb_w).map(move |mbx| (mbx, mby)))
                .collect();
            let hpel = HpelRef::build(&self.recon_y, self.width, self.height);
            let w = self.width;
            let h = self.height;
            let (mvs, me_receipt) =
                parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
                    diamond_motion_search(y, &hpel, w, h, mbx, mby)
                });
            used_threads = me_receipt.threads;

            bw.write_ue(0); // first_mb_in_slice
            bw.write_ue(5); // slice_type = P (all P)
            bw.write_ue(0); // pic_parameter_set_id
            bw.write_bits(self.frame_num & 0x0F, 4); // frame_num
            bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
            let multi_ref = self.config.use_cabac
                && self.config.max_ref_frames >= 2
                && self.has_prev_ref
                && kind == PictureKind::Anchor;
            if multi_ref {
                bw.write_bit(true); // num_ref_idx_active_override_flag = 1
                bw.write_ue(1);     // num_ref_idx_l0_active_minus1 = 1 (2 active L0 refs)
            } else {
                bw.write_bit(false); // num_ref_idx_active_override_flag = 0
            }
            // ITU-T H.264 clause 7.3.3: a picture that is not coded as an
            // intra picture carries the flag for its reference list whether
            // it is kept as a reference or not.
            bw.write_bit(false); // ref_pic_list_modification_flag_l0
            if kind == PictureKind::Anchor {
                bw.write_bit(false); // adaptive_ref_pic_marking_mode_flag
            }
            if self.config.use_cabac {
                bw.write_ue(0); // cabac_init_idc = 0
            }
            bw.write_se(qp_delta); // slice_qp_delta
            bw.write_ue(0); // disable_deblocking_filter_idc = 0 (in-loop §8.7 deblocking enabled)
            bw.write_se(0); // slice_alpha_c0_offset_div2
            bw.write_se(0); // slice_beta_offset_div2

            // Track coded quarter-pel MVs per macroblock for H.264 MV prediction (Section 8.4.1.3)
            let ref1_mvs: Vec<(i32, i32, u32)> = if multi_ref {
                // compute.threads decides the MV tracking thread count; the
                // picture geometry bounds the number of chunks.
                let num_threads = self.mv_track_threads.min(self.mb_h.max(1));
                let rows_per_chunk = self.mb_h.div_ceil(num_threads);
                let mut out = vec![(0i32, 0i32, u32::MAX); self.mb_w * self.mb_h];
                let mb_w = self.mb_w;
                let w = self.width;
                let h = self.height;
                let prev_y = &self.prev_recon_y;
                let qp_thresh = u32::from(qp) * 16;
                std::thread::scope(|sc| {
                    for (chunk_idx, chunk) in out.chunks_mut(rows_per_chunk * mb_w).enumerate() {
                        let start_row = chunk_idx * rows_per_chunk;
                        let mvs_slice = &mvs[start_row * mb_w..(start_row * mb_w + chunk.len()).min(mvs.len())];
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

            let mut mb_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];
            if self.config.use_cabac {
                bw.write_cabac_align_one_bits();
                let mut cabac = CabacEncoder::new();
                let mut ctx = init_cabac_contexts(CabacSliceType::P, qp);
                let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
                let mut cur_qp = qp;
                let total_mbs = self.mb_w * self.mb_h;
                for (idx, &(mvx, mvy, sad)) in mvs.iter().enumerate() {
                    let (mbx, mby) = mb_coords[idx];
                    let (mvp_x, mvp_y) = predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0);
                    let (skip_x, skip_y) = predict_skip_mv_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby);
                    let skip_thresh = u32::from(qp) * 10;
                    let can_skip = mvx == skip_x
                        && mvy == skip_y
                        && sad <= skip_thresh
                        && chroma_skip_ok(u, v, &self.recon_u, &self.recon_v, self.width / 2, self.height / 2, mbx, mby, skip_x, skip_y, qp);

                    let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                    let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];

                    if can_skip {
                        cabac.encode_mb_skip_flag(&mut ctx, CabacSliceType::P, left_not_skip, top_not_skip, true);
                        st.mark_skip(mbx, mby);
                        copy_mb_from_ref(
                            &self.recon_y, &self.recon_u, &self.recon_v,
                            &mut next_recon_y, &mut next_recon_u, &mut next_recon_v,
                            self.width, self.height, mbx, mby, skip_x, skip_y,
                        );
                        clear_mb_nz(&mut nz_luma, &mut nz_u, &mut nz_v, self.mb_w, mbx, mby);
                        mb_mvs[idx] = (skip_x, skip_y);
                        frame_mvs[idx] = (skip_x, skip_y);
                        mb_refs[idx] = 0;
                        mb_qps[idx] = cur_qp;
                        skipped_mbs += 1;
                    } else {
                        cabac.encode_mb_skip_flag(&mut ctx, CabacSliceType::P, left_not_skip, top_not_skip, false);
                        // RDO Intra-in-P: evaluate all available I_16x16 modes (V, H, DC, Plane) with SATD
                        let mut best_intra_satd = u32::MAX;
                        for mode in [2u8, 0, 1, 3] {
                            if (mode == 0 && mby == 0) || (mode == 1 && mbx == 0) || (mode == 3 && (mbx == 0 || mby == 0)) {
                                continue;
                            }
                            let ip = build_intra16_pred(&next_recon_y, self.width, self.height, mbx, mby, u32::from(mode));
                            let isatd = mb_satd_16x16(y, self.width, self.height, mbx * 16, mby * 16, &ip);
                            if isatd < best_intra_satd {
                                best_intra_satd = isatd;
                            }
                        }
                        let mut inter_pred_mb = [0u8; 256];
                        for dy in 0..16 {
                            let py = (mby * 16 + dy).min(self.height - 1) as i32;
                            for dx in 0..16 {
                                let px = (mbx * 16 + dx).min(self.width - 1) as i32;
                                inter_pred_mb[dy * 16 + dx] = sample_luma_qpel(&self.recon_y, self.width, self.height, px, py, mvx, mvy);
                            }
                        }
                        let inter_satd = mb_satd_16x16(y, self.width, self.height, mbx * 16, mby * 16, &inter_pred_mb);
                        let lambda_satd = (0.85_f64 * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0)).max(1.0) as u32;
                        let prefer_intra = best_intra_satd + 12 * lambda_satd < inter_satd && inter_satd > u32::from(qp) * 48;
                        if prefer_intra {
                            let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                            encode_intra_16x16_mb_cabac(
                                &mut cabac, &mut ctx, &mut st,
                                y, u, v,
                                &mut next_recon_y, &mut next_recon_u, &mut next_recon_v,
                                &mut nz_luma,
                                self.width, self.height, self.mb_w, mbx, mby, target_qp, &mut cur_qp, true,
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
                                let (mvp1_x, mvp1_y) = predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 1);
                                let (r1x, r1y, r1_sad) = ref1_mvs[idx];
                                if r1_sad + 3 * lambda_satd < sad {
                                    chosen_ref = 1;
                                    c_mvx = r1x;
                                    c_mvy = r1y;
                                    c_mvpx = mvp1_x;
                                    c_mvpy = mvp1_y;
                                }
                            }
                            let left_ref_nz = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)] && mb_refs[mby * self.mb_w + mbx - 1] > 0;
                            let top_ref_nz = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)] && mb_refs[(mby - 1) * self.mb_w + mbx] > 0;
                            let (ry_ref, ru_ref, rv_ref) = if chosen_ref == 1 {
                                (&self.prev_recon_y[..], &self.prev_recon_u[..], &self.prev_recon_v[..])
                            } else {
                                (&self.recon_y[..], &self.recon_u[..], &self.recon_v[..])
                            };
                            let used_8x8 = encode_inter_16x16_mb_cabac(
                                &mut cabac, &mut ctx, &mut st,
                                y, u, v,
                                ry_ref, ru_ref, rv_ref,
                                &mut next_recon_y, &mut next_recon_u, &mut next_recon_v,
                                &mut nz_luma,
                                self.width, self.height, self.mb_w, mbx, mby,
                                c_mvx, c_mvy, c_mvpx, c_mvpy, target_qp, &mut cur_qp,
                                multi_ref, chosen_ref, left_ref_nz, top_ref_nz,
                                false, 0,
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
                let (mvp_x, mvp_y) = predict_mv_16x16(&mb_mvs, &mb_is_intra, self.mb_w, mbx, mby);
                let (skip_x, skip_y) = predict_skip_mv(&mb_mvs, &mb_is_intra, self.mb_w, mbx, mby);
                let skip_thresh = u32::from(qp) * 10;

                // Emit P_Skip when skip_mv matches quarter-pel MV and residual is negligible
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
                    // RDO Intra-in-P check: on scene cuts/occlusions, Intra 16x16 beats Inter
                    let intra_var_sad = {
                        let mut sum = 0u32;
                        let mut cnt = 0u32;
                        let bx0 = mbx * 16;
                        let by0 = mby * 16;
                        if mby > 0 {
                            for dx in 0..16 {
                                sum += u32::from(next_recon_y[(by0 - 1) * w + (bx0 + dx).min(w - 1)]);
                                cnt += 1;
                            }
                        }
                        if mbx > 0 {
                            for dy in 0..16 {
                                sum += u32::from(next_recon_y[(by0 + dy).min(h - 1) * w + (bx0 - 1)]);
                                cnt += 1;
                            }
                        }
                        let dc = if cnt > 0 { ((sum + cnt / 2) / cnt) as u8 } else { 128u8 };
                        mb_sad(y, w, h, bx0, by0, &[dc; 256])
                    };
                    if intra_var_sad + 384 < sad {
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

        // Apply ITU-T H.264 §8.7 in-loop deblocking filter so DPB reference matches compliant decoders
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
                    mv_l0: if m_intra { (0, 0) } else { (frame_mvs[mbi].0 as i16, frame_mvs[mbi].1 as i16) },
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

        let nal_header = if is_idr {
            0x65
        } else if kind == PictureKind::Anchor {
            0x41
        } else {
            0x01
        };
        let nal = rbsp_to_ebsp(nal_header, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);

        self.rate_ctrl.update_after_frame((avcc_sample.len() as u64) * 8);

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
        let qp = self.rate_ctrl.select_qp(false);
        let qp_delta = i32::from(qp) - 26;
        let raw_yuv_bytes = picture.y.len() + picture.u.len() + picture.v.len();
        let w = self.width;
        let h = self.height;

        let mut bw = BitWriter::new();
        let mut next_recon_y = vec![128u8; w * h];
        let mut next_recon_u = vec![128u8; (w / 2) * (h / 2)];
        let mut next_recon_v = vec![128u8; (w / 2) * (h / 2)];
        let w4 = self.mb_w * 4;
        let mut nz_luma = vec![0u8; w4 * self.mb_h * 4];
        let mut mb_qps = vec![qp; self.mb_w * self.mb_h];
        let mut mb_is_intra = vec![false; self.mb_w * self.mb_h];
        let mut mb_is_8x8 = vec![false; self.mb_w * self.mb_h];
        let mut mb_refs = vec![0i8; self.mb_w * self.mb_h];
        let mut frame_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];
        let frame_vaq_qps = compute_frame_vaq_qps(
            &picture.y,
            w,
            h,
            self.mb_w,
            self.mb_h,
            qp,
            self.rate_ctrl.qp_min,
        );

        // The picture before it is the first reference list and the picture
        // after it is the second one.
        let mb_coords: Vec<(usize, usize)> = (0..self.mb_h)
            .flat_map(|mby| (0..self.mb_w).map(move |mbx| (mbx, mby)))
            .collect();
        let hpel_l0 = HpelRef::build(&self.prev_recon_y, w, h);
        let hpel_l1 = HpelRef::build(&self.recon_y, w, h);
        let (mvs_l0, me_receipt) =
            parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
                diamond_motion_search(&picture.y, &hpel_l0, w, h, mbx, mby)
            });
        let used_threads = me_receipt.threads;
        let (mvs_l1, _) = parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
            diamond_motion_search(&picture.y, &hpel_l1, w, h, mbx, mby)
        });

        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(6); // slice_type = B (all B)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(self.frame_num & 0x0F, 4); // frame_num
        bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // direct_spatial_mv_pred_flag
        bw.write_bit(true); // num_ref_idx_active_override_flag = 1
        bw.write_ue(0); // num_ref_idx_l0_active_minus1
        bw.write_ue(0); // num_ref_idx_l1_active_minus1
        // ITU-T H.264 clause 7.3.3: a B picture carries the flag for each of
        // its two reference lists whether it is kept as a reference or not.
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
        let total_mbs = self.mb_w * self.mb_h;
        let mut mb_mvs = vec![(0i32, 0i32); total_mbs];
        let lambda = (0.85_f64 * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0)).max(1.0) as u64;

        for idx in 0..total_mbs {
            let mbx = idx % self.mb_w;
            let mby = idx / self.mb_w;
            let (mv_l0x, mv_l0y, sad_l0) = mvs_l0[idx];
            let (mv_l1x, mv_l1y, sad_l1) = mvs_l1[idx];
            let (mvp_l0x, mvp_l0y) =
                predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0);
            let (mvp_l1x, mvp_l1y) =
                predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 1);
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
            cabac.encode_mb_skip_flag(&mut ctx, CabacSliceType::B, left_not_skip, top_not_skip, false);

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

        // Apply ITU-T H.264 §8.7 in-loop deblocking filter so the picture
        // matches the one a compliant decoder builds.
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

        // The picture is not kept as a reference, so the pictures that follow
        // it are still predicted from the picture before it.
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr += 1;

        let nal = rbsp_to_ebsp(0x01, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);
        self.rate_ctrl.update_after_frame((avcc_sample.len() as u64) * 8);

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

/// ITU-T H.264 §8.4.1.1 ref_idx-aware P_Skip MV derivation (P_Skip always uses ref_idx_l0 = 0).
fn predict_skip_mv_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
) -> (i32, i32) {
    if mbx == 0 || mby == 0 {
        return (0, 0);
    }
    let ia = mby * mb_w + mbx - 1;
    let ib = (mby - 1) * mb_w + mbx;
    if (mb_refs[ia] == 0 && mb_mvs[ia] == (0, 0)) || (mb_refs[ib] == 0 && mb_mvs[ib] == (0, 0)) {
        return (0, 0);
    }
    predict_mv_16x16_ref(mb_mvs, mb_refs, mb_w, mbx, mby, 0)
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
    sad * 4 <= u32::from(qp) * 6
}


/// Precomputed ITU-T H.264 §8.4.2.2.1 half-pel planes (full, h, v, hv) for O(1) quarter-pel lookup.
struct HpelRef {
    w: usize,
    h: usize,
    full: Vec<u8>,
    half_h: Vec<u8>,
    half_v: Vec<u8>,
    half_hv: Vec<u8>,
}

impl HpelRef {
    fn build(plane: &[u8], w: usize, h: usize) -> Self {
        let len = w * h;
        let mut half_h = vec![0u8; len];
        let mut half_v = vec![0u8; len];
        let mut half_hv = vec![0u8; len];
        let mut tmp_h = vec![0i32; len];

        for y in 0..h {
            let yi = y as i32;
            let row = y * w;
            for x in 0..w {
                let xi = x as i32;
                let hh = luma_hpel_h(plane, w, h, xi, yi);
                tmp_h[row + x] = hh;
                half_h[row + x] = ((hh + 16) >> 5).clamp(0, 255) as u8;
                let hv = luma_hpel_v(plane, w, h, xi, yi);
                half_v[row + x] = ((hv + 16) >> 5).clamp(0, 255) as u8;
            }
        }
        let sample_tmp = |x: i32, y: i32| -> i32 {
            let cx = x.clamp(0, (w - 1) as i32) as usize;
            let cy = y.clamp(0, (h - 1) as i32) as usize;
            tmp_h[cy * w + cx]
        };
        for y in 0..h {
            let yi = y as i32;
            let row = y * w;
            for x in 0..w {
                let xi = x as i32;
                let j1 = sample_tmp(xi, yi - 2)
                    - 5 * sample_tmp(xi, yi - 1)
                    + 20 * sample_tmp(xi, yi)
                    + 20 * sample_tmp(xi, yi + 1)
                    - 5 * sample_tmp(xi, yi + 2)
                    + sample_tmp(xi, yi + 3);
                half_hv[row + x] = ((j1 + 512) >> 10).clamp(0, 255) as u8;
            }
        }
        Self {
            w,
            h,
            full: plane.to_vec(),
            half_h,
            half_v,
            half_hv,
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

/// Multi-scale +/-16 integer diamond search + half-pel + quarter-pel refinement (returns quarter-pel MV).
fn diamond_motion_search(
    cur_y: &[u8],
    hpel: &HpelRef,
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
) -> (i32, i32, u32) {
    let ref_y = &hpel.full;
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    let sad_int = |dx: i32, dy: i32| -> u32 {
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

    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut best_sad = sad_int(0, 0);
    if best_sad < 160 {
        return (0, 0, best_sad);
    }

    for step in [8i32, 4, 2, 1] {
        loop {
            let mut improved = false;
            let candidates = [
                (best_dx - step, best_dy),
                (best_dx + step, best_dy),
                (best_dx, best_dy - step),
                (best_dx, best_dy + step),
                (best_dx - step, best_dy - step),
                (best_dx + step, best_dy + step),
                (best_dx - step, best_dy + step),
                (best_dx + step, best_dy - step),
            ];
            for (cx, cy) in candidates {
                if cx.abs() <= 16 && cy.abs() <= 16 {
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

    // Half-pel & quarter-pel refinement using exact ITU-T §8.4.2.2.1 6-tap Wiener MC
    let sad_qpel = |qx: i32, qy: i32| -> u32 {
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
    // Quarter-pel 4-neighbor refinement
    for &(ox, oy) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let s = sad_qpel(best_qx + ox, best_qy + oy) + 12;
        if s < best_qsad {
            best_qsad = s;
            best_qx += ox;
            best_qy += oy;
        }
    }
    (best_qx, best_qy, best_qsad)
}

/// ITU-T H.264 Section 8.3.4.1: Chroma 8x8 Intra DC prediction (4x4 sub-block rules).
fn predict_chroma_8x8(recon: &[u8], cw: usize, ch: usize, mbx: usize, mby: usize, mode: u32) -> [u8; 64] {
    if mode == 0 { return predict_chroma_dc_8x8(recon, cw, ch, mbx, mby); }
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

fn predict_chroma_dc_8x8(recon: &[u8], cw: usize, ch: usize, mbx: usize, mby: usize) -> [u8; 64] {
    let bx = mbx * 8;
    let by = mby * 8;
    let has_top = mby > 0;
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
    let mut cdc = [0i32; 4];
    let mut ac_q = [[0i32; 15]; 4];
    let mut q_blocks = [[0i32; 16]; 4];
    let mut has_ac_nz = false;

    for by4 in 0..2 {
        for bx4 in 0..2 {
            let bidx = by4 * 2 + bx4;
            let mut res = [0i32; 16];
            for dy in 0..4 {
                for dx in 0..4 {
                    let px = (bx + bx4 * 4 + dx).min(cw - 1);
                    let py = (by + by4 * 4 + dy).min(ch - 1);
                    let p = i32::from(pred[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                    res[dy * 4 + dx] = i32::from(src[py * cw + px]) - p;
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
            for dy in 0..4 {
                for dx in 0..4 {
                    let px = (bx + bx4 * 4 + dx).min(cw - 1);
                    let py = (by + by4 * 4 + dy).min(ch - 1);
                    let p = i32::from(pred[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                    recon[py * cw + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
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
    mb_skipped: Vec<bool>,
    mb_is_i4x4: Vec<bool>,
    mb_is_intra: Vec<bool>,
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
            mb_skipped: vec![false; total],
            mb_is_i4x4: vec![false; total],
            mb_is_intra: vec![false; total],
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
        let cb = if mby > 0 { arr[self.mb_idx(mbx, mby - 1)] } else { unavail };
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
        let cb = if by > 0 { arr[(by - 1) * stride + bx] } else { unavail };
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
        } else if mby > 0 {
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
        let cb = if mby > 0 {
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
        let top = if mby > 0 {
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
    let mut sum_lv = 0.0_f64;
    for mby in 0..mb_h {
        let by = mby * 16;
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
            log_vars[mby * mb_w + mbx] = lv;
            sum_lv += lv;
        }
    }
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
) {
    let has_top = mby > 0;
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

    if has_top {
        let mut pred_v = [0u8; 256];
        for dy in 0..16 {
            for dx in 0..16 {
                pred_v[dy * 16 + dx] = recon_y[(by - 1) * w + (bx + dx).min(w - 1)];
            }
        }
        let s = mb_sad(y, w, h, bx, by, &pred_v);
        if s < best_sad { best_sad = s; best_mode = 0; best_pred = pred_v; }
    }
    if has_left {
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
    let mut dc_zz = [0i32; 16];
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

    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let pred_u = predict_chroma_dc_8x8(recon_u, cw, ch, mbx, mby);
    let pred_v = predict_chroma_dc_8x8(recon_v, cw, ch, mbx, mby);
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, true);
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, true);

    let cbp_chroma: u8 = if u_ac_nz || v_ac_nz { 2 } else if u_dc_nz || v_dc_nz { 1 } else { 0 };
    let idx = st.mb_idx(mbx, mby);

    if in_p_slice {
        cabac.encode_mb_type_p_intra_16x16(ctx, best_mode, has_luma_ac, cbp_chroma);
    } else {
        let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
        let top_not_i4 = mby > 0 && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
        cabac.encode_mb_type_i_16x16(ctx, left_not_i4, top_not_i4, best_mode, has_luma_ac, cbp_chroma);
    }
    cabac.encode_intra_chroma_pred_mode(ctx, false, false, 0);
    let dq_qp = i32::from(qp) - i32::from(*cur_qp);
    cabac.encode_mb_qp_delta(ctx, st.prev_qp_delta_nz, dq_qp);
    st.prev_qp_delta_nz = dq_qp != 0;
    *cur_qp = qp;

    st.mb_skipped[idx] = false;
    st.mb_is_i4x4[idx] = false;
    st.mb_is_intra[idx] = true;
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
) -> bool {
    let bx = mbx * 16;
    let by = mby * 16;
    let mvd_x = mvx - mvp_x;
    let mvd_y = mvy - mvp_y;

    if b_slice {
        // ITU-T H.264 clause 9.3.3.1.1.3 counts the neighbouring macroblocks
        // that are neither skipped nor direct. Every macroblock of this
        // picture is predicted, so only their presence counts.
        let inc = usize::from(mbx > 0) + usize::from(mby > 0);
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

    let mut pred16 = [0i32; 256];
    let mut res16 = [0i32; 256];
    let mut orig16 = [0i32; 256];
    for dy in 0..16 {
        let py = (by + dy).min(h - 1);
        for dx in 0..16 {
            let px = (bx + dx).min(w - 1);
            let o = i32::from(y[py * w + px]);
            let p = i32::from(sample_luma_qpel(ref_y, w, h, px as i32, py as i32, mvx, mvy));
            orig16[dy * 16 + dx] = o;
            pred16[dy * 16 + dx] = p;
            res16[dy * 16 + dx] = o - p;
        }
    }

    // Candidate A: 4x4 transform
    let mut luma_4x4_zz = [[0i32; 16]; 16];
    let mut recon_4x4 = [0u8; 256];
    let mut cbp_luma_4x4 = 0u8;
    let mut ssd_4x4 = 0u64;
    let mut cost_bits_4x4 = 0u64;
    for blk_y in 0..4 {
        for blk_x in 0..4 {
            let blk_idx = blk_y * 4 + blk_x;
            let mut res = [0i32; 16];
            for dy in 0..4 {
                for dx in 0..4 {
                    res[dy * 4 + dx] = res16[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)];
                }
            }
            let dct = forward_dct_4x4(&res);
            let q = quantize_4x4_trellis(&dct, qp, false);
            let mut any_nz = false;
            for z in 0..16 {
                let c = q[ZIGZAG_4X4[z]];
                luma_4x4_zz[blk_idx][z] = c;
                if c != 0 {
                    any_nz = true;
                    cost_bits_4x4 += 3 + u64::from(c.unsigned_abs().min(32));
                }
            }
            if any_nz {
                let sub8 = (blk_y / 2) * 2 + (blk_x / 2);
                cbp_luma_4x4 |= 1 << sub8;
                cost_bits_4x4 += 2;
                let dq = dequantize_4x4(&q, qp);
                let idct = inverse_dct_4x4(&dq);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let off = (blk_y * 4 + dy) * 16 + (blk_x * 4 + dx);
                        let r = (pred16[off] + idct[dy * 4 + dx]).clamp(0, 255);
                        recon_4x4[off] = r as u8;
                        let d = orig16[off] - r;
                        ssd_4x4 += (d * d) as u64;
                    }
                }
            } else {
                for dy in 0..4 {
                    for dx in 0..4 {
                        let off = (blk_y * 4 + dy) * 16 + (blk_x * 4 + dx);
                        let r = pred16[off].clamp(0, 255);
                        recon_4x4[off] = r as u8;
                        let d = orig16[off] - r;
                        ssd_4x4 += (d * d) as u64;
                    }
                }
            }
        }
    }

    // Candidate B: 8x8 transform (High profile)
    let mut luma_8x8_zz = [[0i32; 64]; 4];
    let mut recon_8x8 = [0u8; 256];
    let mut cbp_luma_8x8 = 0u8;
    let mut ssd_8x8 = 0u64;
    let mut cost_bits_8x8 = 0u64;
    for sub8 in 0..4 {
        let sy = (sub8 / 2) * 8;
        let sx = (sub8 % 2) * 8;
        let mut res = [0i32; 64];
        for dy in 0..8 {
            for dx in 0..8 {
                res[dy * 8 + dx] = res16[(sy + dy) * 16 + (sx + dx)];
            }
        }
        let dct = forward_dct_8x8(&res);
        let q = quantize_8x8_trellis(&dct, qp, false);
        let mut any_nz = false;
        for z in 0..64 {
            let c = q[ZIGZAG_8X8[z]];
            luma_8x8_zz[sub8][z] = c;
            if c != 0 {
                any_nz = true;
                cost_bits_8x8 += 3 + u64::from(c.unsigned_abs().min(32));
            }
        }
        if any_nz {
            cbp_luma_8x8 |= 1 << sub8;
            let dq = dequantize_8x8(&q, qp);
            let idct = inverse_dct_8x8(&dq);
            for dy in 0..8 {
                for dx in 0..8 {
                    let off = (sy + dy) * 16 + (sx + dx);
                    let r = (pred16[off] + idct[dy * 8 + dx]).clamp(0, 255);
                    recon_8x8[off] = r as u8;
                    let d = orig16[off] - r;
                    ssd_8x8 += (d * d) as u64;
                }
            }
        } else {
            for dy in 0..8 {
                for dx in 0..8 {
                    let off = (sy + dy) * 16 + (sx + dx);
                    let r = pred16[off].clamp(0, 255);
                    recon_8x8[off] = r as u8;
                    let d = orig16[off] - r;
                    ssd_8x8 += (d * d) as u64;
                }
            }
        }
    }

    let lambda = lambda_for_qp(qp) as u64;
    let rd_4x4 = ssd_4x4 + lambda * cost_bits_4x4;
    let rd_8x8 = ssd_8x8 + lambda * cost_bits_8x8;
    let use_8x8 = cbp_luma_8x8 != 0 && rd_8x8 <= rd_4x4;
    let cbp_luma = if use_8x8 { cbp_luma_8x8 } else { cbp_luma_4x4 };
    let chosen_recon = if use_8x8 { &recon_8x8 } else { &recon_4x4 };
    for dy in 0..16 {
        let py = (by + dy).min(h - 1);
        for dx in 0..16 {
            let px = (bx + dx).min(w - 1);
            recon_y[py * w + px] = chosen_recon[dy * 16 + dx];
        }
    }

    let cw = w / 2;
    let ch = h / 2;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
    let mut pred_u = [128u8; 64];
    let mut pred_v = [128u8; 64];
    for dy in 0..8 {
        for dx in 0..8 {
            let cx = (mbx * 8 + dx) as i32;
            let cy = (mby * 8 + dy) as i32;
            pred_u[dy * 8 + dx] = sample_chroma_mc(ref_u, cw, ch, cx, cy, mvx, mvy);
            pred_v[dy * 8 + dx] = sample_chroma_mc(ref_v, cw, ch, cx, cy, mvx, mvy);
        }
    }
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, false);
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, false);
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
    if cbp_luma != 0 {
        let left_8x8 = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)] && st.mb_transform_8x8[st.mb_idx(mbx - 1, mby)];
        let top_8x8 = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)] && st.mb_transform_8x8[st.mb_idx(mbx, mby - 1)];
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
    let pred_u = predict_chroma_dc_8x8(recon_u, cw, ch, mbx, mby);
    let pred_v = predict_chroma_dc_8x8(recon_v, cw, ch, mbx, mby);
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
    for dy in 0..8 {
        for dx in 0..8 {
            let cx = (mbx * 8 + dx) as i32;
            let cy = (mby * 8 + dy) as i32;
            pred_u[dy * 8 + dx] = sample_chroma_mc(ref_u, cw, ch, cx, cy, mvx, mvy);
            pred_v[dy * 8 + dx] = sample_chroma_mc(ref_v, cw, ch, cx, cy, mvx, mvy);
        }
    }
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
    for dy in 0..16 {
        let py = (mby * 16 + dy).min(h - 1);
        for dx in 0..16 {
            let px = (mbx * 16 + dx).min(w - 1);
            recon_y[py * w + px] = sample_luma_qpel(ref_y, w, h, px as i32, py as i32, mvx, mvy);
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    for dy in 0..8 {
        let py = (mby * 8 + dy).min(ch - 1);
        for dx in 0..8 {
            let px = (mbx * 8 + dx).min(cw - 1);
            recon_u[py * cw + px] =
                sample_chroma_mc(ref_u, cw, ch, px as i32, py as i32, mvx, mvy);
            recon_v[py * cw + px] =
                sample_chroma_mc(ref_v, cw, ch, px as i32, py as i32, mvx, mvy);
        }
    }
}

fn build_sps_nal(width: usize, height: usize, mb_w: usize, mb_h: usize, fps: u32, use_cabac: bool, max_ref_frames: u8) -> Vec<u8> {
    let level_idc: u32 = if mb_w * mb_h > 8704 { 51 } else { 42 };
    let mut bw = BitWriter::new();
    bw.write_bits(if use_cabac { 100 } else { 66 }, 8); // profile_idc = High (100) for CABAC+8x8, Baseline (66) for CAVLC
    bw.write_bits(if use_cabac { 0x00 } else { 0xC0 }, 8); // constraint flags
    bw.write_bits(level_idc, 8); // level_idc
    bw.write_ue(0); // seq_parameter_set_id
    if use_cabac {
        bw.write_ue(1); // chroma_format_idc = 1 (4:2:0)
        bw.write_ue(0); // bit_depth_luma_minus8 = 0
        bw.write_ue(0); // bit_depth_chroma_minus8 = 0
        bw.write_bit(false); // qpprime_y_zero_transform_bypass_flag
        bw.write_bit(false); // seq_scaling_matrix_present_flag
    }
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 (4 bits)
    bw.write_ue(0); // pic_order_cnt_type = 0
    bw.write_ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4 (8 bits)
    bw.write_ue(if use_cabac { u32::from(max_ref_frames.clamp(1, 2)) } else { 1 }); // max_num_ref_frames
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
    // VUI parameters (timing_info only -- no encoder/app strings)
    bw.write_bit(true); // vui_parameters_present_flag
    bw.write_bit(false); // aspect_ratio_info_present_flag
    bw.write_bit(false); // overscan_info_present_flag
    bw.write_bit(false); // video_signal_type_present_flag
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

fn build_pps_nal(use_cabac: bool) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_bit(use_cabac); // entropy_coding_mode_flag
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
    if use_cabac {
        bw.write_bit(true); // transform_8x8_mode_flag = true (High profile 8x8 DCT)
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

#[derive(Debug, Clone)]
pub struct DecodedYuvFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// The two-reference form uses truncated rather than unsigned Exp-Golomb.
fn read_ref_index(br: &mut BitReader<'_>, active_minus1: u32) -> Result<u8, String> {
    let index = if active_minus1 == 1 { 1 - br.read_bit()? } else { br.read_ue()? };
    if index > active_minus1 {
        return Err(format!("invalid reference index {index}"));
    }
    u8::try_from(index).map_err(|_| "Invalid picture reference".into())
}

#[derive(Clone, Copy)]
struct MotionBlock {
    reference: i16,
    vector: (i32, i32),
}

struct MotionGrid {
    stride: usize,
    blocks: Vec<Option<MotionBlock>>,
}

impl MotionGrid {
    fn at(&self, x: usize, y: usize) -> Option<MotionBlock> {
        if x < self.stride && y < self.blocks.len() / self.stride { self.blocks[y * self.stride + x] } else { None }
    }

    fn direct_reference(&self, x: usize, y: usize) -> i16 {
        [self.at(x.wrapping_sub(1), y), self.at(x, y.wrapping_sub(1)),
         self.at(x + 4, y.wrapping_sub(1)).or_else(|| self.at(x.wrapping_sub(1), y.wrapping_sub(1)))]
            .into_iter().flatten().map(|b| b.reference).filter(|&r| r >= 0).min().unwrap_or(-1)
    }

    fn store(&mut self, x: usize, y: usize, width: usize, height: usize, block: MotionBlock) {
        for row in y..y + height {
            let start = row * self.stride + x;
            self.blocks[start..start + width].fill(Some(block));
        }
    }

    fn prediction(&self, x: usize, y: usize, width: usize, height: usize, reference: u8, skip: bool) -> (i32, i32) {
        let at = |column: usize, row: usize| {
            if column < self.stride && row < self.blocks.len() / self.stride {
                self.blocks[row * self.stride + column]
            } else {
                None
            }
        };
        let left = at(x.wrapping_sub(1), y);
        let above = at(x, y.wrapping_sub(1));
        let diagonal = at(x + width, y.wrapping_sub(1))
            .or_else(|| at(x.wrapping_sub(1), y.wrapping_sub(1)));
        if skip && [left, above].iter().any(|n| n.is_none_or(|b| b.reference == 0 && b.vector == (0, 0))) {
            return (0, 0);
        }
        let matching = |b: &MotionBlock| b.reference == i16::from(reference);
        let preferred = match (width, height) {
            (4, 2) if y % 4 == 0 => above,
            (4, 2) => left,
            (2, 4) if x % 4 == 0 => left,
            (2, 4) => diagonal,
            _ => None,
        };
        if let Some(block) = preferred.filter(matching) { return block.vector; }
        let zero = MotionBlock { reference: -1, vector: (0, 0) };
        let a = left.unwrap_or(zero);
        if above.is_none() && diagonal.is_none() { return a.vector; }
        let b = above.unwrap_or(zero);
        let c = diagonal.unwrap_or(zero);
        let mut matches = [a, b, c].into_iter().filter(matching);
        if let Some(only) = matches.next() {
            if matches.next().is_none() { return only.vector; }
        }
        (median3(a.vector.0, b.vector.0, c.vector.0), median3(a.vector.1, b.vector.1, c.vector.1))
    }
}

#[derive(Clone, Copy)]
struct PredictionWeight {
    denominator: u32,
    scale: i32,
    offset: i32,
}

impl PredictionWeight {
    fn apply(self, sample: u8) -> u8 {
        let rounding = if self.denominator == 0 {
            0
        } else {
            1 << (self.denominator - 1)
        };
        ((i32::from(sample) * self.scale + (self.offset << self.denominator) + rounding)
            >> self.denominator)
            .clamp(0, 255) as u8
    }
}

fn apply_biweight(a: u8, wa: PredictionWeight, b: u8, wb: PredictionWeight) -> u8 {
    let offset = ((wa.offset + wb.offset + 1) | 1) << wa.denominator;
    ((i32::from(a) * wa.scale + i32::from(b) * wb.scale + offset)
        >> (wa.denominator + 1))
        .clamp(0, 255) as u8
}

fn weight_macroblock(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    width: usize,
    mbx: usize,
    mby: usize,
    weights: &[PredictionWeight; 3],
) {
    for (plane, pixels) in [y, u, v].into_iter().enumerate() {
        let side = if plane == 0 { 16 } else { 8 };
        let stride = if plane == 0 { width } else { width / 2 };
        for row in mby * side..(mby + 1) * side {
            for col in mbx * side..(mbx + 1) * side {
                if col < stride {
                    if let Some(value) = pixels.get_mut(row * stride + col) {
                        *value = weights[plane].apply(*value);
                    }
                }
            }
        }
    }
}

const MB_SHAPE_16X16: u8 = 0;
const MB_SHAPE_16X8: u8 = 1;
const MB_SHAPE_8X16: u8 = 2;
const MB_SHAPE_8X8: u8 = 3;

struct ReferencePicture {
    frame: DecodedYuvFrame,
    frame_num: u32,
    poc: i32,
    long_term: Option<u32>,
    motion: [Vec<Option<MotionBlock>>; 2],
    intra: Vec<bool>,
    shape: Vec<u8>,
    list_frame_nums: [Vec<u32>; 2],
}

struct TemporalDirect<'a> {
    motion: [&'a [Option<MotionBlock>]; 2],
    intra: &'a [bool],
    shape: &'a [u8],
    list_maps: [Vec<usize>; 2],
    scales: Vec<i32>,
    mb_w: usize,
    w4: usize,
}

fn temporal_scale_factor(poc: i32, poc1: i32, poc0: i32, long_term: bool) -> i32 {
    let td = (poc1 - poc0).clamp(-128, 127);
    if td == 0 || long_term {
        return 256;
    }
    let tb = (poc - poc0).clamp(-128, 127);
    let tx = (16384 + (td.abs() >> 1)) / td;
    ((tb * tx + 32) >> 6).clamp(-1024, 1023)
}

impl TemporalDirect<'_> {
    fn shape_at(&self, mbx: usize, mby: usize) -> u8 {
        self.shape.get(mby * self.mb_w + mbx).copied().unwrap_or(MB_SHAPE_16X16)
    }

    fn derive_block(&self, gx: usize, gy: usize) -> (MotionBlock, MotionBlock) {
        let mb_index = (gy / 4) * self.mb_w + gx / 4;
        if self.intra.get(mb_index).copied().unwrap_or(false) {
            return (
                MotionBlock { reference: 0, vector: (0, 0) },
                MotionBlock { reference: 0, vector: (0, 0) },
            );
        }
        let index = gy * self.w4 + gx;
        for list in 0..2 {
            let Some(Some(block)) = self.motion[list].get(index) else {
                continue;
            };
            if block.reference < 0 {
                continue;
            }
            let old = block.reference as usize;
            let ref0 = self.list_maps[list].get(old).copied().unwrap_or(0);
            let scale = self.scales.get(ref0).copied().unwrap_or(256);
            let mv_l0 = (
                (scale * block.vector.0 + 128) >> 8,
                (scale * block.vector.1 + 128) >> 8,
            );
            let mv_l1 = (
                mv_l0.0 - block.vector.0,
                mv_l0.1 - block.vector.1,
            );
            return (
                MotionBlock { reference: ref0 as i16, vector: mv_l0 },
                MotionBlock { reference: 0, vector: mv_l1 },
            );
        }
        (
            MotionBlock { reference: 0, vector: (0, 0) },
            MotionBlock { reference: 0, vector: (0, 0) },
        )
    }
}

fn store_temporal_direct(
    temporal: &TemporalDirect,
    direct_8x8_inference: bool,
    mbx: usize,
    mby: usize,
    l0_grid: &mut MotionGrid,
    l1_grid: &mut MotionGrid,
    mvd0: &mut MotionGrid,
    mvd1: &mut MotionGrid,
) -> (MotionBlock, MotionBlock) {
    let gx = mbx * 4;
    let gy = mby * 4;
    let mut first = (
        MotionBlock { reference: 0, vector: (0, 0) },
        MotionBlock { reference: 0, vector: (0, 0) },
    );
    if temporal.shape_at(mbx, mby) == MB_SHAPE_16X16 {
        let (l0, l1) = temporal.derive_block(gx, gy);
        l0_grid.store(gx, gy, 4, 4, l0);
        l1_grid.store(gx, gy, 4, 4, l1);
        mvd0.store(gx, gy, 4, 4, MotionBlock { reference: l0.reference, vector: (0, 0) });
        mvd1.store(gx, gy, 4, 4, MotionBlock { reference: l1.reference, vector: (0, 0) });
        return (l0, l1);
    }
    let per_4x4 = temporal.shape_at(mbx, mby) == MB_SHAPE_8X8 && !direct_8x8_inference;
    for y8 in 0..2 {
        for x8 in 0..2 {
            let bx = gx + x8 * 2;
            let by = gy + y8 * 2;
            if per_4x4 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (l0, l1) = temporal.derive_block(bx + dx, by + dy);
                        l0_grid.store(bx + dx, by + dy, 1, 1, l0);
                        l1_grid.store(bx + dx, by + dy, 1, 1, l1);
                        mvd0.store(
                            bx + dx,
                            by + dy,
                            1,
                            1,
                            MotionBlock { reference: l0.reference, vector: (0, 0) },
                        );
                        mvd1.store(
                            bx + dx,
                            by + dy,
                            1,
                            1,
                            MotionBlock { reference: l1.reference, vector: (0, 0) },
                        );
                        if x8 == 0 && y8 == 0 && dx == 0 && dy == 0 {
                            first = (l0, l1);
                        }
                    }
                }
            } else {
                let (l0, l1) = temporal.derive_block(gx + x8 * 3, gy + y8 * 3);
                l0_grid.store(bx, by, 2, 2, l0);
                l1_grid.store(bx, by, 2, 2, l1);
                mvd0.store(bx, by, 2, 2, MotionBlock { reference: l0.reference, vector: (0, 0) });
                mvd1.store(bx, by, 2, 2, MotionBlock { reference: l1.reference, vector: (0, 0) });
                if x8 == 0 && y8 == 0 {
                    first = (l0, l1);
                }
            }
        }
    }
    first
}

pub struct BaselineH264Decoder {
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    entropy_coding_mode_flag: bool,
    constrained_intra: bool,
    transform_8x8_mode_flag: bool,
    direct_8x8_inference: bool,
    frame_num_bits: u32,
    poc_lsb_bits: u32,
    poc_type: u32,
    pic_init_qp_minus26: i32,
    num_ref_l0_default_minus1: u32,
    num_ref_l1_default_minus1: u32,
    weighted_pred: bool,
    weighted_bipred: u8,
    chroma_qp_index_offset: i32,
    second_chroma_qp_index_offset: i32,
    scaling4: [[i32; 16]; 6],
    scaling8: [[i32; 64]; 2],
    reference_limit: usize,
    references: Vec<ReferencePicture>,
    max_long_term_index: Option<u32>,
    previous_poc_lsb: i32,
    previous_poc_msb: i32,
}

impl BaselineH264Decoder {
    pub fn from_avcc(avcc: &[u8]) -> Result<Self, String> {
        if avcc.len() < 11 {
            return Err("avcc too short".to_string());
        }
        let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        if 8 + sps_len > avcc.len() {
            return Err("avcc sps truncated".to_string());
        }
        let sps_rbsp = ebsp_to_rbsp(&avcc[8..8 + sps_len]);
        let mut br = BitReader::new(&sps_rbsp);
        let profile = br.read_bits(8)?;
        let constraint = br.read_bits(8)? as u8;
        let pps_extension_available = !matches!(profile, 66 | 77 | 88) || (constraint >> 5) & 7 == 0;
        let _level = br.read_bits(8)?;
        let _sps_id = br.read_ue()?;
        let mut scaling4 = [[16i32; 16]; 6];
        let mut scaling8 = [[16i32; 64]; 2];
        let mut seq_scaling_present = false;
        if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128) {
            let chroma_fmt = br.read_ue()?;
            if chroma_fmt == 3 { let _ = br.read_bit()?; }
            let _ = br.read_ue()?;
            let _ = br.read_ue()?;
            let _ = br.read_bit()?;
            seq_scaling_present = br.read_bit()? != 0;
            if seq_scaling_present {
                let count = if chroma_fmt == 3 { 12 } else { 8 };
                for i in 0..count {
                    if i < 6 {
                        let default = default_scaling4(i >= 3);
                        if br.read_bit()? != 0 {
                            let mut matrix = [16i32; 16];
                            read_scaling_matrix(&mut br, 16, &default, &mut matrix)?;
                            scaling4[i] = matrix;
                        } else {
                            scaling4[i] = match i {
                                0 | 3 => default,
                                _ => scaling4[i - 1],
                            };
                        }
                    } else {
                        let inter = if chroma_fmt == 3 { i >= 9 } else { i == 7 };
                        let default = default_scaling8(inter);
                        if br.read_bit()? != 0 {
                            let mut matrix = [16i32; 64];
                            read_scaling_matrix(&mut br, 64, &default, &mut matrix)?;
                            if i < 8 {
                                scaling8[i - 6] = matrix;
                            }
                        } else if i < 8 {
                            scaling8[i - 6] = default;
                        }
                    }
                }
            }
        }
        let sps_scaling4 = scaling4;
        let sps_scaling8 = scaling8;
        let frame_num_bits = br.read_ue()? + 4;
        let poc_type = br.read_ue()?;
        let poc_lsb_bits = if poc_type == 0 { br.read_ue()? + 4 } else { 0 };
        if frame_num_bits > 16 || poc_lsb_bits > 16 { return Err("unsupported AVC picture number width".to_string()); }
        let reference_limit = br.read_ue()? as usize;
        let _gaps = br.read_bit()?;
        let mb_w = (br.read_ue()? + 1) as usize;
        let mb_h = (br.read_ue()? + 1) as usize;
        let _frame_mbs_only = br.read_bit()?;
        let direct_8x8_inference = br.read_bit()? != 0;
        let crop_flag = br.read_bit()?;
        let (crop_r, crop_b) = if crop_flag != 0 {
            let _cl = br.read_ue()?;
            let cr = br.read_ue()? as usize;
            let _ct = br.read_ue()?;
            let cb = br.read_ue()? as usize;
            (cr, cb)
        } else {
            (0, 0)
        };
        // Parse PPS entropy_coding_mode_flag from avcC
        let mut entropy_coding_mode_flag = false;
        let mut constrained_intra = false;
        let mut transform_8x8_mode_flag = false;
        let mut pic_init_qp_minus26 = 0i32;
        let mut num_ref_l0_default_minus1 = 0u32;
        let mut num_ref_l1_default_minus1 = 0u32;
        let mut weighted_pred = false;
        let mut weighted_bipred = 0;
        let mut chroma_qp_index_offset = 0i32;
        let mut second_chroma_qp_index_offset = 0i32;
        let pps_count_off = 8 + sps_len;
        if pps_count_off + 3 <= avcc.len() && avcc[pps_count_off] >= 1 {
            let pps_len = u16::from_be_bytes([avcc[pps_count_off + 1], avcc[pps_count_off + 2]]) as usize;
            if pps_count_off + 3 + pps_len <= avcc.len() {
                let pps_rbsp = ebsp_to_rbsp(&avcc[pps_count_off + 3..pps_count_off + 3 + pps_len]);
                let mut pbr = BitReader::new(&pps_rbsp);
                if pbr.read_ue().is_ok() && pbr.read_ue().is_ok() {
                    if let Ok(ecm) = pbr.read_bit() {
                        entropy_coding_mode_flag = ecm != 0;
                    }
                    let _ = pbr.read_bit();
                    let sg = pbr.read_ue().unwrap_or(0);
                    if sg == 0 {
                        num_ref_l0_default_minus1 = pbr.read_ue().unwrap_or(0);
                        num_ref_l1_default_minus1 = pbr.read_ue().unwrap_or(0);
                        weighted_pred = pbr.read_bit()? != 0;
                        weighted_bipred=pbr.read_bits(2)? as u8;
                        if weighted_bipred>2 {return Err("Invalid AVC bidirectional weighting mode".into());}
                        pic_init_qp_minus26 = pbr.read_se().unwrap_or(0);
                        let _pic_init_qs = pbr.read_se();
                        chroma_qp_index_offset = pbr.read_se()?;
                        second_chroma_qp_index_offset = chroma_qp_index_offset;
                        let _ = pbr.read_bit();
                        constrained_intra=pbr.read_bit()?!=0;
                        let _ = pbr.read_bit();
                        let trailing = pbr.bit_pos < pps_rbsp.len()*8
                            && ((pps_rbsp[pbr.bit_pos/8] >> (7-pbr.bit_pos%8)) & 1)!=0
                            && (pbr.bit_pos+1..pps_rbsp.len()*8).all(|bit| ((pps_rbsp[bit/8] >> (7-bit%8)) & 1)==0);
                        if pps_extension_available && !trailing && pbr.bit_pos < pps_rbsp.len()*8 {
                            transform_8x8_mode_flag=pbr.read_bit()?!=0;
                            if pbr.read_bit()?!=0 {
                                let count = 6 + 2 * usize::from(transform_8x8_mode_flag);
                                for i in 0..count {
                                    if i < 6 {
                                        let default = default_scaling4(i >= 3);
                                        if pbr.read_bit()? != 0 {
                                            let mut matrix = [16i32; 16];
                                            read_scaling_matrix(&mut pbr, 16, &default, &mut matrix)?;
                                            scaling4[i] = matrix;
                                        } else {
                                            scaling4[i] = match i {
                                                0 => if seq_scaling_present { sps_scaling4[0] } else { default },
                                                3 => if seq_scaling_present { sps_scaling4[3] } else { default },
                                                _ => scaling4[i - 1],
                                            };
                                        }
                                    } else {
                                        let default = default_scaling8(i == 7);
                                        if pbr.read_bit()? != 0 {
                                            let mut matrix = [16i32; 64];
                                            read_scaling_matrix(&mut pbr, 64, &default, &mut matrix)?;
                                            scaling8[i - 6] = matrix;
                                        } else if seq_scaling_present {
                                            scaling8[i - 6] = sps_scaling8[i - 6];
                                        } else {
                                            scaling8[i - 6] = default;
                                        }
                                    }
                                }
                            }
                            second_chroma_qp_index_offset=pbr.read_se()?;
                        }
                        if !(-12..=12).contains(&chroma_qp_index_offset) || !(-12..=12).contains(&second_chroma_qp_index_offset) {
                            return Err("AVC chroma QP offset is outside the syntax range".into());
                        }
                    }
                }
            }
        }
        let width = mb_w * 16 - crop_r * 2;
        let height = mb_h * 16 - crop_b * 2;
        Ok(Self {
            width,
            height,
            mb_w,
            mb_h,
            entropy_coding_mode_flag,
            constrained_intra,
            transform_8x8_mode_flag,
            direct_8x8_inference,
            frame_num_bits,
            poc_lsb_bits,
            poc_type,
            pic_init_qp_minus26,
            num_ref_l0_default_minus1,
            num_ref_l1_default_minus1,
            weighted_pred,
            weighted_bipred,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            scaling4,
            scaling8,
            reference_limit,
            references: Vec::new(),
            max_long_term_index: None,
            previous_poc_lsb: 0,
            previous_poc_msb: 0,
        })
    }

    fn reference(&self, index: usize) -> Result<(&[u8], &[u8], &[u8]),String> {
        let picture=self.references.get(index).ok_or("Missing reference picture")?;
        Ok((&picture.frame.y,&picture.frame.u,&picture.frame.v))
    }

    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        let mut pos = 0usize;
        let mut slice_nal: Option<&[u8]> = None;
        while pos + 4 <= sample.len() {
            let nlen = u32::from_be_bytes([
                sample[pos],
                sample[pos + 1],
                sample[pos + 2],
                sample[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + nlen > sample.len() {
                return Err("avcc sample truncated".to_string());
            }
            let nal = &sample[pos..pos + nlen];
            pos += nlen;
            if !nal.is_empty() {
                let nt = nal[0] & 0x1F;
                if nt == 5 || nt == 1 {
                    slice_nal = Some(nal);
                }
            }
        }
        let nal = slice_nal.ok_or_else(|| "no slice NAL in avcc sample".to_string())?;
        let is_idr = (nal[0] & 0x1F) == 5;
        let nal_ref_idc = nal[0] >> 5;
        let rbsp = ebsp_to_rbsp(nal);
        let mut br = BitReader::new(&rbsp);
        let scaling4 = self.scaling4;
        let scaling8 = self.scaling8;

        let first_mb = br.read_ue()?;
        if first_mb != 0 {return Err("AVC slices beginning after the first macroblock are unsupported".to_string());}
        let slice_type = br.read_ue()? % 5;
        let _pps_id = br.read_ue()?;
        let frame_num = br.read_bits(self.frame_num_bits as u8)?;
        if is_idr {
            let _idr_pic_id = br.read_ue()?;
        }
        let (poc,poc_lsb,poc_msb) = if self.poc_type==0 {
            let lsb=br.read_bits(self.poc_lsb_bits as u8)? as i32;
            let maximum=1i32<<self.poc_lsb_bits;
            let (prior_lsb,prior_msb)=if is_idr {(0,0)} else {(self.previous_poc_lsb,self.previous_poc_msb)};
            let msb=if lsb<prior_lsb && prior_lsb-lsb>=maximum/2 {prior_msb+maximum}
                else if lsb>prior_lsb && lsb-prior_lsb>maximum/2 {prior_msb-maximum} else {prior_msb};
            (msb+lsb,lsb,msb)
        } else {(0,0,0)};
        let mut num_ref_l0_minus1 = self.num_ref_l0_default_minus1;
        let mut num_ref_l1_minus1 = self.num_ref_l1_default_minus1;
        let mut direct_spatial = false;
        if slice_type == 0 || slice_type == 1 {
            if slice_type == 1 {
                direct_spatial = br.read_bit()? != 0;
            }
            let num_ref_override = br.read_bit()?;
            if num_ref_override != 0 {
                num_ref_l0_minus1 = br.read_ue()?;
                if slice_type == 1 {
                    num_ref_l1_minus1 = br.read_ue()?;
                }
            }
        }
        let mut reference_modifications: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
        if slice_type != 2 && slice_type != 4 {
            for list in 0..if slice_type == 1 { 2 } else { 1 } {
                if br.read_bit()? != 0 {
                    loop {
                        let operation = br.read_ue()?;
                        if operation == 3 {
                            break;
                        }
                        if operation > 2 {
                            return Err("Invalid reference-list modification".into());
                        }
                        let difference = br.read_ue()?;
                        if operation!=2 && difference >= (1u32 << self.frame_num_bits) {
                            return Err("Reference-list difference exceeds frame-number range".into());
                        }
                        reference_modifications[list].push((operation, if operation==2 {difference} else {difference+1}));
                        let active = if list == 0 {
                            num_ref_l0_minus1 + 1
                        } else {
                            num_ref_l1_minus1 + 1
                        };
                        if reference_modifications[list].len() > active as usize {
                            return Err("Reference-list modification exceeds active list".into());
                        }
                    }
                }
            }
        }
        if num_ref_l0_minus1 >= 32 || num_ref_l1_minus1 >= 32 {
            return Err("AVC active reference count exceeds the syntax range".into());
        }
        let identity = [PredictionWeight {
            denominator: 0,
            scale: 1,
            offset: 0,
        }; 3];
        let mut prediction_weights = [
            vec![identity; num_ref_l0_minus1 as usize + 1],
            vec![identity; num_ref_l1_minus1 as usize + 1],
        ];
        let explicit_weights = (slice_type == 0 && self.weighted_pred)
            || (slice_type == 1 && self.weighted_bipred == 1);
        if explicit_weights {
            let luma = br.read_ue()?;
            let chroma = br.read_ue()?;
            if luma > 7 || chroma > 7 {
                return Err("Invalid prediction weight denominator".into());
            }
            let lists = if slice_type == 1 { 2 } else { 1 };
            for list_weights in prediction_weights.iter_mut().take(lists) {
                for weights in list_weights {
                    weights[0] = PredictionWeight {
                        denominator: luma,
                        scale: 1 << luma,
                        offset: 0,
                    };
                    if br.read_bit()? != 0 {
                        weights[0].scale = br.read_se()?;
                        weights[0].offset = br.read_se()?;
                        if !(-128..=127).contains(&weights[0].scale)
                            || !(-128..=127).contains(&weights[0].offset)
                        {
                            return Err("AVC prediction weight is outside the syntax range".into());
                        }
                    }
                    weights[1] = PredictionWeight {
                        denominator: chroma,
                        scale: 1 << chroma,
                        offset: 0,
                    };
                    weights[2] = weights[1];
                    if br.read_bit()? != 0 {
                        for weight in &mut weights[1..] {
                            weight.scale = br.read_se()?;
                            weight.offset = br.read_se()?;
                            if !(-128..=127).contains(&weight.scale)
                                || !(-128..=127).contains(&weight.offset)
                            {
                                return Err(
                                    "AVC prediction weight is outside the syntax range".into()
                                );
                            }
                        }
                    }
                }
            }
        }
        let mut idr_long_term = false;
        let mut adaptive_marking = false;
        let mut memory_operations = Vec::new();
        if is_idr {
            let _no_output_of_prior_pictures = br.read_bit()?;
            idr_long_term = br.read_bit()? != 0;
        } else if nal_ref_idc != 0 {
            adaptive_marking = br.read_bit()? != 0;
            if adaptive_marking {
                loop {
                    let operation = br.read_ue()?;
                    if operation == 0 {
                        break;
                    }
                    if operation > 6 {
                        return Err("Invalid AVC reference memory operation".into());
                    }
                    let first = if matches!(operation, 1 | 2 | 3 | 4 | 6) {
                        br.read_ue()?
                    } else {
                        0
                    };
                    let second = if operation == 3 { br.read_ue()? } else { 0 };
                    if matches!(operation, 1 | 3) && first >= (1u32 << self.frame_num_bits) {
                        return Err("AVC marking difference exceeds frame-number range".into());
                    }
                    memory_operations.push((operation, first, second));
                }
            }
        }
        if self.entropy_coding_mode_flag && slice_type != 2 {
            let cabac_init_idc = br.read_ue()?;
            if cabac_init_idc != 0 {
                return Err(format!("AVC CABAC initialization table {cabac_init_idc} is unsupported"));
            }
        }
        let slice_qp = (26 + self.pic_init_qp_minus26 + br.read_se()?).rem_euclid(52) as u8;
        let deblock_idc = br.read_ue()?;
        let (alpha_off, beta_off) = if deblock_idc != 1 {
            (br.read_se()? * 2, br.read_se()? * 2)
        } else {
            (0, 0)
        };

        let mut b_indices: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        if slice_type == 1 {
            if self.poc_type != 0 {
                return Err("B reference ordering requires picture order counts".into());
            }
            for list in 0..2 {
                b_indices[list] = (0..self.references.len()).collect();
                b_indices[list].sort_by_key(|&i| {
                    let p = i64::from(self.references[i].poc);
                    if let Some(index)=self.references[i].long_term {return (2,i64::from(index)); }
                    if list == 0 {
                        if p < i64::from(poc) {
                            (0, -p)
                        } else {
                            (1, p)
                        }
                    } else {
                        if p > i64::from(poc) {
                            (0, p)
                        } else {
                            (1, -p)
                        }
                    }
                });
            }
            if b_indices[0] == b_indices[1] && b_indices[1].len() > 1 {
                b_indices[1].swap(0, 1);
            }
        }
        let mut p_indices: Vec<usize> = (0..self.references.len()).collect();
        let frame_modulus = 1i64 << self.frame_num_bits;
        let picture_number = |i: usize| {
            let n = i64::from(self.references[i].frame_num);
            if n > i64::from(frame_num) {
                n - frame_modulus
            } else {
                n
            }
        };
        p_indices.sort_by_key(|&i| match self.references[i].long_term {Some(index)=>(1,i64::from(index)),None=>(0,-picture_number(i))});
        for list in 0..if slice_type == 1 { 2 } else { 1 } {
            let indices = if slice_type == 1 {
                &mut b_indices[list]
            } else {
                &mut p_indices
            };
            let mut predicted = i64::from(frame_num);
            for (position, &(operation, difference)) in reference_modifications[list].iter().enumerate()
            {
                let index=if operation==2 {
                    (0..self.references.len()).find(|&i|self.references[i].long_term==Some(difference))
                } else {
                    predicted=(predicted+if operation==0 {-i64::from(difference)} else {i64::from(difference)}).rem_euclid(frame_modulus);
                    let target=if predicted>i64::from(frame_num) {predicted-frame_modulus} else {predicted};
                    (0..self.references.len()).find(|&i| self.references[i].long_term.is_none() && picture_number(i)==target)
                }.ok_or("Modified reference picture is unavailable")?;
                if position > indices.len() {
                    return Err("Modified reference list is incomplete".into());
                }
                indices.insert(position, index);
                let mut scan = position + 1;
                while scan < indices.len() {
                    if indices[scan] == index {
                        indices.remove(scan);
                    } else {
                        scan += 1;
                    }
                }
            }
        }
        let b_references: [Vec<(&[u8], &[u8], &[u8])>; 2] = [
            b_indices[0]
                .iter()
                .map(|&i| self.reference(i))
                .collect::<Result<_, _>>()?,
            b_indices[1]
                .iter()
                .map(|&i| self.reference(i))
                .collect::<Result<_, _>>()?,
        ];
        let w4 = self.mb_w * 4;
        let mut bidirectional_weights = vec![vec![(32, 32); b_indices[1].len()]; b_indices[0].len()];
        if slice_type == 1 && self.weighted_bipred == 2 {
            for (i, &index0) in b_indices[0].iter().enumerate() {
                for (j, &index1) in b_indices[1].iter().enumerate() {
                    let a = &self.references[index0];
                    let b = &self.references[index1];
                    let distance = (b.poc - a.poc).clamp(-128, 127);
                    if a.long_term.is_none() && b.long_term.is_none() && distance != 0 {
                        let elapsed = (poc - a.poc).clamp(-128, 127);
                        let reciprocal = (16384 + (distance.abs() >> 1)) / distance;
                        let scale = (elapsed * reciprocal + 32) >> 8;
                        if (-64..=128).contains(&scale) {
                            bidirectional_weights[i][j] = (64 - scale, scale);
                        }
                    }
                }
            }
        }
        let blend = |a: u8, b: u8, r0: usize, r1: usize| {
            let (w0, w1) = bidirectional_weights[r0][r1];
            ((i32::from(a) * w0 + i32::from(b) * w1 + 32) >> 6).clamp(0, 255) as u8
        };
        let temporal_direct = if slice_type == 1 && !direct_spatial {
            let Some(&col_index) = b_indices[1].first() else {
                return Err("AVC B slice has no second-list reference picture".into());
            };
            let col = &self.references[col_index];
            let mut list_maps = [Vec::new(), Vec::new()];
            for list in 0..2 {
                list_maps[list] = col.list_frame_nums[list]
                    .iter()
                    .map(|&number| {
                        b_indices[0]
                            .iter()
                            .position(|&i| self.references[i].frame_num == number)
                            .unwrap_or(0)
                    })
                    .collect();
            }
            let col_poc = col.poc;
            let scales = b_indices[0]
                .iter()
                .map(|&i| {
                    let reference = &self.references[i];
                    temporal_scale_factor(poc, col_poc, reference.poc, reference.long_term.is_some())
                })
                .collect();
            Some(TemporalDirect {
                motion: [col.motion[0].as_slice(), col.motion[1].as_slice()],
                intra: &col.intra,
                shape: &col.shape,
                list_maps,
                scales,
                mb_w: self.mb_w,
                w4,
            })
        } else {
            None
        };
        let direct_shape = |mbx: usize, mby: usize| -> u8 {
            b_indices[1]
                .first()
                .and_then(|&index| self.references[index].shape.get(mby * self.mb_w + mbx))
                .copied()
                .unwrap_or(MB_SHAPE_16X16)
        };
        let direct_block = |temporal: &TemporalDirect, gx: usize, gy: usize, x8: usize, y8: usize| -> (MotionBlock, MotionBlock) {
            if self.direct_8x8_inference {
                temporal.derive_block(
                    gx + if x8 == 0 { 0 } else { 3 },
                    gy + if y8 == 0 { 0 } else { 3 },
                )
            } else {
                temporal.derive_block(gx, gy)
            }
        };
        let single_weight = |list: usize, reference: usize, plane: usize, sample: u8| -> u8 {
            if slice_type == 1 {
                if self.weighted_bipred == 1 {
                    prediction_weights[list][reference][plane].apply(sample)
                } else {
                    sample
                }
            } else {
                prediction_weights[0][reference][plane].apply(sample)
            }
        };
        let combine_bi = |plane: usize, r0: usize, a: u8, r1: usize, b: u8| -> u8 {
            if slice_type == 1 && self.weighted_bipred == 1 {
                apply_biweight(
                    a,
                    prediction_weights[0][r0][plane],
                    b,
                    prediction_weights[1][r1][plane],
                )
            } else {
                blend(a, b, r0, r1)
            }
        };
        let p_references = p_indices
            .iter()
            .map(|&i| self.reference(i))
            .collect::<Result<Vec<_>, _>>()?;
        let p_reference = |index: u8| {
            p_references
                .get(usize::from(index))
                .copied()
                .ok_or_else(|| "Missing active reference picture".to_string())
        };
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let mut out_y = vec![128u8; w * h];
        let mut out_u = vec![128u8; cw * ch];
        let mut out_v = vec![128u8; cw * ch];
        let w2 = self.mb_w * 2;
        let mut nz_luma = vec![0u8; w4 * self.mb_h * 4];
        let mut nz_u = vec![0u8; w2 * self.mb_h * 2];
        let mut nz_v = vec![0u8; w2 * self.mb_h * 2];
        let mut cur_qp = slice_qp;
        let mut b_grid_l0 = MotionGrid {
            stride: w4,
            blocks: vec![None; self.mb_w * self.mb_h * 16],
        };
        let mut b_grid_l1 = MotionGrid {
            stride: w4,
            blocks: vec![None; self.mb_w * self.mb_h * 16],
        };
        let colocated_zero = |x: usize, y: usize| {
            let Some(&index) = b_indices[1].first() else {
                return false;
            };
            let picture = &self.references[index];
            if picture.long_term.is_some() || picture.intra[(y / 4) * self.mb_w + x / 4] {
                return false;
            }
            let (cx, cy) = if self.direct_8x8_inference {
                (
                    x / 4 * 4 + if x % 4 < 2 { 0 } else { 3 },
                    y / 4 * 4 + if y % 4 < 2 { 0 } else { 3 },
                )
            } else {
                (x, y)
            };
            let offset = cy * w4 + cx;
            let block = picture.motion[0][offset]
                .filter(|b| b.reference >= 0)
                .or(picture.motion[1][offset].filter(|b| b.reference >= 0));
            block.is_some_and(|b| {
                b.reference == 0 && b.vector.0.unsigned_abs() <= 1 && b.vector.1.unsigned_abs() <= 1
            })
        };
        let mut dec_mb_intra = vec![slice_type == 2; self.mb_w * self.mb_h];
        let mut dec_mb_shape = vec![MB_SHAPE_16X16; self.mb_w * self.mb_h];
        let mut dec_mb_8x8 = vec![false; self.mb_w * self.mb_h];
        let mut dec_frame_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];
        let mut dec_mb_qps = vec![cur_qp; self.mb_w * self.mb_h];
        let mut dec_mb_refs = vec![if slice_type == 2 { -1i8 } else { 0i8 }; self.mb_w * self.mb_h];

        if self.entropy_coding_mode_flag {
            // cabac_alignment_one_bit repeats to the next byte boundary before the
            // arithmetic stream. A malformed boundary must not decode as pixels.
            while br.bit_pos & 7 != 0 {
                if br.read_bit()? != 1 {
                    return Err("invalid AVC CABAC alignment padding".to_string());
                }
            }
            let byte_pos = (br.bit_pos + 7) / 8;
            let cabac_bytes = if byte_pos <= rbsp.len() { &rbsp[byte_pos..] } else { &[] };
            let mut cabac = CabacDecoder::new(cabac_bytes);
            let stype = match slice_type {
                2 => CabacSliceType::I,
                1 => CabacSliceType::B,
                _ => CabacSliceType::P,
            };
            let mut ctx = init_cabac_contexts(stype, slice_qp);
            let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
            let total_mbs = self.mb_w * self.mb_h;
            let mut mb_mvs = vec![(0i32, 0i32); total_mbs];
            let mut mb_mvs_l1 = vec![(0i32, 0i32); total_mbs];
            let mut mb_refs_l1 = vec![-1i8; total_mbs];
            let mut b_ref_context = [MotionGrid {stride:w4,blocks:vec![None;total_mbs*16]},MotionGrid {stride:w4,blocks:vec![None;total_mbs*16]}];
            let mut b_direct = vec![false;total_mbs];
            let mut b_mvd_l0 = MotionGrid { stride: w4, blocks: vec![None; total_mbs * 16] };
            let mut b_mvd_l1 = MotionGrid { stride: w4, blocks: vec![None; total_mbs * 16] };
            let mut chroma_modes = vec![0u8; self.mb_w * self.mb_h];
            let mut intra4_modes = vec![2u8; w4 * self.mb_h * 4];

            for mb_idx in 0..total_mbs {
                let mbx = mb_idx % self.mb_w;
                let mby = mb_idx / self.mb_w;
                let is_p_slice = slice_type == 0;
                let is_b_slice = slice_type == 1;

                if is_p_slice {
                    let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                    let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];
                    if cabac.decode_mb_skip_flag(&mut ctx, CabacSliceType::P, left_not_skip, top_not_skip) {
                        st.mark_skip(mbx, mby);
                        let (sx, sy) = b_grid_l0.prediction(mbx*4,mby*4,4,4,0,true);
                        dec_mb_refs[mb_idx] = 0;
                        let planes=p_reference(0)?;
                        copy_mb_from_ref(
                            planes.0, planes.1, planes.2,
                            &mut out_y, &mut out_u, &mut out_v,
                            w, h, mbx, mby, sx, sy,
                        );
                    weight_macroblock(&mut out_y,&mut out_u,&mut out_v,w,mbx,mby,&prediction_weights[0][0]);
                        b_grid_l0.store(mbx*4,mby*4,4,4,MotionBlock {reference:0,vector:(sx,sy)});
                        b_grid_l1.store(mbx*4,mby*4,4,4,MotionBlock {reference:-1,vector:(0,0)});
                        b_mvd_l0.store(mbx*4,mby*4,4,4,MotionBlock {reference:0,vector:(0,0)});
                        b_ref_context[0].store(mbx*4,mby*4,4,4,MotionBlock {reference:0,vector:(0,0)});
                        mb_mvs[mb_idx] = (sx, sy);
                        dec_frame_mvs[mb_idx] = (sx, sy);
                        dec_mb_qps[mb_idx] = cur_qp;
                        let eos = cabac.decode_terminate();
                        if eos != u8::from(mb_idx + 1 == total_mbs) {
                            return Err(format!("AVC CABAC termination {eos} at macroblock {mb_idx} of {total_mbs}, slice type {slice_type}"));
                        }
                        continue;
                    }
                } else if is_b_slice {
                    let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                    let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];
                    if cabac.decode_mb_skip_flag(&mut ctx, CabacSliceType::B, left_not_skip, top_not_skip) {
                        let (gx, gy) = (mbx * 4, mby * 4);
                        let (mv0, mv1);
                        if direct_spatial {
                            let mut direct_refs = [
                                b_grid_l0.direct_reference(gx, gy),
                                b_grid_l1.direct_reference(gx, gy),
                            ];
                            if direct_refs == [-1, -1] {
                                direct_refs = [0, 0];
                            }
                            mv0 = if direct_refs[0] < 0 {
                                (0, 0)
                            } else {
                                b_grid_l0.prediction(gx, gy, 4, 4, direct_refs[0] as u8, false)
                            };
                            mv1 = if direct_refs[1] < 0 {
                                (0, 0)
                            } else {
                                b_grid_l1.prediction(gx, gy, 4, 4, direct_refs[1] as u8, false)
                            };
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let zero = colocated_zero(gx + dx, gy + dy);
                                    b_grid_l0.store(
                                        gx + dx,
                                        gy + dy,
                                        1,
                                        1,
                                        MotionBlock {
                                            reference: direct_refs[0],
                                            vector: if direct_refs[0] == 0 && zero { (0, 0) } else { mv0 },
                                        },
                                    );
                                    b_grid_l1.store(
                                        gx + dx,
                                        gy + dy,
                                        1,
                                        1,
                                        MotionBlock {
                                            reference: direct_refs[1],
                                            vector: if direct_refs[1] == 0 && zero { (0, 0) } else { mv1 },
                                        },
                                    );
                                }
                            }
                        } else {
                            let temporal = temporal_direct
                                .as_ref()
                                .ok_or("Missing temporal direct state")?;
                            let (l0, l1) = store_temporal_direct(
                                temporal,
                                self.direct_8x8_inference,
                                mbx,
                                mby,
                                &mut b_grid_l0,
                                &mut b_grid_l1,
                                &mut b_mvd_l0,
                                &mut b_mvd_l1,
                            );
                            mv0 = l0.vector;
                            mv1 = l1.vector;
                            mb_refs_l1[mb_idx] = l1.reference as i8;
                        }
                        dec_mb_shape[mb_idx] = direct_shape(mbx, mby);
                        st.mark_skip(mbx, mby);
                        dec_mb_refs[mb_idx] = 0;
                        dec_frame_mvs[mb_idx] = mv0;
                        dec_mb_qps[mb_idx] = cur_qp;
                        for dy in 0..16 {
                            for dx in 0..16 {
                                let px = mbx * 16 + dx;
                                let py = mby * 16 + dy;
                                if px < w && py < h {
                                    let cell0 = b_grid_l0
                                        .at(px / 4, py / 4)
                                        .ok_or("Missing direct motion")?;
                                    let cell1 = b_grid_l1
                                        .at(px / 4, py / 4)
                                        .ok_or("Missing direct motion")?;
                                    let r0 = cell0.reference;
                                    let r1 = cell1.reference;
                                    let a = if r0 >= 0 {
                                        let planes = *b_references[0]
                                            .get(r0 as usize)
                                            .ok_or("Missing direct reference")?;
                                        sample_luma_qpel(planes.0, w, h, px as i32, py as i32, cell0.vector.0, cell0.vector.1)
                                    } else {
                                        0
                                    };
                                    let b = if r1 >= 0 {
                                        let planes = *b_references[1]
                                            .get(r1 as usize)
                                            .ok_or("Missing direct reference")?;
                                        sample_luma_qpel(planes.0, w, h, px as i32, py as i32, cell1.vector.0, cell1.vector.1)
                                    } else {
                                        0
                                    };
                                    out_y[py * w + px] = if r0 < 0 {
                                        single_weight(1, r1 as usize, 0, b)
                                    } else if r1 < 0 {
                                        single_weight(0, r0 as usize, 0, a)
                                    } else {
                                        combine_bi(0, r0 as usize, a, r1 as usize, b)
                                    };
                                }
                            }
                        }
                        for dy in 0..8 {
                            for dx in 0..8 {
                                let px = mbx * 8 + dx;
                                let py = mby * 8 + dy;
                                if px < cw && py < ch {
                                    let cell0 = b_grid_l0
                                        .at(px / 2, py / 2)
                                        .ok_or("Missing direct motion")?;
                                    let cell1 = b_grid_l1
                                        .at(px / 2, py / 2)
                                        .ok_or("Missing direct motion")?;
                                    let r0 = cell0.reference;
                                    let r1 = cell1.reference;
                                    let (u0, v0) = if r0 >= 0 {
                                        let planes = *b_references[0]
                                            .get(r0 as usize)
                                            .ok_or("Missing direct reference")?;
                                        (
                                            sample_chroma_mc(planes.1, cw, ch, px as i32, py as i32, cell0.vector.0, cell0.vector.1),
                                            sample_chroma_mc(planes.2, cw, ch, px as i32, py as i32, cell0.vector.0, cell0.vector.1),
                                        )
                                    } else {
                                        (0, 0)
                                    };
                                    let (u1, v1) = if r1 >= 0 {
                                        let planes = *b_references[1]
                                            .get(r1 as usize)
                                            .ok_or("Missing direct reference")?;
                                        (
                                            sample_chroma_mc(planes.1, cw, ch, px as i32, py as i32, cell1.vector.0, cell1.vector.1),
                                            sample_chroma_mc(planes.2, cw, ch, px as i32, py as i32, cell1.vector.0, cell1.vector.1),
                                        )
                                    } else {
                                        (0, 0)
                                    };
                                    out_u[py * cw + px] = if r0 < 0 {
                                        single_weight(1, r1 as usize, 1, u1)
                                    } else if r1 < 0 {
                                        single_weight(0, r0 as usize, 1, u0)
                                    } else {
                                        combine_bi(1, r0 as usize, u0, r1 as usize, u1)
                                    };
                                    out_v[py * cw + px] = if r0 < 0 {
                                        single_weight(1, r1 as usize, 2, v1)
                                    } else if r1 < 0 {
                                        single_weight(0, r0 as usize, 2, v0)
                                    } else {
                                        combine_bi(2, r0 as usize, v0, r1 as usize, v1)
                                    };
                                }
                            }
                        }
                        let eos = cabac.decode_terminate();
                        if eos != u8::from(mb_idx + 1 == total_mbs) {
                            return Err(format!("AVC CABAC termination {eos} at macroblock {mb_idx} of {total_mbs}, slice type {slice_type}"));
                        }
                        continue;
                    }
                }

                let mb_type = if is_p_slice {
                    cabac.decode_mb_type_p(&mut ctx)?
                } else if is_b_slice {
                    // Skipped neighbours use direct prediction and contribute
                    // zero to the macroblock-type context (9.3.3.1.1.3).
                    let inc = usize::from(mbx > 0 && !st.mb_skipped[mb_idx - 1] && !b_direct[mb_idx-1])
                        + usize::from(mby > 0 && !st.mb_skipped[mb_idx - self.mb_w] && !b_direct[mb_idx-self.mb_w]);
                    u32::from(cabac.decode_mb_type_b(&mut ctx, inc)?)
                } else {
                    let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
                    let top_not_i4 = mby > 0 && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
                    cabac.decode_mb_type_i(&mut ctx, left_not_i4, top_not_i4)
                };
                if is_b_slice && mb_type >= 48 {
                    return Err("AVC B-slice PCM macroblocks are unsupported".to_string());
                }

                b_direct[mb_idx]=is_b_slice && mb_type==0;
                let is_i16 = if is_p_slice {
                    (6..=29).contains(&mb_type)
                } else if is_b_slice {
                    (24..=47).contains(&mb_type)
                } else {
                    (1..=24).contains(&mb_type)
                };
                if (mb_type == 0 && !is_p_slice && !is_b_slice)
                    || (mb_type == 5 && is_p_slice)
                    || (mb_type == 23 && is_b_slice)
                {
                    let mut use_8x8 = false;
                    if self.transform_8x8_mode_flag {
                        let left_8x8 = mbx > 0 && st.mb_transform_8x8[st.mb_idx(mbx - 1, mby)];
                        let top_8x8 = mby > 0 && st.mb_transform_8x8[st.mb_idx(mbx, mby - 1)];
                        use_8x8 = cabac.decode_transform_size_8x8_flag(&mut ctx, left_8x8, top_8x8);
                    }
                    st.mb_transform_8x8[mb_idx] = use_8x8;
                    dec_mb_8x8[mb_idx] = use_8x8;
                    let mut modes = [2u8; 16];
                    let mode_positions: &[(usize,usize)] = if use_8x8 { &[(0,0),(2,0),(0,2),(2,2)] }
                        else { &LUMA_4X4_ZORDER };
                    for &(dx, dy) in mode_positions {
                        let gx = mbx * 4 + dx;
                        let gy = mby * 4 + dy;
                        let left = if gx > 0 { intra4_modes[gy * w4 + gx - 1] } else { 2 };
                        let top = if gy > 0 { intra4_modes[(gy - 1) * w4 + gx] } else { 2 };
                        let predicted = if gx == 0 || gy == 0 ||
                            (self.constrained_intra && dx == 0 && mbx > 0 && !dec_mb_intra[mb_idx - 1]) ||
                            (self.constrained_intra && dy == 0 && mby > 0 && !dec_mb_intra[mb_idx - self.mb_w]) { 2 } else { left.min(top) };
                        let mode = cabac.decode_intra4x4_pred_mode(&mut ctx, predicted);
                        modes[dy * 4 + dx] = mode;
                        for yy in 0..if use_8x8 { 2 } else { 1 } {
                            for xx in 0..if use_8x8 { 2 } else { 1 } {
                                intra4_modes[(gy + yy) * w4 + gx + xx] = mode;
                            }
                        }
                    }
                    let chroma_mode = cabac.decode_intra_chroma_pred_mode(&mut ctx, mbx > 0 && chroma_modes[mb_idx - 1] != 0, mby > 0 && chroma_modes[mb_idx - self.mb_w] != 0);
                    chroma_modes[mb_idx] = chroma_mode;
                    let (cc_a, cc_b) = st.cbp_chroma_cond(mbx, mby);
                    let (cbp_luma, cbp_chroma) = cabac.decode_cbp(&mut ctx,
                        |i, cur| st.cbp_luma_cond(mbx, mby, i, cur), cc_a, cc_b);
                    st.mb_skipped[mb_idx] = false;
                    st.mb_is_i4x4[mb_idx] = true;
                    st.mb_is_intra[mb_idx] = true;
                    st.mb_cbp_luma[mb_idx] = cbp_luma;
                    st.mb_cbp_chroma[mb_idx] = cbp_chroma;
                    dec_mb_intra[mb_idx] = true;
                    dec_mb_refs[mb_idx] = -1;
                    st.cbf_luma_dc[mb_idx] = 0;
                    if cbp_luma != 0 || cbp_chroma != 0 {
                        let delta = cabac.decode_mb_qp_delta(&mut ctx, st.prev_qp_delta_nz);
                        st.prev_qp_delta_nz = delta != 0;
                        cur_qp = (i32::from(cur_qp) + delta).rem_euclid(52) as u8;
                    } else { st.prev_qp_delta_nz = false; }
                    dec_mb_qps[mb_idx] = cur_qp;
                    if use_8x8 {
                        for (sub, &(dx, dy)) in [(0,0),(2,0),(0,2),(2,2)].iter().enumerate() {
                            let mut q = [0i32; 64];
                            if cbp_luma & (1 << sub) != 0 {
                                let mut zz = [0i32; 64];
                                cabac.decode_residual_block_8x8(&mut ctx, &mut zz);
                                for z in 0..64 { q[ZIGZAG_8X8[z]] = zz[z]; }
                            }
                            let res = inverse_dct_8x8(&dequantize_8x8_scaled(&q, cur_qp, &scaling8[0]));
                            let top_right = !(dx == 2 && dy == 2 || dx == 2 && dy == 0 && mbx + 1 == self.mb_w);
                            let pred = intra8_prediction(&out_y, w, mbx * 16 + dx * 4, mby * 16 + dy * 4,
                                modes[dy * 4 + dx], top_right);
                            for y in 0..8 { for x in 0..8 {
                                let px = (mbx * 16 + dx * 4 + x).min(w - 1);
                                let py = (mby * 16 + dy * 4 + y).min(h - 1);
                                out_y[py * w + px] = (i32::from(pred[y * 8 + x]) + res[y * 8 + x]).clamp(0,255) as u8;
                            }}
                            for yy in 0..2 { for xx in 0..2 {
                                let gx = mbx * 4 + dx + xx; let gy = mby * 4 + dy + yy;
                                st.cbf_luma_4x4[gy * w4 + gx] = u8::from(cbp_luma & (1 << sub) != 0);
                                nz_luma[gy * w4 + gx] = st.cbf_luma_4x4[gy * w4 + gx];
                            }}
                        }
                    } else { for &(dx, dy) in &LUMA_4X4_ZORDER {
                        let gx = mbx * 4 + dx;
                        let gy = mby * 4 + dy;
                        let mut q = [0i32; 16];
                        if cbp_luma & (1 << ((dy / 2) * 2 + dx / 2)) != 0 {
                            let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, gx, gy, true);
                            let mut zz = [0i32; 16];
                            let cbf = cabac.decode_residual_block(&mut ctx, 2, &mut zz, ca, cb);
                            st.cbf_luma_4x4[gy * w4 + gx] = u8::from(cbf);
                            nz_luma[gy * w4 + gx] = u8::from(cbf);
                            if cbf { for z in 0..16 { q[ZIGZAG_4X4[z]] = zz[z]; } }
                        } else { st.cbf_luma_4x4[gy * w4 + gx] = 0; nz_luma[gy * w4 + gx] = 0; }
                        let dq = dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]);
                        let residual = inverse_dct_4x4(&dq);
                        let top_right = !(dx == 1 && dy % 2 == 1 || dx == 3 && dy > 0);
                        let pred = intra4_prediction(&out_y, w, gx * 4, gy * 4, modes[dy * 4 + dx], top_right);
                        for y in 0..4 { for x in 0..4 {
                            let px = (gx * 4 + x).min(w - 1);
                            let py = (gy * 4 + y).min(h - 1);
                            out_y[py * w + px] = (i32::from(pred[y * 4 + x]) + residual[y * 4 + x]).clamp(0, 255) as u8;
                        }}
                    }}
                    // Chroma residual follows the luma blocks in the same macroblock.
                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, u32::from(chroma_mode));
                    let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, u32::from(chroma_mode));
                    let mut dc = [[0i32; 4]; 2];
                    let mut ac = [[[0i32; 16]; 4]; 2];
                    if cbp_chroma > 0 {
                        for plane in 0..2 {
                            let (ca, cb) = if plane == 0 { st.cbf_cond_mb(&st.cbf_chroma_dc_u, mbx, mby, true) }
                                else { st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, true) };
                            let cbf = if plane == 0 { &mut st.cbf_chroma_dc_u } else { &mut st.cbf_chroma_dc_v };
                            cbf[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 3, &mut dc[plane], ca, cb));
                        }
                    }
                    if cbp_chroma == 2 {
                        for plane in 0..2 { for by4 in 0..2 { for bx4 in 0..2 {
                            let gx = mbx * 2 + bx4; let gy = mby * 2 + by4;
                            let (ca, cb) = if plane == 0 { st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, gx, gy, true) }
                                else { st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, gx, gy, true) };
                            let cbf = if plane == 0 { &mut st.cbf_chroma_ac_u } else { &mut st.cbf_chroma_ac_v };
                            let mut zz = [0i32; 15];
                            let present = cabac.decode_residual_block(&mut ctx, 4, &mut zz, ca, cb);
                            cbf[gy * w2 + gx] = u8::from(present);
                            if present { let mut q = [0i32; 16]; for z in 1..16 { q[ZIGZAG_4X4[z]] = zz[z - 1]; }
                                ac[plane][by4 * 2 + bx4] = dequantize_4x4_scaled(&q, if plane==0 {qpc} else {qpc_v}, &scaling4[1 + plane]); }
                        }}}
                    }
                    for plane in 0..2 {
                        let dc_dq = dequantize_chroma_dc_2x2_scaled(&dc[plane], if plane==0 {qpc} else {qpc_v}, scaling4[1 + plane][0]);
                        let (out, pred) = if plane == 0 { (&mut out_u, &pred_u) } else { (&mut out_v, &pred_v) };
                        for by4 in 0..2 { for bx4 in 0..2 {
                            let b = by4 * 2 + bx4;
                            let mut q = ac[plane][b]; q[0] = dc_dq[b];
                            let res = inverse_dct_4x4(&q);
                            for y in 0..4 { for x in 0..4 {
                                let px = (mbx * 8 + bx4 * 4 + x).min(cw - 1);
                                let py = (mby * 8 + by4 * 4 + y).min(ch - 1);
                                out[py * cw + px] = (i32::from(pred[(by4 * 4 + y) * 8 + bx4 * 4 + x]) + res[y * 4 + x]).clamp(0,255) as u8;
                            }}
                        }}
                    }
                } else if is_i16 {
                    let t = if is_p_slice {
                        mb_type - 6
                    } else if is_b_slice {
                        mb_type - 24
                    } else {
                        mb_type - 1
                    };
                    let pred_mode = t % 4;
                    let cbp_chroma = ((t / 4) % 3) as u8;
                    let has_luma_ac = t >= 12;
                    let chroma_mode = cabac.decode_intra_chroma_pred_mode(&mut ctx, mbx > 0 && chroma_modes[mb_idx - 1] != 0, mby > 0 && chroma_modes[mb_idx - self.mb_w] != 0);
                    chroma_modes[mb_idx] = chroma_mode;
                    let dq_qp = cabac.decode_mb_qp_delta(&mut ctx, st.prev_qp_delta_nz);
                    st.prev_qp_delta_nz = dq_qp != 0;
                    cur_qp = (i32::from(cur_qp) + dq_qp).rem_euclid(52) as u8;
                    dec_mb_qps[mb_idx] = cur_qp;

                    st.mb_skipped[mb_idx] = false;
                    st.mb_is_i4x4[mb_idx] = false;
                    st.mb_is_intra[mb_idx] = true;
                    st.mb_mvd[mb_idx] = (0, 0);
                    st.mb_cbp_luma[mb_idx] = if has_luma_ac { 0x0F } else { 0 };
                    st.mb_cbp_chroma[mb_idx] = cbp_chroma;
                    dec_mb_intra[mb_idx] = true;
                    dec_mb_refs[mb_idx] = -1;
                    mb_mvs[mb_idx] = (0, 0);

                    let (ca, cb) = st.cbf_cond_mb(&st.cbf_luma_dc, mbx, mby, true);
                    let mut dc_zz = [0i32; 16];
                    st.cbf_luma_dc[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 0, &mut dc_zz, ca, cb));
                    let mut dc_q = [0i32; 16];
                    for z in 0..16 { dc_q[ZIGZAG_4X4[z]] = dc_zz[z]; }
                    let dq_dc = dequantize_luma_dc_4x4_scaled(&dc_q, cur_qp, scaling4[0][0]);

                    let mut ac_dq = [[0i32; 16]; 16];
                    if has_luma_ac {
                        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
                            let bx4 = mbx * 4 + blk_x;
                            let by4 = mby * 4 + blk_y;
                            let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, bx4, by4, true);
                            let mut ac_zz = [0i32; 15];
                            let cbf = cabac.decode_residual_block(&mut ctx, 1, &mut ac_zz, ca, cb);
                            st.cbf_luma_4x4[by4 * w4 + bx4] = u8::from(cbf);
                            nz_luma[by4 * w4 + bx4] = u8::from(cbf);
                            if cbf {
                                let mut q = [0i32; 16];
                                for z in 1..16 { q[ZIGZAG_4X4[z]] = ac_zz[z - 1]; }
                                ac_dq[blk_y * 4 + blk_x] = dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]);
                            }
                        }
                    } else {
                        for dy in 0..4 {
                            for dx in 0..4 {
                                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                            }
                        }
                    }

                    if !intra16_mode_available(mbx, mby, pred_mode) {
                        return Err(format!("AVC intra 16x16 prediction mode {pred_mode} is unavailable at macroblock {mbx},{mby}"));
                    }
                    let pred = build_intra16_pred(&out_y, w, h, mbx, mby, pred_mode);
                    let bx = mbx * 16;
                    let by = mby * 16;
                    for blk_y in 0..4 {
                        for blk_x in 0..4 {
                            let bidx = blk_y * 4 + blk_x;
                            let mut dq = ac_dq[bidx];
                            dq[0] = dq_dc[bidx];
                            let idct = inverse_dct_4x4(&dq);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let px = (bx + blk_x * 4 + dx).min(w - 1);
                                    let py = (by + blk_y * 4 + dy).min(h - 1);
                                    let p = i32::from(pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                                    out_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }

                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, u32::from(chroma_mode));
                    let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, u32::from(chroma_mode));
                    let mut u_dc_zz = [0i32; 4];
                    let mut v_dc_zz = [0i32; 4];
                    if cbp_chroma >= 1 {
                        let (cau, cbu) = st.cbf_cond_mb(&st.cbf_chroma_dc_u, mbx, mby, true);
                        st.cbf_chroma_dc_u[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 3, &mut u_dc_zz, cau, cbu));
                        let (cav, cbv) = st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, true);
                        st.cbf_chroma_dc_v[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 3, &mut v_dc_zz, cav, cbv));
                    } else {
                        st.cbf_chroma_dc_u[mb_idx] = 0;
                        st.cbf_chroma_dc_v[mb_idx] = 0;
                    }
                    let u_dc_dq = dequantize_chroma_dc_2x2_scaled(&u_dc_zz, qpc, scaling4[1][0]);
                    let v_dc_dq = dequantize_chroma_dc_2x2_scaled(&v_dc_zz, qpc_v, scaling4[2][0]);
                    let mut u_ac_dq = [[0i32; 16]; 4];
                    let mut v_ac_dq = [[0i32; 16]; 4];
                    if cbp_chroma == 2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, cx2, cy2, true);
                                let mut ac_zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block(&mut ctx, 4, &mut ac_zz, ca, cb);
                                st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
                                if cbf {
                                    let mut q = [0i32; 16];
                                    for z in 1..16 { q[ZIGZAG_4X4[z]] = ac_zz[z - 1]; }
                                    u_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc, &scaling4[1]);
                                }
                            }
                        }
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, cx2, cy2, true);
                                let mut ac_zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block(&mut ctx, 4, &mut ac_zz, ca, cb);
                                st.cbf_chroma_ac_v[cy2 * w2 + cx2] = u8::from(cbf);
                                if cbf {
                                    let mut q = [0i32; 16];
                                    for z in 1..16 { q[ZIGZAG_4X4[z]] = ac_zz[z - 1]; }
                                    v_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc_v, &scaling4[2]);
                                }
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
                    for by4 in 0..2 {
                        for bx4 in 0..2 {
                            let bidx = by4 * 2 + bx4;
                            let mut du = u_ac_dq[bidx]; du[0] = u_dc_dq[bidx];
                            let mut dv = v_ac_dq[bidx]; dv[0] = v_dc_dq[bidx];
                            let iu = inverse_dct_4x4(&du);
                            let iv = inverse_dct_4x4(&dv);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let px = (mbx * 8 + bx4 * 4 + dx).min(cw - 1);
                                    let py = (mby * 8 + by4 * 4 + dy).min(ch - 1);
                                    let pu = i32::from(pred_u[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                                    let pv = i32::from(pred_v[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                                    out_u[py * cw + px] = (pu + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                                    out_v[py * cw + px] = (pv + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                } else if (is_p_slice && mb_type <= 4) || is_b_slice {
                    if is_p_slice {
                        dec_mb_shape[mb_idx] = match mb_type {
                            0 => MB_SHAPE_16X16,
                            1 => MB_SHAPE_16X8,
                            2 => MB_SHAPE_8X16,
                            _ => MB_SHAPE_8X8,
                        };
                    } else if mb_type == 0 {
                        dec_mb_shape[mb_idx] = direct_shape(mbx, mby);
                    } else if mb_type == 22 {
                        dec_mb_shape[mb_idx] = MB_SHAPE_8X8;
                    } else if mb_type >= 4 {
                        dec_mb_shape[mb_idx] = if mb_type % 2 == 0 { MB_SHAPE_16X8 } else { MB_SHAPE_8X16 };
                    } else {
                        dec_mb_shape[mb_idx] = MB_SHAPE_16X16;
                    }
                    let sub_partition = (is_b_slice && (mb_type == 0 || mb_type >= 4))
                        || (is_p_slice && (1..=4).contains(&mb_type));
                    let mut sub_small = false;
                    if sub_partition {
                        let (kinds, regions) = if is_p_slice {
                            if mb_type >= 3 {
                                let mut kinds = vec![0u8; 4];
                                for kind in &mut kinds {
                                    *kind = match cabac.decode_sub_mb_type_p(&mut ctx) {
                                        0 => 1,
                                        1 => 4,
                                        2 => 5,
                                        _ => 10,
                                    };
                                }
                                (
                                    kinds,
                                    vec![(0, 0, 2, 2), (2, 0, 2, 2), (0, 2, 2, 2), (2, 2, 2, 2)],
                                )
                            } else {
                                (
                                    vec![1, 1],
                                    if mb_type == 1 {
                                        vec![(0, 0, 4, 2), (0, 2, 4, 2)]
                                    } else {
                                        vec![(0, 0, 2, 4), (2, 0, 2, 4)]
                                    },
                                )
                            }
                        } else if mb_type == 22 {
                            let mut kinds = vec![0u8; 4];
                            for kind in &mut kinds {
                                *kind = cabac.decode_sub_mb_type_b(&mut ctx);
                            }
                            (
                                kinds,
                                vec![(0, 0, 2, 2), (2, 0, 2, 2), (0, 2, 2, 2), (2, 2, 2, 2)],
                            )
                        } else if mb_type == 0 {
                            (vec![0], vec![(0, 0, 4, 4)])
                        } else {
                            let pairs = [
                                (1, 1),
                                (2, 2),
                                (1, 2),
                                (2, 1),
                                (1, 3),
                                (2, 3),
                                (3, 1),
                                (3, 2),
                                (3, 3),
                            ];
                            let (a, b) = pairs[((mb_type - 4) / 2) as usize];
                            let regions = if mb_type % 2 == 0 {
                                vec![(0, 0, 4, 2), (0, 2, 4, 2)]
                            } else {
                                vec![(0, 0, 2, 4), (2, 0, 2, 4)]
                            };
                            (vec![a, b], regions)
                        };
                        sub_small = kinds
                            .iter()
                            .any(|&k| k > 3 || (k == 0 && !self.direct_8x8_inference));
                        if kinds.contains(&0) && !direct_spatial {
                            let temporal = temporal_direct
                                .as_ref()
                                .ok_or("Missing temporal direct state")?;
                            if is_b_slice && mb_type == 0 {
                                store_temporal_direct(
                                    temporal,
                                    self.direct_8x8_inference,
                                    mbx,
                                    mby,
                                    &mut b_grid_l0,
                                    &mut b_grid_l1,
                                    &mut b_mvd_l0,
                                    &mut b_mvd_l1,
                                );
                            } else {
                                for sub in 0..kinds.len() {
                                    if kinds[sub] != 0 {
                                        continue;
                                    }
                                    let (rx, ry, rw, rh) = regions[sub];
                                    for dy in 0..rh {
                                        for dx in 0..rw {
                                            let gx = mbx * 4 + rx + dx;
                                            let gy = mby * 4 + ry + dy;
                                            let (l0, l1) = if self.direct_8x8_inference {
                                                direct_block(temporal, mbx * 4, mby * 4, rx / 2, ry / 2)
                                            } else {
                                                temporal.derive_block(gx, gy)
                                            };
                                            b_grid_l0.store(gx, gy, 1, 1, l0);
                                            b_grid_l1.store(gx, gy, 1, 1, l1);
                                            b_mvd_l0.store(
                                                gx,
                                                gy,
                                                1,
                                                1,
                                                MotionBlock { reference: l0.reference, vector: (0, 0) },
                                            );
                                            b_mvd_l1.store(
                                                gx,
                                                gy,
                                                1,
                                                1,
                                                MotionBlock { reference: l1.reference, vector: (0, 0) },
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        let mut references = [[-1i16; 4]; 2];
                        let uses = |kind: u8, list: usize| match kind {
                            0 => false,
                            1 | 4 | 5 | 10 => list == 0,
                            2 | 6 | 7 | 11 => list == 1,
                            _ => true,
                        };
                        for list in 0..if is_b_slice { 2 } else { 1 } {
                            let grid = &mut b_ref_context[list];
                            for sub in 0..kinds.len() {
                                if !uses(kinds[sub], list) {
                                    continue;
                                }
                                let (rx, ry, _, _) = regions[sub];
                                let x = mbx * 4 + rx;
                                let y = mby * 4 + ry;
                                let maximum = if list == 0 {
                                    num_ref_l0_minus1
                                } else {
                                    num_ref_l1_minus1
                                };
                                let reference = if maximum > 0 && !(is_p_slice && mb_type == 4) {
                                    cabac.decode_ref_idx_l0(
                                        &mut ctx,
                                        grid.at(x.wrapping_sub(1), y)
                                            .is_some_and(|b| b.reference > 0),
                                        grid.at(x, y.wrapping_sub(1))
                                            .is_some_and(|b| b.reference > 0),
                                    )?
                                } else {
                                    0
                                };
                                let available = if is_b_slice {
                                    b_references[list].len()
                                } else {
                                    p_references.len()
                                };
                                if usize::from(reference) >= available {
                                    return Err(format!(
                                        "Subpartition reference {reference} on list {list} is unavailable at macroblock {mb_idx} (kind {}) with {available} pictures",
                                        kinds[sub]
                                    ));
                                }
                                if u32::from(reference) > maximum {
                                    return Err("AVC subpartition reference exceeds the active list".into());
                                }
                                references[list][sub] = i16::from(reference);
                                let (_, _, rw, rh) = regions[sub];
                                grid.store(
                                    x,
                                    y,
                                    rw,
                                    rh,
                                    MotionBlock {
                                        reference: i16::from(reference),
                                        vector: (0, 0),
                                    },
                                );
                            }
                        }
                        let mut direct_refs = [
                            b_grid_l0.direct_reference(mbx * 4, mby * 4),
                            b_grid_l1.direct_reference(mbx * 4, mby * 4),
                        ];
                        if direct_refs == [-1, -1] {
                            direct_refs = [0, 0];
                        }
                        for list in 0..if is_b_slice { 2 } else { 1 } {
                            let (grid, differences) = if list == 0 {
                                (&mut b_grid_l0, &mut b_mvd_l0)
                            } else {
                                (&mut b_grid_l1, &mut b_mvd_l1)
                            };
                            let direct_mv = if direct_refs[list] < 0 {
                                (0, 0)
                            } else {
                                grid.prediction(mbx * 4, mby * 4, 4, 4, direct_refs[list] as u8, false)
                            };
                            for sub in 0..kinds.len() {
                                let kind = kinds[sub];
                                let (rx, ry, rw, rh) = regions[sub];
                                let x = mbx * 4 + rx;
                                let y = mby * 4 + ry;
                                if kind == 0 {
                                    if is_b_slice && !direct_spatial {
                                        continue;
                                    }
                                    for dy in 0..rh {
                                        for dx in 0..rw {
                                            let vector = if direct_refs[list] == 0 && colocated_zero(x + dx, y + dy)
                                            {
                                                (0, 0)
                                            } else {
                                                direct_mv
                                            };
                                            grid.store(
                                                x + dx,
                                                y + dy,
                                                1,
                                                1,
                                                MotionBlock {
                                                    reference: direct_refs[list],
                                                    vector,
                                                },
                                            );
                                        }
                                    }
                                    differences.store(
                                        x,
                                        y,
                                        rw,
                                        rh,
                                        MotionBlock {
                                            reference: direct_refs[list],
                                            vector: (0, 0),
                                        },
                                    );
                                    continue;
                                }
                                if !uses(kind, list) {
                                    grid.store(
                                        x,
                                        y,
                                        rw,
                                        rh,
                                        MotionBlock {
                                            reference: -1,
                                            vector: (0, 0),
                                        },
                                    );
                                    differences.store(
                                        x,
                                        y,
                                        rw,
                                        rh,
                                        MotionBlock {
                                            reference: -1,
                                            vector: (0, 0),
                                        },
                                    );
                                    continue;
                                }
                                let (pw, ph) = match kind {
                                    4 | 6 | 8 => (2, 1),
                                    5 | 7 | 9 => (1, 2),
                                    10..=12 => (1, 1),
                                    _ => (rw, rh),
                                };
                                for dy in (0..rh).step_by(ph) {
                                    for dx in (0..rw).step_by(pw) {
                                        let gx = x + dx;
                                        let gy = y + dy;
                                        let mv =
                                            grid.prediction(gx, gy, pw, ph, references[list][sub] as u8, false);
                                        let a = differences
                                            .at(gx.wrapping_sub(1), gy)
                                            .map_or((0, 0), |b| b.vector);
                                        let b = differences
                                            .at(gx, gy.wrapping_sub(1))
                                            .map_or((0, 0), |b| b.vector);
                                        let d = (
                                            cabac.decode_mvd(
                                                &mut ctx,
                                                0,
                                                a.0.unsigned_abs().saturating_add(b.0.unsigned_abs()),
                                            ),
                                            cabac.decode_mvd(
                                                &mut ctx,
                                                1,
                                                a.1.unsigned_abs().saturating_add(b.1.unsigned_abs()),
                                            ),
                                        );
                                        grid.store(
                                            gx,
                                            gy,
                                            pw,
                                            ph,
                                            MotionBlock {
                                                reference: references[list][sub],
                                                vector: (mv.0 + d.0, mv.1 + d.1),
                                            },
                                        );
                                        differences.store(
                                            gx,
                                            gy,
                                            pw,
                                            ph,
                                            MotionBlock {
                                                reference: references[list][sub],
                                                vector: d,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        for dy in 0..4 {
                            for dx in 0..4 {
                                let gx = mbx * 4 + dx;
                                let gy = mby * 4 + dy;
                                let mut present = false;
                                for (list, grid) in [&b_grid_l0, &b_grid_l1].into_iter().enumerate() {
                                    if let Some(block) = grid.at(gx, gy).filter(|b| b.reference >= 0) {
                                        if block.reference as usize
                                            >= if is_b_slice {
                                                b_references[list].len()
                                            } else {
                                                p_references.len()
                                            }
                                        {
                                            return Err("Missing partition reference".into());
                                        }
                                        present = true;
                                    }
                                }
                                if !present {
                                    return Err("Partition has no prediction reference".into());
                                }
                            }
                        }
                    }
                    let bi = is_b_slice && mb_type == 3;
                    let split_l1_l0 = false;
                    let ref_idx = if is_b_slice && mb_type == 2 && num_ref_l1_minus1 > 0 {
                        cabac.decode_ref_idx_l0(
                            &mut ctx,
                            b_ref_context[1]
                                .at((mbx * 4).wrapping_sub(1), mby * 4)
                                .is_some_and(|b| b.reference > 0),
                            b_ref_context[1]
                                .at(mbx * 4, (mby * 4).wrapping_sub(1))
                                .is_some_and(|b| b.reference > 0),
                        )?
                    } else if !sub_partition && num_ref_l0_minus1 > 0 && (!is_b_slice || mb_type != 2) {
                        let left_ref_nz = if is_b_slice || is_p_slice {
                            b_ref_context[0]
                                .at((mbx * 4).wrapping_sub(1), mby * 4)
                                .is_some_and(|b| b.reference > 0)
                        } else {
                            mbx > 0
                                && !st.mb_skipped[st.mb_idx(mbx - 1, mby)]
                                && dec_mb_refs[mby * self.mb_w + mbx - 1] > 0
                        };
                        let top_ref_nz = if is_b_slice || is_p_slice {
                            b_ref_context[0]
                                .at(mbx * 4, (mby * 4).wrapping_sub(1))
                                .is_some_and(|b| b.reference > 0)
                        } else {
                            mby > 0
                                && !st.mb_skipped[st.mb_idx(mbx, mby - 1)]
                                && dec_mb_refs[(mby - 1) * self.mb_w + mbx] > 0
                        };
                        cabac.decode_ref_idx_l0(&mut ctx, left_ref_nz, top_ref_nz)?
                    } else {
                        0
                    };
                    let active_reference_maximum = if is_b_slice && mb_type == 2 {
                        num_ref_l1_minus1
                    } else {
                        num_ref_l0_minus1
                    };
                    if !sub_partition && u32::from(ref_idx) > active_reference_maximum {
                        return Err("AVC reference exceeds the active list".into());
                    }
                    if !is_b_slice && usize::from(ref_idx) >= prediction_weights[0].len() {
                        return Err("AVC reference index exceeds the active list".into());
                    }
                    if is_b_slice
                        && !sub_partition
                        && usize::from(ref_idx) >= b_references[usize::from(mb_type == 2)].len()
                    {
                        return Err(format!(
                            "B picture reference {ref_idx} is unavailable at macroblock {mb_idx}, type {mb_type}"
                        ));
                    }
                    let mut reference_l1 = 0;
                    if (bi || split_l1_l0) && num_ref_l1_minus1 > 0 {
                        let ref_l1 = cabac.decode_ref_idx_l0(
                            &mut ctx,
                            b_ref_context[1]
                                .at((mbx * 4).wrapping_sub(1), mby * 4)
                                .is_some_and(|b| b.reference > 0),
                            b_ref_context[1]
                                .at(mbx * 4, (mby * 4).wrapping_sub(1))
                                .is_some_and(|b| b.reference > 0),
                        )?;
                        if u32::from(ref_l1) > num_ref_l1_minus1 {
                            return Err("AVC second-list reference exceeds the active list".into());
                        }
                        reference_l1 = ref_l1;
                        if usize::from(ref_l1) >= b_references[1].len() {
                            return Err(format!(
                                "B picture second-list reference {ref_l1} is unavailable at macroblock {mb_idx}"
                            ));
                        }
                    }
                    // A B picture takes its prediction from the picture before
                    // it or from the picture after it, and the macroblock type
                    // says which one it is.
                    let list = if is_b_slice {
                        u8::from(mb_type == 2)
                    } else {
                        0
                    };
                    let selected = if is_b_slice { list } else { ref_idx };
                    dec_mb_refs[mb_idx] = selected as i8;
                    let (mvp_x, mvp_y) = if (is_b_slice || is_p_slice) && !split_l1_l0 {
                        (if list == 0 { &b_grid_l0 } else { &b_grid_l1 }).prediction(
                            mbx * 4,
                            mby * 4,
                            4,
                            4,
                            ref_idx,
                            false,
                        )
                    } else if split_l1_l0 {
                        b_grid_l0.prediction(mbx * 4, mby * 4 + 2, 4, 2, ref_idx, false)
                    } else {
                        predict_mv_16x16_ref(&mb_mvs, &dec_mb_refs, self.mb_w, mbx, mby, selected as i8)
                    };
                    let (amvd_x, amvd_y) = if is_b_slice || is_p_slice {
                        let grid = if list == 0 { &b_mvd_l0 } else { &b_mvd_l1 };
                        let gx = mbx * 4;
                        let gy = mby * 4 + if split_l1_l0 { 2 } else { 0 };
                        let a = grid.at(gx.wrapping_sub(1), gy).map_or((0, 0), |b| b.vector);
                        let b = grid.at(gx, gy.wrapping_sub(1)).map_or((0, 0), |b| b.vector);
                        (
                            a.0.unsigned_abs().saturating_add(b.0.unsigned_abs()),
                            a.1.unsigned_abs().saturating_add(b.1.unsigned_abs()),
                        )
                    } else {
                        (
                            st.amvd_neighbors(mbx, mby, 0, list as i8),
                            st.amvd_neighbors(mbx, mby, 1, list as i8),
                        )
                    };
                    let mvd_x = if sub_partition {
                        0
                    } else {
                        cabac.decode_mvd(&mut ctx, 0, amvd_x)
                    };
                    let mvd_y = if sub_partition {
                        0
                    } else {
                        cabac.decode_mvd(&mut ctx, 1, amvd_y)
                    };
                    let mvx = mvp_x + mvd_x;
                    let mvy = mvp_y + mvd_y;
                    let mut difference_l1 = (0, 0);
                    let (mv1x, mv1y) = if bi || split_l1_l0 {
                        let (px, py) = if split_l1_l0 {
                            b_grid_l1.prediction(mbx * 4, mby * 4, 4, 2, reference_l1, false)
                        } else {
                            b_grid_l1.prediction(mbx * 4, mby * 4, 4, 4, reference_l1, false)
                        };
                        let gx = mbx * 4;
                        let gy = mby * 4;
                        let a = b_mvd_l1
                            .at(gx.wrapping_sub(1), gy)
                            .map_or((0, 0), |b| b.vector);
                        let b = b_mvd_l1
                            .at(gx, gy.wrapping_sub(1))
                            .map_or((0, 0), |b| b.vector);
                        let dx = cabac.decode_mvd(
                            &mut ctx,
                            0,
                            a.0.unsigned_abs().saturating_add(b.0.unsigned_abs()),
                        );
                        let dy = cabac.decode_mvd(
                            &mut ctx,
                            1,
                            a.1.unsigned_abs().saturating_add(b.1.unsigned_abs()),
                        );
                        difference_l1 = (dx, dy);
                        mb_refs_l1[mb_idx] = 0;
                        mb_mvs_l1[mb_idx] = (px + dx, py + dy);
                        (px + dx, py + dy)
                    } else {
                        (0, 0)
                    };
                    if !sub_partition {
                        let (x, y) = (mbx * 4, mby * 4);
                        if bi || list == 0 {
                            b_ref_context[0].store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(ref_idx),
                                    vector: (0, 0),
                                },
                            );
                        }
                        if bi || list == 1 {
                            b_ref_context[1].store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(if bi { reference_l1 } else { ref_idx }),
                                    vector: (0, 0),
                                },
                            );
                        }
                        let absent = MotionBlock {
                            reference: -1,
                            vector: (0, 0),
                        };
                        b_grid_l0.store(x, y, 4, 4, absent);
                        b_grid_l1.store(x, y, 4, 4, absent);
                        b_mvd_l0.store(x, y, 4, 4, absent);
                        b_mvd_l1.store(x, y, 4, 4, absent);
                        if bi {
                            b_mvd_l0.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: 0,
                                    vector: (mvd_x, mvd_y),
                                },
                            );
                            b_mvd_l1.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: 0,
                                    vector: difference_l1,
                                },
                            );
                            b_grid_l0.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(ref_idx),
                                    vector: (mvx, mvy),
                                },
                            );
                            b_grid_l1.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(reference_l1),
                                    vector: (mv1x, mv1y),
                                },
                            );
                        } else if split_l1_l0 {
                            b_mvd_l1.store(
                                x,
                                y,
                                4,
                                2,
                                MotionBlock {
                                    reference: 0,
                                    vector: difference_l1,
                                },
                            );
                            b_mvd_l0.store(
                                x,
                                y + 2,
                                4,
                                2,
                                MotionBlock {
                                    reference: 0,
                                    vector: (mvd_x, mvd_y),
                                },
                            );
                            b_grid_l1.store(
                                x,
                                y,
                                4,
                                2,
                                MotionBlock {
                                    reference: i16::from(reference_l1),
                                    vector: (mv1x, mv1y),
                                },
                            );
                            b_grid_l0.store(
                                x,
                                y + 2,
                                4,
                                2,
                                MotionBlock {
                                    reference: i16::from(ref_idx),
                                    vector: (mvx, mvy),
                                },
                            );
                        } else if list == 0 {
                            b_mvd_l0.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: 0,
                                    vector: (mvd_x, mvd_y),
                                },
                            );
                            b_grid_l0.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(ref_idx),
                                    vector: (mvx, mvy),
                                },
                            );
                        } else {
                            b_mvd_l1.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: 0,
                                    vector: (mvd_x, mvd_y),
                                },
                            );
                            b_grid_l1.store(
                                x,
                                y,
                                4,
                                4,
                                MotionBlock {
                                    reference: i16::from(ref_idx),
                                    vector: (mvx, mvy),
                                },
                            );
                        }
                    }
                    mb_mvs[mb_idx] = (mvx, mvy);
                    dec_frame_mvs[mb_idx] = (mvx, mvy);
                    let (cc_a, cc_b) = st.cbp_chroma_cond(mbx, mby);
                    let (cbp_luma, cbp_chroma) = cabac.decode_cbp(
                        &mut ctx,
                        |i, cur| st.cbp_luma_cond(mbx, mby, i, cur),
                        cc_a,
                        cc_b,
                    );

                    let use_8x8 = if !sub_small && cbp_luma != 0 && self.transform_8x8_mode_flag {
                        let left_8x8 = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)] && st.mb_transform_8x8[st.mb_idx(mbx - 1, mby)];
                        let top_8x8 = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)] && st.mb_transform_8x8[st.mb_idx(mbx, mby - 1)];
                        cabac.decode_transform_size_8x8_flag(&mut ctx, left_8x8, top_8x8)
                    } else {
                        false
                    };
                    dec_mb_8x8[mb_idx] = use_8x8;

                    st.mb_skipped[mb_idx] = false;
                    st.mb_is_i4x4[mb_idx] = false;
                    st.mb_is_intra[mb_idx] = false;
                    st.mb_transform_8x8[mb_idx] = use_8x8;
                    st.mb_mvd[mb_idx] = (mvd_x, mvd_y);
                    st.mb_pred_list[mb_idx] = list as i8;
                    st.mb_cbp_luma[mb_idx] = cbp_luma;
                    st.mb_cbp_chroma[mb_idx] = cbp_chroma;
                    st.cbf_luma_dc[mb_idx] = 0;

                    let mut luma_dq = [[0i32; 16]; 16];
                    let mut luma_8x8_dq = [[0i32; 64]; 4];
                    if cbp_luma != 0 || cbp_chroma != 0 {
                        let dq_qp = cabac.decode_mb_qp_delta(&mut ctx, st.prev_qp_delta_nz);
                        st.prev_qp_delta_nz = dq_qp != 0;
                        cur_qp = (i32::from(cur_qp) + dq_qp).rem_euclid(52) as u8;
                        dec_mb_qps[mb_idx] = cur_qp;
                        if use_8x8 {
                            for sub8 in 0..4 {
                                let sub_nz = (cbp_luma & (1 << sub8)) != 0;
                                if sub_nz {
                                    let mut zz = [0i32; 64];
                                    cabac.decode_residual_block_8x8(&mut ctx, &mut zz);
                                    let mut q = [0i32; 64];
                                    for z in 0..64 { q[ZIGZAG_8X8[z]] = zz[z]; }
                                    luma_8x8_dq[sub8] = dequantize_8x8_scaled(&q, cur_qp, &scaling8[1]);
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
                                    let mut zz = [0i32; 16];
                                    let cbf = cabac.decode_residual_block(&mut ctx, 2, &mut zz, ca, cb);
                                    st.cbf_luma_4x4[by4 * w4 + bx4] = u8::from(cbf);
                                    nz_luma[by4 * w4 + bx4] = u8::from(cbf);
                                    if cbf {
                                        let mut q = [0i32; 16];
                                        for z in 0..16 { q[ZIGZAG_4X4[z]] = zz[z]; }
                                        luma_dq[blk_y * 4 + blk_x] = dequantize_4x4_scaled(&q, cur_qp, &scaling4[3]);
                                    }
                                } else {
                                    st.cbf_luma_4x4[by4 * w4 + bx4] = 0;
                                    nz_luma[by4 * w4 + bx4] = 0;
                                }
                            }
                        }
                    } else {
                        st.prev_qp_delta_nz = false;
                        dec_mb_qps[mb_idx] = cur_qp;
                        for dy in 0..4 {
                            for dx in 0..4 {
                                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                            }
                        }
                    }

                    let (ry_ref, ru_ref, rv_ref) = if is_b_slice {
                        // The first list is the picture before this one and the
                        // second list is the picture after it.
                        if list == 0 {
                            *b_references[0].get(usize::from(ref_idx)).ok_or("Missing B list reference")?
                        } else {
                            *b_references[1].get(usize::from(ref_idx)).ok_or("Missing B list reference")?
                        }
                    } else {p_reference(ref_idx)?};
                    let second_ref = if bi || split_l1_l0 {
                        Some(*b_references[1].get(usize::from(reference_l1)).ok_or("Missing B second-list reference")?)
                    } else { None };
                    let partition_sample = |px:usize, py:usize, plane:usize| {
                        let (gx,gy) = if plane == 0 {(px/4,py/4)} else {(px/2,py/2)};
                        let mut samples=[None;2];
                        for (list,grid) in [&b_grid_l0,&b_grid_l1].into_iter().enumerate() {
                            if let Some(block)=grid.at(gx,gy).filter(|b|b.reference>=0) {
                                let planes=if is_b_slice {b_references[list][block.reference as usize]} else {p_references[block.reference as usize]};
                                let (vx,vy)=block.vector;
                                let v=if plane==0 {sample_luma_qpel(planes.0,w,h,px as i32,py as i32,vx,vy)}
                                    else {sample_chroma_mc(if plane==1 {planes.1} else {planes.2},cw,ch,px as i32,py as i32,vx,vy)};
                                samples[list]=Some((v,block.reference as usize));
                            }
                        }
                        match samples {
                            [Some((a,r0)),Some((b,r1))]=>combine_bi(plane,r0,a,r1,b),
                            [Some((v,r)),None]=>single_weight(0,r,plane,v),
                            [None,Some((v,r))]=>single_weight(1,r,plane,v),
                            _=>unreachable!("partition references were validated"),
                        }
                    };
                    let luma_sample = |px: usize, py: usize| {
                        if sub_partition {return partition_sample(px,py,0);}
                        let a = sample_luma_qpel(ry_ref, w, h, px as i32, py as i32, mvx, mvy);
                        if let Some((y, _, _)) = second_ref {
                            let b = sample_luma_qpel(y, w, h, px as i32, py as i32, mv1x, mv1y);
                            if split_l1_l0 && py < mby * 16 + 8 {
                                single_weight(1,usize::from(reference_l1),0,b)
                            } else if split_l1_l0 {
                                single_weight(usize::from(list),usize::from(ref_idx),0,a)
                            } else {
                                combine_bi(0,usize::from(ref_idx),a,usize::from(reference_l1),b)
                            }
                        } else {
                            single_weight(usize::from(list),usize::from(ref_idx),0,a)
                        }
                    };
                    let bx = mbx * 16;
                    let by = mby * 16;
                    if use_8x8 {
                        for sub8 in 0..4 {
                            let sy = (sub8 / 2) * 8;
                            let sx = (sub8 % 2) * 8;
                            let idct = inverse_dct_8x8(&luma_8x8_dq[sub8]);
                            for dy in 0..8 {
                                for dx in 0..8 {
                                    let px = (bx + sx + dx).min(w - 1);
                                    let py = (by + sy + dy).min(h - 1);
                                    let p = i32::from(luma_sample(px, py));
                                    out_y[py * w + px] = (p + idct[dy * 8 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    } else {
                        for blk_y in 0..4 {
                            for blk_x in 0..4 {
                                let idct = inverse_dct_4x4(&luma_dq[blk_y * 4 + blk_x]);
                                for dy in 0..4 {
                                    for dx in 0..4 {
                                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                                        let py = (by + blk_y * 4 + dy).min(h - 1);
                                        let p = i32::from(luma_sample(px, py));
                                        out_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }
                    }

                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let mut pred_u = [128u8; 64];
                    let mut pred_v = [128u8; 64];
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let cx = (mbx * 8 + dx) as i32;
                            let cy = (mby * 8 + dy) as i32;
                            if sub_partition {
                                pred_u[dy*8+dx]=partition_sample(cx as usize,cy as usize,1);
                                pred_v[dy*8+dx]=partition_sample(cx as usize,cy as usize,2);
                                continue;
                            }
                            let au = sample_chroma_mc(ru_ref, cw, ch, cx, cy, mvx, mvy);
                            let av = sample_chroma_mc(rv_ref, cw, ch, cx, cy, mvx, mvy);
                            if let Some((_, u, v)) = second_ref {
                                let bu = sample_chroma_mc(u, cw, ch, cx, cy, mv1x, mv1y);
                                let bv = sample_chroma_mc(v, cw, ch, cx, cy, mv1x, mv1y);
                                if split_l1_l0 {
                                    pred_u[dy * 8 + dx] = if dy < 4 {
                                        single_weight(1, usize::from(reference_l1), 1, bu)
                                    } else {
                                        single_weight(usize::from(list), usize::from(ref_idx), 1, au)
                                    };
                                    pred_v[dy * 8 + dx] = if dy < 4 {
                                        single_weight(1, usize::from(reference_l1), 2, bv)
                                    } else {
                                        single_weight(usize::from(list), usize::from(ref_idx), 2, av)
                                    };
                                } else {
                                    pred_u[dy * 8 + dx] = combine_bi(1,usize::from(ref_idx),au,usize::from(reference_l1),bu);
                                    pred_v[dy * 8 + dx] = combine_bi(2,usize::from(ref_idx),av,usize::from(reference_l1),bv);
                                }
                            } else {
                                pred_u[dy * 8 + dx] = single_weight(usize::from(list), usize::from(ref_idx), 1, au);
                                pred_v[dy * 8 + dx] = single_weight(usize::from(list), usize::from(ref_idx), 2, av);
                            }
                        }
                    }
                    let mut u_dc_zz = [0i32; 4];
                    let mut v_dc_zz = [0i32; 4];
                    if cbp_chroma >= 1 {
                        let (cau, cbu) = st.cbf_cond_mb(&st.cbf_chroma_dc_u, mbx, mby, false);
                        st.cbf_chroma_dc_u[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 3, &mut u_dc_zz, cau, cbu));
                        let (cav, cbv) = st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, false);
                        st.cbf_chroma_dc_v[mb_idx] = u8::from(cabac.decode_residual_block(&mut ctx, 3, &mut v_dc_zz, cav, cbv));
                    } else {
                        st.cbf_chroma_dc_u[mb_idx] = 0;
                        st.cbf_chroma_dc_v[mb_idx] = 0;
                    }
                    let u_dc_dq = dequantize_chroma_dc_2x2_scaled(&u_dc_zz, qpc, scaling4[4][0]);
                    let v_dc_dq = dequantize_chroma_dc_2x2_scaled(&v_dc_zz, qpc_v, scaling4[5][0]);
                    let mut u_ac_dq = [[0i32; 16]; 4];
                    let mut v_ac_dq = [[0i32; 16]; 4];
                    if cbp_chroma == 2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, cx2, cy2, false);
                                let mut ac_zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block(&mut ctx, 4, &mut ac_zz, ca, cb);
                                st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
                                if cbf {
                                    let mut q = [0i32; 16];
                                    for z in 1..16 { q[ZIGZAG_4X4[z]] = ac_zz[z - 1]; }
                                    u_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc, &scaling4[4]);
                                }
                            }
                        }
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) = st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, cx2, cy2, false);
                                let mut ac_zz = [0i32; 15];
                                let cbf = cabac.decode_residual_block(&mut ctx, 4, &mut ac_zz, ca, cb);
                                st.cbf_chroma_ac_v[cy2 * w2 + cx2] = u8::from(cbf);
                                if cbf {
                                    let mut q = [0i32; 16];
                                    for z in 1..16 { q[ZIGZAG_4X4[z]] = ac_zz[z - 1]; }
                                    v_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc_v, &scaling4[5]);
                                }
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
                    for by4 in 0..2 {
                        for bx4 in 0..2 {
                            let bidx = by4 * 2 + bx4;
                            let mut du = u_ac_dq[bidx]; du[0] = u_dc_dq[bidx];
                            let mut dv = v_ac_dq[bidx]; dv[0] = v_dc_dq[bidx];
                            let iu = inverse_dct_4x4(&du);
                            let iv = inverse_dct_4x4(&dv);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let px = (mbx * 8 + bx4 * 4 + dx).min(cw - 1);
                                    let py = (mby * 8 + by4 * 4 + dy).min(ch - 1);
                                    let pu = i32::from(pred_u[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                                    let pv = i32::from(pred_v[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                                    out_u[py * cw + px] = (pu + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                                    out_v[py * cw + px] = (pv + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                } else {
                    return Err(format!("unsupported CABAC mb_type {mb_type} (slice_type={slice_type}, macroblock={mb_idx})"));
                }
                if dec_mb_intra[mb_idx] {
                    let absent=MotionBlock {reference:-1,vector:(0,0)};
                    b_grid_l0.store(mbx*4,mby*4,4,4,absent); b_grid_l1.store(mbx*4,mby*4,4,4,absent);
                }
                let eos = cabac.decode_terminate();
                if eos != u8::from(mb_idx + 1 == total_mbs) {
                    return Err(format!("AVC CABAC termination {eos} at macroblock {mb_idx} of {total_mbs}, slice type {slice_type}"));
                }
            }
        } else if slice_type == 2 {
            // I-slice
            let mut intra4_modes = vec![2u8; w4 * self.mb_h * 4];
            for mby in 0..self.mb_h {
                for mbx in 0..self.mb_w {
                    let mb_type = br.read_ue()?;
                    if mb_type == 0 {
                        let mut modes = [2u8; 16];
                        for &(dx, dy) in &LUMA_4X4_ZORDER {
                            let gx = mbx * 4 + dx;
                            let gy = mby * 4 + dy;
                            let a = if gx > 0 { intra4_modes[gy * w4 + gx - 1] } else { 2 };
                            let b = if gy > 0 { intra4_modes[(gy - 1) * w4 + gx] } else { 2 };
                            let predicted = if gx == 0 || gy == 0 { 2 } else { a.min(b) };
                            let mode = if br.read_bit()? != 0 { predicted } else {
                                let rem = br.read_bits(3)? as u8;
                                rem + u8::from(rem >= predicted)
                            };
                            modes[dy * 4 + dx] = mode;
                            intra4_modes[gy * w4 + gx] = mode;
                        }
                        let chroma_mode = br.read_ue()?;
                        let cbp_code = br.read_ue()? as usize;
                        let cbp = *INTRA_CODENUM_TO_CBP.get(cbp_code)
                            .ok_or_else(|| format!("invalid intra CBP codeNum {cbp_code}"))?;
                        if cbp != 0 {
                            cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
                        }
                        dec_mb_qps[mby * self.mb_w + mbx] = cur_qp;
                        for &(dx, dy) in &LUMA_4X4_ZORDER {
                            let gx = mbx * 4 + dx;
                            let gy = mby * 4 + dy;
                            let mut q = [0i32; 16];
                            if cbp & (1 << ((dy / 2) * 2 + dx / 2)) != 0 {
                                let mut zz = [0i32; 16];
                                let nc = compute_nc(&nz_luma, w4, gx, gy);
                                let tc = read_cavlc_block(&mut br, nc, &mut zz)?;
                                nz_luma[gy * w4 + gx] = tc as u8;
                                for z in 0..16 { q[ZIGZAG_4X4[z]] = zz[z]; }
                            }
                            let dq = dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]);
                            let residual = inverse_dct_4x4(&dq);
                            let top_right = !(dx == 1 && dy % 2 == 1 || dx == 3 && dy > 0);
                            let pred = intra4_prediction(&out_y, w, gx * 4, gy * 4, modes[dy * 4 + dx], top_right);
                            for y in 0..4 { for x in 0..4 {
                                let px = (gx * 4 + x).min(w - 1);
                                let py = (gy * 4 + y).min(h - 1);
                                out_y[py * w + px] = (i32::from(pred[y * 4 + x]) + residual[y * 4 + x]).clamp(0, 255) as u8;
                            }}
                        }
                        let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                        let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, chroma_mode);
                        let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, chroma_mode);
                        decode_chroma_residual(&mut br, u32::from(cbp >> 4), qpc, qpc_v, &pred_u, &pred_v,
                            &mut out_u, &mut out_v, &mut nz_u, &mut nz_v, cw, ch, self.mb_w, mbx, mby,
                            &scaling4[1], &scaling4[2])?;
                        continue;
                    }
                    if !(1..=24).contains(&mb_type) {
                        return Err(format!("unsupported I mb_type {mb_type}"));
                    }
                    let t = mb_type - 1;
                    let pred_mode = t % 4;
                    let cbp_chroma = (t / 4) % 3;
                    let cbp_luma = if t >= 12 { 15u32 } else { 0u32 };
                    let chroma_mode = br.read_ue()?;
                    cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
                    dec_mb_qps[mby * self.mb_w + mbx] = cur_qp;

                    let dc_nc = compute_nc(&nz_luma, w4, mbx * 4, mby * 4);
                    let mut dc_zz = [0i32; 16];
                    read_cavlc_block(&mut br, dc_nc, &mut dc_zz)?;
                    let mut dc_q = [0i32; 16];
                    for z in 0..16 {
                        dc_q[ZIGZAG_4X4[z]] = dc_zz[z];
                    }
                    let dq_dc = dequantize_luma_dc_4x4_scaled(&dc_q, cur_qp, scaling4[0][0]);

                    let mut ac_dq = [[0i32; 16]; 16];
                    if cbp_luma != 0 {
                        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
                            let bx4 = mbx * 4 + blk_x;
                            let by4 = mby * 4 + blk_y;
                            let nc = compute_nc(&nz_luma, w4, bx4, by4);
                            let mut ac_zz = [0i32; 15];
                            let tc = read_cavlc_block(&mut br, nc, &mut ac_zz)?;
                            nz_luma[by4 * w4 + bx4] = tc as u8;
                            let mut q = [0i32; 16];
                            for z in 1..16 {
                                q[ZIGZAG_4X4[z]] = ac_zz[z - 1];
                            }
                            ac_dq[blk_y * 4 + blk_x] = dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]);
                        }
                    }

                    // Intra 16x16 luma prediction + reconstruction
                    if !intra16_mode_available(mbx, mby, pred_mode) {
                        return Err(format!("AVC intra 16x16 prediction mode {pred_mode} is unavailable at macroblock {mbx},{mby}"));
                    }
                    let pred = build_intra16_pred(&out_y, w, h, mbx, mby, pred_mode);
                    let bx = mbx * 16;
                    let by = mby * 16;
                    for blk_y in 0..4 {
                        for blk_x in 0..4 {
                            let bidx = blk_y * 4 + blk_x;
                            let mut dq = ac_dq[bidx];
                            dq[0] = dq_dc[bidx];
                            let idct = inverse_dct_4x4(&dq);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let px = (bx + blk_x * 4 + dx).min(w - 1);
                                    let py = (by + blk_y * 4 + dy).min(h - 1);
                                    let p = i32::from(pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                                    out_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }

                    // Chroma DC + AC
                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, chroma_mode);
                    let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, chroma_mode);
                    decode_chroma_residual(
                        &mut br,
                        cbp_chroma,
                        qpc,
                        qpc_v,
                        &pred_u,
                        &pred_v,
                        &mut out_u,
                        &mut out_v,
                        &mut nz_u,
                        &mut nz_v,
                        cw,
                        ch,
                        self.mb_w,
                        mbx,
                        mby,
                        &scaling4[1],
                        &scaling4[2],
                    )?;
                }
            }
        } else if slice_type == 0 {
            // P-slice
            let mut intra4_modes = vec![2u8; w4 * self.mb_h * 4];
            let total_mbs = self.mb_w * self.mb_h;
            let mut grid = MotionGrid { stride: w4, blocks: vec![None; w4 * self.mb_h * 4] };
            let mut mb_idx = 0usize;
            while mb_idx < total_mbs {
                let skip_run = br.read_ue()? as usize;
                for _ in 0..skip_run {
                    if mb_idx >= total_mbs {
                        return Err("h264 P_Skip exceeds frame MB count".to_string());
                    }
                    let mbx = mb_idx % self.mb_w;
                    let mby = mb_idx / self.mb_w;
                    let (sx, sy) = grid.prediction(mbx * 4, mby * 4, 4, 4, 0, true);
                    let planes=p_reference(0)?;
                    copy_mb_from_ref(
                        planes.0,
                        planes.1,
                        planes.2,
                        &mut out_y,
                        &mut out_u,
                        &mut out_v,
                        w,
                        h,
                        mbx,
                        mby,
                        sx,
                        sy,
                    );
                    weight_macroblock(&mut out_y,&mut out_u,&mut out_v,w,mbx,mby,&prediction_weights[0][0]);
                    grid.store(mbx*4, mby*4, 4, 4, MotionBlock { reference: 0, vector: (sx, sy) });
                    dec_mb_qps[mb_idx] = cur_qp;
                    dec_frame_mvs[mb_idx] = (sx, sy);
                    mb_idx += 1;
                }
                if mb_idx >= total_mbs {
                    break;
                }
                let mbx = mb_idx % self.mb_w;
                let mby = mb_idx / self.mb_w;
                let mb_type = br.read_ue()?;
                if mb_type == 5 {
                    let mut modes = [2u8; 16];
                    for &(dx, dy) in &LUMA_4X4_ZORDER {
                        let gx = mbx * 4 + dx; let gy = mby * 4 + dy;
                        let a = if gx > 0 { intra4_modes[gy * w4 + gx - 1] } else { 2 };
                        let b = if gy > 0 { intra4_modes[(gy - 1) * w4 + gx] } else { 2 };
                        let predicted = if gx == 0 || gy == 0 ||
                            (self.constrained_intra && dx == 0 && mbx > 0 && !dec_mb_intra[mb_idx - 1]) ||
                            (self.constrained_intra && dy == 0 && mby > 0 && !dec_mb_intra[mb_idx - self.mb_w]) { 2 } else { a.min(b) };
                        let mode = if br.read_bit()? != 0 { predicted } else {
                            let rem = br.read_bits(3)? as u8; rem + u8::from(rem >= predicted)
                        };
                        modes[dy * 4 + dx] = mode; intra4_modes[gy * w4 + gx] = mode;
                    }
                    let chroma_mode = br.read_ue()?;
                    let cbp_code = br.read_ue()? as usize;
                    let cbp = *INTRA_CODENUM_TO_CBP.get(cbp_code).ok_or("invalid intra CBP codeNum")?;
                    if cbp != 0 { cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8; }
                    dec_mb_qps[mb_idx] = cur_qp;
                    for &(dx, dy) in &LUMA_4X4_ZORDER {
                        let gx = mbx * 4 + dx; let gy = mby * 4 + dy;
                        let mut q = [0i32; 16];
                        if cbp & (1 << ((dy / 2) * 2 + dx / 2)) != 0 {
                            let mut zz = [0i32; 16];
                            let nc = compute_nc(&nz_luma, w4, gx, gy);
                            let tc = read_cavlc_block(&mut br, nc, &mut zz)?;
                            nz_luma[gy * w4 + gx] = tc as u8;
                            for z in 0..16 { q[ZIGZAG_4X4[z]] = zz[z]; }
                        }
                        let res = inverse_dct_4x4(&dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]));
                        let top_right = !(dx == 1 && dy % 2 == 1 || dx == 3 && dy > 0);
                        let pred = intra4_prediction(&out_y, w, gx * 4, gy * 4, modes[dy * 4 + dx], top_right);
                        for y in 0..4 { for x in 0..4 {
                            let px = (gx * 4 + x).min(w - 1); let py = (gy * 4 + y).min(h - 1);
                            out_y[py * w + px] = (i32::from(pred[y * 4 + x]) + res[y * 4 + x]).clamp(0, 255) as u8;
                        }}
                    }
                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, chroma_mode);
                    let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, chroma_mode);
                    decode_chroma_residual(&mut br, u32::from(cbp >> 4), qpc, qpc_v, &pred_u, &pred_v,
                        &mut out_u, &mut out_v, &mut nz_u, &mut nz_v, cw, ch, self.mb_w, mbx, mby,
                        &scaling4[1], &scaling4[2])?;
                    grid.store(mbx*4, mby*4, 4, 4, MotionBlock { reference: -1, vector: (0, 0) });
                    dec_mb_intra[mb_idx] = true;
                    mb_idx += 1; continue;
                }
                if (6..=29).contains(&mb_type) {
                    // Intra 16x16 inside P-slice (Table 7-13: offset by 5)
                    let t = mb_type - 6;
                    let pred_mode = t % 4;
                    let cbp_chroma = (t / 4) % 3;
                    let cbp_luma = if t >= 12 { 15u32 } else { 0u32 };
                    let chroma_mode = br.read_ue()?;
                    cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
                    dec_mb_qps[mb_idx] = cur_qp;

                    let dc_nc = compute_nc(&nz_luma, w4, mbx * 4, mby * 4);
                    let mut dc_zz = [0i32; 16];
                    read_cavlc_block(&mut br, dc_nc, &mut dc_zz)?;
                    let mut dc_q = [0i32; 16];
                    for z in 0..16 {
                        dc_q[ZIGZAG_4X4[z]] = dc_zz[z];
                    }
                    let dq_dc = dequantize_luma_dc_4x4_scaled(&dc_q, cur_qp, scaling4[0][0]);

                    let mut ac_dq = [[0i32; 16]; 16];
                    if cbp_luma != 0 {
                        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
                            let bx4 = mbx * 4 + blk_x;
                            let by4 = mby * 4 + blk_y;
                            let nc = compute_nc(&nz_luma, w4, bx4, by4);
                            let mut ac_zz = [0i32; 15];
                            let tc = read_cavlc_block(&mut br, nc, &mut ac_zz)?;
                            nz_luma[by4 * w4 + bx4] = tc as u8;
                            let mut q = [0i32; 16];
                            for z in 1..16 {
                                q[ZIGZAG_4X4[z]] = ac_zz[z - 1];
                            }
                            ac_dq[blk_y * 4 + blk_x] = dequantize_4x4_scaled(&q, cur_qp, &scaling4[0]);
                        }
                    } else {
                        for dy in 0..4 {
                            for dx in 0..4 {
                                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                            }
                        }
                    }

                    if !intra16_mode_available(mbx, mby, pred_mode) {
                        return Err(format!("AVC intra 16x16 prediction mode {pred_mode} is unavailable at macroblock {mbx},{mby}"));
                    }
                    let pred = build_intra16_pred(&out_y, w, h, mbx, mby, pred_mode);
                    let bx = mbx * 16;
                    let by = mby * 16;
                    for blk_y in 0..4 {
                        for blk_x in 0..4 {
                            let bidx = blk_y * 4 + blk_x;
                            let mut dq = ac_dq[bidx];
                            dq[0] = dq_dc[bidx];
                            let idct = inverse_dct_4x4(&dq);
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let px = (bx + blk_x * 4 + dx).min(w - 1);
                                    let py = (by + blk_y * 4 + dy).min(h - 1);
                                    let p = i32::from(pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)]);
                                    out_y[py * w + px] = (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }

                    let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                    let pred_u = predict_chroma_8x8(&out_u, cw, ch, mbx, mby, chroma_mode);
                    let pred_v = predict_chroma_8x8(&out_v, cw, ch, mbx, mby, chroma_mode);
                    decode_chroma_residual(
                        &mut br,
                        cbp_chroma,
                        qpc,
                        qpc_v,
                        &pred_u,
                        &pred_v,
                        &mut out_u,
                        &mut out_v,
                        &mut nz_u,
                        &mut nz_v,
                        cw,
                        ch,
                        self.mb_w,
                        mbx,
                        mby,
                        &scaling4[1],
                        &scaling4[2],
                    )?;
                    grid.store(mbx*4, mby*4, 4, 4, MotionBlock { reference: -1, vector: (0, 0) });
                    dec_mb_intra[mb_idx] = true;
                    mb_idx += 1;
                    continue;
                }
                if mb_type > 4 {
                    return Err(format!("unsupported P mb_type {mb_type}"));
                }
                let mut part_mvs = [(0, 0); 16];
                let mut part_refs = [0u8; 16];
                if mb_type >= 3 {
                    let mut sub_types = [0u32; 4];
                    for stype in &mut sub_types { *stype = br.read_ue()?; if *stype > 3 { return Err("invalid P sub-macroblock type".to_string()); } }
                    if num_ref_l0_minus1 > 0 && mb_type == 3 {
                        for sub in 0..4 {
                            let ref_idx = read_ref_index(&mut br, num_ref_l0_minus1)?;
                            let sx = (sub % 2) * 2; let sy = (sub / 2) * 2;
                            for y in 0..2 { for x in 0..2 { part_refs[(sy+y)*4+sx+x] = ref_idx; }}
                        }
                    }
                    for (sub, &stype) in sub_types.iter().enumerate() {
                        let sx = (sub % 2) * 2; let sy = (sub / 2) * 2;
                        let regions: &[(usize,usize,usize,usize)] = match stype {
                            0 => &[(0,0,2,2)], 1 => &[(0,0,2,1),(0,1,2,1)],
                            2 => &[(0,0,1,2),(1,0,1,2)],
                            _ => &[(0,0,1,1),(1,0,1,1),(0,1,1,1),(1,1,1,1)],
                        };
                        for &(ox,oy,pw,ph) in regions {
                            let (x, y) = (mbx*4 + sx + ox, mby*4 + sy + oy);
                            let reference = part_refs[sy * 4 + sx];
                            let (mvp_x, mvp_y) = grid.prediction(x, y, pw, ph, reference, false);
                            let mv = (mvp_x + br.read_se()?, mvp_y + br.read_se()?);
                            grid.store(x, y, pw, ph, MotionBlock { reference: i16::from(reference), vector: mv });
                            for y in 0..ph { for x in 0..pw { part_mvs[(sy + oy + y) * 4 + sx + ox + x] = mv; }}
                        }
                    }
                } else {
                    let regions: &[(usize,usize,usize,usize)] = match mb_type {
                        1 => &[(0,0,4,2),(0,2,4,2)],
                        2 => &[(0,0,2,4),(2,0,2,4)],
                        _ => &[(0,0,4,4)],
                    };
                    let mut region_refs = [0u8; 2];
                    if num_ref_l0_minus1 > 0 { for item in region_refs.iter_mut().take(regions.len()) {
                        *item = read_ref_index(&mut br, num_ref_l0_minus1)?;
                    }}
                    for (region, &(sx,sy,pw,ph)) in regions.iter().enumerate() {
                        let (x, y) = (mbx*4 + sx, mby*4 + sy);
                        let reference = region_refs[region];
                        let (mvp_x, mvp_y) = grid.prediction(x, y, pw, ph, reference, false);
                        let mv = (mvp_x + br.read_se()?, mvp_y + br.read_se()?);
                        grid.store(x, y, pw, ph, MotionBlock { reference: i16::from(reference), vector: mv });
                        for y in 0..ph { for x in 0..pw { let at = (sy + y) * 4 + sx + x;
                            part_mvs[at] = mv; part_refs[at] = region_refs[region]; }}
                    }
                }
                let (mvx_q, mvy_q) = part_mvs[0];
                dec_frame_mvs[mb_idx] = (mvx_q, mvy_q);
                dec_mb_refs[mb_idx] = part_refs[0] as i8;
                dec_mb_shape[mb_idx] = match mb_type {
                    1 => MB_SHAPE_16X8,
                    2 => MB_SHAPE_8X16,
                    3 | 4 => MB_SHAPE_8X8,
                    _ => MB_SHAPE_16X16,
                };

                let cbp_code = br.read_ue()? as usize;
                if cbp_code >= 48 {
                    return Err(format!("h264 invalid inter CBP codeNum {cbp_code} at macroblock {mb_idx}, type {mb_type}"));
                }
                let cbp = INTER_CODENUM_TO_CBP[cbp_code];
                let cbp_luma = u32::from(cbp & 0x0F);
                let cbp_chroma = u32::from(cbp >> 4);

                let mut luma_dq = [[0i32; 16]; 16];
                if cbp != 0 {
                    cur_qp = (i32::from(cur_qp) + br.read_se()?).rem_euclid(52) as u8;
                    for (z_idx, &(blk_x, blk_y)) in LUMA_4X4_ZORDER.iter().enumerate() {
                        let sub8 = z_idx / 4;
                        let bx4 = mbx * 4 + blk_x;
                        let by4 = mby * 4 + blk_y;
                        if (cbp_luma & (1 << sub8)) != 0 {
                            let nc = compute_nc(&nz_luma, w4, bx4, by4);
                            let mut zz = [0i32; 16];
                            let tc = read_cavlc_block(&mut br, nc, &mut zz)?;
                            nz_luma[by4 * w4 + bx4] = tc as u8;
                            let mut q = [0i32; 16];
                            for z in 0..16 {
                                q[ZIGZAG_4X4[z]] = zz[z];
                            }
                            luma_dq[blk_y * 4 + blk_x] = dequantize_4x4_scaled(&q, cur_qp, &scaling4[3]);
                        }
                    }
                }

                // Reconstruct luma
                dec_mb_qps[mb_idx] = cur_qp;
                let bx = (mbx * 16) as i32;
                let by = (mby * 16) as i32;
                for blk_y in 0..4 {
                    for blk_x in 0..4 {
                        let idct = inverse_dct_4x4(&luma_dq[blk_y * 4 + blk_x]);
                        for dy in 0..4 {
                            for dx in 0..4 {
                                let cx = (bx + (blk_x * 4 + dx) as i32).clamp(0, (w - 1) as i32) as usize;
                                let cy = (by + (blk_y * 4 + dy) as i32).clamp(0, (h - 1) as i32) as usize;
                                let (mvx,mvy) = part_mvs[blk_y * 4 + blk_x];
                                let (ref_y, _, _) = p_reference(part_refs[blk_y * 4 + blk_x])?;
                                let ref_p = i32::from(prediction_weights[0][usize::from(part_refs[blk_y*4+blk_x])][0].apply(sample_luma_qpel(
                                    ref_y,
                                    w,
                                    h,
                                    cx as i32,
                                    cy as i32,
                                    mvx,
                                    mvy,
                                )));
                                out_y[cy * w + cx] = (ref_p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                            }
                        }
                    }
                }

                // Chroma MC + residual
                let mut pred_u = [128u8; 64];
                let mut pred_v = [128u8; 64];
                for dy in 0..8 {
                    for dx in 0..8 {
                        let cx = (mbx * 8 + dx) as i32;
                        let cy = (mby * 8 + dy) as i32;
                        let (mvx,mvy) = part_mvs[(dy / 2) * 4 + dx / 2];
                        let ref_idx = part_refs[(dy / 2) * 4 + dx / 2];
                        let (_, ref_u, ref_v) = p_reference(ref_idx)?;
                        pred_u[dy * 8 + dx] = prediction_weights[0][usize::from(ref_idx)][1].apply(sample_chroma_mc(ref_u, cw, ch, cx, cy, mvx, mvy));
                        pred_v[dy * 8 + dx] = prediction_weights[0][usize::from(ref_idx)][2].apply(sample_chroma_mc(ref_v, cw, ch, cx, cy, mvx, mvy));
                    }
                }
                let qpc = QPC_TABLE[(i32::from(cur_qp) + self.chroma_qp_index_offset).clamp(0,51) as usize];
                    let qpc_v = QPC_TABLE[(i32::from(cur_qp) + self.second_chroma_qp_index_offset).clamp(0,51) as usize];
                decode_chroma_residual(
                    &mut br,
                    cbp_chroma,
                    qpc,
                    qpc_v,
                    &pred_u,
                    &pred_v,
                    &mut out_u,
                    &mut out_v,
                    &mut nz_u,
                    &mut nz_v,
                    cw,
                    ch,
                    self.mb_w,
                    mbx,
                    mby,
                    &scaling4[4],
                    &scaling4[5],
                )?;
                mb_idx += 1;
            }
            b_grid_l0=grid;
        } else {
            return Err(format!("unsupported slice_type {slice_type}"));
        }

        if deblock_idc == 0 {
            let mut dinfo = Vec::with_capacity(self.mb_w * self.mb_h);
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
                    let m_intra = dec_mb_intra[mbi];
                    dinfo.push(MbDeblockInfo {
                        is_intra: m_intra,
                        qp: dec_mb_qps[mbi],
                        nz_luma_mask: nz_mask,
                        mv_l0: if m_intra { (0, 0) } else { (dec_frame_mvs[mbi].0 as i16, dec_frame_mvs[mbi].1 as i16) },
                        ref_l0: if m_intra { -1 } else { dec_mb_refs[mbi] },
                        mv_l1: (0, 0),
                        ref_l1: -1,
                        transform_8x8: dec_mb_8x8[mbi],
                    });
                }
            }
            deblock_frame_yuv420p_with_chroma_offsets(&mut out_y, &mut out_u, &mut out_v, w, h, &dinfo, alpha_off, beta_off, [self.chroma_qp_index_offset,self.second_chroma_qp_index_offset]);
        }
        let active_l0 = num_ref_l0_minus1 as usize + 1;
        let active_l1 = num_ref_l1_minus1 as usize + 1;
        let list_frame_nums = if slice_type == 1 {
            [
                b_indices[0]
                    .iter()
                    .take(active_l0)
                    .map(|&i| self.references[i].frame_num)
                    .collect(),
                b_indices[1]
                    .iter()
                    .take(active_l1)
                    .map(|&i| self.references[i].frame_num)
                    .collect(),
            ]
        } else if slice_type == 0 {
            [
                p_indices
                    .iter()
                    .take(active_l0)
                    .map(|&i| self.references[i].frame_num)
                    .collect(),
                Vec::new(),
            ]
        } else {
            [Vec::new(), Vec::new()]
        };
        if nal_ref_idc != 0 {
            // Validate the complete marking transaction before changing the retained pictures.
            let mut retained: Vec<(usize, Option<u32>)> = self
                .references
                .iter()
                .enumerate()
                .map(|(i, p)| (i, p.long_term))
                .collect();
            let mut maximum = self.max_long_term_index;
            let mut current_long_term = None;
            let mut reset = false;
            if is_idr {
                retained.clear();
                maximum = if idr_long_term { Some(0) } else { None };
                current_long_term = maximum;
            } else if adaptive_marking {
                for &(operation, first, second) in &memory_operations {
                    match operation {
                        1 | 3 => {
                            let target = i64::from(frame_num) - i64::from(first) - 1;
                            let position = retained
                                .iter()
                                .position(|&(i, long)| long.is_none() && picture_number(i) == target)
                                .ok_or("AVC marking references a missing short-term picture")?;
                            if operation == 1 {
                                retained.remove(position);
                            } else {
                                if maximum.is_none_or(|max| second > max) {
                                    return Err(
                                        "AVC long-term assignment exceeds the signalled maximum".into(),
                                    );
                                }
                                let source = retained[position].0;
                                retained.retain(|&(i, long)| i == source || long != Some(second));
                                retained
                                    .iter_mut()
                                    .find(|entry| entry.0 == source)
                                    .ok_or("Missing AVC marking source")?
                                    .1 = Some(second);
                            }
                        }
                        2 => {
                            let position =
                                retained
                                    .iter()
                                    .position(|&(_, long)| long == Some(first))
                                    .ok_or("AVC marking references a missing long-term picture")?;
                            retained.remove(position);
                        }
                        4 => {
                            if first as usize > self.reference_limit {
                                return Err(
                                    "AVC long-term maximum exceeds the reference capacity".into()
                                );
                            }
                            maximum = first.checked_sub(1);
                            retained.retain(|&(_, long)| {
                                long.is_none_or(|i| maximum.is_some_and(|max| i <= max))
                            });
                        }
                        5 => {
                            retained.clear();
                            maximum = None;
                            reset = true;
                        }
                        6 => {
                            if maximum.is_none_or(|max| first > max) {
                                return Err(
                                    "AVC current long-term index exceeds the signalled maximum".into(),
                                );
                            }
                            retained.retain(|&(_, long)| long != Some(first));
                            current_long_term = Some(first);
                        }
                        _ => return Err("Invalid AVC memory operation".into()),
                    }
                }
            } else {
                while retained.len() >= self.reference_limit.max(1) {
                    let position = retained
                        .iter()
                        .enumerate()
                        .filter(|(_, entry)| entry.1.is_none())
                        .min_by_key(|(_, entry)| picture_number(entry.0))
                        .map(|(i, _)| i)
                        .ok_or("AVC reference buffer has no short-term eviction candidate")?;
                    retained.remove(position);
                }
            }
            if retained.len() + 1 > self.reference_limit.max(1) {
                return Err("AVC adaptive marking exceeds the reference buffer capacity".into());
            }
            let marks: Vec<Option<Option<u32>>> = (0..self.references.len())
                .map(|i| {
                    retained
                        .iter()
                        .find(|entry| entry.0 == i)
                        .map(|entry| entry.1)
                })
                .collect();
            self.references = std::mem::take(&mut self.references)
                .into_iter()
                .enumerate()
                .filter_map(|(i, mut picture)| {
                    marks[i].map(|long| {
                        picture.long_term = long;
                        picture
                    })
                })
                .collect();
            self.references.push(ReferencePicture {
                frame: DecodedYuvFrame {
                    width: w,
                    height: h,
                    y: out_y.clone(),
                    u: out_u.clone(),
                    v: out_v.clone(),
                },
                frame_num: if reset { 0 } else { frame_num },
                poc: if reset { 0 } else { poc },
                long_term: current_long_term,
                motion: [b_grid_l0.blocks, b_grid_l1.blocks],
                intra: dec_mb_intra,
                shape: dec_mb_shape,
                list_frame_nums,
            });
            self.max_long_term_index = maximum;
            self.previous_poc_lsb = if reset { 0 } else { poc_lsb };
            self.previous_poc_msb = if reset { 0 } else { poc_msb };
        }
        Ok(DecodedYuvFrame {
            width: w,
            height: h,
            y: out_y,
            u: out_u,
            v: out_v,
        })
    }
}

fn intra8_prediction(recon: &[u8], stride: usize, bx: usize, by: usize, mode: u8, top_right: bool) -> [u8; 64] {
    let height = recon.len() / stride;
    let top = by > 0; let left = bx > 0;
    let top_row = by.saturating_sub(1).min(height.saturating_sub(1));
    let left_col = bx.saturating_sub(1).min(stride.saturating_sub(1));
    let mut t = [128i32; 16]; let mut l = [128i32; 8];
    for i in 0..16 { if top { let sx = bx + if i >= 8 && !top_right { 7 } else { i };
        t[i] = i32::from(recon[top_row * stride + sx.min(stride - 1)]); } }
    for i in 0..8 { if left { l[i] = i32::from(recon[(by + i).min(height - 1) * stride + left_col]); } }
    let corner = if top && left { i32::from(recon[top_row * stride + left_col]) } else { 128 };
    // Clause 8.3.2.2 reference-sample filtering precedes directional prediction.
    let mut ft = t; let mut fl = l;
    for i in 0..16 { let before = if i == 0 { if left {corner} else {t[0]} } else { t[i - 1] };
        let after = t[(i + 1).min(15)]; ft[i] = (before + 2 * t[i] + after + 2) >> 2; }
    for i in 0..8 { let before = if i == 0 { if top {corner} else {l[0]} } else { l[i - 1] };
        let after = l[(i + 1).min(7)]; fl[i] = (before + 2 * l[i] + after + 2) >> 2; }
    let fc = if top && left { (l[0] + 2 * corner + t[0] + 2) >> 2 } else { corner };
    let a2 = |a: i32,b: i32| (a + b + 1) >> 1;
    let a3 = |a: i32,b: i32,c: i32| (a + 2*b + c + 2) >> 2;
    let mut out = [128u8; 64];
    for y in 0..8usize { for x in 0..8usize {
        let v = match mode {
            0 => ft[x], 1 => fl[y],
            2 => match (top,left) { (true,true) => (ft[..8].iter().sum::<i32>() + fl.iter().sum::<i32>() + 8) >> 4,
                (true,false) => (ft[..8].iter().sum::<i32>() + 4) >> 3,
                (false,true) => (fl.iter().sum::<i32>() + 4) >> 3, _ => 128 },
            3 => { let k = x+y; a3(ft[k],ft[k+1],ft[(k+2).min(15)]) },
            4 => { let k=x as i32-y as i32;
                let at=|n:i32| if n == -1 {fc} else if n < -1 {fl[(-n-2) as usize]} else {ft[n as usize]};
                a3(at(k-2),at(k-1),at(k)) },
            5 => { let z=2*x as i32-y as i32;
                if z>=0 { let k=(z/2) as usize; if z&1==0 {a2(if k==0 {fc}else{ft[k-1]},ft[k])} else {a3(if k==0 {fc}else{ft[k-1]},ft[k],ft[k+1])} }
                else if z == -1 {a3(fl[0],fc,ft[0])} else {let k=(-z-2) as usize; a3(if k==0{fc}else{fl[k-1]},fl[k],fl[(k+1).min(7)])} },
            6 => { let z=2*y as i32-x as i32;
                if z>=0 {let k=(z/2) as usize; if z&1==0 {a2(if k==0{fc}else{fl[k-1]},fl[k])} else {a3(if k==0{fc}else{fl[k-1]},fl[k],fl[k+1])}}
                else if z == -1 {a3(ft[0],fc,fl[0])} else {let k=(-z-2) as usize; a3(if k==0{fc}else{ft[k-1]},ft[k],ft[k+1])} },
            7 => {let k=x+y/2; if y&1==0 {a2(ft[k],ft[k+1])} else {a3(ft[k],ft[k+1],ft[k+2])}},
            8 => {let k=(y+x/2).min(7); if x&1==0 {a2(fl[k],fl[(k+1).min(7)])} else {a3(fl[k],fl[(k+1).min(7)],fl[(k+2).min(7)])}},
            _ => 128,
        };
        out[y*8+x] = v.clamp(0,255) as u8;
    }}
    out
}

fn intra4_prediction(recon: &[u8], stride: usize, bx: usize, by: usize, mode: u8, top_right: bool) -> [u8; 16] {
    let height = recon.len() / stride;
    let top = by > 0;
    let left = bx > 0;
    let top_row = by.saturating_sub(1).min(height.saturating_sub(1));
    let left_col = bx.saturating_sub(1).min(stride.saturating_sub(1));
    let mut t = [128i32; 8];
    let mut l = [128i32; 8];
    for i in 0..8 {
        if top { t[i] = i32::from(recon[top_row * stride + (bx + if i >= 4 && !top_right { 3 } else { i }).min(stride - 1)]); }
        if left { l[i] = i32::from(recon[(by + i.min(3)).min(height - 1) * stride + left_col]); }
    }
    let tl = if top && left { i32::from(recon[top_row * stride + left_col]) } else { 128 };
    let avg2 = |a: i32, b: i32| (a + b + 1) >> 1;
    let avg3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let mut p = [128u8; 16];
    for y in 0..4usize { for x in 0..4usize {
        let v = match mode {
            0 => t[x],
            1 => l[y],
            2 => match (top, left) {
                (true, true) => (t[..4].iter().sum::<i32>() + l[..4].iter().sum::<i32>() + 4) >> 3,
                (true, false) => (t[..4].iter().sum::<i32>() + 2) >> 2,
                (false, true) => (l[..4].iter().sum::<i32>() + 2) >> 2,
                _ => 128,
            },
            3 => { let k = x + y; avg3(t[k], t[k + 1], t[(k + 2).min(7)]) },
            4 => { let k = x as i32 - y as i32;
                let at = |n: i32| if n == -1 { tl } else if n < -1 { l[(-n - 2) as usize] } else { t[n as usize] };
                avg3(at(k - 2), at(k - 1), at(k))
            },
            5 => { let z = 2 * x as i32 - y as i32;
                if z >= 0 { let k = (z / 2) as usize; if z & 1 == 0 { avg2(if k == 0 { tl } else { t[k - 1] }, t[k]) } else { avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1]) } }
                else if z == -1 { avg3(l[0], tl, t[0]) } else { let k = ((-z - 2) / 2) as usize; if z & 1 == 0 { avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1]) } else { avg3(l[k], l[k + 1], l[k + 2]) } }
            },
            6 => { let z = 2 * y as i32 - x as i32;
                if z >= 0 { let k = (z / 2) as usize; if z & 1 == 0 { avg2(if k == 0 { tl } else { l[k - 1] }, l[k]) } else { avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1]) } }
                else if z == -1 { avg3(t[0], tl, l[0]) } else { let k = ((-z - 2) / 2) as usize; if z & 1 == 0 { avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1]) } else { avg3(t[k], t[k + 1], t[k + 2]) } }
            },
            7 => { let k = x + y / 2; if y & 1 == 0 { avg2(t[k], t[k + 1]) } else { avg3(t[k], t[k + 1], t[k + 2]) } },
            8 => { let k = y + x / 2; if x & 1 == 0 { avg2(l[k], l[k + 1]) } else { avg3(l[k], l[k + 1], l[k + 2]) } },
            _ => 128,
        };
        p[y * 4 + x] = v.clamp(0, 255) as u8;
    }}
    p
}

fn intra16_mode_available(mbx: usize, mby: usize, mode: u32) -> bool {
    match mode {
        0 => mby > 0,
        1 => mbx > 0,
        3 => mbx > 0 && mby > 0,
        _ => true,
    }
}

fn build_intra16_pred(
    recon_y: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mode: u32,
) -> [u8; 256] {
    let bx = mbx * 16;
    let by = mby * 16;
    let mut pred = [128u8; 256];
    match mode {
        0 => {
            for dy in 0..16 {
                for dx in 0..16 {
                    pred[dy * 16 + dx] = recon_y[by.saturating_sub(1) * w + (bx + dx).min(w - 1)];
                }
            }
        }
        3 => return build_intra16_plane_pred(recon_y, w, h, mbx, mby),
        1 => {
            for dy in 0..16 {
                let lv = recon_y[(by + dy).min(h - 1) * w + bx.saturating_sub(1)];
                for dx in 0..16 {
                    pred[dy * 16 + dx] = lv;
                }
            }
        }
        _ => {
            let mut sum = 0u32;
            let mut cnt = 0u32;
            if mby > 0 {
                for dx in 0..16 {
                    sum += u32::from(recon_y[(by - 1) * w + (bx + dx).min(w - 1)]);
                    cnt += 1;
                }
            }
            if mbx > 0 {
                for dy in 0..16 {
                    sum += u32::from(recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
                    cnt += 1;
                }
            }
            let dc = if cnt > 0 { ((sum + cnt / 2) / cnt) as u8 } else { 128 };
            pred.fill(dc);
        }
    }
    pred
}

#[allow(clippy::too_many_arguments)]
fn decode_chroma_residual(
    br: &mut BitReader<'_>,
    cbp_chroma: u32,
    qpc: u8,
    qpc_v: u8,
    pred_u: &[u8; 64],
    pred_v: &[u8; 64],
    out_u: &mut [u8],
    out_v: &mut [u8],
    nz_u: &mut [u8],
    nz_v: &mut [u8],
    cw: usize,
    ch: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    scaling_u: &[i32; 16],
    scaling_v: &[i32; 16],
) -> Result<(), String> {
    let mut u_dc = [0i32; 4];
    let mut v_dc = [0i32; 4];
    if cbp_chroma >= 1 {
        read_cavlc_block(br, -1, &mut u_dc)?;
        read_cavlc_block(br, -1, &mut v_dc)?;
    }
    let dq_u_dc = dequantize_chroma_dc_2x2_scaled(&u_dc, qpc, scaling_u[0]);
    let dq_v_dc = dequantize_chroma_dc_2x2_scaled(&v_dc, qpc_v, scaling_v[0]);

    let w2 = mb_w * 2;
    let mut u_ac_dq = [[0i32; 16]; 4];
    let mut v_ac_dq = [[0i32; 16]; 4];
    if cbp_chroma == 2 {
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let nc = compute_nc(nz_u, w2, cx2, cy2);
                let mut zz = [0i32; 15];
                let tc = read_cavlc_block(br, nc, &mut zz)?;
                nz_u[cy2 * w2 + cx2] = tc as u8;
                let mut q = [0i32; 16];
                for z in 1..16 {
                    q[ZIGZAG_4X4[z]] = zz[z - 1];
                }
                u_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc, scaling_u);
            }
        }
        for by4 in 0..2 {
            for bx4 in 0..2 {
                let cx2 = mbx * 2 + bx4;
                let cy2 = mby * 2 + by4;
                let nc = compute_nc(nz_v, w2, cx2, cy2);
                let mut zz = [0i32; 15];
                let tc = read_cavlc_block(br, nc, &mut zz)?;
                nz_v[cy2 * w2 + cx2] = tc as u8;
                let mut q = [0i32; 16];
                for z in 1..16 {
                    q[ZIGZAG_4X4[z]] = zz[z - 1];
                }
                v_ac_dq[by4 * 2 + bx4] = dequantize_4x4_scaled(&q, qpc_v, scaling_v);
            }
        }
    }

    let bx = mbx * 8;
    let by = mby * 8;
    for by4 in 0..2 {
        for bx4 in 0..2 {
            let bidx = by4 * 2 + bx4;
            let mut du = u_ac_dq[bidx];
            du[0] = dq_u_dc[bidx];
            let iu = inverse_dct_4x4(&du);
            let mut dv = v_ac_dq[bidx];
            dv[0] = dq_v_dc[bidx];
            let iv = inverse_dct_4x4(&dv);
            for dy in 0..4 {
                for dx in 0..4 {
                    let px = (bx + bx4 * 4 + dx).min(cw - 1);
                    let py = (by + by4 * 4 + dy).min(ch - 1);
                    let pu = i32::from(pred_u[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                    let pv = i32::from(pred_v[(by4 * 4 + dy) * 8 + (bx4 * 4 + dx)]);
                    out_u[py * cw + px] = (pu + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                    out_v[py * cw + px] = (pv + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                }
            }
        }
    }
    Ok(())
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
}
