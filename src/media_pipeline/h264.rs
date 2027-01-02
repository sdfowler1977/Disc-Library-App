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
/// A sample holds parameter sets, slices, the access unit delimiter,
/// supplementary enhancement information that a player may need, and
/// ITU-T H.264 §7.3.2.7 CBR filler data (`0xFF` stuffing + `0x80` stop bit).
/// Anything else names the tool that produced the stream.
const PRODUCTION_NAL_TYPES: &[u8] = &[1, 5, 6, 7, 8, 9, 12];

/// The SEI payload types a player needs in order to play the picture.
///
/// Buffering period, picture timing, film grain and recovery point describe
/// the picture itself. Every other message, including the
/// `user_data_unregistered` message an encoder uses to sign its own work, is
/// provenance and never reaches a file.
const PLAYBACK_SEI_PAYLOAD_TYPES: &[u32] = &[0, 1, 3, 4];

/// Strictly split a length-prefixed AVCC sample into the NAL units it carries.
///
/// Rejects truncated length prefixes, zero-length NALs, truncated NAL payloads,
/// trailing garbage, and empty samples so provenance bytes cannot hide outside
/// parsed NAL boundaries.
fn parse_avcc_nal_units(sample: &[u8], nal_length_size: usize) -> Result<Vec<&[u8]>, String> {
    if !(1..=4).contains(&nal_length_size) {
        return Err(format!("invalid AVCC NAL length size {nal_length_size}"));
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        if pos + nal_length_size > sample.len() {
            return Err("truncated NAL length prefix in a production sample".to_string());
        }
        let mut len = 0usize;
        for &b in &sample[pos..pos + nal_length_size] {
            len = (len << 8) | usize::from(b);
        }
        pos += nal_length_size;
        if len == 0 || pos + len > sample.len() {
            return Err("invalid or truncated NAL unit in a production sample".to_string());
        }
        out.push(&sample[pos..pos + len]);
        pos += len;
    }
    if out.is_empty() {
        return Err("the video sample carries no NAL unit".to_string());
    }
    Ok(out)
}

/// Split a 4-byte length-prefixed AVCC sample into the NAL units it carries.
fn avcc_nal_units(sample: &[u8]) -> Vec<&[u8]> {
    parse_avcc_nal_units(sample, 4).unwrap_or_default()
}

/// Append one NAL unit with a big-endian `nal_length_size`-byte length prefix.
fn write_avcc_nal(out: &mut Vec<u8>, nal: &[u8], nal_length_size: usize) -> Result<(), String> {
    let max_len = if nal_length_size == 4 {
        u32::MAX as usize
    } else {
        (1usize << (nal_length_size * 8)) - 1
    };
    if nal.is_empty() || nal.len() > max_len {
        return Err("NAL unit length exceeds AVCC length prefix range".to_string());
    }
    let be = (nal.len() as u32).to_be_bytes();
    out.extend_from_slice(&be[4 - nal_length_size..]);
    out.extend_from_slice(nal);
    Ok(())
}

/// Parse all SEI `(payload_type, payload_bytes)` messages inside an SEI NAL.
///
/// Unescapes EBSP emulation prevention bytes first and returns `None` if the
/// NAL carries no valid SEI message or has a truncated/malformed tail so
/// non-playback payloads can never sneak past via malformed framing.
fn parse_sei_messages(nal: &[u8]) -> Option<Vec<(u32, Vec<u8>)>> {
    if nal.len() < 2 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(nal);
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < rbsp.len() {
        if rbsp[pos] == 0x80 && rbsp[pos + 1..].iter().all(|&b| b == 0) {
            break;
        }
        let mut payload_type = 0u32;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_type = payload_type.checked_add(255)?;
            pos += 1;
        }
        let &last_type = rbsp.get(pos)?;
        payload_type = payload_type.checked_add(u32::from(last_type))?;
        pos += 1;

        let mut payload_size = 0usize;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_size = payload_size.checked_add(255)?;
            pos += 1;
        }
        let &last_size = rbsp.get(pos)?;
        payload_size = payload_size.checked_add(usize::from(last_size))?;
        pos += 1;

        let end = pos.checked_add(payload_size)?;
        if end > rbsp.len() {
            return None;
        }
        out.push((payload_type, rbsp[pos..end].to_vec()));
        pos = end;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Re-encode retained playback SEI messages into an EBSP NAL unit.
fn encode_sei_nal(nal_header: u8, messages: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut rbsp = Vec::new();
    for (ptype, payload) in messages {
        let mut t = *ptype;
        while t >= 255 {
            rbsp.push(0xFF);
            t -= 255;
        }
        rbsp.push(t as u8);
        let mut s = payload.len();
        while s >= 255 {
            rbsp.push(0xFF);
            s -= 255;
        }
        rbsp.push(s as u8);
        rbsp.extend_from_slice(payload);
    }
    rbsp.push(0x80);
    rbsp_to_ebsp(nal_header, &rbsp)
}

/// Remove the supplementary enhancement information a player does not need
/// from a length-prefixed AVCC sample with the given NAL length prefix size
/// (`1..=4`, from `avcC` byte 4).
///
/// A production sample keeps only the messages that describe the picture, so
/// an encoder's own `user_data_unregistered` signature, a statistics block or
/// any other tool metadata never reaches the file. Mixed SEI NAL units retain
/// only their playback messages; malformed SEI NAL units are dropped.
pub fn strip_non_playback_sei_with_len_size(
    sample: &[u8],
    nal_length_size: usize,
) -> Result<Vec<u8>, String> {
    let nals = parse_avcc_nal_units(sample, nal_length_size)?;
    let mut out = Vec::with_capacity(sample.len());
    for nal in nals {
        let nal_type = nal[0] & 0x1F;
        if nal_type != 6 {
            write_avcc_nal(&mut out, nal, nal_length_size)?;
            continue;
        }
        let Some(messages) = parse_sei_messages(nal) else {
            continue;
        };
        if messages
            .iter()
            .all(|(ptype, _)| PLAYBACK_SEI_PAYLOAD_TYPES.contains(ptype))
        {
            write_avcc_nal(&mut out, nal, nal_length_size)?;
        } else {
            let kept: Vec<(u32, Vec<u8>)> = messages
                .into_iter()
                .filter(|(ptype, _)| PLAYBACK_SEI_PAYLOAD_TYPES.contains(ptype))
                .collect();
            if !kept.is_empty() {
                let rebuilt = encode_sei_nal(nal[0], &kept);
                write_avcc_nal(&mut out, &rebuilt, nal_length_size)?;
            }
        }
    }
    Ok(out)
}

/// Remove the supplementary enhancement information a player does not need.
///
/// A production sample keeps only the messages that describe the picture, so
/// an encoder's own `user_data_unregistered` signature, a statistics block or
/// any other tool metadata never reaches the file.
pub fn strip_non_playback_sei(sample: &[u8]) -> Vec<u8> {
    strip_non_playback_sei_with_len_size(sample, 4).unwrap_or_else(|_| sample.to_vec())
}

/// Refuse a production sample that carries anything but playback information,
/// using the given AVCC NAL length prefix size (`1..=4`).
///
/// The check runs on every sample that is written, so a stream that arrived
/// from elsewhere cannot smuggle an encoder signature into a finished file.
pub fn verify_avcc_sample_clean_with_len_size(
    sample: &[u8],
    nal_length_size: usize,
) -> Result<(), String> {
    let nals = parse_avcc_nal_units(sample, nal_length_size)?;
    for nal in nals {
        let nal_type = nal[0] & 0x1F;
        if !PRODUCTION_NAL_TYPES.contains(&nal_type) {
            return Err(format!(
                "forbidden NAL unit type {nal_type} in a production sample"
            ));
        }
        if nal_type == 12 {
            // ITU-T H.264 §7.3.2.7 filler_data_rbsp: strictly 0xFF payload bytes
            // terminated by a single 0x80 rbsp_trailing_bits byte, zero metadata.
            if nal.len() < 2
                || *nal.last().unwrap_or(&0) != 0x80
                || nal[1..nal.len() - 1].iter().any(|&b| b != 0xFF)
            {
                return Err(
                    "malformed filler data NAL unit in a production sample".to_string(),
                );
            }
        }
        if nal_type == 6 {
            let Some(messages) = parse_sei_messages(nal) else {
                return Err(
                    "malformed supplemental NAL unit in a production sample".to_string(),
                );
            };
            for (payload_type, _) in messages {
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

/// Refuse a production sample that carries anything but playback information.
///
/// The check runs on every sample that is written, so a stream that arrived
/// from elsewhere cannot smuggle an encoder signature into a finished file.
pub fn verify_avcc_sample_clean(sample: &[u8]) -> Result<(), String> {
    verify_avcc_sample_clean_with_len_size(sample, 4)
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

/// Hardware/software encoder preference (hw, DISC_SOFTWARE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPreference {
    PreferHardware,
    ForceSoftware,
}

/// Rate-control mode for owned video encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControlMode {
    /// Single-pass variable bitrate with target average bitrate and optional max-bitrate VBV ceiling.
    Vbr,
    /// True two-pass variable bitrate: Pass 1 analyzes frame complexity across the sequence,
    /// solves global bit allocation respecting target + max bitrate, and Pass 2 encodes with that plan.
    Vbr2Pass,
    /// Constant bitrate with tight 1-second VBV window and filler stuffing.
    Cbr,
    /// Constant quantizer (fixed QP 0..=51 for every picture and macroblock; no motion/complexity adaptation).
    Cqp { qp: u8 },
    /// True psychovisual Constant Rate Factor (complexity- and motion-adaptive QP around `crf`,
    /// distinct from fixed-QP CQP, with optional max-bitrate VBV clamping).
    Crf { crf: u8 },
    /// Constant Rate Factor in tenths (`0..=510` -> `0.0..=51.0`): perceptual
    /// complexity-adaptive quantizer bounded by optional `max_bitrate_kbps`.
    CrfTenths { crf_tenths: u16 },
    /// Mathematically lossless ITU-T H.264 `I_PCM` coding (bit-exact pixel recovery).
    Lossless,
}

/// Multipass VBR analysis mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultipassMode {
    /// Single-pass encoding.
    #[default]
    Single,
    /// Two-pass VBR: Pass 1 analyzes the complete source at quarter resolution
    /// (2x2 downsampled) to collect spatial complexity, motion, and scene-cut
    /// statistics; Pass 2 solves global bit allocation bounded by target and
    /// max bitrate across the entire source.
    QuarterRes,
    /// Two-pass VBR: Pass 1 analyzes the complete source at full resolution
    /// for exact complexity and motion statistics; Pass 2 solves global bit
    /// allocation bounded by target and max bitrate across the entire source.
    FullRes,
}

/// Pass-1 measured statistics and Pass-2 bit/QP plan for one video frame.
#[derive(Debug, Clone, Default)]
pub struct Pass1FrameStats {
    pub frame_index: usize,
    pub pts_us: u64,
    pub keyframe: bool,
    pub scene_cut: bool,
    pub intra_complexity: f64,
    pub inter_complexity: f64,
    pub complexity: f64,
    pub target_bits: u64,
    pub planned_qp: u8,
}

/// Measured telemetry recorded across real Pass-1 analysis and Pass-2 encoding.
#[derive(Debug, Clone, Default)]
pub struct MultipassStats {
    pub mode: MultipassMode,
    pub pass1_frames: u64,
    pub pass2_frames: u64,
    pub pass1_width: usize,
    pub pass1_height: usize,
    pub total_pass1_complexity: f64,
    pub pass2_target_bits: u64,
    pub pass2_actual_bits: u64,
    pub max_bitrate_clamps: u64,
    pub cap_exceeded_frames: u64,
    pub peak_window_bitrate_kbps: u32,
    pub frame_qps: Vec<u8>,
}

/// Incremental full-source Pass-1 complexity/scene-cut analyzer.
#[derive(Debug, Clone)]
pub struct Pass1Analyzer {
    width: usize,
    height: usize,
    mode: MultipassMode,
    pass1_width: usize,
    pass1_height: usize,
    prev_luma: Option<Vec<u8>>,
    stats: Vec<Pass1FrameStats>,
    total_complexity: f64,
}

impl Pass1Analyzer {
    pub fn new(width: usize, height: usize, mode: MultipassMode) -> Self {
        let effective = match mode {
            MultipassMode::Single => MultipassMode::FullRes,
            other => other,
        };
        let (pw, ph) = match effective {
            MultipassMode::QuarterRes => ((width / 2).max(2), (height / 2).max(2)),
            _ => (width, height),
        };
        Self {
            width,
            height,
            mode: effective,
            pass1_width: pw,
            pass1_height: ph,
            prev_luma: None,
            stats: Vec::new(),
            total_complexity: 0.0,
        }
    }

    pub fn pass1_dimensions(&self) -> (usize, usize) {
        (self.pass1_width, self.pass1_height)
    }

    pub fn mode(&self) -> MultipassMode {
        self.mode
    }

    pub fn len(&self) -> usize {
        self.stats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stats.is_empty()
    }

    pub fn total_complexity(&self) -> f64 {
        self.total_complexity
    }

    pub fn last_is_keyframe(&self) -> bool {
        self.stats.last().is_some_and(|s| s.keyframe)
    }

    /// Analyze one source luma plane in Pass 1 and append its statistics.
    pub fn push_luma(&mut self, y: &[u8], pts_us: u64, force_keyframe: bool) {
        let idx = self.stats.len();
        let scaled = if self.mode == MultipassMode::QuarterRes {
            downsample_luma_2x2(y, self.width, self.height)
        } else {
            y[..self.width * self.height].to_vec()
        };
        let intra_c = measure_plane_spatial_complexity(&scaled, self.pass1_width, self.pass1_height);
        let (inter_c, scene_cut) = match self.prev_luma.as_deref() {
            Some(prev) => {
                let mad = measure_plane_mad(&scaled, prev);
                (mad.max(1.0), mad > 34.0)
            }
            None => (intra_c, false),
        };
        let keyframe = force_keyframe || idx == 0 || scene_cut;
        let complexity = if keyframe {
            (intra_c * 1.6).max(4.0)
        } else {
            (0.35 * intra_c + 0.65 * inter_c).max(2.0)
        };
        self.stats.push(Pass1FrameStats {
            frame_index: idx,
            pts_us,
            keyframe,
            scene_cut,
            intra_complexity: intra_c,
            inter_complexity: inter_c,
            complexity,
            target_bits: 0,
            planned_qp: 22,
        });
        self.total_complexity += complexity;
        self.prev_luma = Some(scaled);
    }

    /// Analyze a duplicate CFR frame in Pass 1 (zero temporal delta vs previous).
    pub fn push_duplicate(&mut self, pts_us: u64) {
        let idx = self.stats.len();
        let intra_c = self
            .stats
            .last()
            .map(|s| s.intra_complexity)
            .unwrap_or(1.0);
        let complexity = (0.20 * intra_c).max(1.0);
        self.stats.push(Pass1FrameStats {
            frame_index: idx,
            pts_us,
            keyframe: false,
            scene_cut: false,
            intra_complexity: intra_c,
            inter_complexity: 0.5,
            complexity,
            target_bits: 0,
            planned_qp: 22,
        });
        self.total_complexity += complexity;
    }

    pub fn into_stats(self) -> Vec<Pass1FrameStats> {
        self.stats
    }
}

/// Full encoder configuration driven by runtime settings (no hardcoded quality/bitrate).
#[derive(Debug, Clone)]
pub struct H264EncoderConfig {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    /// Optional exact rational frame rate `(numerator, denominator)` in frames
    /// per second. When `None`, the integer rate `(fps, 1)` is used.
    pub frame_rate: Option<(u32, u32)>,
    pub bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    /// Optional explicit VBV / CPB buffer size in kilobits (`output.buffer_size_kbps`).
    pub vbv_buffer_size_kbps: Option<u32>,
    pub rate_control: RateControlMode,
    /// When true, selects two-pass VBR analysis + R-D bit allocation when
    /// encoding offline clips via [`RealH264Encoder::encode_two_pass_vbr`].
    pub vbr_two_pass: bool,
    pub keyframe_interval: u32,
    /// Force an independent picture for every input frame.
    pub all_intra: bool,
    pub qp_min: u8,
    pub qp_max: u8,
    pub texture_cleanup: TextureCleanup,
    pub enhancement_mode: EnhancementMode,
    pub encoder_preference: EncoderPreference,
    pub use_cabac: bool,
    /// Optional explicit ITU-T H.264 `profile_idc` (`66` Baseline, `77` Main,
    /// `100` High, `244` High 4:4:4 Predictive lossless).
    pub profile_idc: Option<u8>,
    /// Maximum active L0 reference frames (1 = default single-ref for best speed/RD; 2 = 2-ref DPB).
    pub max_ref_frames: u8,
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
    /// Single-pass or two-pass (quarter-resolution / full-resolution) VBR analysis.
    pub multipass: MultipassMode,
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

/// Normalize a rational frame rate `(numerator, denominator)` to reduced
/// positive terms.
pub fn normalize_frame_rate(num: u32, den: u32) -> (u32, u32) {
    let n = num.max(1);
    let d = den.max(1);
    let g = gcd_u32(n, d);
    (n / g, d / g)
}

/// Nearest whole frames per second for a rational frame rate, at least 1.
pub fn rounded_fps(num: u32, den: u32) -> u32 {
    let n = u64::from(num.max(1));
    let d = u64::from(den.max(1));
    ((n + d / 2) / d).max(1) as u32
}

/// Compute ITU-T H.264 Annex E VUI `(num_units_in_tick, time_scale)` for
/// progressive frames (`frame_mbs_only_flag = 1`), where
/// `frame_rate = time_scale / (2 * num_units_in_tick)`.
fn vui_timing_info(fps_num: u32, fps_den: u32) -> (u32, u32) {
    let (n, d) = normalize_frame_rate(fps_num, fps_den);
    let mut ts = u64::from(n) * 2;
    let mut nu = u64::from(d);
    if ts > u64::from(u32::MAX) {
        let g = gcd_u64(ts, nu);
        ts /= g;
        nu /= g;
        while ts > u64::from(u32::MAX) {
            ts >>= 1;
            nu = (nu >> 1).max(1);
        }
    }
    (nu as u32, ts.max(2) as u32)
}

impl H264EncoderConfig {
    pub fn new(width: usize, height: usize, fps: u32, bitrate_kbps: u32) -> Self {
        let f = fps.max(1);
        Self {
            width,
            height,
            fps: f,
            frame_rate: None,
            // The configured bitrate passes through: the 200 kbps floor was
            // artificial and silently rewrote every lower choice.
            bitrate_kbps,
            max_bitrate_kbps: None,
            vbv_buffer_size_kbps: None,
            rate_control: RateControlMode::Vbr,
            vbr_two_pass: false,
            keyframe_interval: f.saturating_mul(2),
            all_intra: false,
            // Let the VBR rate controller spend its configured bitrate budget
            // down to transparent low QPs (QP 10) on clean upscaled detail and
            // smooth dark gradients without blowing frame-0 VBR budget.
            qp_min: 10,
            qp_max: 46,
            texture_cleanup: TextureCleanup::Off,
            enhancement_mode: EnhancementMode::Standard,
            encoder_preference: EncoderPreference::PreferHardware,
            use_cabac: true,
            profile_idc: None,
            max_ref_frames: 1,
            color_primaries: None,
            transfer_characteristics: None,
            matrix_coefficients: None,
            full_range: false,
            b_frames: 0,
            multipass: MultipassMode::Single,
        }
    }

    /// Resolved ITU-T H.264 `profile_idc` written into SPS and `avcC`.
    pub const fn resolved_profile_idc(&self) -> u8 {
        match self.profile_idc {
            Some(idc) => idc,
            None => {
                if matches!(self.rate_control, RateControlMode::Lossless) {
                    244
                } else if self.use_cabac {
                    100
                } else {
                    66
                }
            }
        }
    }

    /// Build an encoder configuration with an exact rational frame rate
    /// (`fps_num / fps_den`, e.g. `24000 / 1001` for 23.976 fps).
    pub fn new_rational(
        width: usize,
        height: usize,
        fps_num: u32,
        fps_den: u32,
        bitrate_kbps: u32,
    ) -> Self {
        let (num, den) = normalize_frame_rate(fps_num, fps_den);
        let approx_fps = rounded_fps(num, den);
        let mut cfg = Self::new(width, height, approx_fps, bitrate_kbps);
        cfg.frame_rate = Some((num, den));
        cfg
    }

    /// Set the exact rational frame rate (`fps_num / fps_den`), updating the
    /// rounded `fps` field to match.
    pub fn set_frame_rate(&mut self, fps_num: u32, fps_den: u32) {
        let (num, den) = normalize_frame_rate(fps_num, fps_den);
        self.fps = rounded_fps(num, den);
        self.frame_rate = Some((num, den));
    }

    /// Effective reduced rational frame rate `(numerator, denominator)`.
    pub fn resolved_frame_rate(&self) -> (u32, u32) {
        match self.frame_rate {
            Some((num, den)) if num > 0 && den > 0 => normalize_frame_rate(num, den),
            _ => (self.fps.max(1), 1),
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

    fn write_byte_align_zero_bits(&mut self) {
        while self.bits != 0 {
            self.write_bit(false);
        }
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) {
        if self.bits == 0 {
            self.bytes.push(byte);
        } else {
            self.write_bits(u32::from(byte), 8);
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

pub(crate) fn ebsp_to_rbsp(nal: &[u8]) -> Vec<u8> {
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

/// Compute normalized spatial complexity of a YUV420p luma plane (`>= 0.25`,
/// baseline ~`1.0` for natural texture) used by CRF perceptual scaling and
/// 2-pass VBR bit allocation.
pub fn frame_complexity_luma(y: &[u8], width: usize, height: usize) -> f64 {
    if width < 8 || height < 8 || y.len() < width * height {
        return 1.0;
    }
    let bx_n = width / 8;
    let by_n = height / 8;
    let mut sum_energy = 0.0f64;
    let mut blocks = 0u64;
    for by in 0..by_n {
        for bx in 0..bx_n {
            let mut mean = 0i64;
            for r in 0..8 {
                let row = (by * 8 + r) * width + bx * 8;
                for c in 0..8 {
                    mean += i64::from(y[row + c]);
                }
            }
            let mean = mean / 64;
            let mut sad = 0i64;
            for r in 0..8 {
                let row = (by * 8 + r) * width + bx * 8;
                for c in 0..8 {
                    sad += (i64::from(y[row + c]) - mean).abs();
                }
            }
            sum_energy += sad as f64 / 64.0;
            blocks += 1;
        }
    }
    let avg_dev = if blocks > 0 { sum_energy / blocks as f64 } else { 12.0 };
    (avg_dev / 16.0).clamp(0.25, 4.0)
}

/// Append an ITU-T H.264 §7.3.2.7 Filler Data NAL unit (`nal_unit_type = 12`)
/// of exact length `total_avcc_bytes` (including the 4-byte AVCC length prefix).
/// Requires `total_avcc_bytes >= 6` (`[len:4][0x0C][0xFF * (len-2)][0x80]`).
fn append_cbr_filler_nal(avcc_sample: &mut Vec<u8>, total_avcc_bytes: usize) {
    if total_avcc_bytes < 6 {
        return;
    }
    let nal_len = total_avcc_bytes - 4;
    avcc_sample.reserve(total_avcc_bytes);
    avcc_sample.extend_from_slice(&(nal_len as u32).to_be_bytes());
    avcc_sample.push(0x0C); // nal_ref_idc = 0, nal_unit_type = 12 (Filler Data)
    avcc_sample.resize(avcc_sample.len() + (nal_len - 2), 0xFF);
    avcc_sample.push(0x80); // rbsp_trailing_bits
}

/// Measure combined spatial detail and temporal motion complexity of a luma
/// plane (normalized around `1.0` for moderate scenes; `< 0.5` for flat/still
/// frames; `> 2.5` for high-motion textured scenes).
pub fn estimate_frame_complexity(
    y: &[u8],
    prev_y: Option<&[u8]>,
    width: usize,
    height: usize,
) -> f64 {
    if width < 4 || height < 4 || y.len() < width * height {
        return 1.0;
    }
    let mut grad_sum = 0u64;
    let mut grad_cnt = 0u64;
    let mut py = 0usize;
    while py + 2 < height {
        let row = py * width;
        let next_row = (py + 2) * width;
        let mut px = 0usize;
        while px + 2 < width {
            let c = y[row + px];
            let dx = c.abs_diff(y[row + px + 2]);
            let dy = c.abs_diff(y[next_row + px]);
            grad_sum += u64::from(dx) + u64::from(dy);
            grad_cnt += 2;
            px += 4;
        }
        py += 4;
    }
    let spatial = (grad_sum as f64) / (grad_cnt.max(1) as f64);

    let temporal = if let Some(prev) = prev_y.filter(|p| p.len() >= width * height) {
        let mut mad_sum = 0u64;
        let mut mad_cnt = 0u64;
        let mut y_idx = 0usize;
        while y_idx < height {
            let row = y_idx * width;
            let mut x_idx = 0usize;
            while x_idx < width {
                mad_sum += u64::from(y[row + x_idx].abs_diff(prev[row + x_idx]));
                mad_cnt += 1;
                x_idx += 4;
            }
            y_idx += 4;
        }
        (mad_sum as f64) / (mad_cnt.max(1) as f64)
    } else {
        spatial * 0.65
    };

    // Normalize so typical broadcast content (~8 gradient, ~6 MAD) lands near 1.0.
    let raw = (0.55 * spatial + 0.90 * temporal) / 10.0;
    raw.clamp(0.15, 8.0)
}

#[inline]
fn qp_to_qscale(qp: f64) -> f64 {
    0.85 * 2.0f64.powf((qp - 12.0) / 6.0)
}

#[inline]
fn qscale_to_qp(qscale: f64) -> f64 {
    12.0 + 6.0 * (qscale.max(0.1) / 0.85).log2()
}

/// Pass-1 rate-distortion measurement recorded for one frame during 2-pass VBR.
#[derive(Debug, Clone)]
pub struct TwoPassFrameStat {
    pub frame_index: usize,
    pub is_keyframe: bool,
    pub complexity: f64,
    pub pass1_qp: u8,
    pub pass1_bits: u64,
}

/// Full sequence statistics collected during Pass 1 of 2-pass VBR encoding.
#[derive(Debug, Clone)]
pub struct TwoPassVbrStats {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub frames: Vec<TwoPassFrameStat>,
}

/// Solved Pass-2 per-frame bit & QP allocation enforcing both global average
/// `target_bitrate_kbps` and 1-second sliding-window `max_bitrate_kbps`.
#[derive(Debug, Clone)]
pub struct TwoPassVbrPlan {
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub frame_target_bits: Vec<u64>,
    pub frame_qps: Vec<u8>,
}

impl TwoPassVbrPlan {
    /// Solve global complexity-weighted 2-pass VBR bit allocation from Pass-1 stats.
    pub fn solve(
        stats: &TwoPassVbrStats,
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        qp_min: u8,
        qp_max: u8,
    ) -> Self {
        let n = stats.frames.len();
        if n == 0 {
            return Self {
                target_bitrate_kbps,
                max_bitrate_kbps,
                frame_target_bits: Vec::new(),
                frame_qps: Vec::new(),
            };
        }
        let fps = stats.fps.max(1) as usize;
        let qmin = qp_min.min(51);
        let qmax = qp_max.clamp(qmin, 51);
        let qscale_min = qp_to_qscale(f64::from(qmin));
        let qscale_max = qp_to_qscale(f64::from(qmax));

        let total_target_bits = (f64::from(target_bitrate_kbps.max(1)) * 1000.0)
            * (n as f64)
            / (fps as f64);

        let mut rd_k = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for st in &stats.frames {
            let k = (st.pass1_bits.max(128) as f64) * qp_to_qscale(f64::from(st.pass1_qp));
            let key_boost = if st.is_keyframe { 1.35 } else { 1.0 };
            let w = st.complexity.clamp(0.15, 8.0).powf(0.65) * key_boost;
            rd_k.push(k);
            weights.push(w);
        }

        let eval_bits = |lambda: f64| -> (f64, Vec<f64>, Vec<f64>) {
            let mut sum = 0.0;
            let mut bits = Vec::with_capacity(n);
            let mut qscales = Vec::with_capacity(n);
            for i in 0..n {
                let raw_qs = (lambda * (rd_k[i] / weights[i].max(1e-6)))
                    .clamp(qscale_min, qscale_max);
                let b = (rd_k[i] / raw_qs).max(128.0);
                sum += b;
                bits.push(b);
                qscales.push(raw_qs);
            }
            (sum, bits, qscales)
        };

        let mut lo = 1e-6f64;
        let mut hi = 1e6f64;
        for _ in 0..48 {
            let mid = (lo * hi).sqrt();
            let (sum, _, _) = eval_bits(mid);
            if sum > total_target_bits {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (_, mut alloc_bits, mut alloc_qs) = eval_bits((lo * hi).sqrt());

        if let Some(max_kbps) = max_bitrate_kbps.filter(|&m| m > 0) {
            let max_win_bits = f64::from(max_kbps) * 1000.0;
            let win = fps.min(n).max(1);
            for _pass in 0..4 {
                let mut adjusted = false;
                for start in 0..=n.saturating_sub(win) {
                    let end = start + win;
                    let win_sum: f64 = alloc_bits[start..end].iter().sum();
                    if win_sum > max_win_bits {
                        let scale = (max_win_bits / win_sum).clamp(0.1, 1.0);
                        for i in start..end {
                            alloc_bits[i] = (alloc_bits[i] * scale).max(128.0);
                            alloc_qs[i] = (rd_k[i] / alloc_bits[i]).clamp(qscale_min, qscale_max);
                        }
                        adjusted = true;
                    }
                }
                if !adjusted {
                    break;
                }
            }
        }

        let frame_target_bits = alloc_bits.iter().map(|&b| b.round() as u64).collect();
        let frame_qps = alloc_qs
            .iter()
            .map(|&qs| qscale_to_qp(qs).round().clamp(f64::from(qmin), f64::from(qmax)) as u8)
            .collect();

        Self {
            target_bitrate_kbps,
            max_bitrate_kbps,
            frame_target_bits,
            frame_qps,
        }
    }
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
    let scene_cut = prev_y.is_some() && frames_since_idr >= 4 && temporal > 28.0;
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
    let effective_target = match max_bitrate_kbps {
        Some(m) if m > 0 && target_bitrate_kbps > m => m,
        _ => target_bitrate_kbps,
    };
    let target_kbps = f64::from(effective_target.max(1));
    let max_kbps = max_bitrate_kbps
        .filter(|&m| m > 0)
        .map(f64::from)
        .unwrap_or(target_kbps * 2.5);
    let buf_bits = f64::from(
        buffer_size_kbps
            .unwrap_or_else(|| (max_kbps.round() as u32).max(effective_target))
            .max(1),
    ) * 1000.0;
    let target_frame_bits = target_kbps * 1000.0 / fps_eff;
    let total_target_bits = target_frame_bits * (stats.len() as f64);
    let max_frame_bits_cap = (max_kbps * 1000.0 / fps_eff) * 2.0;
    let win_len = fps_eff.round().max(1.0) as usize;
    let max_window_bits = max_kbps * 1000.0 * (win_len as f64 / fps_eff);
    let qcomp = 0.60f64;

    let weights: Vec<f64> = stats
        .iter()
        .map(|s| {
            let kf_boost = if s.is_keyframe { 1.45 } else { 1.0 };
            s.combined_complexity.max(1.0).powf(qcomp) * kf_boost
        })
        .collect();
    let weight_sum: f64 = weights.iter().sum::<f64>().max(1.0);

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
    let base_qp: f64 = if effective_target >= 20_000 {
        14.0
    } else if effective_target >= 10_000 {
        17.0
    } else if effective_target >= 5_000 {
        20.0
    } else if effective_target >= 2_000 {
        24.0
    } else if effective_target >= 800 {
        28.0
    } else {
        32.0
    };
    let qlo = qp_min.min(51);
    let qhi = qp_max.clamp(qlo, 51);
    let mean_comp = (stats.iter().map(|s| s.combined_complexity).sum::<f64>()
        / (stats.len() as f64))
        .max(1.0);

    stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let bits = alloc_bits[i].max(64.0);
            let rel_comp = (s.combined_complexity / mean_comp).clamp(0.20, 5.0);
            let unconstrained = (total_target_bits * (weights[i] / weight_sum)).max(64.0);
            let cap_ratio = (unconstrained / bits).max(1.0);
            // Complex scenes with larger bit allocations receive lower QP for fidelity,
            // while VBV cap pressure raises QP cleanly to stay within max_bitrate_kbps.
            let q_adj = -3.0 * rel_comp.log2() + 6.0 * cap_ratio.log2();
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

/// VBV-style rate controller supporting VBR 1-pass (with hard max-bitrate ceiling),
/// VBR 2-pass (Pass-1 global complexity plan + Pass-2 closed-loop tracking),
/// CBR (with ITU-T H.264 Filler Data NAL stuffing), true psychovisual CRF, and fixed-QP CQP.
#[derive(Debug, Clone)]
pub struct RateController {
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub vbv_buffer_size_kbps: Option<u32>,
    pub fps: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub mode: RateControlMode,
    pub qp_min: u8,
    pub qp_max: u8,
    pub current_qp: u8,
    avg_qp_f64: f64,
    vbv_buffer_bits: i64,
    vbv_max_bits: i64,
    peak_vbv_bits: i64,
    peak_vbv_max_bits: i64,
    pass2_qp_hint: Option<u8>,
    pass2_target_bits: Option<u64>,
    next_frame_target_bits: Option<i64>,
    crf_qp_offset: i32,
    vbv_retry_qp: Option<u8>,
    total_bits: u64,
    total_frames: u64,
    next_qp_override: Option<u8>,
    peak_window_bits: VecDeque<u64>,
    peak_window_sum: u64,
    window_bits: VecDeque<u64>,
    window_bits_sum: u64,
    peak_1s_bits: u64,
    pub peak_window_kbps: u32,
    frame_complexity: Option<f64>,
    cbr_bit_deficit: f64,
    /// Exponentially smoothed complexity reference for true CRF rate-factor adaptation.
    crf_ref_complexity: f64,
    /// Most recently computed frame QP (used for CRF / 2-pass telemetry inspection).
    pub last_selected_qp: u8,
    pub reencode_passes: u64,
    pub filler_bytes_emitted: u64,
    min_p_reserve_bits: u64,
    min_idr_reserve_bits: u64,
    keyframe_interval: u32,
    two_pass_vbr_plan: Option<TwoPassVbrPlan>,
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
        Self::with_mode_and_vbv(target_bitrate_kbps, max_bitrate_kbps, None, fps, mode, qp_min, qp_max)
    }

    pub fn with_mode_and_vbv(
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        vbv_buffer_size_kbps: Option<u32>,
        fps: u32,
        mode: RateControlMode,
        qp_min: u8,
        qp_max: u8,
    ) -> Self {
        Self::with_mode_vbv_and_rate(
            target_bitrate_kbps,
            max_bitrate_kbps,
            vbv_buffer_size_kbps,
            fps,
            1,
            mode,
            qp_min,
            qp_max,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_mode_vbv_and_rate(
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        vbv_buffer_size_kbps: Option<u32>,
        fps_num: u32,
        fps_den: u32,
        mode: RateControlMode,
        qp_min: u8,
        qp_max: u8,
    ) -> Self {
        // Honor a configured peak bitrate even if it is below target_bitrate_kbps.
        // The configured bitrate passes through with no artificial 200 kbps floor.
        let kbps = match max_bitrate_kbps {
            Some(max_k) if max_k > 0 && target_bitrate_kbps > max_k => max_k,
            _ => target_bitrate_kbps,
        };
        let (fn_num, fn_den) = normalize_frame_rate(fps_num, fps_den);
        let f = rounded_fps(fn_num, fn_den);
        let qmin = qp_min.min(51);
        let qmax = qp_max.clamp(qmin, 51);
        let vbv_max = if let Some(buf_kb) = vbv_buffer_size_kbps.filter(|&b| b > 0) {
            i64::from(buf_kb) * 1000
        } else {
            match mode {
                RateControlMode::Cbr => i64::from(kbps) * 1000, // 1.0-second CBR VBV window
                RateControlMode::Crf { .. } => {
                    i64::from(max_bitrate_kbps.unwrap_or(kbps.max(2_000))) * 2000
                }
                _ => i64::from(max_bitrate_kbps.unwrap_or(kbps).max(kbps)) * 4000, // 4.0-second VBR VBV window
            }
        };
        let initial_qp = match mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => qp.min(51),
            RateControlMode::Crf { crf } => crf.clamp(qmin, qmax),
            RateControlMode::CrfTenths { crf_tenths } => {
                ((f64::from(crf_tenths.min(510)) / 10.0).round() as u8).clamp(qmin, qmax)
            }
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
        let peak_vbv_max = max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| i64::from(m.max(kbps)) * 1000)
            .unwrap_or(0);
        Self {
            target_bitrate_kbps: kbps,
            max_bitrate_kbps,
            vbv_buffer_size_kbps,
            fps: f,
            fps_num: fn_num,
            fps_den: fn_den,
            mode,
            qp_min: qmin,
            qp_max: qmax,
            current_qp: initial_qp,
            avg_qp_f64: f64::from(initial_qp),
            vbv_buffer_bits: vbv_max / 2,
            vbv_max_bits: vbv_max,
            peak_vbv_bits: 0,
            peak_vbv_max_bits: peak_vbv_max,
            pass2_qp_hint: None,
            pass2_target_bits: None,
            next_frame_target_bits: None,
            crf_qp_offset: 0,
            vbv_retry_qp: None,
            total_bits: 0,
            total_frames: 0,
            peak_window_bits: VecDeque::with_capacity(f as usize + 1),
            peak_window_sum: 0,
            window_bits: VecDeque::with_capacity(f as usize + 1),
            window_bits_sum: 0,
            peak_1s_bits: 0,
            peak_window_kbps: 0,
            next_qp_override: None,
            frame_complexity: None,
            cbr_bit_deficit: 0.0,
            crf_ref_complexity: 24.0,
            last_selected_qp: initial_qp,
            reencode_passes: 0,
            filler_bytes_emitted: 0,
            min_p_reserve_bits: 128,
            min_idr_reserve_bits: 256,
            keyframe_interval: u32::MAX,
            two_pass_vbr_plan: None,
            two_pass_plan: Vec::new(),
            two_pass_cursor: 0,
            planned_bits_so_far: 0,
        }
    }

    /// Exact rational frame rate `(numerator, denominator)`.
    pub fn frame_rate(&self) -> (u32, u32) {
        (self.fps_num.max(1), self.fps_den.max(1))
    }

    /// Number of pictures in one nominal 1-second sliding window.
    fn window_frames(&self) -> usize {
        rounded_fps(self.fps_num, self.fps_den).max(1) as usize
    }

    /// Convert `bits` spanning `frames` pictures into bits per second using the
    /// exact rational frame rate.
    fn bits_to_bps(&self, bits: u64, frames: u64) -> u64 {
        if frames == 0 {
            return 0;
        }
        let num = u128::from(bits).saturating_mul(u128::from(self.fps_num.max(1)));
        let den = u128::from(frames).saturating_mul(u128::from(self.fps_den.max(1)));
        (num / den.max(1)).min(u128::from(u64::MAX)) as u64
    }

    /// Exact bit budget for `window_frames()` pictures at `bitrate_kbps`.
    fn window_budget_bits(&self, bitrate_kbps: u32) -> u64 {
        let win_len = u128::from(self.window_frames() as u64);
        let bits_per_sec = u128::from(bitrate_kbps).saturating_mul(1000);
        let num = bits_per_sec
            .saturating_mul(win_len)
            .saturating_mul(u128::from(self.fps_den.max(1)));
        (num / u128::from(self.fps_num.max(1))).min(u128::from(u64::MAX)) as u64
    }

    /// Exact nominal bits per picture at `bitrate_kbps`.
    fn frame_budget_bits(&self, bitrate_kbps: u32) -> u64 {
        let bits_per_sec = u128::from(bitrate_kbps).saturating_mul(1000);
        let num = bits_per_sec.saturating_mul(u128::from(self.fps_den.max(1)));
        (num / u128::from(self.fps_num.max(1))).min(u128::from(u64::MAX)) as u64
    }

    /// Supply a per-frame complexity-calibrated QP and bit target from a Pass 1
    /// analysis pass (cleared automatically when `None` is passed).
    pub fn set_pass2_frame_hint(&mut self, qp: Option<u8>, target_bits: Option<u64>) {
        self.pass2_qp_hint = qp.map(|q| q.clamp(self.qp_min, self.qp_max));
        self.pass2_target_bits = target_bits;
    }

    /// Supply spatial texture energy and temporal motion MAD for Constant Rate Factor
    /// perceptual QP adaptation (distinct from fixed-quantizer CQP).
    pub fn set_crf_frame_metrics(&mut self, spatial_energy: f64, temporal_mad: f64, is_idr: bool) {
        let spatial_std = spatial_energy.max(0.0).sqrt();
        let combined = (spatial_std + 1.45 * temporal_mad.max(0.0)).max(0.5);
        let ref_complexity = 18.0f64;
        let qcomp = 0.60f64;
        let qscale_mult = (combined / ref_complexity).powf(1.0 - qcomp);
        let mut delta = (6.0 * qscale_mult.log2()).round() as i32;
        if !is_idr && temporal_mad > 10.0 {
            let motion_mask = ((temporal_mad - 10.0) / 12.0).clamp(0.0, 4.0).round() as i32;
            delta += motion_mask;
        } else if spatial_std < 4.0 && temporal_mad < 2.0 {
            delta = delta.min(-2);
        }
        self.crf_qp_offset = delta.clamp(-6, 10);
    }

    /// Compute the active sliding 1-second bitrate (kbps) after the most recent frame.
    pub fn current_window_bitrate_kbps(&self) -> u32 {
        if self.window_bits.is_empty() {
            return 0;
        }
        let bps = self.bits_to_bps(self.window_bits_sum, self.window_bits.len() as u64);
        (bps / 1000) as u32
    }

    fn peak_vbv_bump(&self) -> i32 {
        if self.peak_vbv_max_bits <= 0 {
            return 0;
        }
        let peak_pct = (self.peak_vbv_bits * 100) / self.peak_vbv_max_bits.max(1);
        if peak_pct > 85 {
            4
        } else if peak_pct > 65 {
            2
        } else {
            0
        }
    }

    /// Compute Pass-2 per-frame target bit allocations from Pass-1 frame
    /// complexities while honoring both `target_bitrate_kbps` and `max_bitrate_kbps`.
    pub fn compute_two_pass_targets(
        complexities: &[f64],
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        fps: u32,
    ) -> Vec<i64> {
        if complexities.is_empty() {
            return Vec::new();
        }
        let n = complexities.len();
        let avg_frame_bits =
            ((f64::from(target_bitrate_kbps.max(1)) * 1000.0) / f64::from(fps.max(1))).max(512.0);
        let total_budget = avg_frame_bits * n as f64;
        let weights: Vec<f64> = complexities
            .iter()
            .map(|c| c.clamp(0.25, 4.0).powf(0.6))
            .collect();
        let sum_w: f64 = weights.iter().sum::<f64>().max(1e-6);
        let max_cap = max_bitrate_kbps.map(|m| {
            let eff = m.max(target_bitrate_kbps.max(1));
            ((f64::from(eff) * 1000.0) / f64::from(fps.max(1)) * 1.25).max(avg_frame_bits)
        });
        let mut alloc: Vec<f64> = weights
            .iter()
            .map(|w| (total_budget * (w / sum_w)).max(256.0))
            .collect();
        if let Some(cap) = max_cap {
            for _ in 0..4 {
                let mut excess = 0.0;
                let mut uncapped_sum = 0.0;
                for v in &mut alloc {
                    if *v > cap {
                        excess += *v - cap;
                        *v = cap;
                    } else {
                        uncapped_sum += *v;
                    }
                }
                if excess <= 1.0 || uncapped_sum <= 1.0 {
                    break;
                }
                for v in &mut alloc {
                    if *v < cap {
                        *v = (*v + excess * (*v / uncapped_sum)).min(cap);
                    }
                }
            }
        }
        alloc.into_iter().map(|b| b.round().max(256.0) as i64).collect()
    }

    /// Supply the exact Pass-2 target bit allocation for the upcoming frame.
    pub fn set_next_frame_target_bits(&mut self, bits: Option<i64>) {
        self.next_frame_target_bits = bits.map(|b| b.max(256));
    }

    pub fn set_two_pass_plan(&mut self, plan: Vec<TwoPassFramePlan>) {
        self.two_pass_plan = plan;
        self.two_pass_vbr_plan = None;
        self.two_pass_cursor = 0;
        self.planned_bits_so_far = 0;
        if !self.two_pass_plan.is_empty() {
            self.mode = RateControlMode::Vbr2Pass;
            self.current_qp = self.two_pass_plan[0].planned_qp;
        }
    }

    pub fn set_two_pass_vbr_plan(&mut self, plan: TwoPassVbrPlan) {
        self.target_bitrate_kbps = plan.target_bitrate_kbps;
        if plan.max_bitrate_kbps.is_some() {
            self.max_bitrate_kbps = plan.max_bitrate_kbps;
        }
        self.mode = RateControlMode::Vbr;
        self.two_pass_vbr_plan = Some(plan);
        self.two_pass_plan.clear();
        self.two_pass_cursor = 0;
        self.planned_bits_so_far = 0;
    }

    pub fn has_two_pass_plan(&self) -> bool {
        !self.two_pass_plan.is_empty() || self.two_pass_vbr_plan.is_some()
    }

    pub fn two_pass_plan_len(&self) -> usize {
        if !self.two_pass_plan.is_empty() {
            self.two_pass_plan.len()
        } else {
            self.two_pass_vbr_plan
                .as_ref()
                .map_or(0, |p| p.frame_target_bits.len())
        }
    }

    pub fn next_planned_keyframe(&self) -> Option<bool> {
        self.two_pass_plan
            .get(self.two_pass_cursor)
            .map(|p| p.force_keyframe)
    }

    pub fn last_selected_qp(&self) -> u8 {
        self.last_selected_qp
    }

    /// Select slice QP using content spatial complexity and temporal motion
    /// (for CRF and VBV max-bitrate enforcement).
    pub fn select_qp_with_complexity(
        &self,
        is_idr: bool,
        spatial_complexity: f64,
        temporal_mad: f64,
    ) -> u8 {
        let mut qp = match self.mode {
            RateControlMode::Cqp { qp } => {
                return if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
                };
            }
            RateControlMode::Crf { crf } => {
                let sp_term = ((spatial_complexity / 18.0).ln().clamp(-1.0, 2.0)) * 1.4;
                let mv_term = if is_idr {
                    -1.5
                } else {
                    (temporal_mad / 12.0).clamp(0.0, 3.5)
                };
                (f64::from(crf) + sp_term + mv_term)
                    .round()
                    .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as u8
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
        };

        if let Some(max_kbps) = self.max_bitrate_kbps.filter(|&m| m > 0) {
            let max_window_bits = u64::from(max_kbps) * 1000;
            if self.window_bits_sum > (max_window_bits * 85) / 100 {
                let over_ratio = (self.window_bits_sum as f64) / (max_window_bits as f64);
                let boost = ((over_ratio - 0.80) * 18.0).ceil().clamp(1.0, 12.0) as u8;
                qp = qp.saturating_add(boost).min(self.qp_max);
            }
        }
        qp
    }

    pub fn select_qp_for_complexity(&self, is_idr: bool, complexity_norm: f64) -> u8 {
        match self.mode {
            RateControlMode::Cqp { qp } => {
                if is_idr {
                    qp.saturating_sub(2).max(self.qp_min)
                } else {
                    qp.min(51)
                }
            }
            RateControlMode::Crf { crf } => {
                let complexity_adj = (complexity_norm.clamp(0.25, 4.0).ln() * 2.5).clamp(-4.0, 6.0);
                let mut qp = (f64::from(crf.min(51)) + complexity_adj).round() as i32;
                if self.peak_vbv_max_bits > 0 {
                    let peak_fill = (self.peak_vbv_bits * 100) / self.peak_vbv_max_bits.max(1);
                    if peak_fill > 85 {
                        qp += 4;
                    } else if peak_fill > 70 {
                        qp += 2;
                    }
                }
                if is_idr {
                    qp -= 2;
                }
                qp.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            RateControlMode::Vbr2Pass => {
                let base = self
                    .two_pass_plan
                    .get(self.two_pass_cursor)
                    .map(|p| p.planned_qp)
                    .unwrap_or(self.current_qp);
                let mut qp = i32::from(base);
                if self.peak_vbv_max_bits > 0 {
                    let peak_fill = (self.peak_vbv_bits * 100) / self.peak_vbv_max_bits.max(1);
                    if peak_fill > 90 {
                        qp += 3;
                    } else if peak_fill > 78 {
                        qp += 1;
                    }
                }
                if is_idr {
                    qp -= 2;
                }
                qp.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            _ => {
                let mut qp = i32::from(self.current_qp);
                if self.peak_vbv_max_bits > 0 {
                    let peak_fill = (self.peak_vbv_bits * 100) / self.peak_vbv_max_bits.max(1);
                    if peak_fill > 90 {
                        qp += 3;
                    } else if peak_fill > 78 {
                        qp += 1;
                    }
                }
                if is_idr {
                    qp -= 2;
                }
                qp.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
        }
    }

    /// Configure exact rational frame rate (`fps_num / fps_den`) so fractional
    /// broadcast frame rates (e.g. 30000/1001) compute exact 1-second ceilings.
    pub fn set_frame_rate(&mut self, fps_num: u32, fps_den: u32) {
        if fps_num > 0 && fps_den > 0 {
            self.fps_num = fps_num;
            self.fps_den = fps_den;
            let rounded = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den))
                .max(1) as u32;
            self.fps = rounded;
        }
    }

    /// Exact rational frame rate in frames per second.
    pub fn exact_fps(&self) -> f64 {
        (f64::from(self.fps_num.max(1)) / f64::from(self.fps_den.max(1))).max(1.0)
    }

    /// Number of frames forming one 1-second sliding peak-bitrate window.
    pub fn window_frame_cap(&self) -> usize {
        self.exact_fps().round().max(1.0) as usize
    }

    /// Peak 1-second bitrate observed in the trailing window, in kbps.
    pub fn recent_window_bitrate_kbps(&self) -> u32 {
        if self.window_bits.is_empty() {
            return 0;
        }
        let bps = self.bits_to_bps(self.window_bits_sum, self.window_bits.len() as u64);
        (bps / 1000) as u32
    }

    fn max_bitrate_qp_penalty(&self) -> i32 {
        let Some(max_kbps) = self.max_bitrate_kbps.filter(|&m| m > 0) else {
            return 0;
        };
        if self.window_bits.is_empty() {
            return 0;
        }
        let max_bps = u64::from(max_kbps).saturating_mul(1000);
        let proj_bps = self.bits_to_bps(self.window_bits_sum, self.window_bits.len() as u64);
        let pct = (proj_bps.saturating_mul(100)) / max_bps.max(1);
        if pct >= 120 {
            6
        } else if pct >= 105 {
            4
        } else if pct >= 95 {
            2
        } else if pct >= 85 {
            1
        } else {
            0
        }
    }

    /// Select slice QP for the current frame given its measured spatial/temporal
    /// complexity (`~1.0` nominal).
    pub fn select_qp_for_frame(&self, is_idr: bool, complexity: f64) -> u8 {
        if self.mode == RateControlMode::Lossless {
            return 0;
        }
        if let Some(retry) = self.vbv_retry_qp {
            return retry.min(51);
        }
        if let Some(qp) = self.next_qp_override {
            return qp;
        }
        let cap_penalty = self.max_bitrate_qp_penalty();
        match self.mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => qp.min(51),
            RateControlMode::Crf { crf } => {
                let base_qs = qp_to_qscale(f64::from(crf.min(51)));
                let cplx = complexity.clamp(0.15, 8.0);
                let adapted_qs = base_qs * cplx.powf(0.40);
                let mut q = qscale_to_qp(adapted_qs).round() as i32;
                if is_idr {
                    q -= 2;
                }
                q += self.crf_qp_offset + cap_penalty.max(self.peak_vbv_bump().max(self.max_bitrate_qp_boost()));
                q.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            RateControlMode::CrfTenths { crf_tenths } => {
                let crf_f = f64::from(crf_tenths.min(510)) / 10.0;
                let base_qs = qp_to_qscale(crf_f);
                let cplx = complexity.clamp(0.15, 8.0);
                let adapted_qs = base_qs * cplx.powf(0.40);
                let mut q = qscale_to_qp(adapted_qs).round() as i32;
                if is_idr {
                    q -= 2;
                }
                q += cap_penalty;
                q.clamp(i32::from(self.qp_min), 51) as u8
            }
            RateControlMode::Vbr2Pass => {
                let base = self
                    .two_pass_plan
                    .get(self.two_pass_cursor)
                    .map(|p| p.planned_qp)
                    .unwrap_or(self.current_qp);
                let mut q = i32::from(base);
                if is_idr {
                    q -= 2;
                }
                q += cap_penalty;
                q.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
            RateControlMode::Vbr | RateControlMode::Cbr => {
                if let Some(plan) = &self.two_pass_vbr_plan {
                    let base = plan
                        .frame_qps
                        .get(self.two_pass_cursor)
                        .copied()
                        .unwrap_or(self.current_qp);
                    let mut q = i32::from(base);
                    if self.planned_bits_so_far > 0 && self.total_frames >= 2 {
                        let ratio = (self.total_bits as f64) / (self.planned_bits_so_far as f64);
                        if ratio > 1.15 {
                            q += 2;
                        } else if ratio > 1.05 {
                            q += 1;
                        } else if ratio < 0.85 {
                            q -= 2;
                        } else if ratio < 0.95 {
                            q -= 1;
                        }
                    }
                    q += cap_penalty;
                    return q.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
                }
                let base = if is_idr {
                    self.current_qp.saturating_sub(2).max(self.qp_min)
                } else {
                    self.current_qp
                };
                (i32::from(base) + cap_penalty)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
            }
        }
    }

    pub fn set_frame_reserve_bits(
        &mut self,
        min_p_bits: u64,
        min_idr_bits: u64,
        keyframe_interval: u32,
    ) {
        self.min_p_reserve_bits = min_p_bits.max(64);
        self.min_idr_reserve_bits = min_idr_bits.max(self.min_p_reserve_bits);
        self.keyframe_interval = keyframe_interval.max(1);
    }

    fn future_slots_reserve_bits(&self, future_slots: u64) -> u64 {
        if future_slots == 0 {
            return 0;
        }
        let idr_slots = future_slots.div_ceil(u64::from(self.keyframe_interval.max(1)));
        let p_slots = future_slots.saturating_sub(idr_slots);
        p_slots
            .saturating_mul(self.min_p_reserve_bits)
            .saturating_add(idr_slots.saturating_mul(self.min_idr_reserve_bits))
    }

    /// Maximum bits the current frame may spend so that every 1-second sliding
    /// window containing this frame fits within `max_win_bits` while reserving
    /// minimum valid NAL overhead for every subsequent frame in each window.
    fn sliding_window_budget_bits(&self, max_win_bits: u64) -> u64 {
        let win_len = self.window_frames();
        let trailing_bits = if self.window_bits.len() >= win_len {
            self.window_bits_sum.saturating_sub(self.window_bits[0])
        } else {
            self.window_bits_sum
        };
        let mut window_budget = max_win_bits.saturating_sub(trailing_bits);
        let max_k = self.window_bits.len().min(win_len.saturating_sub(1));
        let mut tail_sum = 0u64;
        for k in 0..=max_k {
            if k > 0 {
                tail_sum = tail_sum.saturating_add(self.window_bits[self.window_bits.len() - k]);
            }
            let future_slots = win_len.saturating_sub(1 + k) as u64;
            let reserved = self.future_slots_reserve_bits(future_slots);
            let allowed = max_win_bits.saturating_sub(tail_sum.saturating_add(reserved));
            if allowed < window_budget {
                window_budget = allowed;
            }
        }
        window_budget
    }

    /// Hard per-frame bit ceiling enforced before committing a coded picture so
    /// 1-second sliding windows never breach `max_bitrate_kbps` (or CBR target).
    pub fn hard_frame_bit_ceiling(&self, is_idr: bool) -> Option<u64> {
        self.max_allowed_frame_bits(is_idr)
    }

    /// Hard ceiling bitrate in kbps enforced per-frame via re-encoding when configured.
    pub fn hard_max_bitrate_kbps(&self) -> Option<u32> {
        match self.mode {
            RateControlMode::Cqp { .. } | RateControlMode::Lossless => None,
            RateControlMode::Cbr => {
                if self.target_bitrate_kbps == 0 {
                    return None;
                }
                Some(
                    self.max_bitrate_kbps
                        .filter(|&m| m > 0)
                        .map_or(self.target_bitrate_kbps, |m| m.min(self.target_bitrate_kbps)),
                )
            }
            _ => self.max_bitrate_kbps.filter(|&m| m > 0),
        }
    }

    /// Strict per-frame bit limit guaranteeing no 1-second sliding window exceeds
    /// the hard max bitrate (or CBR target bitrate). Never returns a value larger
    /// than the remaining headroom in the active 1-second sliding window.
    pub fn max_allowed_frame_bits(&self, is_idr: bool) -> Option<u64> {
        let max_kbps = self.hard_max_bitrate_kbps()?;
        let win_len = self.window_frames();
        let max_win_bits = self.window_budget_bits(max_kbps);
        let avg_frame_bits = self.frame_budget_bits(max_kbps);
        // Reserve enough syntax for upcoming keyframes as well as the
        // headroom for the window ending at this picture.
        let remaining_window = self.sliding_window_budget_bits(max_win_bits);
        let burst = if win_len < 4 {
            remaining_window
        } else if is_idr {
            avg_frame_bits * 3
        } else {
            avg_frame_bits * 2
        };

        let cap = match self.mode {
            RateControlMode::Cbr if is_idr => avg_frame_bits * 3 / 2,
            RateControlMode::Cbr => avg_frame_bits + avg_frame_bits / 4,
            _ if self.window_bits.len() + 1 < win_len => {
                let slots = (win_len - self.window_bits.len()) as u64;
                let reserve = (slots - 1) * (avg_frame_bits / 4).min(1024);
                let budget = max_win_bits.saturating_sub(self.window_bits_sum).saturating_sub(reserve);
                let paced = if is_idr {
                    (avg_frame_bits * 3).max(max_win_bits / 3)
                } else {
                    (budget / slots * 2).max(avg_frame_bits)
                };
                paced.min(budget)
            }
            _ => remaining_window,
        };
        Some(cap.min(remaining_window).min(burst))
    }

    /// Number of AVCC Filler Data NAL bytes (`nal_unit_type = 12`, minimum 6 bytes)
    /// needed to keep a CBR stream pinned to `target_bitrate_kbps` without
    /// exceeding the 1-second CPB window.
    pub fn cbr_filler_bytes_needed(&self, encoded_bytes: usize) -> usize {
        if self.mode != RateControlMode::Cbr || self.target_bitrate_kbps == 0 {
            return 0;
        }
        let target_bps = u128::from(self.target_bitrate_kbps).saturating_mul(1000);
        let target_cum_bits = ((u128::from(self.total_frames) + 1)
            * target_bps
            * u128::from(self.fps_den.max(1)))
            / u128::from(self.fps_num.max(1));
        let encoded_bits = (encoded_bytes as u64).saturating_mul(8);
        let current_cum_bits = u128::from(self.total_bits).saturating_add(u128::from(encoded_bits));
        let cap = self.hard_max_bitrate_kbps().unwrap_or(self.target_bitrate_kbps);
        let win_budget = self.sliding_window_budget_bits(self.window_budget_bits(cap));
        let win_headroom_bits = win_budget.saturating_sub(encoded_bits);
        let deficit_bits = target_cum_bits
            .saturating_sub(current_cum_bits)
            .min(u128::from(win_headroom_bits)) as u64;
        let needed_bytes = (deficit_bits / 8) as usize;
        if needed_bytes >= 6 {
            needed_bytes
        } else {
            0
        }
    }

    /// In CBR mode, compute exact ITU-T H.264 Filler Data NAL stuffing bytes
    /// needed to keep the leaky-bucket output bitrate constant at `target_bitrate_kbps`
    /// without ever overflowing the 1-second sliding window ceiling.
    pub fn compute_cbr_filler_bytes(&mut self, coded_frame_bytes: usize) -> usize {
        if self.mode != RateControlMode::Cbr || self.target_bitrate_kbps == 0 {
            return 0;
        }
        let target_frame_bits = (f64::from(self.target_bitrate_kbps)
            * 1000.0
            * f64::from(self.fps_den.max(1)))
            / f64::from(self.fps_num.max(1));
        let coded_bits = (coded_frame_bytes as f64) * 8.0;
        self.cbr_bit_deficit = (self.cbr_bit_deficit + (target_frame_bits - coded_bits))
            .clamp(-target_frame_bits * 2.0, target_frame_bits * 4.0);
        if self.cbr_bit_deficit < 48.0 {
            return 0;
        }
        // The cumulative target accounts for fractional bytes, while the
        // leaky bucket bounds how much deficit a single picture can repay.
        let pad_bytes = ((self.cbr_bit_deficit / 8.0).floor() as usize)
            .min(self.cbr_filler_bytes_needed(coded_frame_bytes));
        if pad_bytes < 6 {
            return 0;
        }
        self.cbr_bit_deficit -= (pad_bytes as f64) * 8.0;
        pad_bytes
    }

    /// Update rate control state after committing a frame coded at `used_qp`.
    pub fn update_after_frame_with_qp(&mut self, frame_bits: u64, used_qp: u8) {
        self.record_qp(used_qp);
        self.update_after_frame(frame_bits);
    }

    fn record_qp(&mut self, used_qp: u8) {
        self.last_selected_qp = used_qp;
        if self.hard_max_bitrate_kbps().is_some() && used_qp > self.current_qp {
            self.current_qp = used_qp.min(51);
        }
    }

    fn finish_sample(&mut self, sample: &mut Vec<u8>, used_qp: u8) {
        let coded_bits = sample.len() as u64 * 8;
        let pad = self.compute_cbr_filler_bytes(sample.len());
        append_cbr_filler_nal(sample, pad);
        self.record_qp(used_qp);
        self.update_after_frame_with_filler(coded_bits, pad as u64 * 8);
    }

    /// Supply the latest picture's temporal/spatial complexity estimate for CRF
    /// perceptual QP modulation.
    pub fn set_frame_complexity(&mut self, complexity: f64) {
        self.frame_complexity = (complexity.is_finite() && complexity >= 0.0).then_some(complexity);
    }

    fn crf_base(&self) -> Option<f64> {
        match self.mode {
            RateControlMode::Crf { crf } => Some(f64::from(crf)),
            RateControlMode::CrfTenths { crf_tenths } => Some(f64::from(crf_tenths.min(510)) / 10.0),
            _ => None,
        }
    }

    /// Peak sliding 1-second bitrate observed across all coded pictures so far.
    pub fn peak_1s_bitrate_kbps(&self) -> u32 {
        (self.peak_1s_bits / 1000) as u32
    }

    fn picture_budget(&self, is_idr: bool) -> Option<u64> {
        let budget = self.max_allowed_frame_bits(is_idr)?;
        // Bound bursts in variable-rate modes even at the start of a window.
        Some(match self.mode {
            RateControlMode::Vbr | RateControlMode::Vbr2Pass =>
                budget.min(self.max_bits_for_next_frame(is_idr).unwrap_or(budget)),
            _ => budget,
        })
    }

    /// Effective strict maximum bitrate ceiling in kbps for bitrate-controlled
    /// modes (`Cbr` enforces `target_bitrate_kbps` when no separate max is set;
    /// `Vbr`, `Vbr2Pass`, and `Crf` enforce `max_bitrate_kbps` when configured).
    pub fn strict_max_bitrate_kbps(&self) -> Option<u32> {
        match self.mode {
            RateControlMode::Cqp { .. } | RateControlMode::Lossless => None,
            RateControlMode::Cbr => self
                .max_bitrate_kbps
                .filter(|&m| m > 0)
                .or((self.target_bitrate_kbps > 0).then_some(self.target_bitrate_kbps)),
            _ => self.max_bitrate_kbps.filter(|&m| m > 0),
        }
    }

    /// Strict bit ceiling for a 1-second sliding window when a ceiling is
    /// active (`Vbr`+max, `Crf`+max, or `Cbr`).
    pub fn max_window_bits(&self) -> Option<u64> {
        let max_kbps = self.strict_max_bitrate_kbps()?;
        let fps_f = self.exact_fps();
        let wcap = self.window_frame_cap() as f64;
        Some((f64::from(max_kbps) * 1000.0 * (wcap / fps_f)).floor().max(1.0) as u64)
    }

    /// Sum of bits already committed in the sliding window that will remain in
    /// the window after the next frame is pushed.
    pub fn prior_window_bits(&self) -> u64 {
        let wcap = self.window_frame_cap();
        if self.peak_window_bits.len() >= wcap {
            self.peak_window_sum
                .saturating_sub(self.peak_window_bits.front().copied().unwrap_or(0))
        } else {
            self.peak_window_sum
        }
    }

    /// Absolute remaining bit headroom in the active 1-second sliding window
    /// before breaching `max_bitrate_kbps`.
    pub fn strict_remaining_window_bits(&self) -> Option<u64> {
        let mw = self.max_window_bits()?;
        Some(mw.saturating_sub(self.prior_window_bits()))
    }

    /// Strict per-frame bit ceiling that guarantees BOTH:
    /// 1. `prior_window_bits + frame_bits <= max_window_bits` (0% 1-second overshoot), and
    /// 2. Future slots in the active 1-second window retain headroom without starvation.
    pub fn strict_frame_bit_ceiling(&self, is_idr: bool, all_intra: bool) -> Option<u64> {
        let mw = self.max_window_bits()?;
        let wcap = self.window_frame_cap().max(1) as u64;
        let prior = self.prior_window_bits();
        let rem = mw.saturating_sub(prior);
        let filled = self
            .peak_window_bits
            .len()
            .min(self.window_frame_cap().saturating_sub(1)) as u64;
        let future_initial_slots = (wcap - 1).saturating_sub(filled);
        let avg_max_frame = (mw / wcap).max(1);

        if all_intra {
            let min_reserve = (avg_max_frame / 3).min(512);
            let future_reserve = future_initial_slots.saturating_mul(min_reserve);
            let window_hard = rem.saturating_sub(future_reserve);
            let expected_so_far = filled.saturating_mul(avg_max_frame);
            let banked = expected_so_far.saturating_sub(prior);
            let burst_cap = avg_max_frame
                .saturating_add(banked)
                .min(avg_max_frame.saturating_mul(2));
            Some(burst_cap.min(window_hard))
        } else {
            let min_p_reserve = (avg_max_frame / 4).min(512);
            let future_reserve = future_initial_slots.saturating_mul(min_p_reserve);
            let window_hard = rem.saturating_sub(future_reserve);
            if is_idr {
                let idr_cap = ((mw * 35) / 100).max(avg_max_frame);
                Some(idr_cap.min(window_hard))
            } else if future_initial_slots > 0 {
                let slots_left = (future_initial_slots + 1).max(1);
                let paced = ((rem / slots_left).saturating_mul(2)).max(avg_max_frame);
                Some(paced.min(window_hard))
            } else {
                let p_cap = ((mw * 25) / 100).max(avg_max_frame.saturating_mul(2));
                Some(p_cap.min(window_hard))
            }
        }
    }

    /// Supply a per-frame QP override (used by multi-pass VBR allocation).
    /// Cleared automatically after the next `update_after_frame`.
    pub fn set_next_qp_override(&mut self, qp: Option<u8>) {
        self.next_qp_override = qp.map(|v| v.clamp(self.qp_min, self.qp_max));
    }

    pub fn select_qp(&self, is_idr: bool) -> u8 {
        if self.mode == RateControlMode::Lossless {
            return 0;
        }
        if let Some(retry) = self.vbv_retry_qp {
            return retry.min(51);
        }
        if self.two_pass_vbr_plan.is_some() {
            return self.select_qp_for_frame(is_idr, 1.0);
        }
        if let Some(override_qp) = self.next_qp_override {
            return override_qp.clamp(self.qp_min, self.qp_max);
        }
        // A supplied complexity estimate selects the perceptual QP. Without one,
        // keep the feedback controller's latest choice for the next picture.
        if let (Some(complexity), Some(base)) = (self.frame_complexity, self.crf_base()) {
            let delta = if complexity > 32.0 {
                3
            } else if complexity > 18.0 {
                2
            } else if complexity > 8.0 {
                1
            } else if complexity > 0.0 && complexity < 1.5 {
                -1
            } else {
                0
            };
            let base = base.round().clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as i32;
            let qp = (base + delta - if is_idr { 2 } else { 0 })
                .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8;
            return if self.hard_max_bitrate_kbps().is_some() {
                qp.max(self.current_qp)
            } else {
                qp
            };
        }
        match self.mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => qp.min(51),
            RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. } => {
                if is_idr {
                    self.current_qp.saturating_sub(1).clamp(self.qp_min, self.qp_max)
                } else {
                    self.current_qp.clamp(self.qp_min, self.qp_max)
                }
            }
            RateControlMode::Vbr2Pass => {
                let base = self
                    .pass2_qp_hint
                    .or_else(|| self.two_pass_plan.get(self.two_pass_cursor).map(|p| p.planned_qp))
                    .unwrap_or(self.current_qp);
                let peak_bump = self.peak_vbv_bump().max(self.max_bitrate_qp_boost()).max(0) as u8;
                let base = if is_idr {
                    base.saturating_sub(2)
                } else {
                    base
                };
                base.saturating_add(peak_bump).clamp(self.qp_min, self.qp_max)
            }
            _ => {
                if let Some(hint) = self.pass2_qp_hint {
                    let peak_bump = self.peak_vbv_bump().max(0) as u8;
                    let base = if is_idr {
                        hint.saturating_sub(2)
                    } else {
                        hint
                    };
                    base.saturating_add(peak_bump).clamp(self.qp_min, self.qp_max)
                } else if is_idr {
                    self.current_qp.saturating_sub(2).max(self.qp_min)
                } else {
                    self.current_qp.clamp(self.qp_min, self.qp_max)
                }
            }
        }
    }

    /// Select QP for a specific picture using measured spatial and temporal complexity.
    pub fn select_qp_for_picture(
        &mut self,
        is_idr: bool,
        spatial_complexity: f64,
        temporal_mad: f64,
    ) -> u8 {
        if self.mode == RateControlMode::Lossless {
            self.last_selected_qp = 0;
            return 0;
        }
        if let Some(retry) = self.vbv_retry_qp {
            let q = retry.min(51);
            self.last_selected_qp = q;
            return q;
        }
        if let Some(qp) = self.next_qp_override {
            let clamped = qp.min(51);
            self.last_selected_qp = clamped;
            return clamped;
        }
        if self.two_pass_vbr_plan.is_some() {
            self.last_selected_qp = self.select_qp_for_frame(is_idr, 1.0);
            return self.last_selected_qp;
        }
        let qp = match self.mode {
            RateControlMode::Lossless => 0,
            RateControlMode::Cqp { qp } => qp.min(51),
            RateControlMode::Crf { crf } => {
                let base_crf = f64::from(crf);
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
                let motion_delta = if is_idr {
                    -2.0
                } else {
                    ((temporal_mad - 6.0) * 0.16).clamp(-2.0, 6.0)
                };
                let vbv_boost = self.max_bitrate_qp_boost().max(self.peak_vbv_bump());
                let target = base_crf + complexity_delta + motion_delta + f64::from(vbv_boost);
                let perceptual = target
                    .round()
                    .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as u8;
                if self.max_bitrate_kbps.is_some() {
                    perceptual.max(self.current_qp)
                } else {
                    perceptual
                }
            }
            RateControlMode::CrfTenths { crf_tenths } => {
                let base_crf = f64::from(crf_tenths.min(510)) / 10.0;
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
                let motion_delta = if is_idr {
                    -2.0
                } else {
                    ((temporal_mad - 6.0) * 0.16).clamp(-2.0, 6.0)
                };
                let vbv_boost = self.max_bitrate_qp_boost().max(self.peak_vbv_bump());
                let target = base_crf + complexity_delta + motion_delta + f64::from(vbv_boost);
                let perceptual = target
                    .round()
                    .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as u8;
                if self.max_bitrate_kbps.is_some() {
                    perceptual.max(self.current_qp)
                } else {
                    perceptual
                }
            }
            RateControlMode::Vbr2Pass => {
                if let Some(hint) = self.pass2_qp_hint {
                    let peak_bump = self.peak_vbv_bump().max(self.max_bitrate_qp_boost()).max(0);
                    let kf_off = if is_idr { -2 } else { 0 };
                    (i32::from(hint) + peak_bump + kf_off)
                        .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
                } else {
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
                    adj += self.max_bitrate_qp_boost().max(self.peak_vbv_bump());
                    let kf_off = if is_idr { -2 } else { 0 };
                    (i32::from(base_qp) + adj + kf_off)
                        .clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8
                }
            }
            RateControlMode::Vbr | RateControlMode::Cbr => {
                let vbv_boost = self.max_bitrate_qp_boost().max(self.peak_vbv_bump());
                let base = if let Some(hint) = self.pass2_qp_hint {
                    i32::from(hint) - if is_idr { 2 } else { 0 }
                } else if is_idr {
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
        let Some(max_kbps) = self.max_bitrate_kbps else {
            return 0;
        };
        if max_kbps == 0 || self.window_bits.is_empty() {
            return 0;
        }
        let max_win_bits = u64::from(max_kbps) * 1000;
        let ratio = (self.window_bits_sum as f64) / (max_win_bits.max(1) as f64);
        if ratio >= 1.10 {
            6
        } else if ratio >= 0.95 {
            4
        } else if ratio >= 0.85 {
            2
        } else {
            0
        }
    }

    /// Maximum bits available for the next frame so the rolling 1-second window
    /// stays strictly at or below `max_bitrate_kbps`.
    pub fn max_bits_for_next_frame(&self, is_idr: bool) -> Option<u64> {
        let max_kbps = self.max_bitrate_kbps.filter(|&k| k > 0)?;
        let window_cap = u64::from(max_kbps) * 1000;
        let fps = u64::from(self.fps.max(1));
        let avg_max = window_cap / fps;
        let per_frame_cap = if is_idr {
            // Allow modest IDR burst up to 1.8x average frame ceiling within the 1s cap.
            (avg_max.saturating_mul(9) / 5).min(window_cap)
        } else {
            // Inter frames stay tightly bounded at 1.25x average frame ceiling.
            (avg_max.saturating_mul(5) / 4).min(window_cap)
        };
        let evicted = if self.window_bits.len() >= self.fps as usize {
            self.window_bits.front().copied().unwrap_or(0)
        } else {
            0
        };
        let used_without_oldest = self.window_bits_sum.saturating_sub(evicted);
        let remaining_window = window_cap.saturating_sub(used_without_oldest);
        // Never allow any artificial floor to push the rolling 1-second window
        // above `window_cap`.
        let effective = if self.window_bits.len() + 1 >= self.fps as usize {
            per_frame_cap.min(remaining_window)
        } else {
            let slots_left = (self.fps as usize - self.window_bits.len()) as u64;
            let remaining_after_this = slots_left.saturating_sub(1);
            // Keep a minimal P-skip margin for the remaining slots of the
            // opening second when the window budget can afford it, without
            // ever raising the budget above `remaining_window`.
            let reserve_per_slot = avg_max.min(256);
            let max_spendable = remaining_window
                .saturating_sub(remaining_after_this.saturating_mul(reserve_per_slot));
            let fair_remaining = remaining_window / slots_left.max(1);
            let burst_fair = if is_idr {
                fair_remaining.saturating_mul(2).max(avg_max)
            } else {
                fair_remaining.saturating_mul(3) / 2
            };
            per_frame_cap
                .min(burst_fair)
                .min(max_spendable)
                .min(remaining_window)
        };
        Some(effective.min(remaining_window).min(window_cap))
    }

    /// Current trailing 1-second sliding-window bitrate in kbps (`bits_in_last_1s / 1000`).
    ///
    /// A 1-second window holds up to `fps` consecutive frames, so an initial IDR
    /// keyframe is measured against its true 1-second budget rather than extrapolated
    /// as if every frame in the second were an IDR keyframe.
    pub fn rolling_window_bitrate_kbps(&self) -> u32 {
        (self.window_bits_sum / 1000) as u32
    }

    /// Advance the two-pass plan cursor by one frame (used after capped Pass-2 frames).
    pub fn advance_two_pass_cursor(&mut self) {
        if let Some(plan) = self.two_pass_plan.get(self.two_pass_cursor) {
            self.planned_bits_so_far = self.planned_bits_so_far.saturating_add(plan.target_bits);
            self.two_pass_cursor += 1;
        }
    }

    pub fn update_after_frame(&mut self, frame_bits: u64) {
        self.update_after_frame_with_filler(frame_bits, 0);
    }

    pub fn update_after_frame_with_filler(&mut self, coded_bits: u64, filler_bits: u64) {
        let frame_bits = coded_bits.saturating_add(filler_bits);
        self.filler_bytes_emitted = self.filler_bytes_emitted.saturating_add(filler_bits / 8);
        self.next_qp_override = None;
        self.total_bits += frame_bits;
        self.total_frames += 1;

        let window_cap = self.window_frame_cap();
        self.peak_window_bits.push_back(frame_bits);
        self.peak_window_sum = self.peak_window_sum.saturating_add(frame_bits);
        while self.peak_window_bits.len() > window_cap {
            if let Some(old) = self.peak_window_bits.pop_front() {
                self.peak_window_sum = self.peak_window_sum.saturating_sub(old);
            }
        }
        // Track 1-second sliding bitrate window for all modes (enforces max_bitrate_kbps and peak telemetry).
        let win_cap = self.window_frames();
        self.window_bits.push_back(frame_bits);
        self.window_bits_sum = self.window_bits_sum.saturating_add(frame_bits);
        while self.window_bits.len() > win_cap {
            if let Some(old) = self.window_bits.pop_front() {
                self.window_bits_sum = self.window_bits_sum.saturating_sub(old);
            }
        }
        let window_1s_bits = self.bits_to_bps(self.window_bits_sum, win_cap as u64);
        if window_1s_bits > self.peak_1s_bits {
            self.peak_1s_bits = window_1s_bits;
        }
        let normalized_1s_bits = if !self.window_bits.is_empty() {
            self.bits_to_bps(self.window_bits_sum, self.window_bits.len() as u64)
        } else {
            0
        };
        let win_kbps = if self.window_bits.len() == win_cap {
            (window_1s_bits / 1000) as u32
        } else {
            (normalized_1s_bits / 1000) as u32
        };
        if win_kbps > self.peak_window_kbps {
            self.peak_window_kbps = win_kbps;
        }

        if matches!(self.mode, RateControlMode::Vbr2Pass) {
            self.advance_two_pass_cursor();
        } else if let Some(plan) = &self.two_pass_vbr_plan {
            if let Some(&planned) = plan.frame_target_bits.get(self.two_pass_cursor) {
                self.planned_bits_so_far = self.planned_bits_so_far.saturating_add(planned);
            }
            self.two_pass_cursor = self.two_pass_cursor.saturating_add(1);
        }

        if matches!(self.mode, RateControlMode::Cqp { .. } | RateControlMode::Lossless) {
            return;
        }
        // Enforce VBR/CRF `max_bitrate_kbps` ceiling via a 1-second peak leaky bucket.
        let mut max_rate_dqp = 0i32;
        if let Some(max_kbps) = self.max_bitrate_kbps.filter(|&m| m > 0) {
            let effective_max = if matches!(
                self.mode,
                RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. }
            ) {
                max_kbps
            } else {
                max_kbps.max(self.target_bitrate_kbps)
            };
            let max_frame_bits = (i64::from(effective_max) * 1000) / i64::from(self.fps);
            self.peak_vbv_bits = (self.peak_vbv_bits + frame_bits as i64 - max_frame_bits)
                .clamp(0, (i64::from(effective_max) * 1000).max(1));
            let peak_pct =
                (self.peak_vbv_bits * 100) / (i64::from(effective_max) * 1000).max(1);
            if frame_bits as i64 > max_frame_bits * 3 / 2 || peak_pct > 85 {
                max_rate_dqp = 3;
            } else if frame_bits as i64 > max_frame_bits || peak_pct > 65 {
                max_rate_dqp = 1;
            }
        }

        let peak_overshoot = self.max_bitrate_kbps.filter(|&m| m > 0).map_or(0.0, |max_kbps| {
            let window_secs = (self.peak_window_bits.len().max(1) as f64) / f64::from(self.fps.max(1));
            let max_window_bits = (f64::from(max_kbps) * 1000.0 * window_secs).max(1.0);
            let win_ratio = (self.peak_window_sum as f64) / max_window_bits;
            if self.peak_window_bits.len() >= window_cap && win_ratio > 0.92 {
                win_ratio.max(1.01)
            } else {
                0.0
            }
        });

        if let Some(crf_base) = self.crf_base() {
            let base_qp = crf_base
                .round()
                .clamp(f64::from(self.qp_min), f64::from(self.qp_max)) as i32;
            let avg_bits = (self.total_bits as f64) / (self.total_frames.max(1) as f64);
            let rel_complexity = (frame_bits as f64) / avg_bits.max(1.0);
            let perceptual_delta = if rel_complexity > 1.50 {
                2
            } else if rel_complexity > 1.20 {
                1
            } else if rel_complexity < 0.65 {
                -1
            } else {
                0
            };
            let mut desired = (base_qp + perceptual_delta)
                .clamp(i32::from(self.qp_min), i32::from(self.qp_max));
            if peak_overshoot > 1.0 {
                let bump = (6.0 * peak_overshoot.log2()).ceil().clamp(2.0, 10.0) as i32;
                desired = (i32::from(self.current_qp).max(desired) + bump)
                    .clamp(i32::from(self.qp_min), i32::from(self.qp_max));
            }
            self.current_qp = desired as u8;
            self.avg_qp_f64 = self.avg_qp_f64 * 0.90 + f64::from(self.current_qp) * 0.10;
            return;
        }

        // Wire accounting includes filler. Only coded bits drive the picture QP.
        self.update_vbv_with_rate_dqp(coded_bits, max_rate_dqp);
    }

    /// Advance VBV without accounting the frame or advancing its plan twice.
    pub fn update_vbv_only(&mut self, frame_bits: u64) {
        self.update_vbv_with_rate_dqp(frame_bits, 0);
    }

    fn update_vbv_with_rate_dqp(&mut self, frame_bits: u64, max_rate_dqp: i32) {
        if !matches!(self.mode, RateControlMode::Vbr | RateControlMode::Vbr2Pass | RateControlMode::Cbr) {
            return;
        }
        let win_kbps = self.rolling_window_bitrate_kbps();
        let normalized_1s_bits = if !self.window_bits.is_empty() {
            self.bits_to_bps(self.window_bits_sum, self.window_bits.len() as u64)
        } else {
            0
        };
        let default_target_bits = self.frame_budget_bits(self.target_bitrate_kbps) as i64;
        let target_frame_bits = self.next_frame_target_bits.take()
            .or_else(|| self.pass2_target_bits.map(|b| (b as i64).max(1)))
            .unwrap_or(default_target_bits);
        self.vbv_buffer_bits = (self.vbv_buffer_bits + frame_bits as i64 - target_frame_bits)
            .clamp(0, self.vbv_max_bits);

        // Enforce explicit VBR/CBR maximum bitrate peak window (`output.video_max_bitrate_kbps`).
        if let Some(max_kbps) = self.max_bitrate_kbps {
            let max_bits_sec = u64::from(max_kbps.max(1)) * 1000;
            let max_frame_bits = self.frame_budget_bits(max_kbps.max(1));
            if normalized_1s_bits > max_bits_sec || frame_bits > max_frame_bits.saturating_mul(2) {
                let excess_pct = normalized_1s_bits.saturating_mul(100) / max_bits_sec.max(1);
                let step = if excess_pct >= 140 {
                    4
                } else if excess_pct >= 115 {
                    3
                } else {
                    2
                };
                self.current_qp = self.current_qp.saturating_add(step).min(self.qp_max);
                self.avg_qp_f64 = self.avg_qp_f64.max(f64::from(self.current_qp) - 2.0);
                return;
            }
        }

        // Smooth ABR/VBR controller with anti-windup + max_bitrate_kbps ceiling enforcement.
        let fill_pct = (self.vbv_buffer_bits * 100) / self.vbv_max_bits.max(1);
        let ratio = (frame_bits as f64) / (target_frame_bits.max(1) as f64);
        let avg_ratio = if self.total_frames > 2 {
            let avg_b = (self.total_bits as f64) / (self.total_frames as f64);
            avg_b / (default_target_bits.max(1) as f64)
        } else {
            ratio
        };
        if ratio >= 0.30 && ratio <= 3.0 {
            self.avg_qp_f64 = self.avg_qp_f64 * 0.90 + f64::from(self.current_qp) * 0.10;
        }
        let cap_penalty = self.max_bitrate_qp_penalty();
        let mut dqp = 0i32;
        let mut unlock_upper = false;
        if let Some(max_kbps) = self.max_bitrate_kbps {
            if max_kbps > 0 && win_kbps > max_kbps {
                dqp = 3;
                unlock_upper = true;
            } else if max_kbps > 0 && win_kbps * 100 > max_kbps * 90 {
                dqp = 2;
                unlock_upper = true;
            }
        }
        if dqp == 0 && cap_penalty > 0 {
            dqp = cap_penalty.min(3);
            if cap_penalty >= 2 {
                unlock_upper = true;
            }
        } else if dqp == 0 {
            if matches!(self.mode, RateControlMode::Cbr) {
                if ratio > 1.25 || avg_ratio > 1.12 {
                    dqp = (5.0 * ratio.max(avg_ratio).log2()).ceil().clamp(2.0, 8.0) as i32;
                    unlock_upper = true;
                } else if fill_pct > 55 && (ratio > 1.02 || avg_ratio > 1.02) {
                    dqp = 1;
                } else if fill_pct < 25 && ratio < 0.80 && avg_ratio < 0.92 {
                    dqp = -2;
                } else if fill_pct < 45 && (ratio < 0.95 || avg_ratio < 0.94) {
                    dqp = -1;
                }
            } else if fill_pct > 92 && ratio > 1.50 {
                dqp = 2;
            } else if fill_pct > 62 && (ratio > 1.05 || avg_ratio > 1.04) {
                dqp = 1;
            } else if fill_pct < 20 && ratio < 0.72 && avg_ratio < 0.90 {
                dqp = -2;
            } else if fill_pct < 40 && (ratio < 0.92 || avg_ratio < 0.88) {
                dqp = -1;
            }
        }
        if max_rate_dqp > 0 {
            dqp = dqp.max(max_rate_dqp);
        }
        // Prevent QP decrease while trailing 1-second window sits above 75% of max_bitrate_kbps.
        if dqp < 0 {
            if let Some(max_kbps) = self.max_bitrate_kbps.filter(|&m| m > 0) {
                let max_win_bits = self.window_budget_bits(max_kbps);
                if self.window_bits_sum.saturating_mul(100) >= max_win_bits.saturating_mul(75) {
                    dqp = 0;
                }
            }
        }
        let mut soft_lo = ((self.avg_qp_f64 - 6.0).round() as i32).max(i32::from(self.qp_min));
        let mut soft_hi = if unlock_upper || cap_penalty >= 2 {
            i32::from(self.qp_max)
        } else {
            ((self.avg_qp_f64 + 8.0).round() as i32).min(i32::from(self.qp_max))
        };
        let window_cap = self.window_frame_cap();
        let peak_overshoot = self.max_bitrate_kbps.filter(|&m| m > 0).map_or(0.0, |max_kbps| {
            let window_secs = (self.peak_window_bits.len().max(1) as f64) / f64::from(self.fps.max(1));
            let max_window_bits = (f64::from(max_kbps) * 1000.0 * window_secs).max(1.0);
            let win_ratio = (self.peak_window_sum as f64) / max_window_bits;
            if self.peak_window_bits.len() >= window_cap && win_ratio > 0.92 {
                win_ratio.max(1.01)
            } else {
                0.0
            }
        });
        if peak_overshoot > 1.0 {
            let bump = (6.0 * peak_overshoot.log2()).ceil().clamp(2.0, 12.0) as i32;
            dqp = dqp.max(bump);
            soft_hi = i32::from(self.qp_max);
            soft_lo = i32::from(self.qp_min);
        }
        let next_qp = (i32::from(self.current_qp) + dqp).clamp(soft_lo, soft_hi);
        self.current_qp = next_qp as u8;
    }

    pub fn peak_window_bitrate_kbps(&self) -> u32 {
        if self.peak_window_bits.is_empty() {
            return 0;
        }
        let bits_per_sec =
            (self.peak_window_sum * u64::from(self.fps.max(1))) / (self.peak_window_bits.len() as u64);
        (bits_per_sec / 1000) as u32
    }

    pub fn average_bitrate_kbps(&self) -> u32 {
        if self.total_frames == 0 {
            return 0;
        }
        let bits_per_sec = self.bits_to_bps(self.total_bits, self.total_frames);
        (bits_per_sec / 1000) as u32
    }
}

/// Measure spatial + temporal luma complexity for two-pass VBR bit allocation.
pub fn estimate_yuv420p_frame_complexity(
    y: &[u8],
    prev_y: Option<&[u8]>,
    width: usize,
    height: usize,
) -> f64 {
    if width < 2 || height < 2 || y.len() < width * height {
        return 1.0;
    }
    let mut spatial = 0u64;
    let mut temporal = 0u64;
    let mut samples = 0u64;
    let step_y = (height / 64).max(1);
    let step_x = (width / 64).max(1);
    let mut row = 0usize;
    while row + 1 < height {
        let base = row * width;
        let below = (row + 1) * width;
        let mut col = 0usize;
        while col + 1 < width {
            let p = y[base + col];
            spatial += u64::from(p.abs_diff(y[base + col + 1]))
                + u64::from(p.abs_diff(y[below + col]));
            if let Some(prev) = prev_y.filter(|buf| buf.len() >= width * height) {
                temporal += u64::from(p.abs_diff(prev[base + col]));
            }
            samples += 1;
            col += step_x;
        }
        row += step_y;
    }
    let denom = samples.max(1) as f64;
    let s = (spatial as f64) / (2.0 * denom);
    let t = if prev_y.is_some() {
        (temporal as f64) / denom
    } else {
        s * 1.4
    };
    (s * 0.55 + t * 0.85).max(0.5)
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
        st.i4_modes[r0 * w4..r1 * w4].fill(2);
    }
}

/// Measured summary of a two-pass VBR H.264 encode (Pass 1 complexity/rate
/// analysis followed by VBV-clamped R-D bit allocation and Pass 2 encode).
#[derive(Debug, Clone)]
pub struct TwoPassVbrReport {
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub pass1_avg_kbps: u32,
    pub pass2_avg_kbps: u32,
    pub peak_1s_kbps: u32,
    pub frame_count: usize,
    pub planned_qps: Vec<u8>,
}

/// Per-frame complexity and bit-cost measurement captured during Pass 1 of
/// two-pass VBR encoding.
#[derive(Debug, Clone, Copy)]
pub struct TwoPassFrameStats {
    pub bits: f64,
    pub qp_used: u8,
    pub weight: f64,
    pub keyframe: bool,
}

/// Streaming two-pass VBR H.264 session shared by both offline batch export
/// (`RealH264Encoder::encode_two_pass_vbr`) and production container recording
/// (`ContainerMediaSink`).
pub struct TwoPassVbrSession {
    pass2_config: H264EncoderConfig,
    p1_enc: RealH264Encoder,
    stats: Vec<TwoPassFrameStats>,
}

impl TwoPassVbrSession {
    pub fn new(mut config: H264EncoderConfig) -> Self {
        let fps = config.fps.max(1);
        let target_kbps = config.bitrate_kbps.max(1);
        let max_kbps = config.max_bitrate_kbps.map(|m| m.max(target_kbps));
        config.vbr_two_pass = true;
        config.rate_control = RateControlMode::Vbr;
        config.max_bitrate_kbps = max_kbps;

        let mut p1_cfg = config.clone();
        let p1_qp = RateController::with_mode(
            target_kbps,
            max_kbps,
            fps,
            RateControlMode::Vbr,
            config.qp_min,
            config.qp_max,
        )
        .current_qp;
        p1_cfg.rate_control = RateControlMode::Cqp { qp: p1_qp };
        let p1_enc = RealH264Encoder::with_config(p1_cfg);
        Self {
            pass2_config: config,
            p1_enc,
            stats: Vec::new(),
        }
    }

    pub fn avcc_record(&self) -> Vec<u8> {
        self.p1_enc.avcc_record()
    }

    pub fn sps_nal(&self) -> &[u8] {
        self.p1_enc.sps_nal()
    }

    pub fn pps_nal(&self) -> &[u8] {
        self.p1_enc.pps_nal()
    }

    pub fn frame_count(&self) -> usize {
        self.stats.len()
    }

    /// Reset Pass 1 state cleanly for a new output segment while retaining the
    /// resolved two-pass target and maximum bitrate configuration.
    pub fn reset(&mut self) {
        let rebuilt = Self::new(self.pass2_config.clone());
        *self = rebuilt;
    }

    /// Execute Pass 1 analysis encode on one YUV420p frame and record its
    /// actual coded bit cost, spatial/temporal complexity weight, and IDR flag.
    pub fn analyze_frame(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> TwoPassFrameStats {
        let sp = self.p1_enc.compute_spatial_complexity(y).max(2.0);
        let tm = self.p1_enc.compute_temporal_mad(y);
        let is_first = self.stats.is_empty();
        let (cf, _) = self
            .p1_enc
            .encode_yuv420p(topo, y, u, v, pts_us, force_keyframe || is_first);
        let bits = (cf.avcc_sample.len() as u64 * 8).max(64) as f64;
        let weight = bits.powf(0.65) * (1.0 + (sp + tm) / 64.0).powf(0.25);
        let stat = TwoPassFrameStats {
            bits,
            qp_used: cf.qp_used,
            weight: weight.max(1.0),
            keyframe: cf.keyframe,
        };
        self.stats.push(stat);
        stat
    }

    /// Solve global complexity-weighted bit allocation with iterative 1-second
    /// VBV `max_bitrate_kbps` clamping and return `(p2_encoder, planned_qps, keyframes, pass1_avg_kbps)`.
    pub fn begin_pass2(&self) -> (RealH264Encoder, Vec<u8>, Vec<bool>, u32) {
        let fps = self.pass2_config.fps.max(1);
        let target_kbps = self.pass2_config.bitrate_kbps.max(1);
        let max_kbps = self.pass2_config.max_bitrate_kbps.map(|m| m.max(target_kbps));
        let p2_enc = RealH264Encoder::with_config(self.pass2_config.clone());
        if self.stats.is_empty() {
            return (p2_enc, Vec::new(), Vec::new(), 0);
        }

        let pass1_avg_kbps = self.p1_enc.rate_ctrl.average_bitrate_kbps();
        let n = self.stats.len();
        let total_target_bits =
            (f64::from(target_kbps) * 1000.0 * (n as f64)) / f64::from(fps);
        let weight_sum: f64 = self.stats.iter().map(|s| s.weight).sum::<f64>().max(1.0);
        let mut alloc_bits: Vec<f64> = self
            .stats
            .iter()
            .map(|s| (total_target_bits * (s.weight / weight_sum)).max(256.0))
            .collect();

        if let Some(cap_kbps) = max_kbps {
            let win_len = (fps as usize).max(1).min(n);
            let max_win_bits =
                f64::from(cap_kbps) * 1000.0 * (win_len as f64) / f64::from(fps);
            for _ in 0..8 {
                let mut adjusted = false;
                for start in 0..=n.saturating_sub(win_len) {
                    let end = start + win_len;
                    let sum: f64 = alloc_bits[start..end].iter().sum();
                    if sum > max_win_bits {
                        let scale = max_win_bits / sum;
                        for b in &mut alloc_bits[start..end] {
                            *b = (*b * scale).max(256.0);
                        }
                        adjusted = true;
                    }
                }
                if !adjusted {
                    break;
                }
            }
        }

        let qmin = self.pass2_config.qp_min.min(51);
        let qmax = self.pass2_config.qp_max.clamp(qmin, 51);
        let mut planned_qps = Vec::with_capacity(n);
        let mut keyframes = Vec::with_capacity(n);
        for (i, st) in self.stats.iter().enumerate() {
            let ratio = (st.bits / alloc_bits[i].max(1.0)).clamp(0.0625, 16.0);
            let delta = 6.0 * ratio.log2();
            let raw_qp = (f64::from(st.qp_used) + delta).round();
            planned_qps.push(raw_qp.clamp(f64::from(qmin), f64::from(qmax)) as u8);
            keyframes.push(st.keyframe);
        }
        (p2_enc, planned_qps, keyframes, pass1_avg_kbps)
    }

    pub fn build_report(
        &self,
        p2_enc: &RealH264Encoder,
        planned_qps: Vec<u8>,
        pass1_avg_kbps: u32,
    ) -> TwoPassVbrReport {
        TwoPassVbrReport {
            target_bitrate_kbps: self.pass2_config.bitrate_kbps.max(1),
            max_bitrate_kbps: self.pass2_config.max_bitrate_kbps,
            pass1_avg_kbps,
            pass2_avg_kbps: p2_enc.rate_ctrl.average_bitrate_kbps(),
            peak_1s_kbps: p2_enc.rate_ctrl.peak_1s_bitrate_kbps(),
            frame_count: planned_qps.len(),
            planned_qps,
        }
    }
}

pub struct RealH264Encoder {
    /// Display (cropped) picture size.
    pub width: usize,
    pub height: usize,
    /// Coded picture size: the display size rounded up to whole macroblocks.
    /// Every internal plane (input, reconstruction, references) uses it, so
    /// the encoder's references match a decoder's sample-for-sample even in
    /// the cropped edge macroblocks.
    coded_w: usize,
    coded_h: usize,
    /// Display-size copy of the reconstruction, built on demand when the
    /// coded size differs from the display size.
    recon_display: std::cell::OnceCell<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    pub fps: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub config: H264EncoderConfig,
    pub rate_ctrl: RateController,
    /// Optional per-frame planned QP injected by Pass-2 of two-pass VBR.
    planned_qp_override: Option<u8>,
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
    /// Motion vectors of the previous P picture (quarter-pel, per macroblock),
    /// used as co-located motion search candidates.
    prev_mvs: Vec<(i32, i32)>,
    /// Reused reconstruction buffers, so a picture does not allocate them again.
    next_recon_y: Vec<u8>,
    next_recon_u: Vec<u8>,
    next_recon_v: Vec<u8>,
    /// Cumulative two-pass analysis & encode statistics for multipass modes.
    multipass_stats: MultipassStats,
}

/// Snapshot of mutable encoder state enabling rollback when strict
/// `max_bitrate_kbps` enforcement must retry a frame at higher QP.
struct H264EncoderSnapshot {
    rate_ctrl: RateController,
    frame_num: u32,
    frame_count: u32,
    idr_pic_id: u32,
    frames_since_idr: u32,
    recon_y: Vec<u8>,
    recon_u: Vec<u8>,
    recon_v: Vec<u8>,
    prev_recon_y: Vec<u8>,
    prev_recon_u: Vec<u8>,
    prev_recon_v: Vec<u8>,
    has_ref: bool,
    has_prev_ref: bool,
    pictures_coded: u64,
    display_index: u64,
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

fn sps_hrd_params(config: &H264EncoderConfig) -> Option<(u64, u64, bool)> {
    if config.rate_control == RateControlMode::Cbr
        || config.max_bitrate_kbps.is_some()
        || config.vbv_buffer_size_kbps.is_some()
    {
        let is_cbr = config.rate_control == RateControlMode::Cbr;
        let rate_kbps = if is_cbr {
            config.bitrate_kbps.max(1)
        } else {
            config
                .max_bitrate_kbps
                .filter(|&m| m > 0)
                .unwrap_or(config.bitrate_kbps.max(1))
        };
        let rate_bps = u64::from(rate_kbps) * 1000;
        let cpb_bits = config
            .vbv_buffer_size_kbps
            .filter(|&b| b > 0)
            .map(|b| u64::from(b) * 1000)
            .unwrap_or(if is_cbr { rate_bps } else { rate_bps * 2 });
        Some((rate_bps, cpb_bits, is_cbr))
    } else {
        None
    }
}

// Keep the estimate and the actual CABAC partition identical, including
// partial macroblock rows and machines exposing just one usable core.
fn cabac_slices(topo: &ComputeTopology, mb_h: usize) -> usize {
    topo.active_workers(mb_h).min(mb_h / 8).max(1)
}

/// Copy the top-left `dw` x `dh` window of a plane with stride `sw`.
fn crop_plane_to(src: &[u8], sw: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(dw * dh);
    for row in 0..dh {
        out.extend_from_slice(&src[row * sw..row * sw + dw]);
    }
    out
}

/// Grow a `sw` x `sh` plane to `dw` x `dh` by replicating its right column
/// and bottom row. Short input is padded from what is present.
fn pad_plane_to(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![128u8; dw * dh];
    if sw == 0 || sh == 0 {
        return out;
    }
    let rows = sh.min(src.len() / sw);
    for row in 0..dh {
        let dst = &mut out[row * dw..row * dw + dw];
        if rows == 0 {
            break;
        }
        let sr = row.min(rows - 1);
        let line = &src[sr * sw..sr * sw + sw];
        dst[..sw].copy_from_slice(line);
        let edge = line[sw - 1];
        dst[sw..].fill(edge);
    }
    out
}

impl RealH264Encoder {
    /// Peak workspace for the single-reference VBR streaming path, including
    /// the caller's planar conversion. Reserve before constructing the encoder.
    pub fn streaming_working_bytes(
        config: &H264EncoderConfig,
        topo: &ComputeTopology,
    ) -> Result<u64, String> {
        let w = (config.width & !1).max(16);
        let h = (config.height & !1).max(16);
        let pixels = w.checked_mul(h).ok_or("H.264 picture size overflow")? as u128;
        let mb_h = h.div_ceil(16);
        let blocks = (w.div_ceil(16) * mb_h) as u128;
        let slices = cabac_slices(topo, mb_h) as u128;
        let yuv = pixels + pixels / 2;
        // Current, previous and next reconstructions, plus input YUV.
        let pictures = 4 * yuv;
        // HpelRef keeps four base planes, all interpolated phases and i16
        // horizontal filter intermediates even while coding the next IDR.
        let interpolation = pixels * (4 + HPEL_PHASE_PLANES.len() as u128 + size_of::<i16>() as u128)
            + 16 * size_of::<Vec<u8>>() as u128;
        // SliceScratch has 24 NZ flags, two MV arrays and four MB fields.
        // CabacSliceState adds 24 coded-block flags, 11 scalar fields and MVD.
        let motion = size_of::<(i32, i32)>() as u128;
        let per_slice = yuv + blocks * (24 + 2 * motion + 4 + 24 + 11 + motion)
            + (size_of::<SliceScratch>() + size_of::<(usize, usize)>()) as u128;
        let maps = blocks * (1 + size_of::<f64>() + size_of::<MbDeblockInfo>()) as u128
            + (mb_h * size_of::<f64>()) as u128;
        // The slices partition the coded data (unlike reconstruction). Allow
        // four bytes per transformed sample plus motion/syntax and headers,
        // including vector growth, escaping, retained NAL and assembled AVCC.
        let coded = blocks * (384 * 4 + 512) + slices * 2048;
        let bitstreams = 8 * coded;
        let windows = 2 * (u128::from(config.fps) + 1) * size_of::<u64>() as u128;
        u64::try_from(pictures + interpolation + slices * per_slice + maps + bitstreams + windows)
            .map_err(|_| "H.264 streaming workspace overflows memory accounting".into())
    }

    pub fn new(width: usize, height: usize, fps: u32, bitrate_kbps: u32) -> Self {
        Self::with_config(H264EncoderConfig::new(width, height, fps, bitrate_kbps))
    }

    pub fn with_config(mut config: H264EncoderConfig) -> Self {
        let w = (config.width & !1).max(16);
        let h = (config.height & !1).max(16);
        let (fps_num, fps_den) = config.resolved_frame_rate();
        let fps = rounded_fps(fps_num, fps_den);
        config.width = w;
        config.height = h;
        config.fps = fps;
        if config.frame_rate.is_some() {
            config.frame_rate = Some((fps_num, fps_den));
        }
        if config.rate_control == RateControlMode::Lossless {
            // ITU-T H.264 I_PCM CAVLC IDR guarantees bit-exact lossless YUV420p reconstruction
            // across all compliant decoders with zero quantization or deblocking distortion.
            config.use_cabac = false;
            config.b_frames = 0;
            config.keyframe_interval = 1;
            config.qp_min = 0;
        }
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let (pw, ph) = (mb_w * 16, mb_h * 16);
        let max_refs = config.max_ref_frames.clamp(1, 2);
        config.max_ref_frames = max_refs;
        if config.rate_control == RateControlMode::Lossless {
            // Mathematically lossless I_PCM uses CAVLC Baseline/Main/High syntax
            // with deblocking disabled so every decoded sample is bit-exact.
            config.use_cabac = false;
            config.qp_min = 0;
            config.b_frames = 0;
        }
        if !matches!(
            config.rate_control,
            RateControlMode::Vbr | RateControlMode::Vbr2Pass
        ) {
            config.multipass = MultipassMode::Single;
        }
        if let Some(max) = config.max_bitrate_kbps.filter(|&max| max > 0) {
            config.bitrate_kbps = config.bitrate_kbps.min(max);
        }
        // A picture that waits for a later picture is predicted from the
        // picture before it and from the picture after it, so the buffer the
        // sequence declares has to hold both of them.
        let sps_refs = if config.b_frames > 0 { 2 } else { max_refs };
        let hrd_params = sps_hrd_params(&config);
        let profile_idc = config.resolved_profile_idc();
        let sps_nal = build_sps_nal(
            w,
            h,
            mb_w,
            mb_h,
            fps_num,
            fps_den,
            profile_idc,
            config.use_cabac,
            sps_refs,
            config.color_primaries,
            config.transfer_characteristics,
            config.matrix_coefficients,
            config.full_range,
            hrd_params,
        );
        let pps_nal = build_pps_nal(profile_idc, config.use_cabac);
        let mut rate_ctrl = RateController::with_mode_vbv_and_rate(
            config.bitrate_kbps,
            config.max_bitrate_kbps,
            config.vbv_buffer_size_kbps,
            fps_num,
            fps_den,
            config.rate_control,
            config.qp_min,
            config.qp_max,
        );
        let keyframe_interval = if config.all_intra { 1 } else { config.keyframe_interval.max(1) };
        let total_mbs = (mb_w * mb_h) as u64;
        let min_p_bits = if config.use_cabac {
            160 + (total_mbs / 16)
        } else {
            128
        };
        let min_idr_bits = if config.use_cabac {
            200 + (total_mbs / 4)
        } else {
            160 + total_mbs.saturating_mul(7)
        };
        rate_ctrl.set_frame_reserve_bits(min_p_bits, min_idr_bits, keyframe_interval);
        // compute.threads: the configured thread count, or the measured core
        // count, with no ceiling. The picture geometry bounds it where it is
        // used.
        let mv_track_threads =
            crate::overrides::resolve_compute_threads(&crate::overrides::load_extra_settings())
                .value as usize;
        let multipass_mode = config.multipass;
        Self {
            width: w,
            height: h,
            coded_w: pw,
            coded_h: ph,
            recon_display: std::cell::OnceCell::new(),
            fps,
            fps_num,
            fps_den,
            config,
            rate_ctrl,
            planned_qp_override: None,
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
            recon_y: vec![128u8; pw * ph],
            recon_u: vec![128u8; (pw / 2) * (ph / 2)],
            recon_v: vec![128u8; (pw / 2) * (ph / 2)],
            prev_recon_y: vec![128u8; pw * ph],
            prev_recon_u: vec![128u8; (pw / 2) * (ph / 2)],
            prev_recon_v: vec![128u8; (pw / 2) * (ph / 2)],
            has_ref: false,
            has_prev_ref: false,
            pending_pictures: VecDeque::new(),
            pictures_seen: 0,
            pictures_coded: 0,
            display_index: 0,
            poc_base: 0,
            slice_scratch: Vec::new(),
            hpel_cache: HpelRef::new(),
            prev_mvs: Vec::new(),
            next_recon_y: Vec::new(),
            next_recon_u: Vec::new(),
            next_recon_v: Vec::new(),
            multipass_stats: MultipassStats {
                mode: multipass_mode,
                ..MultipassStats::default()
            },
        }
    }

    pub fn sps_nal(&self) -> &[u8] {
        &self.sps_nal
    }

    pub fn pps_nal(&self) -> &[u8] {
        &self.pps_nal
    }

    /// Exact rational frame rate `(numerator, denominator)` configured on this encoder.
    pub fn frame_rate(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den)
    }

    /// Configured GOP keyframe interval in pictures.
    pub fn keyframe_interval(&self) -> u32 {
        self.keyframe_interval
    }

    /// The reconstruction of the last coded picture at the display size.
    pub fn recon_planes(&self) -> (&[u8], &[u8], &[u8]) {
        if self.coded_w == self.width && self.coded_h == self.height {
            return (&self.recon_y, &self.recon_u, &self.recon_v);
        }
        let (y, u, v) = self.recon_display.get_or_init(|| {
            (
                crop_plane_to(&self.recon_y, self.coded_w, self.width, self.height),
                crop_plane_to(&self.recon_u, self.coded_w / 2, self.width / 2, self.height / 2),
                crop_plane_to(&self.recon_v, self.coded_w / 2, self.width / 2, self.height / 2),
            )
        });
        (y, u, v)
    }

    /// Whether display-size planes must be padded to the coded size.
    #[inline]
    fn needs_padding(&self, y: &[u8]) -> bool {
        (self.coded_w != self.width || self.coded_h != self.height)
            && y.len() != self.coded_w * self.coded_h
    }

    /// Pad display-size planes to the coded size by edge replication.
    fn pad_to_coded(&self, y: &[u8], u: &[u8], v: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            pad_plane_to(y, self.width, self.height, self.coded_w, self.coded_h),
            pad_plane_to(u, self.width / 2, self.height / 2, self.coded_w / 2, self.coded_h / 2),
            pad_plane_to(v, self.width / 2, self.height / 2, self.coded_w / 2, self.coded_h / 2),
        )
    }

    /// Pass 2 complexity-guided QP and bit-target override for the next picture.
    pub fn set_pass2_frame_hint(&mut self, qp: Option<u8>, target_bits: Option<u64>) {
        self.rate_ctrl.set_pass2_frame_hint(qp, target_bits);
    }

    pub fn set_next_qp_override(&mut self, qp: Option<u8>) {
        self.rate_ctrl.set_next_qp_override(qp);
    }

    pub fn set_frame_rate(&mut self, fps_num: u32, fps_den: u32) {
        self.rate_ctrl.set_frame_rate(fps_num, fps_den);
        if fps_num > 0 && fps_den > 0 {
            self.fps = self.rate_ctrl.fps;
            self.config.set_frame_rate(fps_num, fps_den);
            (self.fps_num, self.fps_den) = self.config.resolved_frame_rate();
            let sps_refs = if self.config.b_frames > 0 {
                2
            } else {
                self.config.max_ref_frames.clamp(1, 2)
            };
            self.sps_nal = build_sps_nal(
                self.width,
                self.height,
                self.mb_w,
                self.mb_h,
                fps_num,
                fps_den,
                self.config.resolved_profile_idc(),
                self.config.use_cabac,
                sps_refs,
                self.config.color_primaries,
                self.config.transfer_characteristics,
                self.config.matrix_coefficients,
                self.config.full_range,
                sps_hrd_params(&self.config),
            );
        }
    }

    /// Install a solved Pass-1 bit-allocation plan so Pass-2 encodes every frame
    /// against its globally solved target bitrate, max-bitrate VBV envelope, and keyframes.
    pub fn set_two_pass_plan(&mut self, plan: Vec<TwoPassFramePlan>) {
        self.rate_ctrl.set_two_pass_plan(plan);
    }

    /// Attach a globally solved 2-pass VBR plan for Pass-2 encoding.
    pub fn set_two_pass_vbr_plan(&mut self, plan: TwoPassVbrPlan) {
        self.rate_ctrl.set_two_pass_vbr_plan(plan);
    }

    pub fn rate_controller(&self) -> &RateController {
        &self.rate_ctrl
    }

    /// The exact slice QP chosen for the most recently encoded picture.
    pub fn last_encoded_qp(&self) -> u8 {
        self.rate_ctrl.last_selected_qp
    }

    /// Number of closed-loop QP re-encode retries triggered to satisfy a hard bitrate cap.
    pub fn reencode_passes(&self) -> u64 {
        self.rate_ctrl.reencode_passes
    }

    /// Cumulative ITU-T H.264 Filler Data NAL (`nal_unit_type = 12`) bytes emitted in CBR mode.
    pub fn filler_bytes_emitted(&self) -> u64 {
        self.rate_ctrl.filler_bytes_emitted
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

    /// Execute a genuine 2-pass VBR encode over a sequence of YUV420p frames:
    /// Pass 1 measures per-frame complexity and solves the global bit budget
    /// against `target_bitrate_kbps` and `max_bitrate_kbps`; Pass 2 encodes
    /// every frame with the solved rate plan.
    pub fn encode_two_pass_yuv420p(
        topo: &ComputeTopology,
        mut config: H264EncoderConfig,
        frames: &[(&[u8], &[u8], &[u8], u64)],
    ) -> (Vec<u8>, Vec<(CompressedFrame, ExecReceipt)>, Vec<TwoPassFramePlan>) {
        config.rate_control = RateControlMode::Vbr2Pass;
        let mut stats = Vec::with_capacity(frames.len());
        let mut prev_y: Option<&[u8]> = None;
        let mut frames_since_idr = 0u32;
        for (idx, &(y, _, _, pts_us)) in frames.iter().enumerate() {
            let s = analyze_frame_pass1(
                y,
                prev_y,
                config.width,
                config.height,
                idx as u64,
                pts_us,
                idx == 0,
                frames_since_idr,
                config.keyframe_interval,
                false,
            );
            frames_since_idr = if s.is_keyframe { 1 } else { frames_since_idr + 1 };
            stats.push(s);
            prev_y = Some(y);
        }
        let plan = solve_two_pass_plan(
            &stats,
            f64::from(config.fps.max(1)),
            config.bitrate_kbps,
            config.max_bitrate_kbps,
            None,
            config.qp_min,
            config.qp_max,
        );
        let mut encoder = Self::with_config(config);
        encoder.set_two_pass_plan(plan.clone());
        let avcc = encoder.avcc_record();
        let mut out = Vec::with_capacity(frames.len());
        for (idx, &(y, u, v, pts_us)) in frames.iter().enumerate() {
            let force_idr = stats.get(idx).is_some_and(|s| s.is_keyframe);
            out.push(encoder.encode_yuv420p(topo, y, u, v, pts_us, force_idr));
        }
        (avcc, out, plan)
    }

    /// Fast 4x4-strided spatial standard deviation for perceptual CRF adaptation.
    #[allow(dead_code)]
    fn compute_spatial_std(&self, y: &[u8]) -> f64 {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut cnt = 0u64;
        let mut py = 0usize;
        while py < self.coded_h {
            let row_off = py * self.coded_w;
            let mut px = 0usize;
            while px < self.coded_w {
                let v = f64::from(y[row_off + px]);
                sum += v;
                sum_sq += v * v;
                cnt += 1;
                px += 4;
            }
            py += 4;
        }
        let n = cnt.max(1) as f64;
        let mean = sum / n;
        (sum_sq / n - mean * mean).max(0.0).sqrt()
    }

    /// Fast 4x4-strided temporal luma MAD between current frame and last reference for
    /// scene-cut IDR detection and MB-tree / lookahead complexity QP weighting.
    fn compute_temporal_mad(&self, y: &[u8]) -> f64 {
        if self.needs_padding(y) {
            let py = pad_plane_to(y, self.width, self.height, self.coded_w, self.coded_h);
            return self.compute_temporal_mad(&py);
        }
        if !self.has_ref || self.recon_y.len() != y.len() {
            return 0.0;
        }
        let mut sum = 0u64;
        let mut cnt = 0u64;
        let mut py = 0usize;
        while py < self.coded_h {
            let row_off = py * self.coded_w;
            let mut px = 0usize;
            while px < self.coded_w {
                sum += u64::from(y[row_off + px].abs_diff(self.recon_y[row_off + px]));
                cnt += 1;
                px += 4;
            }
            py += 4;
        }
        (sum as f64) / (cnt.max(1) as f64)
    }

    /// Fast 4x4-strided spatial gradient/variance complexity measure for
    /// real perceptual CRF modulation and 2-pass VBR bit allocation.
    #[allow(dead_code)]
    fn compute_spatial_complexity(&self, y: &[u8]) -> f64 {
        if self.needs_padding(y) {
            let py = pad_plane_to(y, self.width, self.height, self.coded_w, self.coded_h);
            return self.compute_spatial_complexity(&py);
        }
        if y.len() < self.coded_w * self.coded_h || self.coded_w < 8 || self.coded_h < 8 {
            return 18.0;
        }
        let mut grad_sum = 0u64;
        let mut cnt = 0u64;
        let mut py = 0usize;
        while py + 4 < self.coded_h {
            let row0 = py * self.coded_w;
            let row1 = (py + 4) * self.coded_w;
            let mut px = 0usize;
            while px + 4 < self.coded_w {
                let c = y[row0 + px];
                let r = y[row0 + px + 4];
                let d = y[row1 + px];
                grad_sum += u64::from(c.abs_diff(r)) + u64::from(c.abs_diff(d));
                cnt += 2;
                px += 4;
            }
            py += 4;
        }
        (grad_sum as f64) / (cnt.max(1) as f64)
    }

    /// Resolve effective slice QP: honors an explicit Pass-2 planned QP (with
    /// closed-loop VBV max-bitrate overflow protection) or invokes the active
    /// VBR/CBR/CRF/CQP rate controller with measured spatial & temporal complexity.
    fn resolve_slice_qp(&mut self, y: &[u8], is_idr: bool) -> u8 {
        if let Some(planned) = self.planned_qp_override {
            let mut qp = planned.clamp(self.rate_ctrl.qp_min, self.rate_ctrl.qp_max);
            if let Some(max_kbps) = self.rate_ctrl.max_bitrate_kbps.filter(|&m| m > 0) {
                let max_window_bits = u64::from(max_kbps) * 1000;
                if self.rate_ctrl.window_bits_sum > (max_window_bits * 90) / 100 {
                    let over = (self.rate_ctrl.window_bits_sum as f64) / (max_window_bits as f64);
                    let boost = ((over - 0.85) * 20.0).ceil().clamp(1.0, 12.0) as u8;
                    qp = qp.saturating_add(boost).min(self.rate_ctrl.qp_max);
                }
            }
            self.rate_ctrl.last_selected_qp = qp;
            return qp;
        }
        let spatial_c = measure_spatial_complexity(y, self.coded_w, self.coded_h, 2);
        let temporal_mad = self.compute_temporal_mad(y);
        self.rate_ctrl
            .select_qp_for_picture(is_idr, spatial_c, temporal_mad)
    }

    pub fn multipass_stats(&self) -> &MultipassStats {
        &self.multipass_stats
    }

    /// Execute a real complete-source two-pass VBR encode from pre-collected Pass-1
    /// statistics and a frame iterator yielding every frame of the source in order.
    pub fn encode_pass2_from_stats<F>(
        &mut self,
        topo: &ComputeTopology,
        mode: MultipassMode,
        pass1_dims: (usize, usize),
        mut p1_stats: Vec<Pass1FrameStats>,
        mut next_frame: F,
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String>
    where
        F: FnMut(usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, u64, bool, bool), String>,
    {
        if p1_stats.is_empty() {
            return Ok(Vec::new());
        }
        if !matches!(
            self.rate_ctrl.mode,
            RateControlMode::Vbr | RateControlMode::Vbr2Pass
        ) {
            return Err(format!(
                "Two-pass VBR encoding is only valid for VBR rate-control modes, not {:?}",
                self.rate_ctrl.mode
            ));
        }
        self.multipass_stats.mode = mode;
        self.multipass_stats.pass1_width = pass1_dims.0;
        self.multipass_stats.pass1_height = pass1_dims.1;
        self.multipass_stats.pass1_frames += p1_stats.len() as u64;
        self.multipass_stats.total_pass1_complexity +=
            p1_stats.iter().map(|s| s.complexity).sum::<f64>();

        let plan_clamps = plan_pass2_allocation(
            &mut p1_stats,
            self.config.bitrate_kbps,
            self.config.max_bitrate_kbps,
            self.fps.max(1),
            self.rate_ctrl.qp_min,
            self.rate_ctrl.qp_max,
            self.rate_ctrl.current_qp,
        );
        self.multipass_stats.max_bitrate_clamps += plan_clamps;

        let mut out = Vec::with_capacity(p1_stats.len());
        for (idx, stat) in p1_stats.iter().enumerate() {
            let (y, u, v, pts_us, force_kf, is_duplicate) = next_frame(idx)?;
            self.multipass_stats.pass2_target_bits += stat.target_bits;

            if is_duplicate && self.has_ref {
                let dup = self.try_encode_duplicate_frame(pts_us)?.ok_or("Missing reference picture")?;
                let bits = (dup.avcc_sample.len() as u64) * 8;
                self.multipass_stats.pass2_frames += 1;
                self.multipass_stats.pass2_actual_bits += bits;
                self.multipass_stats.frame_qps.push(dup.qp_used);
                self.multipass_stats.peak_window_bitrate_kbps = self
                    .multipass_stats
                    .peak_window_bitrate_kbps
                    .max(self.rate_ctrl.rolling_window_bitrate_kbps());
                let receipt = ExecReceipt {
                    operation: "h264_duplicate_frame".to_string(),
                    device_id: "cpu:0".to_string(),
                    engine: "owned-h264-pskip".to_string(),
                    threads: 1,
                    bytes_processed: dup.raw_yuv_bytes as u64,
                    host_device_transfers: 0,
                    fallback_used: false,
                    fallback_reason: None,
                    elapsed_us: 0,
                };
                out.push((dup, receipt));
                continue;
            }

            let (compressed, receipt) = self.try_encode_yuv420p_with_qp(
                topo, &y, &u, &v, pts_us, force_kf || stat.keyframe, Some(stat.planned_qp),
            )?;
            let actual_bits = (compressed.avcc_sample.len() as u64) * 8;
            self.multipass_stats.pass2_frames += 1;
            self.multipass_stats.pass2_actual_bits += actual_bits;
            self.multipass_stats.frame_qps.push(compressed.qp_used);
            out.push((compressed, receipt));
        }
        Ok(out)
    }

    /// Execute a real complete-source two-pass VBR encode over all frames of a sequence.
    ///
    /// Pass 1 analyzes spatial complexity, temporal motion, and scene cuts across
    /// the entire sequence at either quarter resolution (`MultipassMode::QuarterRes`)
    /// or full resolution (`MultipassMode::FullRes`), then solves a global power-law
    /// water-filling bit-allocation curve bounded by `bitrate_kbps` and
    /// `max_bitrate_kbps`. Pass 2 encodes every frame using its Pass-1-planned QP
    /// and enforces the configured peak bitrate ceiling across both keyframes and
    /// inter frames, returning `Err` truthfully if a frame cannot satisfy the
    /// configured peak ceiling.
    pub fn encode_two_pass_sequence(
        &mut self,
        topo: &ComputeTopology,
        frames: &[(&[u8], &[u8], &[u8], u64, bool)],
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut analyzer = Pass1Analyzer::new(self.width, self.height, self.config.multipass);
        for &(y, _u, _v, pts_us, force_kf) in frames {
            analyzer.push_luma(y, pts_us, force_kf);
        }
        let mode = analyzer.mode();
        let dims = analyzer.pass1_dimensions();
        let stats = analyzer.into_stats();
        self.encode_pass2_from_stats(topo, mode, dims, stats, |idx| {
            let (y, u, v, pts_us, force_kf) = frames[idx];
            Ok((y.to_vec(), u.to_vec(), v.to_vec(), pts_us, force_kf, false))
        })
    }

    /// Compatibility alias forwarding to [`Self::encode_two_pass_sequence`].
    pub fn encode_two_pass_window(
        &mut self,
        topo: &ComputeTopology,
        frames: &[(&[u8], &[u8], &[u8], u64, bool)],
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String> {
        self.encode_two_pass_sequence(topo, frames)
    }

    /// Encode one mathematically lossless H.264 IDR frame using ITU-T H.264 §7.3.5
    /// `I_PCM` macroblocks (raw 256 Y + 64 Cb + 64 Cr bytes per 16x16 MB, CAVLC,
    /// deblocking disabled) so decoding recovers every pixel bit-for-bit (`MSE = 0`).
    fn encode_lossless_ipcm_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let w = self.coded_w;
        let h = self.coded_h;
        let cw = w / 2;
        let ch = h / 2;
        let raw_yuv_bytes = w * h + cw * ch * 2;
        let mut bw = BitWriter::new();
        self.frame_num = 0;
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num
        bw.write_ue(self.idr_pic_id % 65535); // idr_pic_id
        bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(-26); // slice_qp_delta -> slice_qp = 0
        bw.write_ue(1); // disable_deblocking_filter_idc = 1 (disabled for bit-exact I_PCM)

        let mut next_recon_y = vec![0u8; w * h];
        let mut next_recon_u = vec![0u8; cw * ch];
        let mut next_recon_v = vec![0u8; cw * ch];
        let total_mbs = self.mb_w * self.mb_h;

        for mby in 0..self.mb_h {
            for mbx in 0..self.mb_w {
                bw.write_ue(25); // mb_type = 25 (I_PCM in I-slice)
                bw.write_byte_align_zero_bits();
                for dy in 0..16 {
                    let py = mby * 16 + dy;
                    let sy = py.min(h - 1);
                    for dx in 0..16 {
                        let px = mbx * 16 + dx;
                        let sx = px.min(w - 1);
                        let sample = y[sy * w + sx];
                        bw.write_bits(u32::from(sample), 8);
                        if py < h && px < w {
                            next_recon_y[py * w + px] = sample;
                        }
                    }
                }
                for dy in 0..8 {
                    let py = mby * 8 + dy;
                    let sy = py.min(ch - 1);
                    for dx in 0..8 {
                        let px = mbx * 8 + dx;
                        let sx = px.min(cw - 1);
                        let sample = u[sy * cw + sx];
                        bw.write_bits(u32::from(sample), 8);
                        if py < ch && px < cw {
                            next_recon_u[py * cw + px] = sample;
                        }
                    }
                }
                for dy in 0..8 {
                    let py = mby * 8 + dy;
                    let sy = py.min(ch - 1);
                    for dx in 0..8 {
                        let px = mbx * 8 + dx;
                        let sx = px.min(cw - 1);
                        let sample = v[sy * cw + sx];
                        bw.write_bits(u32::from(sample), 8);
                        if py < ch && px < cw {
                            next_recon_v[py * cw + px] = sample;
                        }
                    }
                }
            }
        }
        bw.write_rbsp_trailing_bits();
        self.idr_pic_id = self.idr_pic_id.wrapping_add(1);

        let nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);

        self.recon_y = next_recon_y;
        self.recon_u = next_recon_u;
        self.recon_v = next_recon_v;
        self.has_ref = true;
        self.has_prev_ref = false;
        self.frame_num = 1;
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = 1;
        self.poc_base = self.display_index;
        self.rate_ctrl.update_after_frame((avcc_sample.len() as u64) * 8);
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        let receipt = ExecReceipt {
            operation: "h264_lossless_ipcm_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-ipcm-lossless".to_string(),
            threads: 1,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };
        (
            CompressedFrame {
                avcc_sample,
                keyframe: true,
                qp_used: 0,
                pts_us,
                skipped_macroblocks: 0,
                intra_macroblocks: total_mbs,
                inter_macroblocks: 0,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }

    /// Supply a one-shot slice QP override for the next coded picture (used by
    /// Pass 2 of real two-pass VBR).
    pub fn set_next_frame_qp_override(&mut self, qp: Option<u8>) {
        self.rate_ctrl.set_next_qp_override(qp);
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
        match self.encode_yuv420p_inner(topo, y, u, v, pts_us, force_keyframe, false) {
            Ok(res) => res,
            Err(_) => unreachable!("non-strict H.264 path returns smallest compliant frame"),
        }
    }

    /// Encode one YUV420p picture with an optional explicit planned QP
    /// (used by Pass 2 of genuine two-pass VBR rate control).
    pub fn encode_yuv420p_with_planned_qp(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
        planned_qp: Option<u8>,
    ) -> (CompressedFrame, ExecReceipt) {
        let prev_planned = self.planned_qp_override;
        self.planned_qp_override = planned_qp;
        let res = self.encode_yuv420p(topo, y, u, v, pts_us, force_keyframe);
        self.planned_qp_override = prev_planned;
        res
    }

    /// Two-Pass VBR H.264 encoding with target and
    /// maximum bitrate control:
    /// - **Pass 1**: encodes the clip at a neutral reference QP to measure real
    ///   per-frame spatial/temporal complexity and actual coded bit costs.
    /// - **Global Allocation & VBV Clamp**: distributes the total target bit
    ///   budget across frames proportional to complexity, iteratively clamps
    ///   every 1-second sliding window to `max_bitrate_kbps`, and solves exact
    ///   per-frame QPs via the R-D log-slope model (`qp_i = qp1 + 6 * log2(b1 / target)`).
    /// - **Pass 2**: encodes every frame using its planned QP with closed-loop
    ///   VBV overflow guard and returns `(avcc_record, pass2_frames, report)`.
    pub fn encode_two_pass_vbr(
        config: H264EncoderConfig,
        topo: &ComputeTopology,
        frames: &[(&[u8], &[u8], &[u8], u64)],
    ) -> (Vec<u8>, Vec<CompressedFrame>, TwoPassVbrReport) {
        let mut session = TwoPassVbrSession::new(config);
        for (idx, &(y, u, v, pts_us)) in frames.iter().enumerate() {
            session.analyze_frame(topo, y, u, v, pts_us, idx == 0);
        }
        let (mut p2_enc, planned_qps, keyframes, pass1_avg_kbps) = session.begin_pass2();
        let avcc = p2_enc.avcc_record();
        let mut out_frames = Vec::with_capacity(frames.len());
        for (idx, &(y, u, v, pts_us)) in frames.iter().enumerate() {
            let (cf, _) = p2_enc.encode_yuv420p_with_planned_qp(
                topo,
                y,
                u,
                v,
                pts_us,
                keyframes[idx],
                Some(planned_qps[idx]),
            );
            out_frames.push(cf);
        }
        let report = session.build_report(&p2_enc, planned_qps, pass1_avg_kbps);
        (avcc, out_frames, report)
    }

    /// Encode one planar YUV420p frame while strictly enforcing any configured
    /// `max_bitrate_kbps` 1-second sliding-window ceiling before committing the
    /// frame. Retries via QP bisection up to QP 51, then P-skip (for inter
    /// frames) or spec-compliant zero-residual DC-predicted IDR (for IDR
    /// frames), and returns an explicit error if the requested ceiling is
    /// physically below the minimum spec-compliant bitstream size.
    pub fn encode_yuv420p_checked(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        self.encode_yuv420p_inner(topo, y, u, v, pts_us, force_keyframe, true)
    }

    /// Fallible encoding path for callers with a configured hard bitrate limit.
    pub fn try_encode_yuv420p(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        self.encode_yuv420p_checked(topo, y, u, v, pts_us, force_keyframe)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_yuv420p_with_qp(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
        qp_override: Option<u8>,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        self.rate_ctrl.set_next_qp_override(qp_override);
        self.encode_yuv420p_checked(topo, y, u, v, pts_us, force_keyframe)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_yuv420p_with_qp(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
        qp_override: Option<u8>,
    ) -> (CompressedFrame, ExecReceipt) {
        self.try_encode_yuv420p_with_qp(topo, y, u, v, pts_us, force_keyframe, qp_override)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    fn encode_yuv420p_inner(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
        refuse_impossible_ceiling: bool,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        if self.needs_padding(y) {
            let (py, pu, pv) = self.pad_to_coded(y, u, v);
            return self.encode_yuv420p_inner(
                topo,
                &py,
                &pu,
                &pv,
                pts_us,
                force_keyframe,
                refuse_impossible_ceiling,
            );
        }
        self.recon_display.take();
        if self.config.rate_control == RateControlMode::Lossless {
            return Ok(self.encode_lossless_ipcm_idr(y, u, v, pts_us));
        }
        let is_idr = self.picture_is_idr(y, force_keyframe);
        let all_intra = self.keyframe_interval <= 1;
        let Some(frame_cap) = self.rate_ctrl.strict_frame_bit_ceiling(is_idr, all_intra) else {
            return self.encode_picture_slice(
                topo,
                y,
                u,
                v,
                pts_us,
                PictureKind::Anchor,
                is_idr,
            );
        };
        let hard_rem = self
            .rate_ctrl
            .strict_remaining_window_bits()
            .unwrap_or(frame_cap);
        let max_kbps = self.rate_ctrl.strict_max_bitrate_kbps().unwrap_or(0);

        let snap = self.snapshot_encode_state();
        let snap_reencode_passes = snap.rate_ctrl.reencode_passes;
        let initial_qp = self.rate_ctrl.select_qp(is_idr);
        let first = self.encode_picture_slice(
            topo,
            y,
            u,
            v,
            pts_us,
            PictureKind::Anchor,
            is_idr,
        )?;
        let mut total_reencode_passes = self.rate_ctrl.reencode_passes;
        if (first.0.avcc_sample.len() as u64) * 8 <= frame_cap {
            return Ok(first);
        }

        // First attempt exceeded strict frame ceiling: restore encoder state
        // and binary-search QP in [initial_qp + 1 ..= 51] for the lowest QP
        // that fits within `frame_cap`.
        let mut best_fit: Option<(CompressedFrame, ExecReceipt, H264EncoderSnapshot)> = None;
        if initial_qp < 51 {
            let mut lo = initial_qp.saturating_add(1).min(51);
            let mut hi = 51u8;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                self.restore_encode_state(&snap);
                self.rate_ctrl.set_next_qp_override(Some(mid));
                let cand = self.encode_picture_slice(
                    topo,
                    y,
                    u,
                    v,
                    pts_us,
                    PictureKind::Anchor,
                    is_idr,
                )?;
                let inner_extra = self
                    .rate_ctrl
                    .reencode_passes
                    .saturating_sub(snap_reencode_passes);
                total_reencode_passes = total_reencode_passes
                    .saturating_add(1)
                    .saturating_add(inner_extra);
                let bits = (cand.0.avcc_sample.len() as u64) * 8;
                if bits <= frame_cap {
                    best_fit = Some((cand.0, cand.1, self.snapshot_encode_state()));
                    if mid == lo {
                        break;
                    }
                    hi = mid - 1;
                } else {
                    if mid == 51 {
                        break;
                    }
                    lo = mid + 1;
                }
            }
        }
        if let Some((cf, rc, best_snap)) = best_fit {
            self.restore_encode_state(&best_snap);
            self.rate_ctrl.reencode_passes = total_reencode_passes;
            return Ok((cf, rc));
        }

        // Even QP 51 exceeded `frame_cap`. Fall back to the minimal compliant
        // bitstream representation: all-P_Skip for P-frames, or zero-residual
        // Intra_16x16 DC IDR at QP 51 for IDR frames.
        let fallback = if !is_idr && snap.has_ref {
            self.restore_encode_state(&snap);
            self.rate_ctrl.set_next_qp_override(Some(51));
            let dup = self
                .encode_duplicate_frame(pts_us)
                .expect("has_ref guarantees duplicate frame");
            let receipt = ExecReceipt {
                operation: "h264_strict_ceiling_pskip".to_string(),
                device_id: "cpu:0".to_string(),
                engine: "owned-h264-strict-ceiling".to_string(),
                threads: 1,
                bytes_processed: (y.len() + u.len() + v.len()) as u64,
                host_device_transfers: 0,
                fallback_used: false,
                fallback_reason: None,
                elapsed_us: 0,
            };
            (dup, receipt)
        } else {
            self.restore_encode_state(&snap);
            self.encode_zero_residual_idr(y, u, v, pts_us)
        };
        total_reencode_passes = total_reencode_passes.saturating_add(1);
        self.rate_ctrl.reencode_passes = total_reencode_passes;

        let fb_bits = (fallback.0.avcc_sample.len() as u64) * 8;
        if refuse_impossible_ceiling && fb_bits > hard_rem {
            self.restore_encode_state(&snap);
            return Err(format!(
                "Requested max_bitrate_kbps ({max_kbps} kbps) cannot be satisfied for {}x{} H.264: minimum spec-compliant frame size ({fb_bits} bits) exceeds strict 1-second ceiling ({hard_rem} bits remaining)",
                self.coded_w, self.coded_h
            ));
        }
        Ok(fallback)
    }

    fn snapshot_encode_state(&self) -> H264EncoderSnapshot {
        H264EncoderSnapshot {
            rate_ctrl: self.rate_ctrl.clone(),
            frame_num: self.frame_num,
            frame_count: self.frame_count,
            idr_pic_id: self.idr_pic_id,
            frames_since_idr: self.frames_since_idr,
            recon_y: self.recon_y.clone(),
            recon_u: self.recon_u.clone(),
            recon_v: self.recon_v.clone(),
            prev_recon_y: self.prev_recon_y.clone(),
            prev_recon_u: self.prev_recon_u.clone(),
            prev_recon_v: self.prev_recon_v.clone(),
            has_ref: self.has_ref,
            has_prev_ref: self.has_prev_ref,
            pictures_coded: self.pictures_coded,
            display_index: self.display_index,
            poc_base: self.poc_base,
        }
    }

    fn restore_encode_state(&mut self, snap: &H264EncoderSnapshot) {
        self.rate_ctrl = snap.rate_ctrl.clone();
        self.frame_num = snap.frame_num;
        self.frame_count = snap.frame_count;
        self.idr_pic_id = snap.idr_pic_id;
        self.frames_since_idr = snap.frames_since_idr;
        self.recon_y.copy_from_slice(&snap.recon_y);
        self.recon_u.copy_from_slice(&snap.recon_u);
        self.recon_v.copy_from_slice(&snap.recon_v);
        self.prev_recon_y.copy_from_slice(&snap.prev_recon_y);
        self.prev_recon_u.copy_from_slice(&snap.prev_recon_u);
        self.prev_recon_v.copy_from_slice(&snap.prev_recon_v);
        self.has_ref = snap.has_ref;
        self.has_prev_ref = snap.has_prev_ref;
        self.pictures_coded = snap.pictures_coded;
        self.display_index = snap.display_index;
        self.poc_base = snap.poc_base;
        self.recon_display.take();
    }

    /// Encode a minimal ITU-T H.264 spec-compliant Intra_16x16 DC-only IDR slice
    /// at QP 51 with zero coded residuals (`cbp_luma = 0`, `cbp_chroma = 0`) for
    /// strict peak-bitrate ceiling enforcement when standard QP 51 still overshoots.
    fn encode_zero_residual_idr(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let qp = 51u8;
        let qp_delta = i32::from(qp) - 26;
        let w = self.coded_w;
        let h = self.coded_h;
        let cw = w / 2;
        let ch = h / 2;
        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let total_mbs = mb_w * mb_h;
        let raw_yuv_bytes = y.len() + u.len() + v.len();

        let mut next_recon_y = vec![128u8; w * h];
        let mut next_recon_u = vec![128u8; cw * ch];
        let mut next_recon_v = vec![128u8; cw * ch];

        self.frame_num = 0;
        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num
        bw.write_ue(self.idr_pic_id % 65535); // idr_pic_id
        bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(qp_delta); // slice_qp_delta
        bw.write_ue(1); // disable_deblocking_filter_idc = 1 (disabled; no offsets)

        let zero_dc = [0i32; 16];
        if self.config.use_cabac {
            bw.write_cabac_align_one_bits();
            let mut cabac = CabacEncoder::new();
            let mut ctx = init_cabac_contexts(CabacSliceType::I, qp);
            let mut st = CabacSliceState::new(mb_w, mb_h);
            for mby in 0..mb_h {
                for mbx in 0..mb_w {
                    let bx = mbx * 16;
                    let by = mby * 16;
                    let dc_y = {
                        let mut sum = 0u32;
                        let mut cnt = 0u32;
                        if mby > 0 {
                            for dx in 0..16 {
                                sum += u32::from(next_recon_y[(by - 1) * w + (bx + dx).min(w - 1)]);
                                cnt += 1;
                            }
                        }
                        if mbx > 0 {
                            for dy in 0..16 {
                                sum += u32::from(next_recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
                                cnt += 1;
                            }
                        }
                        if cnt > 0 { ((sum + cnt / 2) / cnt) as u8 } else { 128u8 }
                    };
                    for dy in 0..16 {
                        let py = (by + dy).min(h - 1);
                        for dx in 0..16 {
                            let px = (bx + dx).min(w - 1);
                            next_recon_y[py * w + px] = dc_y;
                        }
                    }
                    let pred_u = predict_chroma_dc_8x8(&next_recon_u, cw, ch, mbx, mby, mby > 0);
                    let pred_v = predict_chroma_dc_8x8(&next_recon_v, cw, ch, mbx, mby, mby > 0);
                    let cbx = mbx * 8;
                    let cby = mby * 8;
                    for dy in 0..8 {
                        let py = (cby + dy).min(ch - 1);
                        for dx in 0..8 {
                            let px = (cbx + dx).min(cw - 1);
                            next_recon_u[py * cw + px] = pred_u[dy * 8 + dx];
                            next_recon_v[py * cw + px] = pred_v[dy * 8 + dx];
                        }
                    }

                    let idx = st.mb_idx(mbx, mby);
                    let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
                    let top_not_i4 = mby > 0 && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
                    cabac.encode_mb_type_i_16x16(&mut ctx, left_not_i4, top_not_i4, 2, false, 0);
                    let left_cz = mbx > 0
                        && st.mb_is_intra[st.mb_idx(mbx - 1, mby)]
                        && st.mb_chroma_mode_nz[st.mb_idx(mbx - 1, mby)];
                    let top_cz = mby > 0
                        && st.mb_is_intra[st.mb_idx(mbx, mby - 1)]
                        && st.mb_chroma_mode_nz[st.mb_idx(mbx, mby - 1)];
                    cabac.encode_intra_chroma_pred_mode(&mut ctx, left_cz, top_cz, 0);
                    st.mb_chroma_mode_nz[idx] = false;
                    cabac.encode_mb_qp_delta(&mut ctx, st.prev_qp_delta_nz, 0);
                    st.prev_qp_delta_nz = false;
                    st.mb_skipped[idx] = false;
                    st.mb_is_i4x4[idx] = false;
                    st.mb_is_intra[idx] = true;
                    st.mb_cbp_luma[idx] = 0;
                    st.mb_cbp_chroma[idx] = 0;
                    let (ca, cb) = st.cbf_cond_mb(&st.cbf_luma_dc, mbx, mby, true);
                    let dc_cbf = cabac.encode_residual_block(&mut ctx, 0, &zero_dc, ca, cb);
                    st.cbf_luma_dc[idx] = u8::from(dc_cbf);
                    let is_last = mby * mb_w + mbx + 1 == total_mbs;
                    cabac.encode_terminate(u8::from(is_last));
                }
            }
            for byte in cabac.into_bytes() {
                bw.write_bits(u32::from(byte), 8);
            }
        } else {
            let nz_luma = vec![0u8; mb_w * 4 * mb_h * 4];
            let w4 = mb_w * 4;
            for mby in 0..mb_h {
                for mbx in 0..mb_w {
                    let bx = mbx * 16;
                    let by = mby * 16;
                    let dc_y = {
                        let mut sum = 0u32;
                        let mut cnt = 0u32;
                        if mby > 0 {
                            for dx in 0..16 {
                                sum += u32::from(next_recon_y[(by - 1) * w + (bx + dx).min(w - 1)]);
                                cnt += 1;
                            }
                        }
                        if mbx > 0 {
                            for dy in 0..16 {
                                sum += u32::from(next_recon_y[(by + dy).min(h - 1) * w + (bx - 1)]);
                                cnt += 1;
                            }
                        }
                        if cnt > 0 { ((sum + cnt / 2) / cnt) as u8 } else { 128u8 }
                    };
                    for dy in 0..16 {
                        let py = (by + dy).min(h - 1);
                        for dx in 0..16 {
                            let px = (bx + dx).min(w - 1);
                            next_recon_y[py * w + px] = dc_y;
                        }
                    }
                    let pred_u = predict_chroma_dc_8x8(&next_recon_u, cw, ch, mbx, mby, mby > 0);
                    let pred_v = predict_chroma_dc_8x8(&next_recon_v, cw, ch, mbx, mby, mby > 0);
                    let cbx = mbx * 8;
                    let cby = mby * 8;
                    for dy in 0..8 {
                        let py = (cby + dy).min(ch - 1);
                        for dx in 0..8 {
                            let px = (cbx + dx).min(cw - 1);
                            next_recon_u[py * cw + px] = pred_u[dy * 8 + dx];
                            next_recon_v[py * cw + px] = pred_v[dy * 8 + dx];
                        }
                    }
                    // I_16x16_2_0_0: mb_type = 1 + 2 = 3
                    bw.write_ue(3);
                    bw.write_ue(0); // intra_chroma_pred_mode = DC
                    bw.write_se(0); // mb_qp_delta = 0
                    let dc_nc = compute_nc(&nz_luma, w4, mbx * 4, mby * 4);
                    write_cavlc_block(&mut bw, dc_nc, &zero_dc);
                }
            }
            bw.write_rbsp_trailing_bits();
        }
        self.idr_pic_id = self.idr_pic_id.wrapping_add(1);

        let nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);

        self.recon_y = next_recon_y;
        self.recon_u = next_recon_u;
        self.recon_v = next_recon_v;
        self.has_ref = true;
        self.has_prev_ref = false;
        self.frame_num = 1;
        self.poc_base = self.display_index;
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = 1;
        self.rate_ctrl.update_after_frame((avcc_sample.len() as u64) * 8);
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        let receipt = ExecReceipt {
            operation: "h264_strict_ceiling_zero_res_idr".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-strict-ceiling".to_string(),
            threads: 1,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };
        (
            CompressedFrame {
                avcc_sample,
                keyframe: true,
                qp_used: qp,
                pts_us,
                skipped_macroblocks: 0,
                intra_macroblocks: total_mbs,
                inter_macroblocks: 0,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }

    /// Encode one bit-exact lossless ITU-T H.264 IDR picture using `I_PCM`
    /// macroblocks (`mb_type = 25`) with in-loop deblocking disabled.
    fn encode_lossless_ipcm_idr(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let w = self.coded_w;
        let h = self.coded_h;
        let cw = w / 2;
        let ch = h / 2;
        let raw_yuv_bytes = y.len() + u.len() + v.len();

        self.frame_num = 0;
        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num
        bw.write_ue(self.idr_pic_id % 65535); // idr_pic_id
        bw.write_bits((self.poc_lsb() & 0xFF) as u32, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(-26); // slice_qp_delta => SliceQPY = 0
        bw.write_ue(1); // disable_deblocking_filter_idc = 1 (disabled; no alpha/beta offsets)

        for mby in 0..self.mb_h {
            for mbx in 0..self.mb_w {
                bw.write_ue(25); // I_PCM macroblock in I-slice
                bw.write_byte_align_zero_bits();
                let by = mby * 16;
                let bx = mbx * 16;
                for dy in 0..16 {
                    let sy = (by + dy).min(h - 1);
                    let row = sy * w;
                    for dx in 0..16 {
                        let sx = (bx + dx).min(w - 1);
                        bw.write_byte(y[row + sx]);
                    }
                }
                let cby = mby * 8;
                let cbx = mbx * 8;
                for dy in 0..8 {
                    let sy = (cby + dy).min(ch - 1);
                    let row = sy * cw;
                    for dx in 0..8 {
                        let sx = (cbx + dx).min(cw - 1);
                        bw.write_byte(u[row + sx]);
                    }
                }
                for dy in 0..8 {
                    let sy = (cby + dy).min(ch - 1);
                    let row = sy * cw;
                    for dx in 0..8 {
                        let sx = (cbx + dx).min(cw - 1);
                        bw.write_byte(v[row + sx]);
                    }
                }
            }
        }
        bw.write_rbsp_trailing_bits();
        self.idr_pic_id = self.idr_pic_id.wrapping_add(1);

        let nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);

        if self.recon_y.len() == y.len() {
            self.recon_y.copy_from_slice(y);
        } else {
            self.recon_y = y.to_vec();
        }
        if self.recon_u.len() == u.len() {
            self.recon_u.copy_from_slice(u);
        } else {
            self.recon_u = u.to_vec();
        }
        if self.recon_v.len() == v.len() {
            self.recon_v.copy_from_slice(v);
        } else {
            self.recon_v = v.to_vec();
        }
        self.has_ref = true;
        self.has_prev_ref = false;
        self.frame_num = 1;
        self.poc_base = self.display_index;
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = 1;
        self.rate_ctrl.update_after_frame((avcc_sample.len() as u64) * 8);
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        let receipt = ExecReceipt {
            operation: "h264_lossless_ipcm_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-ipcm-lossless".to_string(),
            threads: 1,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };
        (
            CompressedFrame {
                avcc_sample,
                keyframe: true,
                qp_used: 0,
                pts_us,
                skipped_macroblocks: 0,
                intra_macroblocks: self.mb_w * self.mb_h,
                inter_macroblocks: 0,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        )
    }

    /// Enforce `ceiling` on an IDR picture that still exceeded `ceiling` at max
    /// quantizer (`qp == 51`), stepping down progressive ITU-T H.264 `I_16x16`
    /// residual tiers until the exact AVCC access unit fits inside `ceiling`
    /// (or reaches the minimum-bit zero-residual IDR).
    #[allow(clippy::too_many_arguments)]
    fn enforce_idr_hard_ceiling(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        qp: u8,
        idr_pic_id: u32,
        poc_lsb: u32,
        ceiling: u64,
        try_single_slice_full: bool,
        initial_bits: u64,
    ) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> {
        const TIERS: [IntraCeilingTier; 6] = [
            IntraCeilingTier::SingleSliceFull,
            IntraCeilingTier::DcOnly,
            IntraCeilingTier::LumaDcOnly,
            IntraCeilingTier::MeanLumaDc,
            IntraCeilingTier::CoarseMeanLumaDc,
            IntraCeilingTier::ZeroResidual,
        ];
        let tiers = if try_single_slice_full {
            &TIERS[..]
        } else {
            &TIERS[1..]
        };
        let mut best_bits = initial_bits;
        let mut best: Option<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = None;
        for &tier in tiers {
            self.rate_ctrl.reencode_passes = self.rate_ctrl.reencode_passes.saturating_add(1);
            let (avcc, ry, ru, rv) =
                self.encode_idr_single_slice_at_tier(y, u, v, qp, idr_pic_id, poc_lsb, tier);
            let bits = (avcc.len() as u64).saturating_mul(8);
            if bits < best_bits {
                best_bits = bits;
                best = Some((avcc, ry, ru, rv));
            }
            if best_bits <= ceiling {
                break;
            }
        }
        best
    }

    /// Encode a single-slice ITU-T H.264 IDR picture (`nal_unit_type = 5`) at
    /// fixed `qp` with residual policy `tier`, returning `(avcc_sample, recon_y,
    /// recon_u, recon_v)` with §8.7 in-loop deblocking already applied so the
    /// encoder DPB matches every compliant decoder bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    fn encode_idr_single_slice_at_tier(
        &self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        qp: u8,
        idr_pic_id: u32,
        poc_lsb: u32,
        tier: IntraCeilingTier,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let w = self.coded_w;
        let h = self.coded_h;
        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let pw = mb_w * 16;
        let ph = mb_h * 16;
        let cw = w / 2;
        let ch = h / 2;
        let pcw = mb_w * 8;
        let pch = mb_h * 8;
        let w4 = mb_w * 4;
        let h4 = mb_h * 4;
        let w2 = mb_w * 2;
        let h2 = mb_h * 2;
        let total_mbs = mb_w * mb_h;
        let use_cabac = self.config.use_cabac;
        let qpc = QPC_TABLE[usize::from(qp.min(51))];
        let needs_pad = w != pw || h != ph;
        let pad_plane = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<u8> {
            let mut out = vec![0u8; dw * dh];
            for row in 0..dh {
                let sr = row.min(sh - 1);
                let dst_row = &mut out[row * dw..(row + 1) * dw];
                dst_row[..sw].copy_from_slice(&src[sr * sw..sr * sw + sw]);
                if dw > sw {
                    let edge = src[sr * sw + sw - 1];
                    dst_row[sw..].fill(edge);
                }
            }
            out
        };
        let src_y_buf;
        let src_u_buf;
        let src_v_buf;
        let (sy, su, sv): (&[u8], &[u8], &[u8]) = if needs_pad {
            src_y_buf = pad_plane(y, w, h, pw, ph);
            src_u_buf = pad_plane(u, cw, ch, pcw, pch);
            src_v_buf = pad_plane(v, cw, ch, pcw, pch);
            (&src_y_buf, &src_u_buf, &src_v_buf)
        } else {
            (y, u, v)
        };

        let mut recon_y = vec![128u8; pw * ph];
        let mut recon_u = vec![128u8; pcw * pch];
        let mut recon_v = vec![128u8; pcw * pch];
        let mut nz_luma = vec![0u8; w4 * h4];
        let mut nz_u = vec![0u8; w2 * h2];
        let mut nz_v = vec![0u8; w2 * h2];

        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num (4 bits)
        bw.write_ue(idr_pic_id); // idr_pic_id
        bw.write_bits(poc_lsb & 0xFF, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(i32::from(qp) - 26); // slice_qp_delta
        bw.write_ue(0); // disable_deblocking_filter_idc = 0
        bw.write_se(0); // slice_alpha_c0_offset_div2 = 0
        bw.write_se(0); // slice_beta_offset_div2 = 0

        let mut cabac_state = if use_cabac {
            bw.write_cabac_align_one_bits();
            Some((
                CabacEncoder::new(),
                init_cabac_contexts(CabacSliceType::I, qp),
                CabacSliceState::new(mb_w, mb_h),
            ))
        } else {
            None
        };

        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                let has_top = mby > 0;
                let has_left = mbx > 0;
                let bx = mbx * 16;
                let by = mby * 16;

                let (best_mode, best_pred) = match tier {
                    IntraCeilingTier::ZeroResidual
                    | IntraCeilingTier::MeanLumaDc
                    | IntraCeilingTier::CoarseMeanLumaDc => {
                        // Constant DC mode lets CABAC contexts saturate to ~0.02 bits/MB;
                        // in CAVLC, V/H uses 3-bit ue(1)/ue(2) instead of 5-bit ue(3).
                        let mode = if use_cabac {
                            2u8
                        } else if has_top {
                            0u8
                        } else if has_left {
                            1u8
                        } else {
                            2u8
                        };
                        let pred =
                            build_intra16_pred(&recon_y, pw, ph, mbx, mby, u32::from(mode), 0);
                        (mode, pred)
                    }
                    IntraCeilingTier::SingleSliceFull
                    | IntraCeilingTier::DcOnly
                    | IntraCeilingTier::LumaDcOnly => {
                        let pred_dc = build_intra16_pred(&recon_y, pw, ph, mbx, mby, 2, 0);
                        let mut mode = 2u8;
                        let mut pred = pred_dc;
                        let mut best_sad = mb_sad(sy, pw, ph, bx, by, &pred_dc);
                        if has_top {
                            let pred_v = build_intra16_pred(&recon_y, pw, ph, mbx, mby, 0, 0);
                            let s = mb_sad(sy, pw, ph, bx, by, &pred_v);
                            if s < best_sad {
                                best_sad = s;
                                mode = 0;
                                pred = pred_v;
                            }
                        }
                        if has_left {
                            let pred_h = build_intra16_pred(&recon_y, pw, ph, mbx, mby, 1, 0);
                            let s = mb_sad(sy, pw, ph, bx, by, &pred_h);
                            if s < best_sad {
                                best_sad = s;
                                mode = 1;
                                pred = pred_h;
                            }
                        }
                        if has_top && has_left {
                            let pred_p = build_intra16_plane_pred(&recon_y, pw, ph, mbx, mby);
                            let s = mb_sad(sy, pw, ph, bx, by, &pred_p);
                            if s < best_sad {
                                mode = 3;
                                pred = pred_p;
                            }
                        }
                        (mode, pred)
                    }
                };

                let mut dc_zz = [0i32; 16];
                let mut ac_blocks = [[0i32; 15]; 16];
                let mut has_luma_ac = false;

                if tier == IntraCeilingTier::ZeroResidual {
                    for dy in 0..16 {
                        let row = (by + dy) * pw + bx;
                        recon_y[row..row + 16].copy_from_slice(&best_pred[dy * 16..dy * 16 + 16]);
                    }
                } else {
                    let keep_luma_ac = tier == IntraCeilingTier::SingleSliceFull;
                    let mut dc_block = [0i32; 16];
                    let mut q_blocks = [[0i32; 16]; 16];
                    for blk_y in 0..4 {
                        for blk_x in 0..4 {
                            let blk_idx = blk_y * 4 + blk_x;
                            let mut res = [0i32; 16];
                            for dy in 0..4 {
                                let py = by + blk_y * 4 + dy;
                                for dx in 0..4 {
                                    let px = bx + blk_x * 4 + dx;
                                    let p = i32::from(
                                        best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)],
                                    );
                                    res[dy * 4 + dx] = i32::from(sy[py * pw + px]) - p;
                                }
                            }
                            let dct = forward_dct_4x4(&res);
                            dc_block[blk_idx] = dct[0];
                            if keep_luma_ac {
                                let mut q = quantize_4x4(&dct, qp, true);
                                q[0] = 0;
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
                    }

                    let dc_had = hadamard_4x4(&dc_block);
                    let mut dc_q = quantize_luma_dc_4x4(&dc_had, qp);
                    match tier {
                        IntraCeilingTier::MeanLumaDc => {
                            for slot in &mut dc_q[1..] {
                                *slot = 0;
                            }
                        }
                        IntraCeilingTier::CoarseMeanLumaDc => {
                            for slot in &mut dc_q[1..] {
                                *slot = 0;
                            }
                            if dc_q[0].abs() < 2 {
                                dc_q[0] = 0;
                            }
                        }
                        _ => {}
                    }
                    for z in 0..16 {
                        dc_zz[z] = dc_q[ZIGZAG_4X4[z]];
                    }
                    let dq_dc = dequantize_luma_dc_4x4(&dc_q, qp);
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
                                let py = by + blk_y * 4 + dy;
                                for dx in 0..4 {
                                    let px = bx + blk_x * 4 + dx;
                                    let p = i32::from(
                                        best_pred[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)],
                                    );
                                    recon_y[py * pw + px] =
                                        (p + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                }

                let cbx = mbx * 8;
                let cby = mby * 8;
                let (best_chroma_mode, cbp_chroma, u_dc_q, v_dc_q, u_ac_q, v_ac_q) = match tier {
                    IntraCeilingTier::SingleSliceFull | IntraCeilingTier::DcOnly => {
                        let mut chroma_mode = 0u8;
                        let mut pred_u =
                            predict_chroma_dc_8x8(&recon_u, pcw, pch, mbx, mby, has_top);
                        let mut pred_v =
                            predict_chroma_dc_8x8(&recon_v, pcw, pch, mbx, mby, has_top);
                        if use_cabac {
                            let chroma_sad = |plane: &[u8], pred: &[u8; 64]| -> u32 {
                                let mut s = 0u32;
                                for dy in 0..8 {
                                    let py = cby + dy;
                                    for dx in 0..8 {
                                        let px = cbx + dx;
                                        s += u32::from(
                                            plane[py * pcw + px].abs_diff(pred[dy * 8 + dx]),
                                        );
                                    }
                                }
                                s
                            };
                            let mut best_csad = chroma_sad(su, &pred_u) + chroma_sad(sv, &pred_v);
                            if has_left {
                                let mut hu = [0u8; 64];
                                let mut hv = [0u8; 64];
                                for dy in 0..8 {
                                    let py = cby + dy;
                                    let lu = recon_u[py * pcw + (cbx - 1)];
                                    let lv = recon_v[py * pcw + (cbx - 1)];
                                    hu[dy * 8..dy * 8 + 8].fill(lu);
                                    hv[dy * 8..dy * 8 + 8].fill(lv);
                                }
                                let s = chroma_sad(su, &hu) + chroma_sad(sv, &hv);
                                if s < best_csad {
                                    best_csad = s;
                                    chroma_mode = 1;
                                    pred_u = hu;
                                    pred_v = hv;
                                }
                            }
                            if has_top {
                                let mut vu = [0u8; 64];
                                let mut vv = [0u8; 64];
                                for dy in 0..8 {
                                    for dx in 0..8 {
                                        let px = cbx + dx;
                                        vu[dy * 8 + dx] = recon_u[(cby - 1) * pcw + px];
                                        vv[dy * 8 + dx] = recon_v[(cby - 1) * pcw + px];
                                    }
                                }
                                let s = chroma_sad(su, &vu) + chroma_sad(sv, &vv);
                                if s < best_csad {
                                    chroma_mode = 2;
                                    pred_u = vu;
                                    pred_v = vv;
                                }
                            }
                        }
                        let keep_ac = tier == IntraCeilingTier::SingleSliceFull;
                        let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
                            transform_quant_recon_chroma_8x8_mode(
                                su, &pred_u, &mut recon_u, pcw, pch, mbx, mby, qpc, true, keep_ac,
                            );
                        let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
                            transform_quant_recon_chroma_8x8_mode(
                                sv, &pred_v, &mut recon_v, pcw, pch, mbx, mby, qpc, true, keep_ac,
                            );
                        let cbp_c: u8 = if u_ac_nz || v_ac_nz {
                            2
                        } else if u_dc_nz || v_dc_nz {
                            1
                        } else {
                            0
                        };
                        (chroma_mode, cbp_c, u_dc_q, v_dc_q, u_ac_q, v_ac_q)
                    }
                    IntraCeilingTier::LumaDcOnly
                    | IntraCeilingTier::MeanLumaDc
                    | IntraCeilingTier::CoarseMeanLumaDc
                    | IntraCeilingTier::ZeroResidual => {
                        let pred_u = predict_chroma_dc_8x8(&recon_u, pcw, pch, mbx, mby, has_top);
                        let pred_v = predict_chroma_dc_8x8(&recon_v, pcw, pch, mbx, mby, has_top);
                        for dy in 0..8 {
                            let row = (cby + dy) * pcw + cbx;
                            recon_u[row..row + 8].copy_from_slice(&pred_u[dy * 8..dy * 8 + 8]);
                            recon_v[row..row + 8].copy_from_slice(&pred_v[dy * 8..dy * 8 + 8]);
                        }
                        (0u8, 0u8, [0i32; 4], [0i32; 4], [[0i32; 15]; 4], [[0i32; 15]; 4])
                    }
                };

                if let Some((ref mut cabac, ref mut ctx, ref mut st)) = cabac_state {
                    let idx = st.mb_idx(mbx, mby);
                    let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
                    let top_not_i4 = mby > st.slice_top && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
                    cabac.encode_mb_type_i_16x16(
                        ctx,
                        left_not_i4,
                        top_not_i4,
                        best_mode,
                        has_luma_ac,
                        cbp_chroma,
                    );
                    let left_cz = mbx > 0
                        && st.mb_is_intra[st.mb_idx(mbx - 1, mby)]
                        && st.mb_chroma_mode_nz[st.mb_idx(mbx - 1, mby)];
                    let top_cz = has_top
                        && st.mb_is_intra[st.mb_idx(mbx, mby - 1)]
                        && st.mb_chroma_mode_nz[st.mb_idx(mbx, mby - 1)];
                    cabac.encode_intra_chroma_pred_mode(ctx, left_cz, top_cz, best_chroma_mode);
                    st.mb_chroma_mode_nz[idx] = best_chroma_mode != 0;
                    cabac.encode_mb_qp_delta(ctx, st.prev_qp_delta_nz, 0);
                    st.prev_qp_delta_nz = false;

                    st.mb_skipped[idx] = false;
                    st.mb_is_i4x4[idx] = false;
                    st.mb_is_intra[idx] = true;
                    st.mb_mvd[idx] = (0, 0);
                    st.mb_cbp_luma[idx] = if has_luma_ac { 0x0F } else { 0 };
                    st.mb_cbp_chroma[idx] = cbp_chroma;

                    let (ca, cb) = st.cbf_cond_mb(&st.cbf_luma_dc, mbx, mby, true);
                    let dc_cbf = cabac.encode_residual_block(ctx, 0, &dc_zz, ca, cb);
                    st.cbf_luma_dc[idx] = u8::from(dc_cbf);

                    if has_luma_ac {
                        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
                            let bx4 = mbx * 4 + blk_x;
                            let by4 = mby * 4 + blk_y;
                            let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, bx4, by4, true);
                            let cbf = cabac.encode_residual_block(
                                ctx,
                                1,
                                &ac_blocks[blk_y * 4 + blk_x],
                                ca,
                                cb,
                            );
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
                        st.cbf_chroma_dc_u[idx] =
                            u8::from(cabac.encode_residual_block(ctx, 3, &u_dc_q, cau, cbu));
                        let (cav, cbv) = st.cbf_cond_mb(&st.cbf_chroma_dc_v, mbx, mby, true);
                        st.cbf_chroma_dc_v[idx] =
                            u8::from(cabac.encode_residual_block(ctx, 3, &v_dc_q, cav, cbv));
                    } else {
                        st.cbf_chroma_dc_u[idx] = 0;
                        st.cbf_chroma_dc_v[idx] = 0;
                    }

                    if cbp_chroma == 2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) =
                                    st.cbf_cond_4x4(&st.cbf_chroma_ac_u, w2, cx2, cy2, true);
                                let cbf = cabac.encode_residual_block(
                                    ctx,
                                    4,
                                    &u_ac_q[by4 * 2 + bx4],
                                    ca,
                                    cb,
                                );
                                st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
                            }
                        }
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let (ca, cb) =
                                    st.cbf_cond_4x4(&st.cbf_chroma_ac_v, w2, cx2, cy2, true);
                                let cbf = cabac.encode_residual_block(
                                    ctx,
                                    4,
                                    &v_ac_q[by4 * 2 + bx4],
                                    ca,
                                    cb,
                                );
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

                    let is_last = mby * mb_w + mbx + 1 == total_mbs;
                    cabac.encode_terminate(u8::from(is_last));
                } else {
                    let mb_type = 1
                        + u32::from(best_mode)
                        + 4 * u32::from(cbp_chroma)
                        + 12 * u32::from(has_luma_ac);
                    bw.write_ue(mb_type);
                    bw.write_ue(u32::from(best_chroma_mode));
                    bw.write_se(0); // mb_qp_delta = 0

                    let dc_nc = compute_nc(&nz_luma, w4, mbx * 4, mby * 4);
                    write_cavlc_block(&mut bw, dc_nc, &dc_zz);

                    if has_luma_ac {
                        for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
                            let bx4 = mbx * 4 + blk_x;
                            let by4 = mby * 4 + blk_y;
                            let nc = compute_nc(&nz_luma, w4, bx4, by4);
                            let tc =
                                write_cavlc_block(&mut bw, nc, &ac_blocks[blk_y * 4 + blk_x]);
                            nz_luma[by4 * w4 + bx4] = tc as u8;
                        }
                    } else {
                        for dy in 0..4 {
                            for dx in 0..4 {
                                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                            }
                        }
                    }

                    if cbp_chroma >= 1 {
                        write_cavlc_block(&mut bw, -1, &u_dc_q);
                        write_cavlc_block(&mut bw, -1, &v_dc_q);
                    }

                    if cbp_chroma == 2 {
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let nc = compute_nc(&nz_u, w2, cx2, cy2);
                                let tc = write_cavlc_block(&mut bw, nc, &u_ac_q[by4 * 2 + bx4]);
                                nz_u[cy2 * w2 + cx2] = tc as u8;
                            }
                        }
                        for by4 in 0..2 {
                            for bx4 in 0..2 {
                                let cx2 = mbx * 2 + bx4;
                                let cy2 = mby * 2 + by4;
                                let nc = compute_nc(&nz_v, w2, cx2, cy2);
                                let tc = write_cavlc_block(&mut bw, nc, &v_ac_q[by4 * 2 + bx4]);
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
            }
        }

        if let Some((cabac, _, _)) = cabac_state {
            for byte in cabac.into_bytes() {
                bw.write_bits(u32::from(byte), 8);
            }
        } else {
            bw.write_rbsp_trailing_bits();
        }

        let mut deblock_info = Vec::with_capacity(total_mbs);
        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                let mut nz_mask = 0u16;
                for dy in 0..4 {
                    for dx in 0..4 {
                        if nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] != 0 {
                            nz_mask |= 1 << (dy * 4 + dx);
                        }
                    }
                }
                deblock_info.push(MbDeblockInfo {
                    is_intra: true,
                    qp,
                    nz_luma_mask: nz_mask,
                    mv_l0: (0, 0),
                    ref_l0: -1,
                    mv_l1: (0, 0),
                    ref_l1: -1,
                    transform_8x8: false,
                });
            }
        }
        deblock_frame_yuv420p(
            &mut recon_y,
            &mut recon_u,
            &mut recon_v,
            pw,
            ph,
            &deblock_info,
            0,
            0,
        );

        let (out_y, out_u, out_v) = if needs_pad {
            let crop_plane = |src: &[u8], sw: usize, dw: usize, dh: usize| -> Vec<u8> {
                let mut out = Vec::with_capacity(dw * dh);
                for row in 0..dh {
                    out.extend_from_slice(&src[row * sw..row * sw + dw]);
                }
                out
            };
            (
                crop_plane(&recon_y, pw, w, h),
                crop_plane(&recon_u, pcw, cw, ch),
                crop_plane(&recon_v, pcw, cw, ch),
            )
        } else {
            (recon_y, recon_u, recon_v)
        };

        let nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc = Vec::with_capacity(4 + nal.len());
        avcc.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc.extend_from_slice(&nal);
        (avcc, out_y, out_u, out_v)
    }

    /// Build the smallest spec-compliant single-slice H.264 IDR access unit
    /// (`I_16x16_2_0_0`, DC prediction, zero luma/chroma residual) for hard-cap
    /// last-resort fallback when an IDR picture still exceeds `max_bitrate_kbps`
    /// at `qp == 51`. Every decoded luma and chroma pixel equals 128, matching
    /// both CABAC and CAVLC decoders and requiring zero in-loop deblocking delta.
    fn build_minimal_idr_slice_sample(
        &self,
        idr_pic_id: u32,
        poc_lsb: u32,
        qp: u8,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let qp_delta = i32::from(qp) - 26;
        let total_mbs = self.mb_w * self.mb_h;
        let zero_dc = [0i32; 16];
        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num = 0 for IDR
        bw.write_ue(idr_pic_id % 65535); // idr_pic_id
        bw.write_bits(poc_lsb & 0xFF, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(qp_delta); // slice_qp_delta
        bw.write_ue(0); // disable_deblocking_filter_idc = 0
        bw.write_se(0); // slice_alpha_c0_offset_div2
        bw.write_se(0); // slice_beta_offset_div2

        if self.config.use_cabac {
            bw.write_cabac_align_one_bits();
            let mut cabac = CabacEncoder::new();
            let mut ctx = init_cabac_contexts(CabacSliceType::I, qp);
            let mut st = CabacSliceState::new(self.mb_w, self.mb_h);
            for mby in 0..self.mb_h {
                for mbx in 0..self.mb_w {
                    let idx = st.mb_idx(mbx, mby);
                    let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
                    let top_not_i4 = mby > st.slice_top && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
                    cabac.encode_mb_type_i_16x16(&mut ctx, left_not_i4, top_not_i4, 2, false, 0);
                    cabac.encode_intra_chroma_pred_mode(&mut ctx, false, false, 0);
                    cabac.encode_mb_qp_delta(&mut ctx, st.prev_qp_delta_nz, 0);
                    st.prev_qp_delta_nz = false;
                    st.mb_skipped[idx] = false;
                    st.mb_is_i4x4[idx] = false;
                    st.mb_is_intra[idx] = true;
                    st.mb_chroma_mode_nz[idx] = false;
                    st.mb_cbp_luma[idx] = 0;
                    st.mb_cbp_chroma[idx] = 0;
                    let (ca, cb) = st.cbf_cond_mb(&st.cbf_luma_dc, mbx, mby, true);
                    let dc_cbf = cabac.encode_residual_block(&mut ctx, 0, &zero_dc, ca, cb);
                    st.cbf_luma_dc[idx] = u8::from(dc_cbf);
                    let is_last = mby * self.mb_w + mbx + 1 == total_mbs;
                    cabac.encode_terminate(u8::from(is_last));
                }
            }
            for byte in cabac.into_bytes() {
                bw.write_bits(u32::from(byte), 8);
            }
        } else {
            for _ in 0..total_mbs {
                // I_16x16 mb_type = 1 + pred_mode(2 = DC) + 4 * cbp_chroma(0) + 12 * cbp_luma(0) = 3
                bw.write_ue(3);
                bw.write_ue(0); // intra_chroma_pred_mode = DC (0)
                bw.write_se(0); // mb_qp_delta = 0
                write_cavlc_block(&mut bw, 0, &zero_dc);
            }
            bw.write_rbsp_trailing_bits();
        }

        let nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);
        let recon_y = vec![128u8; self.coded_w * self.coded_h];
        let recon_u = vec![128u8; (self.coded_w / 2) * (self.coded_h / 2)];
        let recon_v = vec![128u8; (self.coded_w / 2) * (self.coded_h / 2)];
        (avcc_sample, recon_y, recon_u, recon_v)
    }
    /// Build a spec-compliant all-`P_Skip` slice sample referencing `ref_idx_l0 = 0`
    /// (latest anchor unchanged). Used both by `encode_duplicate_frame` and as the
    /// hard-VBV last-resort fallback if a non-IDR picture still exceeds `max_bitrate_kbps`
    /// at `qp == 51`.
    fn build_all_skip_p_slice_sample(
        &self,
        frame_num: u32,
        poc_lsb: u32,
        qp: u8,
        nal_header: u8,
    ) -> Vec<u8> {
        let qp_delta = i32::from(qp) - 26;
        let total_mbs = self.mb_w * self.mb_h;
        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(5); // slice_type = P (all P)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(frame_num & 0x0F, 4); // frame_num
        bw.write_bits(poc_lsb & 0xFF, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // num_ref_idx_active_override_flag = 0 (ref 0 = latest anchor)
        bw.write_bit(false); // ref_pic_list_modification_flag_l0
        if (nal_header & 0x60) != 0 {
            bw.write_bit(false); // adaptive_ref_pic_marking_mode_flag = 0 (sliding window)
        }
        if self.config.use_cabac {
            bw.write_ue(0); // cabac_init_idc = 0
        }
        bw.write_se(qp_delta); // slice_qp_delta
        bw.write_ue(0); // disable_deblocking_filter_idc = 0
        bw.write_se(0); // slice_alpha_c0_offset_div2
        bw.write_se(0); // slice_beta_offset_div2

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
        self.try_encode_duplicate_frame(pts_us)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible variant of `encode_duplicate_frame` that returns `Err` when even
    /// an all-`P_Skip` slice exceeds the configured hard maximum bitrate budget.
    pub fn try_encode_duplicate_frame(
        &mut self,
        pts_us: u64,
    ) -> Result<Option<CompressedFrame>, String> {
        if !self.has_ref {
            return Ok(None);
        }
        if self.config.rate_control == RateControlMode::Lossless {
            let y = self.recon_y.clone();
            let u = self.recon_u.clone();
            let v = self.recon_v.clone();
            return Ok(Some(self.encode_lossless_ipcm_idr(&y, &u, &v, pts_us).0));
        }
        let max_bits = self.rate_ctrl.max_allowed_frame_bits(false);
        let qp = self.rate_ctrl.select_qp(false);
        let total_mbs = self.mb_w * self.mb_h;
        let raw_yuv_bytes = self.recon_y.len() + self.recon_u.len() + self.recon_v.len();
        let mut avcc_sample = self.build_all_skip_p_slice_sample(
            self.frame_num & 0x0F,
            (self.poc_lsb() & 0xFF) as u32,
            qp,
            0x01,
        );
        if let Some(limit_bits) = max_bits {
            let coded_bits = (avcc_sample.len() as u64) * 8;
            if coded_bits > limit_bits {
                let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                return Err(format!(
                    "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} duplicate P-frame: minimum all-skip slice is {coded_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                    self.coded_w,
                    self.coded_h,
                    avcc_sample.len()
                ));
            }
        }

        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = self.frames_since_idr.saturating_add(1);
        self.rate_ctrl.finish_sample(&mut avcc_sample, qp);
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);

        Ok(Some(CompressedFrame {
            avcc_sample,
            keyframe: false,
            qp_used: qp,
            pts_us,
            skipped_macroblocks: total_mbs,
            intra_macroblocks: 0,
            inter_macroblocks: 0,
            raw_yuv_bytes,
            composition_offset_frames,
        }))
    }

    /// True when the picture that is about to be coded starts a new sequence.
    fn picture_is_idr(&self, y: &[u8], force_keyframe: bool) -> bool {
        if self.config.all_intra {
            return true;
        }
        if let Some(planned_kf) = self.rate_ctrl.next_planned_keyframe() {
            return force_keyframe || !self.has_ref || planned_kf;
        }
        let temporal_mad = self.compute_temporal_mad(y);
        let scene_cut = self.has_ref && self.frames_since_idr >= 12 && temporal_mad > 45.0;
        force_keyframe
            || !self.has_ref
            || scene_cut
            || (self.frames_since_idr >= self.keyframe_interval)
    }

    /// Fast sampled luma spatial variance for Constant Rate Factor complexity scoring.
    fn compute_spatial_variance(&self, y: &[u8]) -> f64 {
        let w = self.coded_w;
        let h = self.coded_h;
        if w < 4 || h < 4 || y.len() < w * h {
            return 0.0;
        }
        let mut var_sum = 0.0f64;
        let mut blocks = 0u64;
        let step_y = (h / 16).clamp(1, 4) * 4;
        let step_x = (w / 16).clamp(1, 4) * 4;
        let mut r = 0usize;
        while r + 4 <= h {
            let mut c = 0usize;
            while c + 4 <= w {
                let mut sum = 0u64;
                let mut sq = 0u64;
                for dr in 0..4 {
                    let row = &y[(r + dr) * w + c..(r + dr) * w + c + 4];
                    for &px in row {
                        let v = u64::from(px);
                        sum += v;
                        sq += v * v;
                    }
                }
                let mean = sum as f64 / 16.0;
                var_sum += ((sq as f64 / 16.0) - mean * mean).max(0.0);
                blocks += 1;
                c += step_x;
            }
            r += step_y;
        }
        if blocks == 0 {
            0.0
        } else {
            var_sum / (blocks as f64)
        }
    }

    /// Code one picture, applying CRF perceptual complexity calibration and strict
    /// 1-second sliding-window VBV `max_bitrate_kbps` ceiling enforcement when configured.
    fn encode_picture_slice(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        kind: PictureKind,
        is_idr: bool,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        if self.config.resolved_profile_idc() == 244
            || self.config.rate_control == RateControlMode::Lossless
        {
            return Ok(self.encode_ipcm_lossless_idr(topo, y, u, v, pts_us));
        }
        if matches!(
            self.rate_ctrl.mode,
            RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. }
        ) {
            let spatial_var = self.compute_spatial_variance(y);
            let temporal_mad = if is_idr {
                0.0
            } else {
                self.compute_temporal_mad(y)
            };
            self.rate_ctrl
                .set_crf_frame_metrics(spatial_var, temporal_mad, is_idr);
        }

        let max_kbps = self
            .rate_ctrl
            .max_bitrate_kbps
            .filter(|&m| {
                m > 0
                    && !matches!(
                        self.rate_ctrl.mode,
                        RateControlMode::Cqp { .. } | RateControlMode::Lossless
                    )
            });

        let Some(cap_kbps) = max_kbps else {
            return self.encode_picture_slice_once(topo, y, u, v, pts_us, kind, is_idr);
        };

        let effective_cap = if matches!(
            self.rate_ctrl.mode,
            RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. }
        ) {
            cap_kbps
        } else {
            cap_kbps.max(self.rate_ctrl.target_bitrate_kbps)
        };

        // Snapshot DPB and rate-control state so VBV-strict retries keep local reconstruction
        // bit-exact and drift-free against compliant decoders.
        let snap_rate = self.rate_ctrl.clone();
        let snap_frame_num = self.frame_num;
        let snap_frame_count = self.frame_count;
        let snap_idr_pic_id = self.idr_pic_id;
        let snap_frames_since_idr = self.frames_since_idr;
        let snap_has_ref = self.has_ref;
        let snap_has_prev_ref = self.has_prev_ref;
        let snap_pictures_coded = self.pictures_coded;
        let snap_display_index = self.display_index;
        let snap_poc_base = self.poc_base;
        let snap_recon_y = self.recon_y.clone();
        let snap_recon_u = self.recon_u.clone();
        let snap_recon_v = self.recon_v.clone();
        let snap_prev_recon_y = self.prev_recon_y.clone();
        let snap_prev_recon_u = self.prev_recon_u.clone();
        let snap_prev_recon_v = self.prev_recon_v.clone();

        let (mut frame, mut receipt) =
            self.encode_picture_slice_once(topo, y, u, v, pts_us, kind, is_idr)?;

        let mut attempts = 0u8;
        while self.rate_ctrl.current_window_bitrate_kbps() > effective_cap
            && frame.qp_used < 51
            && attempts < 6
        {
            attempts += 1;
            let cur_win = self.rate_ctrl.current_window_bitrate_kbps().max(1);
            let ratio = f64::from(cur_win) / f64::from(effective_cap.max(1));
            let step = (6.0 * ratio.log2()).ceil().clamp(2.0, 12.0) as u8;
            let retry_qp = frame.qp_used.saturating_add(step).min(51);

            self.rate_ctrl = snap_rate.clone();
            self.frame_num = snap_frame_num;
            self.frame_count = snap_frame_count;
            self.idr_pic_id = snap_idr_pic_id;
            self.frames_since_idr = snap_frames_since_idr;
            self.has_ref = snap_has_ref;
            self.has_prev_ref = snap_has_prev_ref;
            self.pictures_coded = snap_pictures_coded;
            self.display_index = snap_display_index;
            self.poc_base = snap_poc_base;
            self.recon_y.copy_from_slice(&snap_recon_y);
            self.recon_u.copy_from_slice(&snap_recon_u);
            self.recon_v.copy_from_slice(&snap_recon_v);
            self.prev_recon_y.copy_from_slice(&snap_prev_recon_y);
            self.prev_recon_u.copy_from_slice(&snap_prev_recon_u);
            self.prev_recon_v.copy_from_slice(&snap_prev_recon_v);

            self.rate_ctrl.vbv_retry_qp = Some(retry_qp);
            let next = self.encode_picture_slice_once(topo, y, u, v, pts_us, kind, is_idr)?;
            self.rate_ctrl.vbv_retry_qp = None;
            frame = next.0;
            receipt = next.1;
        }
        self.rate_ctrl.vbv_retry_qp = None;
        Ok((frame, receipt))
    }

    fn encode_picture_slice_once(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        kind: PictureKind,
        is_idr: bool,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        // Slice encoders commit references and counters only after the bit budget
        // is met. Restore the provisional rate estimate if no valid slice fits.
        let prior_crf = self.rate_ctrl.crf_ref_complexity;
        let prior_qp = self.rate_ctrl.last_selected_qp;
        let multi_ref = !is_idr
            && self.config.use_cabac
            && self.config.max_ref_frames >= 2
            && self.has_prev_ref
            && kind == PictureKind::Anchor;
        let result = if self.config.use_cabac && !multi_ref {
            self.encode_picture_slice_parallel_cabac(topo, y, u, v, pts_us, kind, is_idr)
        } else {
            self.encode_picture_slice_serial(topo, y, u, v, pts_us, kind, is_idr)
        };
        match result {
            Ok(frame) => {
                self.multipass_stats.peak_window_bitrate_kbps = self.rate_ctrl.peak_1s_bitrate_kbps();
                Ok(frame)
            }
            Err(error) => {
                self.rate_ctrl.crf_ref_complexity = prior_crf;
                self.rate_ctrl.last_selected_qp = prior_qp;
                self.rate_ctrl.next_qp_override = None;
                if let Some(max) = self.rate_ctrl.hard_max_bitrate_kbps() {
                    self.multipass_stats.cap_exceeded_frames += 1;
                    Err(format!("{error} (max_bitrate_kbps={max})"))
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Encode a bit-exact ITU-T H.264 High 4:4:4 Predictive (`profile_idc = 244`)
    /// lossless IDR access unit using CAVLC `I_PCM` macroblocks with deblocking disabled.
    fn encode_ipcm_lossless_idr(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
    ) -> (CompressedFrame, ExecReceipt) {
        let start = Instant::now();
        let w = self.coded_w;
        let h = self.coded_h;
        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let cw = w / 2;
        let ch = h / 2;
        let idr_pic_id = self.idr_pic_id % 65535;
        let poc_lsb = (self.poc_lsb() & 0xFF) as u32;

        let mut bw = BitWriter::new();
        bw.write_ue(0); // first_mb_in_slice
        bw.write_ue(7); // slice_type = I (all I)
        bw.write_ue(0); // pic_parameter_set_id
        bw.write_bits(0, 4); // frame_num
        bw.write_ue(idr_pic_id); // idr_pic_id
        bw.write_bits(poc_lsb, 8); // pic_order_cnt_lsb
        bw.write_bit(false); // no_output_of_prior_pics_flag
        bw.write_bit(false); // long_term_reference_flag
        bw.write_se(-26); // slice_qp_delta -> QP = 0
        bw.write_ue(1); // disable_deblocking_filter_idc = 1 (lossless)

        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                bw.write_ue(25); // mb_type = I_PCM
                while bw.bits != 0 {
                    bw.write_bit(false);
                }
                for dy in 0..16 {
                    let sy = (mby * 16 + dy).min(h - 1);
                    for dx in 0..16 {
                        let sx = (mbx * 16 + dx).min(w - 1);
                        bw.write_bits(u32::from(y[sy * w + sx]), 8);
                    }
                }
                for dy in 0..8 {
                    let sy = (mby * 8 + dy).min(ch - 1);
                    for dx in 0..8 {
                        let sx = (mbx * 8 + dx).min(cw - 1);
                        bw.write_bits(u32::from(u[sy * cw + sx]), 8);
                    }
                }
                for dy in 0..8 {
                    let sy = (mby * 8 + dy).min(ch - 1);
                    for dx in 0..8 {
                        let sx = (mbx * 8 + dx).min(cw - 1);
                        bw.write_bits(u32::from(v[sy * cw + sx]), 8);
                    }
                }
            }
        }
        bw.write_rbsp_trailing_bits();
        let slice_nal = rbsp_to_ebsp(0x65, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + slice_nal.len());
        avcc_sample.extend_from_slice(&(slice_nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&slice_nal);

        self.recon_y.copy_from_slice(&y[..w * h]);
        self.recon_u.copy_from_slice(&u[..cw * ch]);
        self.recon_v.copy_from_slice(&v[..cw * ch]);
        self.has_ref = true;
        self.has_prev_ref = false;
        self.frame_num = 1;
        self.poc_base = self.display_index;
        self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = 1;
        let bits = (avcc_sample.len() as u64) * 8;
        self.rate_ctrl.update_after_frame_with_qp(bits, 0);
        let raw_yuv_bytes = w * h + 2 * cw * ch;
        let _ = topo;
        let receipt = ExecReceipt {
            operation: "h264_real_compress_frame".to_string(),
            device_id: "cpu:0".to_string(),
            engine: "owned-h264-ipcm-lossless".to_string(),
            threads: 1,
            bytes_processed: raw_yuv_bytes as u64,
            host_device_transfers: 0,
            fallback_used: false,
            fallback_reason: None,
            elapsed_us: start.elapsed().as_micros() as u64,
        };
        let composition_offset_frames = self.composition_offset();
        self.pictures_coded = self.pictures_coded.wrapping_add(1);
        let frame = CompressedFrame {
            avcc_sample,
            keyframe: true,
            qp_used: 0,
            pts_us,
            skipped_macroblocks: 0,
            intra_macroblocks: mb_w * mb_h,
            inter_macroblocks: 0,
            raw_yuv_bytes,
            composition_offset_frames,
        };
        (frame, receipt)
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
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        let start = Instant::now();
        let raw_yuv_bytes = y.len() + u.len() + v.len();
        let max_bits = self.rate_ctrl.picture_budget(is_idr);
        let mut qp = self.resolve_slice_qp(y, is_idr);
        let nal_header: u8 = if is_idr {
            0x65
        } else if kind == PictureKind::Anchor {
            0x41
        } else {
            0x01
        };
        let frame_num = if is_idr { 0 } else { self.frame_num & 0x0F };
        let poc_lsb = (self.poc_lsb() & 0xFF) as u32;
        let saved_idr_pic_id = self.idr_pic_id;

        let (mut avcc_sample, mut next_recon_y, mut next_recon_u, mut next_recon_v, skipped_mbs, intra_mbs, inter_mbs, num_slices);
        let mut attempt = 0u8;
        loop {
            self.idr_pic_id = saved_idr_pic_id;
            let res = self.encode_picture_slice_parallel_cabac_at_qp(
                topo, y, u, v, kind, is_idr, qp, attempt > 0,
            );
            let coded_bits = (res.0.len() as u64) * 8;
            if let Some(limit_bits) = max_bits {
                if coded_bits > limit_bits {
                    self.multipass_stats.max_bitrate_clamps += 1;
                    if qp < 51 {
                        self.rate_ctrl.reencode_passes = self.rate_ctrl.reencode_passes.saturating_add(1);
                        let ratio = (coded_bits as f64) / (limit_bits.max(1) as f64);
                        let jump = if attempt >= 6 {
                            51 - qp
                        } else {
                            ((6.0 * ratio.log2()).ceil() as u8).clamp(2, 16)
                        };
                        qp = qp.saturating_add(jump).min(51);
                        attempt = attempt.saturating_add(1);
                        self.next_recon_y = res.1;
                        self.next_recon_u = res.2;
                        self.next_recon_v = res.3;
                        continue;
                    }
                    if is_idr {
                        let (min_sample, min_y, min_u, min_v) = self
                            .enforce_idr_hard_ceiling(
                                y, u, v, 51, saved_idr_pic_id % 65535, poc_lsb,
                                limit_bits, res.7 > 1 && self.config.use_cabac, coded_bits,
                            )
                            .filter(|(sample, ..)| sample.len() as u64 * 8 <= limit_bits)
                            .unwrap_or_else(|| {
                                self.build_minimal_idr_slice_sample(saved_idr_pic_id, poc_lsb, 51)
                            });
                        let min_bits = (min_sample.len() as u64) * 8;
                        if min_bits <= limit_bits {
                            self.idr_pic_id = saved_idr_pic_id.wrapping_add(1);
                            avcc_sample = min_sample;
                            next_recon_y = min_y;
                            next_recon_u = min_u;
                            next_recon_v = min_v;
                            skipped_mbs = 0;
                            intra_mbs = self.mb_w * self.mb_h;
                            inter_mbs = 0;
                            num_slices = 1;
                            break;
                        }
                        self.idr_pic_id = saved_idr_pic_id;
                        self.next_recon_y = res.1;
                        self.next_recon_u = res.2;
                        self.next_recon_v = res.3;
                        let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                        return Err(format!(
                            "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} IDR frame: minimum compliant IDR is {min_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                            self.coded_w,
                            self.coded_h,
                            min_sample.len()
                        ));
                    }
                    if self.has_ref {
                        let skip_sample =
                            self.build_all_skip_p_slice_sample(frame_num, poc_lsb, 51, nal_header);
                        let skip_bits = (skip_sample.len() as u64) * 8;
                        if skip_bits <= limit_bits {
                            avcc_sample = skip_sample;
                            next_recon_y = self.recon_y.clone();
                            next_recon_u = self.recon_u.clone();
                            next_recon_v = self.recon_v.clone();
                            skipped_mbs = self.mb_w * self.mb_h;
                            intra_mbs = 0;
                            inter_mbs = 0;
                            num_slices = 1;
                            break;
                        }
                        self.idr_pic_id = saved_idr_pic_id;
                        self.next_recon_y = res.1;
                        self.next_recon_u = res.2;
                        self.next_recon_v = res.3;
                        let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                        return Err(format!(
                            "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} P-frame: minimum all-skip slice is {skip_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                            self.coded_w,
                            self.coded_h,
                            skip_sample.len()
                        ));
                    }
                    self.idr_pic_id = saved_idr_pic_id;
                    self.next_recon_y = res.1;
                    self.next_recon_u = res.2;
                    self.next_recon_v = res.3;
                    let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                    return Err(format!(
                        "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} frame: coded size {coded_bits} bits ({} bytes) exceeds allowed budget of {limit_bits} bits",
                        self.coded_w,
                        self.coded_h,
                        res.0.len()
                    ));
                }
            }
            avcc_sample = res.0;
            next_recon_y = res.1;
            next_recon_u = res.2;
            next_recon_v = res.3;
            skipped_mbs = res.4;
            intra_mbs = res.5;
            inter_mbs = res.6;
            num_slices = res.7;
            break;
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
            self.frame_num = if is_idr { 1 } else { (self.frame_num + 1) & 0x0F };
            if is_idr {
                self.poc_base = self.display_index;
            }
        }
        self.next_recon_y = next_recon_y;
        self.next_recon_u = next_recon_u;
        self.next_recon_v = next_recon_v;
        self.rate_ctrl.finish_sample(&mut avcc_sample, qp);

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
        Ok((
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
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_picture_slice_parallel_cabac_at_qp(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        kind: PictureKind,
        is_idr: bool,
        qp: u8,
        retry: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, usize, usize) {
        let qp_delta = i32::from(qp) - 26;
        let w = self.coded_w;
        let h = self.coded_h;
        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let w4 = mb_w * 4;
        let h4 = mb_h * 4;
        let cw = w / 2;
        let ch = h / 2;
        let frame_vaq_qps = if retry
            || qp >= 51
            || (matches!(self.config.rate_control, RateControlMode::Cqp { .. })
                && matches!(self.rate_ctrl.mode, RateControlMode::Cqp { .. }))
        {
            vec![qp; mb_w * mb_h]
        } else {
            compute_frame_vaq_qps(y, w, h, mb_w, mb_h, qp, self.rate_ctrl.qp_min, &self.rate_ctrl)
        };
        // Keep at least 8 macroblock rows (128 px) per slice so vertical intra
        // prediction, motion-vector prediction, and CABAC probability adaptation
        // stay intact while still saturating CPU cores on 1080p (8 slices) and
        // 4K (10-12 slices). During strict peak-bitrate clamping, collapse to a
        // single slice to eliminate per-slice header and CABAC reset overhead.
        let num_slices = if retry {
            1
        } else {
            cabac_slices(topo, mb_h)
        };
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
        let pps_transform_8x8 = self.config.resolved_profile_idc() == 100;
        for (slot, &(row_lo, row_hi)) in self.slice_scratch[..num_slices]
            .iter_mut()
            .zip(ranges.iter())
        {
            slot.prepare(row_lo, row_hi, mb_w, qp, is_idr);
            slot.st.pps_transform_8x8 = pps_transform_8x8;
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
                        bw.write_ue(0); // disable_deblocking_filter_idc = 0 (in-loop §8.7 deblocking, film tune -1,-1)
                        bw.write_se(-1); // slice_alpha_c0_offset_div2 (-1 -> alpha_off = -2)
                        bw.write_se(-1); // slice_beta_offset_div2 (-1 -> beta_off = -2)
                        bw.write_cabac_align_one_bits();
                        let mut cabac = CabacEncoder::new();
                        let mut ctx = init_cabac_contexts(CabacSliceType::I, qp);
                        let mut cur_qp = qp;
                        for mby in row_lo..row_hi {
                            for mbx in 0..mb_w {
                                let mbi = mby * mb_w + mbx;
                                let target_qp = vaq[mbi];
                                let lambda = lambda_satd_for_qp(target_qp);
                                let i16_cost = intra16_best_satd(
                                    y, &slot.recon_y, w, h, mbx, mby, row_lo, lambda,
                                );
                                let plan = intra4x4_plan_if_better(
                                    &slot.st, y, &slot.recon_y, w, h, mb_w, mbx, mby, target_qp,
                                    i16_cost,
                                );
                                encode_intra_mb_best_cabac(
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
                                    plan,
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
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1);
        } else {
            let mut hpel = std::mem::replace(&mut self.hpel_cache, HpelRef::new());
            if !retry {
                hpel.build_into(&self.recon_y, w, h);
            }
            let ref_y = &self.recon_y;
            let ref_u = &self.recon_u;
            let ref_v = &self.recon_v;
            let vaq = &frame_vaq_qps;
            let prev_mvs: &[(i32, i32)] = if self.prev_mvs.len() == mb_w * mb_h {
                &self.prev_mvs
            } else {
                &[]
            };
            let me_range: i32 = if w >= 1920 {
                32
            } else if w >= 1280 {
                24
            } else {
                16
            };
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
                        bw.write_ue(0); // disable_deblocking_filter_idc = 0 (in-loop §8.7 deblocking, film tune -1,-1)
                        bw.write_se(-1); // slice_alpha_c0_offset_div2 (-1 -> alpha_off = -2)
                        bw.write_se(-1); // slice_beta_offset_div2 (-1 -> beta_off = -2)
                        bw.write_cabac_align_one_bits();
                        let mut cabac = CabacEncoder::new();
                        let mut ctx = init_cabac_contexts(CabacSliceType::P, qp);
                        let mut cur_qp = qp;
                        let skip_thresh = u32::from(qp) * 12;
                        for mby in row_lo..row_hi {
                            for mbx in 0..mb_w {
                                let mbi = mby * mb_w + mbx;
                                let (mvp_x, mvp_y) = predict_mv_16x16_ref(
                                    &slot.mb_mvs,
                                    &slot.mb_refs,
                                    mb_w,
                                    mbx,
                                    mby,
                                    0,
                                    row_lo,
                                );
                                let (skip_x, skip_y) = predict_skip_mv_ref(
                                    &slot.mb_mvs,
                                    &slot.mb_refs,
                                    mb_w,
                                    mbx,
                                    mby,
                                    row_lo,
                                );
                                let skip_sad = sad_at_mv(y, &hpel, w, h, mbx, mby, skip_x, skip_y);
                                let mut skip_chroma = false;
                                if skip_sad <= skip_thresh {
                                    skip_chroma = chroma_skip_ok(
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
                                    );
                                }
                                let pre_skip = skip_sad <= skip_thresh && skip_chroma;
                                let (mvx, mvy, sad) = if pre_skip {
                                    (skip_x, skip_y, skip_sad)
                                } else {
                                    let mut cands = [(0i32, 0i32); 5];
                                    let mut nc = 0;
                                    cands[nc] = (skip_x, skip_y);
                                    nc += 1;
                                    if mbx > 0 && slot.mb_refs[mbi - 1] >= 0 {
                                        cands[nc] = slot.mb_mvs[mbi - 1];
                                        nc += 1;
                                    }
                                    if mby > row_lo {
                                        if slot.mb_refs[mbi - mb_w] >= 0 {
                                            cands[nc] = slot.mb_mvs[mbi - mb_w];
                                            nc += 1;
                                        }
                                        if mbx + 1 < mb_w && slot.mb_refs[mbi - mb_w + 1] >= 0 {
                                            cands[nc] = slot.mb_mvs[mbi - mb_w + 1];
                                            nc += 1;
                                        }
                                    }
                                    if let Some(&c) = prev_mvs.get(mbi) {
                                        cands[nc] = c;
                                        nc += 1;
                                    }
                                    rd_motion_search(
                                        y,
                                        &hpel,
                                        w,
                                        h,
                                        mbx,
                                        mby,
                                        mvp_x,
                                        mvp_y,
                                        &cands[..nc],
                                        lambda_satd_for_qp(qp),
                                        me_range,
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
                                    let lambda_satd = lambda_satd_for_qp(qp);
                                    let target_qp = vaq[mbi];
                                    // Intra-in-P can only win when the inter residual is
                                    // above the gate. Score Intra 16x16 and Intra 4x4 and
                                    // take the cheaper one.
                                    let mut prefer_intra = false;
                                    let mut intra_plan = None;
                                    if inter_satd > u32::from(qp) * 48 {
                                        let i16_cost = intra16_best_satd(
                                            y, &slot.recon_y, w, h, mbx, mby, row_lo, lambda_satd,
                                        );
                                        intra_plan = intra4x4_plan_if_better(
                                            &slot.st, y, &slot.recon_y, w, h, mb_w, mbx, mby,
                                            target_qp, i16_cost,
                                        );
                                        let intra_cost = intra_plan
                                            .as_ref()
                                            .map_or(i16_cost, |p| p.cost);
                                        prefer_intra = intra_cost.saturating_add(12 * lambda_satd)
                                            < inter_satd;
                                    }
                                    if prefer_intra {
                                        encode_intra_mb_best_cabac(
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
                                            intra_plan,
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
            self.hpel_cache = hpel;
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
        let mut avcc_sample = Vec::new();
        let mut deblock_info = Vec::with_capacity(mb_w * mb_h);
        for slot in self.slice_scratch[..num_slices].iter_mut() {
            avcc_sample.extend_from_slice(&(slot.nal.len() as u32).to_be_bytes());
            avcc_sample.extend_from_slice(&slot.nal);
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
        if !is_idr {
            self.prev_mvs.clear();
            self.prev_mvs.extend(
                deblock_info.iter().map(|m| (i32::from(m.mv_l0.0), i32::from(m.mv_l0.1))),
            );
        }
        // Apply ITU-T H.264 §8.7 in-loop deblocking (film tune -1/-1 -> -2/-2)
        // across the stitched frame so DPB references match compliant decoders
        // while preserving crisp AI-enhanced detail and preventing dark banding.
        deblock_frame_yuv420p(
            &mut next_recon_y,
            &mut next_recon_u,
            &mut next_recon_v,
            w,
            h,
            &deblock_info,
            -2,
            -2,
        );
        (
            avcc_sample,
            next_recon_y,
            next_recon_u,
            next_recon_v,
            skipped_mbs,
            intra_mbs,
            inter_mbs,
            num_slices,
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
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        let start = Instant::now();
        let raw_yuv_bytes = y.len() + u.len() + v.len();
        let max_bits = self.rate_ctrl.picture_budget(is_idr);
        let mut qp = self.resolve_slice_qp(y, is_idr);
        let nal_header = if is_idr {
            0x65
        } else if kind == PictureKind::Anchor {
            0x41
        } else {
            0x01
        };
        let frame_num = if is_idr { 0 } else { self.frame_num & 0x0F };
        let poc_lsb = (self.poc_lsb() & 0xFF) as u32;
        let saved_idr_pic_id = self.idr_pic_id;

        let (mut avcc_sample, next_recon_y, next_recon_u, next_recon_v, skipped_mbs, intra_mbs, inter_mbs, used_threads);
        let mut attempt = 0u8;
        loop {
            self.idr_pic_id = saved_idr_pic_id;
            let res = self.encode_picture_slice_serial_at_qp(topo, y, u, v, kind, is_idr, qp, attempt > 0);
            let coded_bits = (res.0.len() as u64) * 8;
            if let Some(limit_bits) = max_bits {
                if coded_bits > limit_bits {
                    self.multipass_stats.max_bitrate_clamps += 1;
                    if qp < 51 {
                        self.rate_ctrl.reencode_passes = self.rate_ctrl.reencode_passes.saturating_add(1);
                        let ratio = (coded_bits as f64) / (limit_bits.max(1) as f64);
                        let jump = if attempt >= 6 {
                            51 - qp
                        } else {
                            ((6.0 * ratio.log2()).ceil() as u8).clamp(2, 16)
                        };
                        qp = qp.saturating_add(jump).min(51);
                        attempt = attempt.saturating_add(1);
                        continue;
                    }
                    if is_idr {
                        let (min_sample, min_y, min_u, min_v) = self
                            .enforce_idr_hard_ceiling(
                                y, u, v, 51, saved_idr_pic_id % 65535, poc_lsb,
                                limit_bits, res.7 > 1 && self.config.use_cabac, coded_bits,
                            )
                            .filter(|(sample, ..)| sample.len() as u64 * 8 <= limit_bits)
                            .unwrap_or_else(|| {
                                self.build_minimal_idr_slice_sample(saved_idr_pic_id, poc_lsb, 51)
                            });
                        let min_bits = (min_sample.len() as u64) * 8;
                        if min_bits <= limit_bits {
                            self.idr_pic_id = saved_idr_pic_id.wrapping_add(1);
                            avcc_sample = min_sample;
                            next_recon_y = min_y;
                            next_recon_u = min_u;
                            next_recon_v = min_v;
                            skipped_mbs = 0;
                            intra_mbs = self.mb_w * self.mb_h;
                            inter_mbs = 0;
                            used_threads = 1;
                            break;
                        }
                        self.idr_pic_id = saved_idr_pic_id;
                        let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                        return Err(format!(
                            "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} IDR frame: minimum compliant IDR is {min_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                            self.coded_w,
                            self.coded_h,
                            min_sample.len()
                        ));
                    }
                    if self.has_ref {
                        let skip_sample =
                            self.build_all_skip_p_slice_sample(frame_num, poc_lsb, 51, nal_header);
                        let skip_bits = (skip_sample.len() as u64) * 8;
                        if skip_bits <= limit_bits {
                            avcc_sample = skip_sample;
                            next_recon_y = self.recon_y.clone();
                            next_recon_u = self.recon_u.clone();
                            next_recon_v = self.recon_v.clone();
                            skipped_mbs = self.mb_w * self.mb_h;
                            intra_mbs = 0;
                            inter_mbs = 0;
                            used_threads = 1;
                            break;
                        }
                        self.idr_pic_id = saved_idr_pic_id;
                        let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                        return Err(format!(
                            "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} P-frame: minimum all-skip slice is {skip_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                            self.coded_w,
                            self.coded_h,
                            skip_sample.len()
                        ));
                    }
                    self.idr_pic_id = saved_idr_pic_id;
                    let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                    return Err(format!(
                        "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} frame: coded size {coded_bits} bits ({} bytes) exceeds allowed budget of {limit_bits} bits",
                        self.coded_w,
                        self.coded_h,
                        res.0.len()
                    ));
                }
            }
            avcc_sample = res.0;
            next_recon_y = res.1;
            next_recon_u = res.2;
            next_recon_v = res.3;
            skipped_mbs = res.4;
            intra_mbs = res.5;
            inter_mbs = res.6;
            used_threads = res.7;
            break;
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
            self.frame_num = if is_idr { 1 } else { (self.frame_num + 1) & 0x0F };
            if is_idr {
                self.poc_base = self.display_index;
            }
        }
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr = if is_idr { 1 } else { self.frames_since_idr + 1 };
        self.rate_ctrl.finish_sample(&mut avcc_sample, qp);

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

        Ok((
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
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_picture_slice_serial_at_qp(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        kind: PictureKind,
        is_idr: bool,
        qp: u8,
        retry: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, usize, usize) {
        let qp_delta = i32::from(qp) - 26;

        let mut bw = BitWriter::new();
        let mut next_recon_y = vec![128u8; self.coded_w * self.coded_h];
        let mut next_recon_u = vec![128u8; (self.coded_w / 2) * (self.coded_h / 2)];
        let mut next_recon_v = vec![128u8; (self.coded_w / 2) * (self.coded_h / 2)];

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
        let frame_vaq_qps = if retry
            || qp >= 51
            || (matches!(self.config.rate_control, RateControlMode::Cqp { .. })
                && matches!(self.rate_ctrl.mode, RateControlMode::Cqp { .. }))
        {
            vec![qp; self.mb_w * self.mb_h]
        } else {
            compute_frame_vaq_qps(y, self.coded_w, self.coded_h, self.mb_w, self.mb_h, qp, self.rate_ctrl.qp_min, &self.rate_ctrl)
        };
        let mut frame_mvs = vec![(0i32, 0i32); self.mb_w * self.mb_h];

        let mut skipped_mbs = 0usize;
        let mut intra_mbs = 0usize;
        let mut inter_mbs = 0usize;
        let mut used_threads = 1usize;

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
                            self.coded_w,
                            self.coded_h,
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
                            self.coded_w,
                            self.coded_h,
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
            let hpel = HpelRef::build(&self.recon_y, self.coded_w, self.coded_h);
            let w = self.coded_w;
            let h = self.coded_h;
            let (mvs, me_receipt) =
                parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
                    diamond_motion_search(y, &hpel, w, h, mbx, mby, 0, 0)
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
                let w = self.coded_w;
                let h = self.coded_h;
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
                st.pps_transform_8x8 = self.config.resolved_profile_idc() == 100;
                let mut cur_qp = qp;
                let total_mbs = self.mb_w * self.mb_h;
                for (idx, &(mvx, mvy, sad)) in mvs.iter().enumerate() {
                    let (mbx, mby) = mb_coords[idx];
                    let (mvp_x, mvp_y) = predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0, 0);
                    let (skip_x, skip_y) = predict_skip_mv_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0);
                    let skip_thresh = u32::from(qp) * 10;
                    let can_skip = mvx == skip_x
                        && mvy == skip_y
                        && sad <= skip_thresh
                        && chroma_skip_ok(u, v, &self.recon_u, &self.recon_v, self.coded_w, self.coded_h, mbx, mby, skip_x, skip_y, qp);

                    let left_not_skip = mbx > 0 && !st.mb_skipped[st.mb_idx(mbx - 1, mby)];
                    let top_not_skip = mby > 0 && !st.mb_skipped[st.mb_idx(mbx, mby - 1)];

                    if can_skip {
                        cabac.encode_mb_skip_flag(&mut ctx, CabacSliceType::P, left_not_skip, top_not_skip, true);
                        st.mark_skip(mbx, mby);
                        copy_mb_from_ref(
                            &self.recon_y, &self.recon_u, &self.recon_v,
                            &mut next_recon_y, &mut next_recon_u, &mut next_recon_v,
                            self.coded_w, self.coded_h, mbx, mby, skip_x, skip_y,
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
                            let ip = build_intra16_pred(&next_recon_y, self.coded_w, self.coded_h, mbx, mby, u32::from(mode), 0);
                            let isatd = mb_satd_16x16(y, self.coded_w, self.coded_h, mbx * 16, mby * 16, &ip);
                            if isatd < best_intra_satd {
                                best_intra_satd = isatd;
                            }
                        }
                        let mut inter_pred_i = [0i32; 256];
                        predict_luma_block_qpel(&self.recon_y, self.coded_w, self.coded_h, mbx * 16, mby * 16, mvx, mvy, &mut inter_pred_i);
                        let mut inter_pred_mb = [0u8; 256];
                        for i in 0..256 {
                            inter_pred_mb[i] = inter_pred_i[i] as u8;
                        }
                        let inter_satd = mb_satd_16x16(y, self.coded_w, self.coded_h, mbx * 16, mby * 16, &inter_pred_mb);
                        let lambda_satd = (0.85_f64 * 2.0_f64.powf((f64::from(qp) - 12.0) / 6.0)).max(1.0) as u32;
                        let prefer_intra = best_intra_satd + 12 * lambda_satd < inter_satd && inter_satd > u32::from(qp) * 48;
                        if prefer_intra {
                            let target_qp = frame_vaq_qps[mby * self.mb_w + mbx];
                            encode_intra_16x16_mb_cabac(
                                &mut cabac, &mut ctx, &mut st,
                                y, u, v,
                                &mut next_recon_y, &mut next_recon_u, &mut next_recon_v,
                                &mut nz_luma,
                                self.coded_w, self.coded_h, self.mb_w, mbx, mby, target_qp, &mut cur_qp, true,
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
                                let (mvp1_x, mvp1_y) = predict_mv_16x16_ref(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 1, 0);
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
                                self.coded_w, self.coded_h, self.mb_w, mbx, mby,
                                c_mvx, c_mvy, c_mvpx, c_mvpy, target_qp, &mut cur_qp,
                                multi_ref, chosen_ref, left_ref_nz, top_ref_nz,
                                false, 0, None,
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
                        self.coded_w,
                        self.coded_h,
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
                        self.coded_w,
                        self.coded_h,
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
                            self.coded_w,
                            self.coded_h,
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
                        self.coded_w,
                        self.coded_h,
                        self.mb_w,
                        mbx,
                        mby,
                        mvx,
                        mvy,
                        mvp_x,
                        mvp_y,
                        qp,
                        self.config.resolved_profile_idc() == 100,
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
            self.coded_w,
            self.coded_h,
            &deblock_info,
            0,
            0,
        );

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

        (
            avcc_sample,
            next_recon_y,
            next_recon_u,
            next_recon_v,
            skipped_mbs,
            intra_mbs,
            inter_mbs,
            used_threads,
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
        self.try_encode_picture(topo, y, u, v, pts_us, force_keyframe)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible variant of `encode_picture` that returns `Err` instead of emitting
    /// an oversized sample when a user-configured hard maximum bitrate cannot be met.
    pub fn try_encode_picture(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String> {
        if self.needs_padding(y) {
            let (py, pu, pv) = self.pad_to_coded(y, u, v);
            return self.try_encode_picture(topo, &py, &pu, &pv, pts_us, force_keyframe);
        }
        self.recon_display.take();
        let display_index = self.pictures_seen;
        let waiting = self.b_frames();
        let period = u64::from(waiting) + 1;
        if waiting == 0 || display_index % period == 0 {
            let out = self.code_anchor(topo, y, u, v, pts_us, force_keyframe, display_index)?;
            self.pictures_seen = self.pictures_seen.wrapping_add(1);
            Ok(out)
        } else {
            self.pictures_seen = self.pictures_seen.wrapping_add(1);
            self.pending_pictures.push_back(PendingPicture {
                y: y.to_vec(),
                u: u.to_vec(),
                v: v.to_vec(),
                pts_us,
                display_index,
            });
            Ok(Vec::new())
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
        self.try_flush_pictures(topo)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible variant of `flush_pictures` that enforces any configured hard
    /// maximum bitrate cap strictly.
    pub fn try_flush_pictures(
        &mut self,
        topo: &ComputeTopology,
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String> {
        self.recon_display.take();
        let mut out = Vec::new();
        while let Some(picture) = self.pending_pictures.pop_back() {
            out.push(self.code_waiting_picture(topo, picture)?);
        }
        Ok(out)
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
    ) -> Result<Vec<(CompressedFrame, ExecReceipt)>, String> {
        let is_idr = self.picture_is_idr(y, force_keyframe);
        let mut out = Vec::new();
        if is_idr {
            // The pictures that wait for this one are shown before it, so
            // they are coded first and are predicted from the picture before
            // them.
            while let Some(picture) = self.pending_pictures.pop_back() {
                out.push(self.code_waiting_picture(topo, picture)?);
            }
        }
        self.display_index = display_index;
        // The refresh picture itself belongs to the new POC epoch. Waiting
        // pictures above still belong to the old one and must be drained first.
        if is_idr {
            self.poc_base = display_index;
        }
        let (frame, receipt) =
            self.encode_picture_slice(topo, y, u, v, pts_us, PictureKind::Anchor, is_idr)?;
        out.push((frame, receipt));
        if !is_idr {
            // The pictures that wait for this one are predicted from this one
            // and from the picture before it.
            while let Some(picture) = self.pending_pictures.pop_back() {
                out.push(self.code_b_picture(topo, picture)?);
            }
        }
        Ok(out)
    }

    /// Code a picture that waits for a later picture that is not there.
    ///
    /// The picture is predicted from the picture before it and it is not kept
    /// as a reference.
    fn code_waiting_picture(
        &mut self,
        topo: &ComputeTopology,
        picture: PendingPicture,
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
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
    ) -> Result<(CompressedFrame, ExecReceipt), String> {
        let start = Instant::now();
        self.display_index = picture.display_index;
        let raw_yuv_bytes = picture.y.len() + picture.u.len() + picture.v.len();
        let total_mbs = self.mb_w * self.mb_h;
        let max_bits = self.rate_ctrl.max_allowed_frame_bits(false);
        let mut qp = self.rate_ctrl.select_qp(false);
        let frame_num = self.frame_num & 0x0F;
        let poc_lsb = (self.poc_lsb() & 0xFF) as u32;

        let (mut avcc_sample, used_threads, skipped_mbs, inter_mbs);
        let mut attempt = 0u8;
        loop {
            let (cand, thr) = self.code_b_picture_at_qp(topo, &picture, qp);
            let coded_bits = (cand.len() as u64) * 8;
            if let Some(limit_bits) = max_bits {
                if coded_bits > limit_bits {
                    if qp < 51 {
                        self.rate_ctrl.reencode_passes = self.rate_ctrl.reencode_passes.saturating_add(1);
                        let ratio = (coded_bits as f64) / (limit_bits.max(1) as f64);
                        let jump = if attempt >= 6 {
                            51 - qp
                        } else {
                            ((6.0 * ratio.log2()).ceil() as u8).clamp(2, 16)
                        };
                        qp = qp.saturating_add(jump).min(51);
                        attempt = attempt.saturating_add(1);
                        continue;
                    }
                    if self.has_ref {
                        let skip_sample =
                            self.build_all_skip_p_slice_sample(frame_num, poc_lsb, 51, 0x01);
                        let skip_bits = (skip_sample.len() as u64) * 8;
                        if skip_bits <= limit_bits {
                            avcc_sample = skip_sample;
                            used_threads = 1;
                            skipped_mbs = total_mbs;
                            inter_mbs = 0;
                            break;
                        }
                        let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                        return Err(format!(
                            "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} B-frame: minimum all-skip slice is {skip_bits} bits ({} bytes), exceeding allowed budget of {limit_bits} bits",
                            self.coded_w,
                            self.coded_h,
                            skip_sample.len()
                        ));
                    }
                    let cap_kbps = self.rate_ctrl.hard_max_bitrate_kbps().unwrap_or(0);
                    return Err(format!(
                        "H.264 hard maximum bitrate ({cap_kbps} kbps) cannot be satisfied for {}x{} B-frame: coded size {coded_bits} bits ({} bytes) exceeds allowed budget of {limit_bits} bits",
                        self.coded_w,
                        self.coded_h,
                        cand.len()
                    ));
                }
            }
            avcc_sample = cand;
            used_threads = thr;
            skipped_mbs = 0;
            inter_mbs = total_mbs;
            break;
        }

        // The picture is not kept as a reference, so the pictures that follow
        // it are still predicted from the picture before it.
        self.frame_count = self.frame_count.wrapping_add(1);
        self.frames_since_idr += 1;
        self.rate_ctrl.finish_sample(&mut avcc_sample, qp);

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

        Ok((
            CompressedFrame {
                avcc_sample,
                keyframe: false,
                qp_used: qp,
                pts_us: picture.pts_us,
                skipped_macroblocks: skipped_mbs,
                intra_macroblocks: 0,
                inter_macroblocks: inter_mbs,
                raw_yuv_bytes,
                composition_offset_frames,
            },
            receipt,
        ))
    }

    fn code_b_picture_at_qp(
        &self,
        topo: &ComputeTopology,
        picture: &PendingPicture,
        qp: u8,
    ) -> (Vec<u8>, usize) {
        let qp_delta = i32::from(qp) - 26;
        let w = self.coded_w;
        let h = self.coded_h;

        let mut bw = BitWriter::new();
        let mut next_recon_y = vec![128u8; w * h];
        let mut next_recon_u = vec![128u8; (w / 2) * (h / 2)];
        let mut next_recon_v = vec![128u8; (w / 2) * (h / 2)];
        let w4 = self.mb_w * 4;
        let mut nz_luma = vec![0u8; w4 * self.mb_h * 4];
        let mut mb_qps = vec![qp; self.mb_w * self.mb_h];
        let mb_is_intra = vec![false; self.mb_w * self.mb_h];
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
            &self.rate_ctrl,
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
                diamond_motion_search(&picture.y, &hpel_l0, w, h, mbx, mby, 0, 0)
            });
        let used_threads = me_receipt.threads;
        let (mvs_l1, _) = parallel_map(topo, "h264_motion_search", &mb_coords, |&(mbx, mby)| {
            diamond_motion_search(&picture.y, &hpel_l1, w, h, mbx, mby, 0, 0)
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
        st.pps_transform_8x8 = self.config.resolved_profile_idc() == 100;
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
                predict_mv_16x16_b_list(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 0, 0);
            let (mvp_l1x, mvp_l1y) =
                predict_mv_16x16_b_list(&mb_mvs, &mb_refs, self.mb_w, mbx, mby, 1, 0);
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
                None,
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

        let nal = rbsp_to_ebsp(0x01, &bw.into_bytes());
        let mut avcc_sample = Vec::with_capacity(4 + nal.len());
        avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&nal);
        (avcc_sample, used_threads)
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

/// Progressive intra residual suppression tiers used when an IDR picture at
/// maximum quantizer (`QP = 51`) still exceeds the hard per-frame bit ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntraCeilingTier {
    /// Full QP 51 residuals collapsed into a single slice (eliminates multi-slice overhead).
    SingleSliceFull,
    /// Suppress luma and chroma AC residuals; keep luma DC (4x4) and chroma DC (2x2).
    DcOnly,
    /// Keep luma DC (4x4) only; zero luma AC and chroma DC+AC (`cbp_chroma = 0`).
    LumaDcOnly,
    /// Keep only macroblock mean luma DC (`dc_q[0]`), zeroing higher DC terms, AC, and chroma.
    MeanLumaDc,
    /// Keep `dc_q[0]` only when `|dc_q[0]| >= 2` (coarsened deadzone).
    CoarseMeanLumaDc,
    /// Minimum-bit valid ITU-T H.264 `I_16x16` IDR picture (all zero residuals).
    ZeroResidual,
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
/// ITU-T H.264 §8.4.1.3.1 median MV prediction for 16x16 P-slice macroblocks.
///
/// `mb_refs[i]` is the neighbour's `ref_idx_l0` (`0` or `1`, or `-1` for intra).
/// Every L0-predicted neighbour contributes its motion vector to the median even
/// when its `ref_idx_l0` differs from `cur_ref`; only the single-match shortcut
/// tests `ref == cur_ref`.
fn predict_mv_16x16_ref(
    mb_mvs: &[(i32, i32)],
    mb_refs: &[i8],
    mb_w: usize,
    mbx: usize,
    mby: usize,
    cur_ref: i8,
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

    // ITU-T H.264 §8.4.1.3.1: when B and C are unavailable and A is available,
    // use A's MV directly regardless of ref_idx.
    if !avail_b && idx_c.is_none() && avail_a {
        return mv_a;
    }

    let matches_a = ref_a == cur_ref;
    let matches_b = ref_b == cur_ref;
    let matches_c = ref_c == cur_ref;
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

/// ITU-T H.264 §8.4.1.3.1 median MV prediction for unipred 16x16 B-slice
/// macroblocks where each list has a single reference (`ref_idx = 0`).
///
/// `mb_refs[i]` is the neighbour's chosen list (`0` = L0, `1` = L1). A
/// neighbouring macroblock predicted from the other list has `ref = -1` and
/// `mv = (0, 0)` on `cur_list`.
fn predict_mv_16x16_b_list(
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

    if !avail_b && idx_c.is_none() && avail_a {
        return mv_a;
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
            #[allow(unused_variables)]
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
                vraw[dy][c] = hpel_v_raw(plane, w, ux + c, row_y);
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
                    let p = std::slice::from_raw_parts(prow, w);
                    let mut put = |x: usize, value: i32| {
                        row_tmp[x] = value as i16;
                        row_hh[x] = ((value + 16) >> 5).clamp(0, 255) as u8;
                    };
                    if w >= 6 {
                        for x in 0..2 {
                            put(x, hpel_h_edge(prow, w, x));
                        }
                        let tmp_mid = &mut row_tmp[2..w - 3];
                        let hh_mid = &mut row_hh[2..w - 3];
                        for ((win, t), o) in p.windows(6).zip(tmp_mid.iter_mut()).zip(hh_mid.iter_mut()) {
                            let value = i32::from(win[0]) - 5 * i32::from(win[1])
                                + 20 * i32::from(win[2])
                                + 20 * i32::from(win[3])
                                - 5 * i32::from(win[4])
                                + i32::from(win[5]);
                            *t = value as i16;
                            *o = ((value + 16) >> 5).clamp(0, 255) as u8;
                        }
                        let mut put = |x: usize, value: i32| {
                            row_tmp[x] = value as i16;
                            row_hh[x] = ((value + 16) >> 5).clamp(0, 255) as u8;
                        };
                        for x in w - 3..w {
                            put(x, hpel_h_edge(prow, w, x));
                        }
                    } else {
                        for x in 0..w {
                            put(x, hpel_h_edge(prow, w, x));
                        }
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

/// Sum of absolute differences of two interior 16x16 blocks with SSE2
/// (`psadbw`). SSE2 is part of the x86_64 baseline, so no runtime check is
/// needed.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sad16_block_sse2(a: *const u8, b: *const u8, stride_a: usize, stride_b: usize) -> u32 {
    use std::arch::x86_64::*;
    let mut acc = _mm_setzero_si128();
    for row in 0..16 {
        let va = _mm_loadu_si128(a.add(row * stride_a) as *const __m128i);
        let vb = _mm_loadu_si128(b.add(row * stride_b) as *const __m128i);
        acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
    }
    (_mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8))) as u32
}

/// SAD against the rounded average of two blocks with SSE2. `pavgb` computes
/// `(a + b + 1) >> 1`, exactly the H.264 quarter-sample average.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sad16_avg_sse2(
    cur: *const u8,
    a: *const u8,
    b: *const u8,
    stride_cur: usize,
    stride_a: usize,
    stride_b: usize,
) -> u32 {
    use std::arch::x86_64::*;
    let mut acc = _mm_setzero_si128();
    for row in 0..16 {
        let vc = _mm_loadu_si128(cur.add(row * stride_cur) as *const __m128i);
        let va = _mm_loadu_si128(a.add(row * stride_a) as *const __m128i);
        let vb = _mm_loadu_si128(b.add(row * stride_b) as *const __m128i);
        acc = _mm_add_epi64(acc, _mm_sad_epu8(vc, _mm_avg_epu8(va, vb)));
    }
    (_mm_cvtsi128_si32(acc) + _mm_cvtsi128_si32(_mm_srli_si128(acc, 8))) as u32
}

#[inline]
unsafe fn sad16_block(a: *const u8, b: *const u8, stride_a: usize, stride_b: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return sad16_block_neon(a, b, stride_a, stride_b);
    }
    #[cfg(target_arch = "x86_64")]
    {
        return sad16_block_sse2(a, b, stride_a, stride_b);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
    #[cfg(target_arch = "x86_64")]
    {
        return sad16_avg_sse2(cur, a, b, stride_cur, stride_a, stride_b);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
    if bx + 16 <= w as i32 && by + 16 <= h as i32 {
        let phase = ((qy & 3) * 4 + (qx & 3)) as usize;
        let ix = bx + (qx >> 2);
        let iy = by + (qy >> 2);
        // Phases averaging two planes read one sample further right/down.
        if ix >= 0 && iy >= 0 && ix + 17 <= w as i32 && iy + 17 <= h as i32 {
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

/// Approximate bits of one motion vector difference component (signed
/// Exp-Golomb length of the quarter-pel difference).
#[inline]
fn mvd_comp_bits(d: i32) -> u32 {
    let code = (d.unsigned_abs() << 1) + 1;
    2 * (31 - code.leading_zeros()) + 1
}

/// Rate-aware 16x16 motion search (returns quarter-pel MV and its raw SAD).
///
/// The search starts from the best of the motion predictor, the zero vector
/// and the supplied candidate vectors (neighbours, co-located vector of the
/// previous picture), runs a hexagon search with a square refinement inside
/// `range` full-pel samples of the predictor, falls back to a coarse
/// multi-scale pattern when the match is still poor, and finishes with
/// half-pel and quarter-pel refinement. Every stage scores
/// `SAD + lambda * bits(mv - mvp)`, so vectors that are cheap to code win
/// ties and the field stays smooth.
#[allow(clippy::too_many_arguments)]
fn rd_motion_search(
    cur_y: &[u8],
    hpel: &HpelRef,
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    mvp_x: i32,
    mvp_y: i32,
    candidates: &[(i32, i32)],
    lambda: u32,
    range: i32,
) -> (i32, i32, u32) {
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    let cur_base = (by as usize) * w + (bx as usize);
    let block_inside = bx + 16 <= w as i32 && by + 16 <= h as i32;
    let sad_qpel = |qx: i32, qy: i32| -> u32 {
        if block_inside {
            let ix = bx + (qx >> 2);
            let iy = by + (qy >> 2);
            // Phases that average two planes may read one sample further
            // right or down.
            if ix >= 0 && iy >= 0 && ix + 17 <= w as i32 && iy + 17 <= h as i32 {
                let phase = ((qy & 3) * 4 + (qx & 3)) as usize;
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
        sad_at_mv(cur_y, hpel, w, h, mbx, mby, qx, qy)
    };
    let mv_cost = |qx: i32, qy: i32| -> u32 { lambda * (mvd_comp_bits(qx - mvp_x) + mvd_comp_bits(qy - mvp_y)) };

    // Exact predictor first: a near-perfect match costs no vector bits.
    let mvp_sad = sad_qpel(mvp_x, mvp_y);
    if mvp_sad < 128 {
        return (mvp_x, mvp_y, mvp_sad);
    }

    // Full-pel search window around the predictor: ITU-T H.264 Table A-1
    // Level 3.1+ specifies MaxVmvR = +/-512 full-pel (+/-2048 qpel), and
    // horizontal vectors stay within +/-2048 full-pel; +/-500 full-pel
    // leaves headroom for the +/-3 qpel sub-pel refinement pass.
    let cx0 = (mvp_x + 2) >> 2;
    let cy0 = (mvp_y + 2) >> 2;
    let lo_x = (cx0 - range).max(-bx - 64).max(-2048);
    let hi_x = (cx0 + range).min(w as i32 - bx + 48).min(2047);
    let lo_y = (cy0 - range).max(-by - 64).max(-500);
    let hi_y = (cy0 + range).min(h as i32 - by + 48).min(500);
    let in_window = |dx: i32, dy: i32| dx >= lo_x && dx <= hi_x && dy >= lo_y && dy <= hi_y;
    let cost_int = |dx: i32, dy: i32| -> (u32, u32) {
        let s = sad_qpel(dx * 4, dy * 4);
        (s + mv_cost(dx * 4, dy * 4), s)
    };

    let mut best_dx = cx0.clamp(lo_x, hi_x);
    let mut best_dy = cy0.clamp(lo_y, hi_y);
    let (mut best_cost, mut best_raw) = cost_int(best_dx, best_dy);
    let try_int = |dx: i32, dy: i32, best_dx: &mut i32, best_dy: &mut i32, best_cost: &mut u32, best_raw: &mut u32| -> bool {
        if !in_window(dx, dy) || (dx == *best_dx && dy == *best_dy) {
            return false;
        }
        let (c, s) = cost_int(dx, dy);
        if c < *best_cost {
            *best_cost = c;
            *best_raw = s;
            *best_dx = dx;
            *best_dy = dy;
            true
        } else {
            false
        }
    };
    try_int(0, 0, &mut best_dx, &mut best_dy, &mut best_cost, &mut best_raw);
    for &(qx, qy) in candidates {
        try_int((qx + 2) >> 2, (qy + 2) >> 2, &mut best_dx, &mut best_dy, &mut best_cost, &mut best_raw);
    }

    if best_raw >= 160 {
        // Poor start: coarse multi-scale probe to catch large motion.
        if best_raw > 1400 {
            for step in [16, 8, 4] {
                if step > range {
                    continue;
                }
                let (sx, sy) = (best_dx, best_dy);
                for (ux, uy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    try_int(sx + ux * step, sy + uy * step, &mut best_dx, &mut best_dy, &mut best_cost, &mut best_raw);
                }
            }
        }
        // Hexagon search.
        const HEX: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];
        for _ in 0..(range / 2).max(2) {
            let (sx, sy) = (best_dx, best_dy);
            let mut moved = false;
            for (ux, uy) in HEX {
                moved |= try_int(sx + ux, sy + uy, &mut best_dx, &mut best_dy, &mut best_cost, &mut best_raw);
            }
            if !moved {
                break;
            }
        }
        // Square refinement.
        let (sx, sy) = (best_dx, best_dy);
        for (ux, uy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
            try_int(sx + ux, sy + uy, &mut best_dx, &mut best_dy, &mut best_cost, &mut best_raw);
        }
    }

    // Half-pel then quarter-pel refinement on the same rate-aware cost.
    let mut best_qx = best_dx * 4;
    let mut best_qy = best_dy * 4;
    if (mvp_x - best_qx).abs() <= 2 && (mvp_y - best_qy).abs() <= 2 {
        let c = mvp_sad + mv_cost(mvp_x, mvp_y);
        if c < best_cost {
            best_cost = c;
            best_raw = mvp_sad;
            best_qx = mvp_x;
            best_qy = mvp_y;
        }
    }
    for scale in [2, 1] {
        let (sx, sy) = (best_qx, best_qy);
        for (ux, uy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
            let qx = sx + ux * scale;
            let qy = sy + uy * scale;
            let s = sad_qpel(qx, qy);
            let c = s + mv_cost(qx, qy);
            if c < best_cost {
                best_cost = c;
                best_raw = s;
                best_qx = qx;
                best_qy = qy;
            }
        }
    }
    (best_qx, best_qy, best_raw)
}

/// Multi-scale +/-16 integer diamond search + half-pel + quarter-pel refinement (returns quarter-pel MV).
fn diamond_motion_search(
    cur_y: &[u8],
    hpel: &HpelRef,
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    start_dx: i32,
    start_dy: i32,
) -> (i32, i32, u32) {
    let ref_y = &hpel.full;
    let bx = (mbx * 16) as i32;
    let by = (mby * 16) as i32;
    let interior = bx >= 20 && by >= 20 && bx + 36 <= w as i32 && by + 36 <= h as i32;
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
    let mut best_dx = (start_dx >> 2).clamp(-16, 16);
    let mut best_dy = (start_dy >> 2).clamp(-16, 16);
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

    let coarse_steps: [i32; 4] = [8, 4, 2, 1];
    let local_steps: [i32; 2] = [2, 1];
    let steps: &[i32] = if best_sad > 1400 { &coarse_steps } else { &local_steps };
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
    transform_quant_recon_chroma_8x8_mode(src, pred, recon, cw, ch, mbx, mby, qpc, intra, true)
}

#[allow(clippy::too_many_arguments)]
fn transform_quant_recon_chroma_8x8_mode(
    src: &[u8],
    pred: &[u8; 64],
    recon: &mut [u8],
    cw: usize,
    ch: usize,
    mbx: usize,
    mby: usize,
    qpc: u8,
    intra: bool,
    keep_ac: bool,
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
            if keep_ac {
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
    pps_transform_8x8: bool,
    /// Intra 4x4 prediction mode per 4x4 luma block (raster over the picture).
    i4_modes: Vec<u8>,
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
            pps_transform_8x8: true,
            i4_modes: vec![2; total * 16],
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
fn compute_frame_vaq_qps(y: &[u8], w: usize, h: usize, mb_w: usize, mb_h: usize, slice_qp: u8, vaq_floor: u8, control: &RateController) -> Vec<u8> {
    let total = mb_w * mb_h;
    if matches!(control.mode, RateControlMode::Cqp { .. }) {
        return vec![slice_qp; total];
    }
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
    let qlo = i32::from(vaq_floor.min(51));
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
    if has_left {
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
    if has_top {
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

/// Rate-distortion multiplier in the SATD domain (`0.85 * 2^((qp - 12) / 6)`).
#[inline]
fn lambda_satd_for_qp(qp: u8) -> u32 {
    const POW6: [f64; 6] = [
        1.0,
        1.122_462_048_309_373,
        1.259_921_049_894_873_2,
        1.414_213_562_373_095,
        1.587_401_051_968_199_4,
        1.781_797_436_280_678_5,
    ];
    let q = i32::from(qp.min(51)) - 12;
    if q <= 0 {
        return 1;
    }
    ((0.85 * POW6[(q % 6) as usize] * f64::from(1u32 << (q / 6))) as u32).max(1)
}

/// Hadamard SATD of one 4x4 residual block.
#[inline]
fn satd_4x4_residual(d: &[i32; 16]) -> u32 {
    let mut t = [0i32; 16];
    for r in 0..4 {
        let a0 = d[r * 4] + d[r * 4 + 1];
        let a1 = d[r * 4] - d[r * 4 + 1];
        let a2 = d[r * 4 + 2] + d[r * 4 + 3];
        let a3 = d[r * 4 + 2] - d[r * 4 + 3];
        t[r * 4] = a0 + a2;
        t[r * 4 + 1] = a1 + a3;
        t[r * 4 + 2] = a0 - a2;
        t[r * 4 + 3] = a1 - a3;
    }
    let mut sum = 0u32;
    for c in 0..4 {
        let a0 = t[c] + t[4 + c];
        let a1 = t[c] - t[4 + c];
        let a2 = t[8 + c] + t[12 + c];
        let a3 = t[8 + c] - t[12 + c];
        sum += (a0 + a2).unsigned_abs()
            + (a1 + a3).unsigned_abs()
            + (a0 - a2).unsigned_abs()
            + (a1 - a3).unsigned_abs();
    }
    (sum + 1) >> 1
}

/// ITU-T H.264 §8.3.1.2 Intra_4x4 sample prediction.
///
/// `top[0]` is p[-1,-1] and `top[1..=8]` are p[0..=7,-1] (the caller has
/// already substituted p[3,-1] for an unavailable top-right). `left[0]` is
/// p[-1,-1] and `left[1..=4]` are p[-1,0..=3].
#[inline]
fn intra4x4_predict(
    mode: u8,
    top: &[i32; 9],
    left: &[i32; 5],
    has_top: bool,
    has_left: bool,
    out: &mut [i32; 16],
) {
    let t = |i: i32| top[(i + 1) as usize];
    let l = |j: i32| left[(j + 1) as usize];
    for y in 0..4i32 {
        for x in 0..4i32 {
            let v = match mode {
                0 => t(x),
                1 => l(y),
                3 => {
                    if x == 3 && y == 3 {
                        (t(6) + 3 * t(7) + 2) >> 2
                    } else {
                        (t(x + y) + 2 * t(x + y + 1) + t(x + y + 2) + 2) >> 2
                    }
                }
                4 => {
                    if x > y {
                        (t(x - y - 2) + 2 * t(x - y - 1) + t(x - y) + 2) >> 2
                    } else if x < y {
                        (l(y - x - 2) + 2 * l(y - x - 1) + l(y - x) + 2) >> 2
                    } else {
                        (t(0) + 2 * t(-1) + l(0) + 2) >> 2
                    }
                }
                5 => {
                    let z = 2 * x - y;
                    if z >= 0 && z & 1 == 0 {
                        (t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (t(x - (y >> 1) - 2) + 2 * t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (l(y - 1) + 2 * l(y - 2) + l(y - 3) + 2) >> 2
                    }
                }
                6 => {
                    let z = 2 * y - x;
                    if z >= 0 && z & 1 == 0 {
                        (l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (l(y - (x >> 1) - 2) + 2 * l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (t(x - 1) + 2 * t(x - 2) + t(x - 3) + 2) >> 2
                    }
                }
                7 => {
                    if y & 1 == 0 {
                        (t(x + (y >> 1)) + t(x + (y >> 1) + 1) + 1) >> 1
                    } else {
                        (t(x + (y >> 1)) + 2 * t(x + (y >> 1) + 1) + t(x + (y >> 1) + 2) + 2) >> 2
                    }
                }
                8 => {
                    let z = x + 2 * y;
                    if z > 5 {
                        l(3)
                    } else if z == 5 {
                        (l(2) + 3 * l(3) + 2) >> 2
                    } else if z & 1 == 0 {
                        (l(y + (x >> 1)) + l(y + (x >> 1) + 1) + 1) >> 1
                    } else {
                        (l(y + (x >> 1)) + 2 * l(y + (x >> 1) + 1) + l(y + (x >> 1) + 2) + 2) >> 2
                    }
                }
                _ => match (has_top, has_left) {
                    (true, true) => {
                        (t(0) + t(1) + t(2) + t(3) + l(0) + l(1) + l(2) + l(3) + 4) >> 3
                    }
                    (true, false) => (t(0) + t(1) + t(2) + t(3) + 2) >> 2,
                    (false, true) => (l(0) + l(1) + l(2) + l(3) + 2) >> 2,
                    (false, false) => 128,
                },
            };
            out[(y * 4 + x) as usize] = v;
        }
    }
}

/// Intra 4x4 analysis result for one macroblock (nothing written to the slice yet).
struct Intra4x4Plan {
    /// Prediction mode per 4x4 block, raster order (`blk_y * 4 + blk_x`).
    modes: [u8; 16],
    /// Predicted (most probable) mode per block, raster order.
    predicted: [u8; 16],
    /// Quantised coefficients per block in zig-zag order, raster block order.
    coeffs: [[i32; 16]; 16],
    /// Reconstructed 16x16 luma.
    recon: [u8; 256],
    cbp_luma: u8,
    /// SATD + lambda * mode bits, including the macroblock overhead.
    cost: u32,
}

/// Whether the encoder can code an Intra 4x4 macroblock here with every
/// prediction sample present in the encoder's picture buffers.
#[inline]
fn intra4x4_allowed(w: usize, h: usize, mb_w: usize, mbx: usize, mby: usize) -> bool {
    let bx = mbx * 16;
    let by = mby * 16;
    bx + 16 <= w && by + 16 <= h && (mbx + 1 == mb_w || bx + 20 <= w)
}

/// Choose the Intra 4x4 modes of one macroblock and reconstruct it locally.
#[allow(clippy::too_many_arguments)]
fn analyse_intra_4x4(
    st: &CabacSliceState,
    y: &[u8],
    recon_y: &[u8],
    w: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    qp: u8,
    lambda: u32,
) -> Intra4x4Plan {
    let bx = mbx * 16;
    let by = mby * 16;
    let mb_has_top = mby > st.slice_top;
    let mb_has_left = mbx > 0;
    let mb_has_tr = mb_has_top && mbx + 1 < mb_w;
    let w4 = mb_w * 4;
    let mut plan = Intra4x4Plan {
        modes: [2; 16],
        predicted: [2; 16],
        coeffs: [[0; 16]; 16],
        recon: [0; 256],
        cbp_luma: 0,
        cost: 24 * lambda,
    };
    // Raster -> z-scan index, for the in-macroblock top-right availability rule.
    let mut zidx = [0usize; 16];
    for (z, &(xx, yy)) in LUMA_4X4_ZORDER.iter().enumerate() {
        zidx[yy * 4 + xx] = z;
    }
    let left_i4 = mb_has_left && st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
    let top_i4 = mb_has_top && st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
    for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
        let ri = blk_y * 4 + blk_x;
        let has_top = blk_y > 0 || mb_has_top;
        let has_left = blk_x > 0 || mb_has_left;
        let has_tr = if blk_y == 0 {
            if blk_x < 3 { mb_has_top } else { mb_has_tr }
        } else if blk_x == 3 {
            false
        } else {
            zidx[(blk_y - 1) * 4 + blk_x + 1] < zidx[ri]
        };
        // Most probable mode (§8.3.1.1).
        let predicted = if !has_top || !has_left {
            2
        } else {
            let mode_a = if blk_x > 0 {
                plan.modes[ri - 1]
            } else if left_i4 {
                st.i4_modes[(mby * 4 + blk_y) * w4 + mbx * 4 - 1]
            } else {
                2
            };
            let mode_b = if blk_y > 0 {
                plan.modes[ri - 4]
            } else if top_i4 {
                st.i4_modes[(mby * 4 - 1) * w4 + mbx * 4 + blk_x]
            } else {
                2
            };
            mode_a.min(mode_b)
        };
        plan.predicted[ri] = predicted;
        // Gather neighbouring samples (MB-relative coordinates).
        let px0 = (blk_x * 4) as i32;
        let py0 = (blk_y * 4) as i32;
        let sample = |sx: i32, sy: i32, local: &[u8; 256]| -> i32 {
            if sx >= 0 && sy >= 0 && sx < 16 && sy < 16 {
                i32::from(local[(sy * 16 + sx) as usize])
            } else {
                let fx = (bx as i32 + sx) as usize;
                let fy = (by as i32 + sy) as usize;
                i32::from(recon_y[fy * w + fx])
            }
        };
        let mut top = [128i32; 9];
        let mut left = [128i32; 5];
        if has_top {
            for i in 0..4 {
                top[1 + i] = sample(px0 + i as i32, py0 - 1, &plan.recon);
            }
            if has_tr {
                for i in 4..8 {
                    top[1 + i] = sample(px0 + i as i32, py0 - 1, &plan.recon);
                }
            } else {
                for i in 4..8 {
                    top[1 + i] = top[4];
                }
            }
        }
        if has_left {
            for j in 0..4 {
                left[1 + j] = sample(px0 - 1, py0 + j as i32, &plan.recon);
            }
        }
        if has_top && has_left {
            let tl = sample(px0 - 1, py0 - 1, &plan.recon);
            top[0] = tl;
            left[0] = tl;
        }
        let mut src = [0i32; 16];
        for dy in 0..4 {
            let row = (by + blk_y * 4 + dy) * w + bx + blk_x * 4;
            for dx in 0..4 {
                src[dy * 4 + dx] = i32::from(y[row + dx]);
            }
        }
        let mut best_mode = 2u8;
        let mut best_cost = u32::MAX;
        let mut best_pred = [0i32; 16];
        let mut pred = [0i32; 16];
        for mode in [2u8, 0, 1, 3, 4, 5, 6, 7, 8] {
            let ok = match mode {
                0 | 3 | 7 => has_top,
                1 | 8 => has_left,
                4..=6 => has_top && has_left,
                _ => true,
            };
            if !ok {
                continue;
            }
            intra4x4_predict(mode, &top, &left, has_top, has_left, &mut pred);
            let mut d = [0i32; 16];
            for k in 0..16 {
                d[k] = src[k] - pred[k];
            }
            let bits = if mode == predicted { 1 } else { 4 };
            let c = satd_4x4_residual(&d) + lambda * bits;
            if c < best_cost {
                best_cost = c;
                best_mode = mode;
                best_pred = pred;
            }
        }
        plan.cost = plan.cost.saturating_add(best_cost);
        plan.modes[ri] = best_mode;
        let mut res = [0i32; 16];
        for k in 0..16 {
            res[k] = src[k] - best_pred[k];
        }
        let dct = forward_dct_4x4(&res);
        let q = quantize_4x4(&dct, qp, true);
        let mut any = false;
        for z in 0..16 {
            let c = q[ZIGZAG_4X4[z]];
            plan.coeffs[ri][z] = c;
            any |= c != 0;
        }
        if any {
            plan.cbp_luma |= 1 << ((blk_y / 2) * 2 + blk_x / 2);
            let idct = inverse_dct_4x4(&dequantize_4x4(&q, qp));
            for dy in 0..4 {
                for dx in 0..4 {
                    plan.recon[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx] =
                        (best_pred[dy * 4 + dx] + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                }
            }
        } else {
            for dy in 0..4 {
                for dx in 0..4 {
                    plan.recon[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx] = best_pred[dy * 4 + dx] as u8;
                }
            }
        }
    }
    plan
}

/// SATD cost of the best Intra 16x16 prediction of a macroblock.
fn intra16_best_satd(
    y: &[u8],
    recon_y: &[u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    slice_top: usize,
    lambda: u32,
) -> u32 {
    let mut best = u32::MAX;
    for mode in [2u32, 0, 1, 3] {
        if (mode == 0 && mby <= slice_top)
            || (mode == 1 && mbx == 0)
            || (mode == 3 && (mbx == 0 || mby <= slice_top))
        {
            continue;
        }
        let p = build_intra16_pred(recon_y, w, h, mbx, mby, mode, slice_top);
        let c = mb_satd_16x16(y, w, h, mbx * 16, mby * 16, &p) + lambda * 2;
        best = best.min(c);
    }
    best
}

/// Choose and code the best intra chroma prediction (DC / horizontal /
/// vertical) for one macroblock, reconstructing it in place.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn intra_chroma_code(
    u: &[u8],
    v: &[u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    w: usize,
    h: usize,
    mbx: usize,
    mby: usize,
    has_top: bool,
    qp: u8,
) -> (u8, u8, [i32; 4], [[i32; 15]; 4], [i32; 4], [[i32; 15]; 4]) {
    let cw = w / 2;
    let ch = h / 2;
    let has_left = mbx > 0;
    let qpc = QPC_TABLE[usize::from(qp.min(51))];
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
    let mut mode = 0u8;
    let mut pred_u = predict_chroma_dc_8x8(recon_u, cw, ch, mbx, mby, has_top);
    let mut pred_v = predict_chroma_dc_8x8(recon_v, cw, ch, mbx, mby, has_top);
    let mut best = chroma_sad(u, &pred_u) + chroma_sad(v, &pred_v);
    if has_left {
        let mut hu = [0u8; 64];
        let mut hv = [0u8; 64];
        for dy in 0..8 {
            let py = (cby + dy).min(ch - 1);
            hu[dy * 8..dy * 8 + 8].fill(recon_u[py * cw + cbx - 1]);
            hv[dy * 8..dy * 8 + 8].fill(recon_v[py * cw + cbx - 1]);
        }
        let s = chroma_sad(u, &hu) + chroma_sad(v, &hv);
        if s < best {
            best = s;
            mode = 1;
            pred_u = hu;
            pred_v = hv;
        }
    }
    if has_top {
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
        if s < best {
            mode = 2;
            pred_u = vu;
            pred_v = vv;
        }
    }
    let (u_dc_nz, u_ac_nz, u_dc_q, u_ac_q) =
        transform_quant_recon_chroma_8x8(u, &pred_u, recon_u, cw, ch, mbx, mby, qpc, true);
    let (v_dc_nz, v_ac_nz, v_dc_q, v_ac_q) =
        transform_quant_recon_chroma_8x8(v, &pred_v, recon_v, cw, ch, mbx, mby, qpc, true);
    let cbp_chroma: u8 = if u_ac_nz || v_ac_nz { 2 } else if u_dc_nz || v_dc_nz { 1 } else { 0 };
    (mode, cbp_chroma, u_dc_q, u_ac_q, v_dc_q, v_ac_q)
}

/// Code one Intra 4x4 macroblock from an analysis plan (CABAC, 4:2:0).
#[allow(clippy::too_many_arguments)]
fn encode_intra_4x4_mb_cabac(
    cabac: &mut CabacEncoder,
    ctx: &mut [CabacCtx; 460],
    st: &mut CabacSliceState,
    plan: &Intra4x4Plan,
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
    let bx = mbx * 16;
    let by = mby * 16;
    let has_top = mby > st.slice_top;
    let idx = st.mb_idx(mbx, mby);
    for dy in 0..16 {
        let row = (by + dy) * w + bx;
        recon_y[row..row + 16].copy_from_slice(&plan.recon[dy * 16..dy * 16 + 16]);
    }
    let (chroma_mode, cbp_chroma, u_dc_q, u_ac_q, v_dc_q, v_ac_q) =
        intra_chroma_code(u, v, recon_u, recon_v, w, h, mbx, mby, has_top, qp);
    let cbp_luma = plan.cbp_luma;

    if in_p_slice {
        cabac.encode_mb_type_p_intra_4x4(ctx);
    } else {
        let left_not_i4 = mbx > 0 && !st.mb_is_i4x4[st.mb_idx(mbx - 1, mby)];
        let top_not_i4 = has_top && !st.mb_is_i4x4[st.mb_idx(mbx, mby - 1)];
        cabac.encode_mb_type_i_4x4(ctx, left_not_i4, top_not_i4);
    }
    if st.pps_transform_8x8 {
        let left_8x8 = mbx > 0
            && !st.mb_skipped[st.mb_idx(mbx - 1, mby)]
            && st.mb_transform_8x8[st.mb_idx(mbx - 1, mby)];
        let top_8x8 = has_top
            && !st.mb_skipped[st.mb_idx(mbx, mby - 1)]
            && st.mb_transform_8x8[st.mb_idx(mbx, mby - 1)];
        cabac.encode_transform_size_8x8_flag(ctx, left_8x8, top_8x8, false);
    }
    for &(blk_x, blk_y) in &LUMA_4X4_ZORDER {
        let ri = blk_y * 4 + blk_x;
        cabac.encode_intra4x4_pred_mode(ctx, plan.predicted[ri], plan.modes[ri]);
    }
    let left_cz = mbx > 0
        && st.mb_is_intra[st.mb_idx(mbx - 1, mby)]
        && st.mb_chroma_mode_nz[st.mb_idx(mbx - 1, mby)];
    let top_cz = has_top
        && st.mb_is_intra[st.mb_idx(mbx, mby - 1)]
        && st.mb_chroma_mode_nz[st.mb_idx(mbx, mby - 1)];
    cabac.encode_intra_chroma_pred_mode(ctx, left_cz, top_cz, chroma_mode);
    let luma_cond = [
        st.cbp_luma_cond(mbx, mby, 0, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 1, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 2, cbp_luma),
        st.cbp_luma_cond(mbx, mby, 3, cbp_luma),
    ];
    let (cc_a, cc_b) = st.cbp_chroma_cond(mbx, mby);
    cabac.encode_cbp(ctx, cbp_luma, cbp_chroma, luma_cond, cc_a, cc_b);

    st.mb_skipped[idx] = false;
    st.mb_is_i4x4[idx] = true;
    st.mb_is_intra[idx] = true;
    st.mb_transform_8x8[idx] = false;
    st.mb_chroma_mode_nz[idx] = chroma_mode != 0;
    st.mb_mvd[idx] = (0, 0);
    st.mb_pred_list[idx] = -1;
    st.mb_cbp_luma[idx] = cbp_luma;
    st.mb_cbp_chroma[idx] = cbp_chroma;
    st.cbf_luma_dc[idx] = 0;
    let w4 = mb_w * 4;
    for blk_y in 0..4 {
        for blk_x in 0..4 {
            st.i4_modes[(mby * 4 + blk_y) * w4 + mbx * 4 + blk_x] = plan.modes[blk_y * 4 + blk_x];
        }
    }

    let w2 = mb_w * 2;
    if cbp_luma == 0 && cbp_chroma == 0 {
        st.prev_qp_delta_nz = false;
        for dy in 0..4 {
            for dx in 0..4 {
                st.cbf_luma_4x4[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
                nz_luma[(mby * 4 + dy) * w4 + (mbx * 4 + dx)] = 0;
            }
        }
        st.cbf_chroma_dc_u[idx] = 0;
        st.cbf_chroma_dc_v[idx] = 0;
        for dy in 0..2 {
            for dx in 0..2 {
                st.cbf_chroma_ac_u[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
                st.cbf_chroma_ac_v[(mby * 2 + dy) * w2 + (mbx * 2 + dx)] = 0;
            }
        }
        return;
    }
    let dq_qp = i32::from(qp) - i32::from(*cur_qp);
    cabac.encode_mb_qp_delta(ctx, st.prev_qp_delta_nz, dq_qp);
    st.prev_qp_delta_nz = dq_qp != 0;
    *cur_qp = qp;

    for (z_idx, &(blk_x, blk_y)) in LUMA_4X4_ZORDER.iter().enumerate() {
        let bx4 = mbx * 4 + blk_x;
        let by4 = mby * 4 + blk_y;
        if (cbp_luma & (1 << (z_idx / 4))) != 0 {
            let (ca, cb) = st.cbf_cond_4x4(&st.cbf_luma_4x4, w4, bx4, by4, true);
            let cbf = cabac.encode_residual_block(ctx, 2, &plan.coeffs[blk_y * 4 + blk_x], ca, cb);
            st.cbf_luma_4x4[by4 * w4 + bx4] = u8::from(cbf);
            nz_luma[by4 * w4 + bx4] = u8::from(cbf);
        } else {
            st.cbf_luma_4x4[by4 * w4 + bx4] = 0;
            nz_luma[by4 * w4 + bx4] = 0;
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
    if cbp_chroma == 2 {
        for (plane_ac, arr_is_u) in [(&u_ac_q, true), (&v_ac_q, false)] {
            for by2 in 0..2 {
                for bx2 in 0..2 {
                    let cx2 = mbx * 2 + bx2;
                    let cy2 = mby * 2 + by2;
                    let arr = if arr_is_u { &st.cbf_chroma_ac_u } else { &st.cbf_chroma_ac_v };
                    let (ca, cb) = st.cbf_cond_4x4(arr, w2, cx2, cy2, true);
                    let cbf = cabac.encode_residual_block(ctx, 4, &plane_ac[by2 * 2 + bx2], ca, cb);
                    if arr_is_u {
                        st.cbf_chroma_ac_u[cy2 * w2 + cx2] = u8::from(cbf);
                    } else {
                        st.cbf_chroma_ac_v[cy2 * w2 + cx2] = u8::from(cbf);
                    }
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
}

/// Code one intra macroblock with the better of Intra 4x4 and Intra 16x16.
///
/// `i16_cost` may carry an already measured Intra 16x16 SATD cost.
#[allow(clippy::too_many_arguments)]
fn encode_intra_mb_best_cabac(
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
    plan: Option<Intra4x4Plan>,
) {
    if let Some(plan) = plan {
        encode_intra_4x4_mb_cabac(
            cabac, ctx, st, &plan, u, v, recon_y, recon_u, recon_v, nz_luma, w, h, mb_w, mbx, mby,
            qp, cur_qp, in_p_slice,
        );
    } else {
        encode_intra_16x16_mb_cabac(
            cabac, ctx, st, y, u, v, recon_y, recon_u, recon_v, nz_luma, w, h, mb_w, mbx, mby, qp,
            cur_qp, in_p_slice,
        );
    }
}

/// Intra 4x4 plan for a macroblock when it beats Intra 16x16 (`None` otherwise).
#[allow(clippy::too_many_arguments)]
fn intra4x4_plan_if_better(
    st: &CabacSliceState,
    y: &[u8],
    recon_y: &[u8],
    w: usize,
    h: usize,
    mb_w: usize,
    mbx: usize,
    mby: usize,
    qp: u8,
    i16_cost: u32,
) -> Option<Intra4x4Plan> {
    if !intra4x4_allowed(w, h, mb_w, mbx, mby) {
        return None;
    }
    let lambda = lambda_satd_for_qp(qp);
    let plan = analyse_intra_4x4(st, y, recon_y, w, mb_w, mbx, mby, qp, lambda);
    (plan.cost < i16_cost).then_some(plan)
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
    if pred_opt.is_some()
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

    // Candidate A: 4x4 transform. The residual is read straight from the
    // picture and the reconstruction is written straight into the slice
    // picture, so no intermediate 16x16 arrays are needed.
    let mut luma_4x4_zz = [[0i32; 16]; 16];
    let mut cbp_luma_4x4 = 0u8;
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
            let dct = forward_dct_4x4(&res);
            let q = quantize_4x4(&dct, qp, false);
            let mut any_nz = false;
            for z in 0..16 {
                let c = q[ZIGZAG_4X4[z]];
                luma_4x4_zz[blk_idx][z] = c;
                if c != 0 {
                    any_nz = true;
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
                            recon_y[row + dx] =
                                (pred[poff + dx] + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                        }
                    }
                } else {
                    for dy in 0..4 {
                        let py = (by + blk_y * 4 + dy).min(h - 1);
                        for dx in 0..4 {
                            let px = (bx + blk_x * 4 + dx).min(w - 1);
                            let poff = (blk_y * 4 + dy) * 16 + blk_x * 4 + dx;
                            recon_y[py * w + px] =
                                (pred[poff] + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                        }
                    }
                }
            } else if interior {
                for dy in 0..4 {
                    let row = (by + blk_y * 4 + dy) * w + bx + blk_x * 4;
                    let poff = (blk_y * 4 + dy) * 16 + blk_x * 4;
                    for dx in 0..4 {
                        recon_y[row + dx] = pred[poff + dx] as u8;
                    }
                }
            } else {
                for dy in 0..4 {
                    let py = (by + blk_y * 4 + dy).min(h - 1);
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx).min(w - 1);
                        recon_y[py * w + px] = pred[(blk_y * 4 + dy) * 16 + blk_x * 4 + dx] as u8;
                    }
                }
            }
        }
    }

    // Candidate B: 8x8 transform (High profile). Chosen when its
    // SSD + lambda * bits beats the 4x4 result; it is typically cheaper on
    // smooth or noisy HD content where the 4x4 transform spends bits on
    // many small blocks.
    let mut luma_8x8_zz = [[0i32; 64]; 4];
    let mut use_8x8 = false;
    let mut cbp_luma = cbp_luma_4x4;
    if st.pps_transform_8x8 && cbp_luma_4x4 != 0 && interior {
        let coeff_bits = |c: i32| -> u64 { 3 + u64::from(c.unsigned_abs().min(32)) };
        let mut bits_4x4 = 0u64;
        for blk in &luma_4x4_zz {
            for &c in blk {
                if c != 0 {
                    bits_4x4 += coeff_bits(c);
                }
            }
        }
        let mut ssd_4x4 = 0u64;
        for dy in 0..16 {
            let row = (by + dy) * w + bx;
            for dx in 0..16 {
                let d = i64::from(y[row + dx]) - i64::from(recon_y[row + dx]);
                ssd_4x4 += (d * d) as u64;
            }
        }
        let mut recon_8x8 = [0u8; 256];
        let mut cbp_luma_8x8 = 0u8;
        let mut ssd_8x8 = 0u64;
        let mut bits_8x8 = 0u64;
        for sub8 in 0..4 {
            let sy = (sub8 / 2) * 8;
            let sx = (sub8 % 2) * 8;
            let mut res = [0i32; 64];
            for dy in 0..8 {
                let row = (by + sy + dy) * w + bx + sx;
                for dx in 0..8 {
                    res[dy * 8 + dx] = i32::from(y[row + dx]) - pred[(sy + dy) * 16 + sx + dx];
                }
            }
            let q = quantize_8x8(&forward_dct_8x8(&res), qp, false);
            let mut any_nz = false;
            for z in 0..64 {
                let c = q[ZIGZAG_8X8[z]];
                luma_8x8_zz[sub8][z] = c;
                if c != 0 {
                    any_nz = true;
                    bits_8x8 += coeff_bits(c);
                }
            }
            let idct = if any_nz {
                cbp_luma_8x8 |= 1 << sub8;
                inverse_dct_8x8(&dequantize_8x8(&q, qp))
            } else {
                [0i32; 64]
            };
            for dy in 0..8 {
                for dx in 0..8 {
                    let off = (sy + dy) * 16 + sx + dx;
                    let r = (pred[off] + idct[dy * 8 + dx]).clamp(0, 255);
                    recon_8x8[off] = r as u8;
                    let d = i64::from(res[dy * 8 + dx] + pred[off] - r);
                    ssd_8x8 += (d * d) as u64;
                }
            }
        }
        let lambda = lambda_for_qp(qp) as u64;
        if cbp_luma_8x8 != 0 && ssd_8x8 + 2 * lambda * bits_8x8 < ssd_4x4 + lambda * bits_4x4 {
            use_8x8 = true;
            cbp_luma = cbp_luma_8x8;
            for dy in 0..16 {
                let row = (by + dy) * w + bx;
                recon_y[row..row + 16].copy_from_slice(&recon_8x8[dy * 16..dy * 16 + 16]);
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
    if cbp_luma != 0 && st.pps_transform_8x8 {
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
    pps_transform_8x8: bool,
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
    // When the PPS enables adaptive transforms, inter macroblocks with
    // coded luma signal the chosen transform before mb_qp_delta. This
    // CAVLC path writes sixteen 4x4 transforms.
    if pps_transform_8x8 && cbp_luma != 0 {
        bw.write_bit(false);
    }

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
/// Write ITU-T H.264 Annex E `hrd_parameters()` syntax block for NAL or VCL HRD.
fn write_hrd_parameters(bw: &mut BitWriter, bit_rate_bps: u64, cpb_size_bits: u64, cbr_flag: bool) {
    bw.write_ue(0); // cpb_cnt_minus1 = 0 (single CPB schedule)
    // Keep 64-bit precision for ordinary rates. Scale only where the
    // unsigned Exp-Golomb value would otherwise exceed its range.
    let scaled = |bits: u64| {
        let mut scale = 0;
        let mut unit = 64;
        while bits.div_ceil(unit) > u64::from(u32::MAX) {
            unit *= 2;
            scale += 1;
        }
        (scale, ((bits + unit / 2) / unit).max(1) as u32)
    };
    let (br_scale, br_val) = scaled(bit_rate_bps);
    let (cpb_scale, cpb_val) = scaled(cpb_size_bits);
    bw.write_bits(br_scale, 4);
    bw.write_bits(cpb_scale + 2, 4);
    bw.write_ue(br_val - 1); // bit_rate_value_minus1[0]
    bw.write_ue(cpb_val - 1); // cpb_size_value_minus1[0]
    bw.write_bit(cbr_flag); // cbr_flag[0]
    bw.write_bits(23, 5); // initial_cpb_removal_delay_length_minus1 = 23 (24 bits)
    bw.write_bits(23, 5); // cpb_removal_delay_length_minus1 = 23 (24 bits)
    bw.write_bits(23, 5); // dpb_output_delay_length_minus1 = 23 (24 bits)
    bw.write_bits(24, 5); // time_offset_length = 24
}

/// Decoded ITU-T H.264 Annex E VUI HRD parameters from an SPS NAL unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H264HrdInfo {
    pub nal_hrd_present: bool,
    pub vcl_hrd_present: bool,
    pub cbr_flag: bool,
    pub bit_rate_bps: u64,
    pub cpb_size_bits: u64,
}

/// Parse ITU-T H.264 Annex E VUI HRD parameters from an SPS NAL unit.
pub fn parse_sps_hrd_info(sps_nal: &[u8]) -> Option<H264HrdInfo> {
    if sps_nal.is_empty() || (sps_nal[0] & 0x1F) != 7 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(sps_nal);
    let mut br = BitReader::new(&rbsp);
    let profile_idc = br.read_bits(8).ok()?;
    let _constraint = br.read_bits(8).ok()?;
    let _level_idc = br.read_bits(8).ok()?;
    let _sps_id = br.read_ue().ok()?;
    if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128) {
        let chroma_format_idc = br.read_ue().ok()?;
        if chroma_format_idc == 3 {
            let _ = br.read_bit().ok()?;
        }
        let _ = br.read_ue().ok()?;
        let _ = br.read_ue().ok()?;
        let _ = br.read_bit().ok()?;
        if br.read_bit().ok()? != 0 {
            let cnt = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..cnt {
                if br.read_bit().ok()? != 0 {
                    let size = if i < 6 { 16 } else { 64 };
                    let mut last = 8i32;
                    let mut next = 8i32;
                    for _ in 0..size {
                        if next != 0 {
                            let d = br.read_se().ok()?;
                            next = (last + d + 256) % 256;
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
    }
    let _ = br.read_ue().ok()?; // log2_max_frame_num_minus4
    let poc_type = br.read_ue().ok()?;
    if poc_type == 0 {
        let _ = br.read_ue().ok()?;
    } else if poc_type == 1 {
        let _ = br.read_bit().ok()?;
        let _ = br.read_se().ok()?;
        let _ = br.read_se().ok()?;
        let n = br.read_ue().ok()?;
        for _ in 0..n {
            let _ = br.read_se().ok()?;
        }
    }
    let _ = br.read_ue().ok()?; // max_num_ref_frames
    let _ = br.read_bit().ok()?; // gaps_in_frame_num_value_allowed_flag
    let _ = br.read_ue().ok()?; // pic_width_in_mbs_minus1
    let _ = br.read_ue().ok()?; // pic_height_in_map_units_minus1
    if br.read_bit().ok()? == 0 {
        let _ = br.read_bit().ok()?;
    }
    let _ = br.read_bit().ok()?; // direct_8x8_inference_flag
    if br.read_bit().ok()? != 0 {
        for _ in 0..4 {
            let _ = br.read_ue().ok()?;
        }
    }
    if br.read_bit().ok()? == 0 {
        return Some(H264HrdInfo {
            nal_hrd_present: false,
            vcl_hrd_present: false,
            cbr_flag: false,
            bit_rate_bps: 0,
            cpb_size_bits: 0,
        });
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
    if br.read_bit().ok()? != 0 {
        let _ = br.read_bits(3).ok()?;
        let _ = br.read_bit().ok()?;
        if br.read_bit().ok()? != 0 {
            let _ = br.read_bits(8).ok()?;
            let _ = br.read_bits(8).ok()?;
            let _ = br.read_bits(8).ok()?;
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
    let parse_hrd = |br: &mut BitReader<'_>| -> Option<(u64, u64, bool)> {
        let cpb_cnt = br.read_ue().ok()?.min(31);
        let br_scale = br.read_bits(4).ok()? as u32;
        let cpb_scale = br.read_bits(4).ok()? as u32;
        let mut br_bps = 0u64;
        let mut cpb_bits = 0u64;
        let mut cbr = false;
        for idx in 0..=cpb_cnt {
            let bv = br.read_ue().ok()?;
            let cv = br.read_ue().ok()?;
            let cf = br.read_bit().ok()? != 0;
            if idx == 0 {
                br_bps = (u64::from(bv) + 1) << (6 + br_scale);
                cpb_bits = (u64::from(cv) + 1) << (4 + cpb_scale);
                cbr = cf;
            }
        }
        let _ = br.read_bits(5).ok()?;
        let _ = br.read_bits(5).ok()?;
        let _ = br.read_bits(5).ok()?;
        let _ = br.read_bits(5).ok()?;
        Some((br_bps, cpb_bits, cbr))
    };
    let mut bit_rate_bps = 0u64;
    let mut cpb_size_bits = 0u64;
    let mut cbr_flag = false;
    let nal_hrd = br.read_bit().ok()? != 0;
    if nal_hrd {
        let (b, c, f) = parse_hrd(&mut br)?;
        bit_rate_bps = b;
        cpb_size_bits = c;
        cbr_flag = f;
    }
    let vcl_hrd = br.read_bit().ok()? != 0;
    if vcl_hrd {
        let (b, c, f) = parse_hrd(&mut br)?;
        if !nal_hrd {
            bit_rate_bps = b;
            cpb_size_bits = c;
            cbr_flag = f;
        }
    }
    if nal_hrd || vcl_hrd {
        let _ = br.read_bit().ok()?; // low_delay_hrd_flag
    }
    Some(H264HrdInfo {
        nal_hrd_present: nal_hrd,
        vcl_hrd_present: vcl_hrd,
        cbr_flag,
        bit_rate_bps,
        cpb_size_bits,
    })
}

/// Decoded ITU-T H.264 Annex E VUI timing information from an SPS NAL unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264TimingInfo {
    pub timing_info_present: bool,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate: bool,
}

impl H264TimingInfo {
    /// Progressive frame rate `(numerator, denominator)` implied by Annex E
    /// (`time_scale / (2 * num_units_in_tick)`), reduced to lowest terms.
    pub fn frame_rate(self) -> Option<(u32, u32)> {
        if !self.timing_info_present || self.num_units_in_tick == 0 || self.time_scale == 0 {
            return None;
        }
        let num = u64::from(self.time_scale);
        let den = u64::from(self.num_units_in_tick) * 2;
        let g = gcd_u64(num, den);
        Some(((num / g) as u32, (den / g) as u32))
    }
}

/// Lightweight summary of an H.264 SPS NAL unit for streaming container indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264SpsSummary {
    pub width: usize,
    pub height: usize,
    pub frame_mbs_only: bool,
    pub frame_num_bits: u32,
    pub timing: H264TimingInfo,
}

/// Inspect an SPS NAL unit without instantiating a full decoder.
pub fn inspect_sps_nal(sps_nal: &[u8]) -> Result<H264SpsSummary, String> {
    if sps_nal.is_empty() || (sps_nal[0] & 0x1F) != 7 {
        return Err("H.264 NAL unit is not an SPS".into());
    }
    let rbsp = ebsp_to_rbsp(sps_nal);
    let sps = parse_sps_rbsp(&rbsp)?;
    Ok(H264SpsSummary {
        width: sps.width,
        height: sps.height,
        frame_mbs_only: sps.frame_mbs_only,
        frame_num_bits: sps.frame_num_bits,
        timing: H264TimingInfo {
            timing_info_present: sps.vui_timing_present,
            num_units_in_tick: sps.vui_num_units_in_tick.unwrap_or(0),
            time_scale: sps.vui_time_scale.unwrap_or(0),
            fixed_frame_rate: sps.vui_fixed_frame_rate,
        },
    })
}

/// Inspect the leading fields of a VCL slice NAL unit (type 1 or 5) without
/// decoding macroblocks. Returns `(first_mb_in_slice_is_zero, is_field_pic)`.
pub fn inspect_vcl_nal_header(
    nal: &[u8],
    frame_mbs_only: bool,
    frame_num_bits: u32,
) -> (bool, bool) {
    if nal.is_empty() {
        return (false, false);
    }
    let rbsp = ebsp_to_rbsp(&nal[..nal.len().min(24)]);
    let mut br = BitReader::new(&rbsp);
    let first_mb = br.read_ue().unwrap_or(1);
    let starts_new = first_mb == 0;
    if frame_mbs_only || !starts_new {
        return (starts_new, false);
    }
    let _slice_type = br.read_ue();
    let _pps_id = br.read_ue();
    let bits = frame_num_bits.clamp(4, 16) as u8;
    let _frame_num = br.read_bits(bits);
    let field_pic_flag = br.read_bit().unwrap_or(0) != 0;
    (starts_new, field_pic_flag)
}

/// Parse ITU-T H.264 Annex E VUI sample aspect ratio from an SPS NAL unit.
#[allow(dead_code)]
pub fn parse_sps_pixel_aspect(sps_nal: &[u8]) -> Option<(u32, u32)> {
    if sps_nal.is_empty() || (sps_nal[0] & 0x1F) != 7 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(sps_nal);
    let sps = parse_sps_rbsp(&rbsp).ok()?;
    sps.vui_pixel_aspect
}

/// Parse ITU-T H.264 Annex E VUI timing information from an SPS NAL unit.
pub fn parse_sps_timing_info(sps_nal: &[u8]) -> Option<H264TimingInfo> {
    if sps_nal.is_empty() || (sps_nal[0] & 0x1F) != 7 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(sps_nal);
    let sps = parse_sps_rbsp(&rbsp).ok()?;
    Some(H264TimingInfo {
        timing_info_present: sps.vui_timing_present,
        num_units_in_tick: sps.vui_num_units_in_tick.unwrap_or(0),
        time_scale: sps.vui_time_scale.unwrap_or(0),
        fixed_frame_rate: sps.vui_fixed_frame_rate,
    })
}

/// Extract the first SPS NAL unit from an ISO/IEC 14496-15 `avcC` record and
/// parse its Annex E VUI timing information.
pub fn parse_avcc_timing_info(avcc: &[u8]) -> Option<H264TimingInfo> {
    if avcc.len() < 8 {
        return None;
    }
    let num_sps = avcc[5] & 0x1F;
    if num_sps == 0 {
        return None;
    }
    let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
    let sps_end = 8usize.checked_add(sps_len)?;
    if sps_end > avcc.len() {
        return None;
    }
    parse_sps_timing_info(&avcc[8..sps_end])
}

#[allow(clippy::too_many_arguments)]
fn build_sps_nal(
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    fps_num: u32,
    fps_den: u32,
    profile_idc: u8,
    use_cabac: bool,
    max_ref_frames: u8,
    color_primaries: Option<u8>,
    transfer_characteristics: Option<u8>,
    matrix_coefficients: Option<u8>,
    full_range: bool,
    hrd_params: Option<(u64, u64, bool)>,
) -> Vec<u8> {
    let level_idc: u32 = if mb_w * mb_h > 8704 { 51 } else { 42 };
    let has_high_ext = matches!(profile_idc, 100 | 110 | 122 | 244);
    let constraint_flags: u32 = if profile_idc == 66 { 0xC0 } else { 0x00 };
    let mut bw = BitWriter::new();
    bw.write_bits(u32::from(profile_idc), 8); // exact profile_idc (66/77/100/244)
    bw.write_bits(constraint_flags, 8); // constraint flags
    bw.write_bits(level_idc, 8); // level_idc
    bw.write_ue(0); // seq_parameter_set_id
    if has_high_ext {
        bw.write_ue(1); // chroma_format_idc = 1 (4:2:0)
        bw.write_ue(0); // bit_depth_luma_minus8 = 0
        bw.write_ue(0); // bit_depth_chroma_minus8 = 0
        bw.write_bit(profile_idc == 244); // qpprime_y_zero_transform_bypass_flag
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
    let (num_units_in_tick, time_scale) = vui_timing_info(fps_num, fps_den);
    bw.write_bit(true); // timing_info_present_flag
    bw.write_bits(num_units_in_tick, 32); // num_units_in_tick
    bw.write_bits(time_scale, 32); // time_scale
    bw.write_bit(true); // fixed_frame_rate_flag
    if let Some((hrd_bps, hrd_cpb, cbr_flag)) = hrd_params {
        bw.write_bit(true); // nal_hrd_parameters_present_flag
        write_hrd_parameters(&mut bw, hrd_bps, hrd_cpb, cbr_flag);
        bw.write_bit(true); // vcl_hrd_parameters_present_flag
        write_hrd_parameters(&mut bw, hrd_bps, hrd_cpb, cbr_flag);
        bw.write_bit(false); // low_delay_hrd_flag
    } else {
        bw.write_bit(false); // nal_hrd_parameters_present_flag
        bw.write_bit(false); // vcl_hrd_parameters_present_flag
    }
    bw.write_bit(false); // pic_struct_present_flag
    bw.write_bit(false); // bitstream_restriction_flag
    bw.write_rbsp_trailing_bits();
    rbsp_to_ebsp(0x67, &bw.into_bytes())
}

fn build_pps_nal(profile_idc: u8, use_cabac: bool) -> Vec<u8> {
    let has_high_ext = matches!(profile_idc, 100 | 110 | 122 | 244);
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
    if has_high_ext {
        bw.write_bit(profile_idc == 100); // transform_8x8_mode_flag (High profile only)
        bw.write_bit(false); // pic_scaling_matrix_present_flag = false
        bw.write_se(0); // second_chroma_qp_index_offset = 0
    }
    bw.write_rbsp_trailing_bits();
    rbsp_to_ebsp(0x68, &bw.into_bytes())
}

// ============================================================================
// Owned H.264 Baseline Profile CAVLC Decoder (for self-verification & PSNR)
// ============================================================================

pub(crate) struct BitReader<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) bit_pos: usize,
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
pub(crate) struct SpsData {
    pub(crate) sps_id: usize,
    pub(crate) level_idc: u8,
    pub(crate) chroma_format_idc: u32,
    pub(crate) bit_depth_luma: u8,
    pub(crate) bit_depth_chroma: u8,
    pub(crate) frame_num_bits: u32,
    pub(crate) poc_type: u32,
    pub(crate) poc_lsb_bits: u32,
    pub(crate) delta_pic_order_always_zero: bool,
    pub(crate) offset_for_non_ref_pic: i32,
    pub(crate) offset_for_top_to_bottom_field: i32,
    pub(crate) poc_cycle_offsets: Vec<i32>,
    pub(crate) max_num_ref_frames: usize,
    pub(crate) mb_w: usize,
    pub(crate) frame_mb_h: usize,
    pub(crate) frame_mbs_only: bool,
    pub(crate) mbaff: bool,
    pub(crate) direct_8x8_inference: bool,
    pub(crate) crop_x: usize,
    pub(crate) crop_y: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) seq_scaling_present: bool,
    pub(crate) scale4x4: [[u8; 16]; 6],
    pub(crate) scale8x8: [[u8; 64]; 2],
    pub(crate) cpb_dpb_delays_present: bool,
    pub(crate) cpb_removal_delay_bits: u8,
    pub(crate) dpb_output_delay_bits: u8,
    pub(crate) pic_struct_present: bool,
    pub(crate) vui_pixel_aspect: Option<(u32, u32)>,
    pub(crate) vui_full_range: Option<bool>,
    pub(crate) vui_matrix_coefficients: Option<u8>,
    pub(crate) vui_primaries: Option<u8>,
    pub(crate) vui_transfer: Option<u8>,
    pub(crate) vui_timing_present: bool,
    pub(crate) vui_num_units_in_tick: Option<u32>,
    pub(crate) vui_time_scale: Option<u32>,
    pub(crate) vui_fixed_frame_rate: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PpsData {
    pub(crate) pps_id: usize,
    pub(crate) sps_id: usize,
    pub(crate) entropy_coding_mode: bool,
    pub(crate) bottom_field_pic_order_present: bool,
    pub(crate) num_ref_l0_default_minus1: u32,
    pub(crate) num_ref_l1_default_minus1: u32,
    pub(crate) weighted_pred: bool,
    pub(crate) weighted_bipred_idc: u8,
    pub(crate) pic_init_qp_minus26: i32,
    pub(crate) pic_init_qs_minus26: i32,
    pub(crate) chroma_qp_offset_u: i32,
    pub(crate) chroma_qp_offset_v: i32,
    pub(crate) deblock_control_present: bool,
    pub(crate) constrained_intra_pred: bool,
    pub(crate) redundant_pic_cnt_present: bool,
    pub(crate) transform_8x8_mode: bool,
    pub(crate) scale4x4: [[u8; 16]; 6],
    pub(crate) scale8x8: [[u8; 64]; 2],
}

pub(crate) fn parse_sps_rbsp(rbsp: &[u8]) -> Result<SpsData, String> {
    let mut br = BitReader::new(rbsp);
    let profile = br.read_bits(8)?;
    let _constraint = br.read_bits(8)?;
    let level_idc = br.read_bits(8)? as u8;
    let sps_id = br.read_ue()? as usize;
    if sps_id >= 32 {
        return Err("invalid H.264 sps_id".into());
    }
    let mut chroma_format_idc = 1u32;
    let mut bit_depth_luma = 8u8;
    let mut bit_depth_chroma = 8u8;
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
        let luma_bits = br.read_ue()? + 8;
        let chroma_bits = br.read_ue()? + 8;
        if luma_bits != 8 || chroma_bits != 8 {
            return Err(format!(
                "unsupported H.264 bit depth {luma_bits}/{chroma_bits} (only 8-bit supported)"
            ));
        }
        bit_depth_luma = luma_bits as u8;
        bit_depth_chroma = chroma_bits as u8;
        let _qpprime_bypass = br.read_bit()?;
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
    let vui = parse_sps_vui(&mut br);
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
        level_idc,
        chroma_format_idc,
        bit_depth_luma,
        bit_depth_chroma,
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
        cpb_dpb_delays_present: vui.cpb_dpb_delays_present,
        cpb_removal_delay_bits: vui.cpb_removal_delay_bits,
        dpb_output_delay_bits: vui.dpb_output_delay_bits,
        pic_struct_present: vui.pic_struct_present,
        vui_pixel_aspect: vui.pixel_aspect,
        vui_full_range: vui.full_range,
        vui_matrix_coefficients: vui.matrix_coefficients,
        vui_primaries: vui.primaries,
        vui_transfer: vui.transfer,
        vui_timing_present: vui.timing_present,
        vui_num_units_in_tick: vui.num_units_in_tick,
        vui_time_scale: vui.time_scale,
        vui_fixed_frame_rate: vui.fixed_frame_rate,
    })
}

struct SpsVuiInfo {
    cpb_dpb_delays_present: bool,
    cpb_removal_delay_bits: u8,
    dpb_output_delay_bits: u8,
    pic_struct_present: bool,
    pixel_aspect: Option<(u32, u32)>,
    full_range: Option<bool>,
    matrix_coefficients: Option<u8>,
    primaries: Option<u8>,
    transfer: Option<u8>,
    timing_present: bool,
    num_units_in_tick: Option<u32>,
    time_scale: Option<u32>,
    fixed_frame_rate: bool,
}

impl Default for SpsVuiInfo {
    fn default() -> Self {
        Self {
            cpb_dpb_delays_present: false,
            cpb_removal_delay_bits: 24,
            dpb_output_delay_bits: 24,
            pic_struct_present: false,
            pixel_aspect: None,
            full_range: None,
            matrix_coefficients: None,
            primaries: None,
            transfer: None,
            timing_present: false,
            num_units_in_tick: None,
            time_scale: None,
            fixed_frame_rate: false,
        }
    }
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

fn parse_sps_vui(br: &mut BitReader<'_>) -> SpsVuiInfo {
    let mut info = SpsVuiInfo::default();
    let Ok(vui_present) = br.read_bit() else {
        return info;
    };
    if vui_present == 0 {
        return info;
    }
    let Ok(ar_present) = br.read_bit() else {
        return info;
    };
    if ar_present != 0 {
        let Ok(idc) = br.read_bits(8) else {
            return info;
        };
        info.pixel_aspect = match idc {
            1 => Some((1, 1)),
            2 => Some((12, 11)),
            3 => Some((10, 11)),
            4 => Some((16, 11)),
            5 => Some((40, 33)),
            6 => Some((24, 11)),
            7 => Some((20, 11)),
            8 => Some((32, 11)),
            9 => Some((80, 33)),
            10 => Some((18, 11)),
            11 => Some((15, 11)),
            12 => Some((64, 33)),
            13 => Some((160, 99)),
            14 => Some((4, 3)),
            15 => Some((3, 2)),
            16 => Some((2, 1)),
            255 => {
                let (Ok(sw), Ok(sh)) = (br.read_bits(16), br.read_bits(16)) else {
                    return info;
                };
                if sw > 0 && sh > 0 {
                    let g = gcd_u64(u64::from(sw), u64::from(sh)) as u32;
                    Some((sw / g, sh / g))
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    let Ok(overscan_present) = br.read_bit() else {
        return info;
    };
    if overscan_present != 0 && br.read_bit().is_err() {
        return info;
    }
    let Ok(signal_type_present) = br.read_bit() else {
        return info;
    };
    if signal_type_present != 0 {
        if br.read_bits(3).is_err() {
            return info;
        }
        let Ok(full_range) = br.read_bit() else {
            return info;
        };
        info.full_range = Some(full_range != 0);
        let Ok(colour_desc_present) = br.read_bit() else {
            return info;
        };
        if colour_desc_present != 0 {
            let Ok(primaries) = br.read_bits(8) else { return info; };
            let Ok(transfer) = br.read_bits(8) else { return info; };
            let Ok(matrix_coeffs) = br.read_bits(8) else {
                return info;
            };
            info.primaries = Some(primaries as u8);
            info.transfer = Some(transfer as u8);
            info.matrix_coefficients = Some(matrix_coeffs as u8);
        }
    }
    let Ok(chroma_loc_present) = br.read_bit() else {
        return info;
    };
    if chroma_loc_present != 0 && (br.read_ue().is_err() || br.read_ue().is_err()) {
        return info;
    }
    let Ok(timing_present) = br.read_bit() else {
        return info;
    };
    if timing_present != 0 {
        let Ok(num_units) = br.read_bits(32) else {
            return info;
        };
        let Ok(time_scale) = br.read_bits(32) else {
            return info;
        };
        let Ok(fixed_frame_rate) = br.read_bit() else {
            return info;
        };
        info.timing_present = true;
        info.fixed_frame_rate = fixed_frame_rate != 0;
        if num_units > 0 && time_scale > 0 {
            info.num_units_in_tick = Some(num_units);
            info.time_scale = Some(time_scale);
        }
    }
    let mut cpb_bits = 24u8;
    let mut dpb_bits = 24u8;
    let Ok(nal_hrd_bit) = br.read_bit() else {
        return info;
    };
    let nal_hrd = nal_hrd_bit != 0;
    if nal_hrd {
        let Some(delays) = parse_hrd_delays(br) else {
            return info;
        };
        (cpb_bits, dpb_bits) = delays;
    }
    let Ok(vcl_hrd_bit) = br.read_bit() else {
        return info;
    };
    let vcl_hrd = vcl_hrd_bit != 0;
    if vcl_hrd {
        let Some(delays) = parse_hrd_delays(br) else {
            return info;
        };
        (cpb_bits, dpb_bits) = delays;
    }
    if (nal_hrd || vcl_hrd) && br.read_bit().is_err() {
        return info;
    }
    let Ok(pic_struct_bit) = br.read_bit() else {
        return info;
    };
    info.cpb_dpb_delays_present = nal_hrd || vcl_hrd;
    info.cpb_removal_delay_bits = cpb_bits;
    info.dpb_output_delay_bits = dpb_bits;
    info.pic_struct_present = pic_struct_bit != 0;
    info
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

pub(crate) fn parse_pps_rbsp(rbsp: &[u8], sps_list: &[Option<SpsData>]) -> Result<PpsData, String> {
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
    let pic_init_qs_minus26 = br.read_se()?;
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
        pic_init_qs_minus26,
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
pub(crate) struct WeightEntry {
    pub(crate) luma_weight: i32,
    pub(crate) luma_offset: i32,
    pub(crate) chroma_weight: [i32; 2],
    pub(crate) chroma_offset: [i32; 2],
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RplmOp {
    SubDiff(u32),
    AddDiff(u32),
    LongTerm(u32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MmcoOp {
    UnmarkShort(u32),
    UnmarkLong(u32),
    AssignLong { diff_minus1: u32, lt_idx: u32 },
    MaxLongIdxPlus1(u32),
    ClearAll,
    CurrentToLong(u32),
}

#[derive(Debug, Clone)]
pub(crate) struct SliceHeader {
    pub(crate) first_mb: usize,
    pub(crate) slice_type: u32,
    pub(crate) pps_id: usize,
    pub(crate) frame_num: i32,
    pub(crate) field_pic: bool,
    pub(crate) bottom_field: bool,
    pub(crate) is_idr: bool,
    pub(crate) nal_ref_idc: u8,
    pub(crate) poc_lsb: u32,
    pub(crate) delta_poc_bottom: i32,
    pub(crate) delta_poc: [i32; 2],
    pub(crate) direct_spatial: bool,
    pub(crate) num_ref_l0: usize,
    pub(crate) num_ref_l1: usize,
    pub(crate) rplm_l0: Vec<RplmOp>,
    pub(crate) rplm_l1: Vec<RplmOp>,
    pub(crate) luma_log2_wd: u32,
    pub(crate) chroma_log2_wd: u32,
    pub(crate) has_explicit_weights: bool,
    pub(crate) weights_l0: Vec<WeightEntry>,
    pub(crate) weights_l1: Vec<WeightEntry>,
    pub(crate) long_term_idr: bool,
    pub(crate) mmco: Vec<MmcoOp>,
    pub(crate) cabac_init_idc: u8,
    pub(crate) slice_qp: u8,
    pub(crate) deblock_idc: u32,
    pub(crate) alpha_off: i32,
    pub(crate) beta_off: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum H264FieldOrder {
    #[default]
    Unknown,
    Progressive,
    TopFieldFirst,
    BottomFieldFirst,
}

/// Lossless high-bit-depth (e.g. 10-bit `0..=1023`) 4:2:0 planar samples
/// carried alongside the 8-bit projection of a [`DecodedYuvFrame`] so
/// precision-sensitive consumers retain every decoded bit end-to-end (R7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighBitDepthPlanes {
    /// Sample bit depth (e.g. `10`).
    pub bit_depth: u8,
    /// Full-precision luma plane (`width * height` samples in `0..(1 << bit_depth)`).
    pub y: Vec<u16>,
    /// Full-precision Cb plane (`(width / 2) * (height / 2)` samples).
    pub u: Vec<u16>,
    /// Full-precision Cr plane (`(width / 2) * (height / 2)` samples).
    pub v: Vec<u16>,
}

/// Chroma subsampling layout carried by [`DecodedYuvFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvChromaFormat {
    /// Monochrome (4:0:0, luma only, empty chroma planes).
    Monochrome400,
    /// Planar YUV 4:2:0 (half-width, half-height chroma).
    #[default]
    Yuv420,
    /// Planar YUV 4:2:2 (half-width, full-height chroma).
    Yuv422,
    /// Planar YUV 4:4:4 (full-width, full-height chroma).
    Yuv444,
}

impl YuvChromaFormat {
    /// Construct from AV1 `mono_chrome`, `subsampling_x`, `subsampling_y` flags.
    pub const fn from_subsampling(
        mono_chrome: bool,
        subsampling_x: bool,
        subsampling_y: bool,
    ) -> Self {
        if mono_chrome {
            Self::Monochrome400
        } else if subsampling_x && subsampling_y {
            Self::Yuv420
        } else if subsampling_x {
            Self::Yuv422
        } else {
            Self::Yuv444
        }
    }

    pub const fn is_monochrome(self) -> bool {
        matches!(self, Self::Monochrome400)
    }

    pub const fn subsampling_x(self) -> bool {
        matches!(self, Self::Yuv420 | Self::Yuv422)
    }

    pub const fn subsampling_y(self) -> bool {
        matches!(self, Self::Yuv420)
    }

    /// Chroma plane `(width, height)` for a luma picture of `width x height`.
    pub const fn chroma_dimensions(self, width: usize, height: usize) -> (usize, usize) {
        match self {
            Self::Monochrome400 => (0, 0),
            Self::Yuv420 => (width.div_ceil(2), height.div_ceil(2)),
            Self::Yuv422 => (width.div_ceil(2), height),
            Self::Yuv444 => (width, height),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedYuvFrame {
    pub width: usize,
    pub height: usize,
    /// Native sample bit depth (`8`, `10`, `12`, or `16`).
    pub bit_depth: u8,
    /// Native chroma subsampling format (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`).
    pub chroma_format: YuvChromaFormat,
    /// 8-bit luma plane (`width * height` bytes; native for 8-bit or rounded
    /// preview for >8-bit).
    pub y: Vec<u8>,
    /// 8-bit Cb chroma plane (empty for monochrome).
    pub u: Vec<u8>,
    /// 8-bit Cr chroma plane (empty for monochrome).
    pub v: Vec<u8>,
    /// Native high-bit-depth luma samples (`0..=(1<<bit_depth)-1`) when
    /// `bit_depth > 8`; empty for 8-bit frames.
    pub y16: Vec<u16>,
    /// Native high-bit-depth Cb chroma samples when `bit_depth > 8` and chroma
    /// is present; empty otherwise.
    pub u16_plane: Vec<u16>,
    /// Native high-bit-depth Cr chroma samples when `bit_depth > 8` and chroma
    /// is present; empty otherwise.
    pub v16_plane: Vec<u16>,
    pub field_order: H264FieldOrder,
    /// Present whenever the decoded picture carries > 8-bit precision (such as
    /// 10-bit HEVC Main 10 or 10-bit AV1 hardware/software decodes).
    pub high_bit_depth: Option<HighBitDepthPlanes>,
}

impl DecodedYuvFrame {
    /// Sample bit depth carried by this picture (`8`, `10`, `12`, or `16`).
    pub fn bit_depth(&self) -> u8 {
        self.high_bit_depth
            .as_ref()
            .map_or(self.bit_depth.max(8), |h| h.bit_depth)
    }

    /// Construct a `DecodedYuvFrame` from lossless 10-bit 4:2:0 planes
    /// (`0..=1023`), preserving exact 10-bit values in both `y16`/`u16_plane`/`v16_plane`
    /// and `high_bit_depth`, and deriving a rounded 8-bit projection in `y`/`u`/`v`
    /// for 8-bit-only callers.
    pub fn from_ten_bit(
        width: usize,
        height: usize,
        y10: Vec<u16>,
        u10: Vec<u16>,
        v10: Vec<u16>,
        field_order: H264FieldOrder,
    ) -> Self {
        let down10 = |s: &u16| -> u8 { (((*s).min(1023) + 2) >> 2).min(255) as u8 };
        let y = y10.iter().map(down10).collect();
        let u = u10.iter().map(down10).collect();
        let v = v10.iter().map(down10).collect();
        Self {
            width,
            height,
            bit_depth: 10,
            chroma_format: YuvChromaFormat::Yuv420,
            y,
            u,
            v,
            y16: y10.clone(),
            u16_plane: u10.clone(),
            v16_plane: v10.clone(),
            field_order,
            high_bit_depth: Some(HighBitDepthPlanes {
                bit_depth: 10,
                y: y10,
                u: u10,
                v: v10,
            }),
        }
    }

    /// Convert this picture into a full-precision [`disc_os_ffi::video_decode::PlanarFrame`],
    /// retaining exact 10-bit planes whenever `high_bit_depth` or native 10-bit
    /// 4:2:0 `y16`/`u16_plane`/`v16_plane` planes are present.
    pub fn to_planar_frame(&self) -> disc_os_ffi::video_decode::PlanarFrame {
        use disc_os_ffi::video_decode::{PlanarFrame, Planes};
        let planes = match &self.high_bit_depth {
            Some(h) if h.bit_depth >= 10 => Planes::Ten {
                y: h.y.clone(),
                u: h.u.clone(),
                v: h.v.clone(),
            },
            _ if self.bit_depth == 10
                && !self.y16.is_empty()
                && self.chroma_format == YuvChromaFormat::Yuv420 =>
            {
                Planes::Ten {
                    y: self.y16.clone(),
                    u: self.u16_plane.clone(),
                    v: self.v16_plane.clone(),
                }
            }
            _ => Planes::Eight {
                y: self.y.clone(),
                u: self.u.clone(),
                v: self.v.clone(),
            },
        };
        PlanarFrame {
            width: self.width as u32,
            height: self.height as u32,
            planes,
        }
    }
}

impl DecodedYuvFrame {
    /// Construct a standard 8-bit YUV 4:2:0 frame.
    pub fn from_8bit_420(
        width: usize,
        height: usize,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        field_order: H264FieldOrder,
    ) -> Self {
        Self {
            width,
            height,
            bit_depth: 8,
            chroma_format: YuvChromaFormat::Yuv420,
            y,
            u,
            v,
            y16: Vec::new(),
            u16_plane: Vec::new(),
            v16_plane: Vec::new(),
            field_order,
            high_bit_depth: None,
        }
    }

    /// Chroma plane `(width, height)` (`(0, 0)` for monochrome).
    pub const fn chroma_dimensions(&self) -> (usize, usize) {
        self.chroma_format.chroma_dimensions(self.width, self.height)
    }

    /// True when the frame preserves >8-bit native samples in `y16`/`u16_plane`/`v16_plane`.
    pub fn is_high_bit_depth(&self) -> bool {
        self.bit_depth > 8 && !self.y16.is_empty()
    }

    /// Convert to 16-bit planar RGB preserving full native bit depth and chroma format.
    pub fn to_rgb16(
        &self,
        matrix: u16,
        full_range: bool,
        _transfer: Option<u16>,
    ) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>), String> {
        let width = self.width;
        let height = self.height;
        if width == 0 || height == 0 {
            return Err("picture dimensions must be non-zero".to_owned());
        }
        let depth = if self.is_high_bit_depth() {
            self.bit_depth
        } else {
            8
        };
        if !(8..=16).contains(&depth) {
            return Err(format!("unsupported YUV bit depth {depth}"));
        }
        let (cw, ch) = self.chroma_dimensions();
        let mono = self.chroma_format.is_monochrome();
        let sx = usize::from(self.chroma_format.subsampling_x());
        let sy = usize::from(self.chroma_format.subsampling_y());
        let count = width.checked_mul(height).ok_or("picture dimensions overflow")?;
        let chroma = cw.checked_mul(ch).ok_or("chroma dimensions overflow")?;
        let (kr, kb) = match matrix {
            1 => (0.2126, 0.0722),
            4 => (0.30, 0.11),
            5 | 6 => (0.299, 0.114),
            7 => (0.212, 0.087),
            9 | 10 => (0.2627, 0.0593),
            0 | 8 => (0.0, 0.0),
            _ => return Err(format!("unsupported H.273 matrix coefficient {matrix}")),
        };
        let max = ((1u32 << depth) - 1) as f64;
        let scale = (1u32 << (depth - 8)) as f64;
        let y_min = if full_range { 0.0 } else { 16.0 * scale };
        let y_span = if full_range { max } else { 219.0 * scale };
        let c_mid = (1u32 << (depth - 1)) as f64;
        let c_span = if full_range { max } else { 224.0 * scale };
        let high = self.is_high_bit_depth();
        if high {
            if self.y16.len() < count || (!mono && (self.u16_plane.len() < chroma || self.v16_plane.len() < chroma)) {
                return Err("native bit-depth YUV planes are smaller than declared frame geometry".to_owned());
            }
        } else if self.y.len() < count || (!mono && (self.u.len() < chroma || self.v.len() < chroma)) {
            return Err("8-bit YUV planes are smaller than declared frame geometry".to_owned());
        }
        let kg = 1.0 - kr - kb;
        let mut r_out = vec![0u16; count];
        let mut g_out = vec![0u16; count];
        let mut b_out = vec![0u16; count];
        for row in 0..height {
            let cy = row >> sy;
            for col in 0..width {
                let yi = row * width + col;
                let yy = if high { f64::from(self.y16[yi]) } else { f64::from(self.y[yi]) };
                let (uu, vv) = if mono {
                    (c_mid, c_mid)
                } else {
                    let ci = cy * cw + (col >> sx);
                    if high {
                        (f64::from(self.u16_plane[ci]), f64::from(self.v16_plane[ci]))
                    } else {
                        (f64::from(self.u[ci]), f64::from(self.v[ci]))
                    }
                };
                let yn = (yy - y_min) / y_span;
                let cb = (uu - c_mid) / c_span;
                let cr = (vv - c_mid) / c_span;
                let (r, g, b) = if mono {
                    (yn, yn, yn)
                } else {
                    match matrix {
                        0 => ((vv - y_min) / y_span, yn, (uu - y_min) / y_span),
                        8 => (yn - cb + cr, yn + cb, yn - cb - cr),
                        _ => {
                            let r = yn + 2.0 * (1.0 - kr) * cr;
                            let b = yn + 2.0 * (1.0 - kb) * cb;
                            let g = yn - (2.0 * kb * (1.0 - kb) * cb + 2.0 * kr * (1.0 - kr) * cr) / kg;
                            (r, g, b)
                        }
                    }
                };
                r_out[yi] = (r.clamp(0.0, 1.0) * 65535.0).round() as u16;
                g_out[yi] = (g.clamp(0.0, 1.0) * 65535.0).round() as u16;
                b_out[yi] = (b.clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
        Ok((r_out, g_out, b_out))
    }

    /// Convert to packed RGB24 directly from native bit depth and chroma format.
    pub fn to_rgb24(&self, matrix: u16, full_range: bool) -> Result<Vec<u8>, String> {
        let (r16, g16, b16) = self.to_rgb16(matrix, full_range, None)?;
        let mut rgb = Vec::with_capacity(r16.len() * 3);
        for i in 0..r16.len() {
            rgb.push(((u32::from(r16[i]) * 255 + 32768) / 65535) as u8);
            rgb.push(((u32::from(g16[i]) * 255 + 32768) / 65535) as u8);
            rgb.push(((u32::from(b16[i]) * 255 + 32768) / 65535) as u8);
        }
        Ok(rgb)
    }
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

pub(crate) fn parse_slice_header<'a>(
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

/// ITU-T H.264 §8.4.2.2.1 4x4 luma quarter-pel motion compensation block helper.
/// Bit-exact with calling `sample_luma_qpel_strided` on each pixel, while hoisting
/// sub-pel phase dispatch and avoiding per-pixel clamping / repeated 6-tap work
/// for interior blocks.
#[allow(clippy::too_many_arguments)]
fn mc_luma_block_4x4(
    plane: &[u8],
    base_y: usize,
    row_stride: usize,
    w: usize,
    h_units: usize,
    bx: i32,
    by: i32,
    mvx: i32,
    mvy: i32,
    out: &mut [i32; 16],
) {
    let ix0 = bx + (mvx >> 2);
    let iy0 = by + (mvy >> 2);
    let fx = mvx & 3;
    let fy = mvy & 3;

    if fx == 0 && fy == 0 {
        if ix0 >= 0 && iy0 >= 0 && (ix0 as usize) + 4 <= w && (iy0 as usize) + 4 <= h_units {
            let sx = ix0 as usize;
            let sy = iy0 as usize;
            for dy in 0..4usize {
                let row = base_y + (sy + dy) * row_stride + sx;
                let dst = dy * 4;
                out[dst] = i32::from(plane[row]);
                out[dst + 1] = i32::from(plane[row + 1]);
                out[dst + 2] = i32::from(plane[row + 2]);
                out[dst + 3] = i32::from(plane[row + 3]);
            }
            return;
        }
        for dy in 0..4usize {
            let cy = (iy0 + dy as i32).clamp(0, h_units as i32 - 1) as usize;
            let row = base_y + cy * row_stride;
            let dst = dy * 4;
            for dx in 0..4usize {
                let cx = (ix0 + dx as i32).clamp(0, w as i32 - 1) as usize;
                out[dst + dx] = i32::from(plane[row + cx]);
            }
        }
        return;
    }

    // Interior fast path: all 6-tap filter reads stay strictly inside [0, w) x [0, h_units).
    if ix0 >= 2 && iy0 >= 2 && (ix0 as usize) + 7 <= w && (iy0 as usize) + 7 <= h_units {
        let sx = ix0 as usize;
        let sy = iy0 as usize;
        let h6_at = |x: usize, y: usize| -> i32 {
            let r = base_y + y * row_stride + x;
            i32::from(plane[r - 2])
                - 5 * i32::from(plane[r - 1])
                + 20 * i32::from(plane[r])
                + 20 * i32::from(plane[r + 1])
                - 5 * i32::from(plane[r + 2])
                + i32::from(plane[r + 3])
        };
        let v6_at = |x: usize, y: usize| -> i32 {
            let c0 = base_y + (y - 2) * row_stride + x;
            i32::from(plane[c0])
                - 5 * i32::from(plane[c0 + row_stride])
                + 20 * i32::from(plane[c0 + 2 * row_stride])
                + 20 * i32::from(plane[c0 + 3 * row_stride])
                - 5 * i32::from(plane[c0 + 4 * row_stride])
                + i32::from(plane[c0 + 5 * row_stride])
        };
        match (fx, fy) {
            (2, 0) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    for dx in 0..4usize {
                        out[dy * 4 + dx] = ((h6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                    }
                }
            }
            (1, 0) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    let row = base_y + y * row_stride + sx;
                    for dx in 0..4usize {
                        let hh = ((h6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                        out[dy * 4 + dx] = (i32::from(plane[row + dx]) + hh + 1) >> 1;
                    }
                }
            }
            (3, 0) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    let row = base_y + y * row_stride + sx;
                    for dx in 0..4usize {
                        let hh = ((h6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                        out[dy * 4 + dx] = (hh + i32::from(plane[row + dx + 1]) + 1) >> 1;
                    }
                }
            }
            (0, 2) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    for dx in 0..4usize {
                        out[dy * 4 + dx] = ((v6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                    }
                }
            }
            (0, 1) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    let row = base_y + y * row_stride + sx;
                    for dx in 0..4usize {
                        let hv = ((v6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                        out[dy * 4 + dx] = (i32::from(plane[row + dx]) + hv + 1) >> 1;
                    }
                }
            }
            (0, 3) => {
                for dy in 0..4usize {
                    let y = sy + dy;
                    let row1 = base_y + (y + 1) * row_stride + sx;
                    for dx in 0..4usize {
                        let hv = ((v6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                        out[dy * 4 + dx] = (hv + i32::from(plane[row1 + dx]) + 1) >> 1;
                    }
                }
            }
            (2, 2) | (2, 1) | (2, 3) | (1, 2) | (3, 2) => {
                let mut h6s = [[0i32; 4]; 9];
                for ry in 0..9usize {
                    let y = sy - 2 + ry;
                    for dx in 0..4usize {
                        h6s[ry][dx] = h6_at(sx + dx, y);
                    }
                }
                for dy in 0..4usize {
                    let y = sy + dy;
                    for dx in 0..4usize {
                        let c_raw = h6s[dy][dx]
                            - 5 * h6s[dy + 1][dx]
                            + 20 * h6s[dy + 2][dx]
                            + 20 * h6s[dy + 3][dx]
                            - 5 * h6s[dy + 4][dx]
                            + h6s[dy + 5][dx];
                        let hc = ((c_raw + 512) >> 10).clamp(0, 255);
                        out[dy * 4 + dx] = match (fx, fy) {
                            (2, 2) => hc,
                            (2, 1) => {
                                let hh = ((h6s[dy + 2][dx] + 16) >> 5).clamp(0, 255);
                                (hh + hc + 1) >> 1
                            }
                            (2, 3) => {
                                let hh = ((h6s[dy + 3][dx] + 16) >> 5).clamp(0, 255);
                                (hc + hh + 1) >> 1
                            }
                            (1, 2) => {
                                let hv = ((v6_at(sx + dx, y) + 16) >> 5).clamp(0, 255);
                                (hv + hc + 1) >> 1
                            }
                            _ => {
                                let hv = ((v6_at(sx + dx + 1, y) + 16) >> 5).clamp(0, 255);
                                (hc + hv + 1) >> 1
                            }
                        };
                    }
                }
            }
            _ => {
                // (1,1), (3,1), (1,3), (3,3)
                let y_off = usize::from(fy == 3);
                let x_off = usize::from(fx == 3);
                for dy in 0..4usize {
                    let y = sy + dy;
                    for dx in 0..4usize {
                        let hh = ((h6_at(sx + dx, y + y_off) + 16) >> 5).clamp(0, 255);
                        let hv = ((v6_at(sx + dx + x_off, y) + 16) >> 5).clamp(0, 255);
                        out[dy * 4 + dx] = (hh + hv + 1) >> 1;
                    }
                }
            }
        }
        return;
    }

    for dy in 0..4usize {
        for dx in 0..4usize {
            out[dy * 4 + dx] = sample_luma_qpel_strided(
                plane,
                base_y,
                row_stride,
                w,
                h_units,
                bx + dx as i32,
                by + dy as i32,
                mvx,
                mvy,
            );
        }
    }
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

/// Optional entropy-domain measurements. Keep magnitudes separate by QP,
/// transform size and prediction mode so unlike quantizers cannot form a comb.
#[derive(Default)]
pub struct AvcCodingStats {
    pub qp: std::collections::BTreeMap<u8, u64>,
    pub ac: std::collections::BTreeMap<(u8, bool, bool), [u64; 64]>,
    pub intra: u64,
    pub skipped: u64,
    pub blocks: u64,
    pub bidirectional: bool,
    pub intra_picture: bool,
    pub residual_blocks: u64,
    pub motion_quarters: u64,
}

impl AvcCodingStats {
    fn picture(&mut self, buf: &PicWorkBuf, sh: &SliceHeader) {
        self.bidirectional |= sh.slice_type % 5 == 1;
        self.intra_picture |= sh.slice_type % 5 == 2;
        for mb in buf.mbs.iter().filter(|m| m.decoded) {
            self.blocks += 1;
            self.intra += u64::from(mb.is_intra);
            self.skipped += u64::from(mb.is_skipped);
            self.residual_blocks += u64::from(mb.cbp_luma != 0 || mb.cbf_luma_dc != 0);
            if !mb.is_ipcm && !mb.is_skipped {
                *self.qp.entry(mb.qp).or_default() += 1;
            }
            for &(x, y) in mb.mv_l0.iter().chain(&mb.mv_l1) {
                self.motion_quarters += u64::from(x.unsigned_abs()) + u64::from(y.unsigned_abs());
            }
        }
    }
}

struct PicWorkBuf {
    coding: Option<Box<AvcCodingStats>>,
    mb_w: usize,
    mb_h: usize,
    coded_w: usize,
    coded_h: usize,
    mbaff: bool,
    field_pic: bool,
    bottom_field: bool,
    luma_only: bool,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    mbs: Vec<MbSlot>,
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
        luma_only: bool,
    ) -> Self {
        let total = mb_w * slice_mb_h;
        let chroma_len = if luma_only {
            0
        } else {
            (coded_w / 2) * (coded_h / 2)
        };
        Self {
            coding: None,
            mb_w,
            mb_h: slice_mb_h,
            coded_w,
            coded_h,
            mbaff,
            field_pic,
            bottom_field,
            luma_only,
            y: vec![128u8; coded_w * coded_h],
            u: vec![128u8; chroma_len],
            v: vec![128u8; chroma_len],
            mbs: vec![MbSlot::fresh(); total],
        }
    }

    #[inline]
    fn measure_ac(&mut self, qp: u8, intra: bool, levels: &[i32]) {
        if let Some(stats) = self.coding.as_mut() {
            let hist = stats.ac.entry((qp, levels.len() == 64, intra)).or_insert([0; 64]);
            for level in &levels[1..] {
                if let Some(n) = hist.get_mut(level.unsigned_abs() as usize) {
                    *n += 1;
                }
            }
        }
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
        pps: &PpsData,
        is_intra: bool,
    ) {
        if self.luma_only {
            return;
        }
        let (_, _, _, base_c, stride_c, _, _, _, bx_c, by_c) = self.mb_plane_geom(mb_addr);
        if self.mbs[mb_addr].cbp_chroma == 0 {
            for dy in 0..8usize {
                let dst = base_c + (by_c + dy) * stride_c + bx_c;
                let src = dy * 8;
                self.u[dst..dst + 8].copy_from_slice(&pred_u[src..src + 8]);
                self.v[dst..dst + 8].copy_from_slice(&pred_v[src..src + 8]);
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
                let u_zero = u_dc[bidx] == 0 && u_ac_q[bidx] == [0i32; 16];
                let v_zero = v_dc[bidx] == 0 && v_ac_q[bidx] == [0i32; 16];
                let iu = if u_zero {
                    [0i32; 16]
                } else {
                    let mut du = dequant4x4_scaled(&u_ac_q[bidx], qpc_u, su);
                    du[0] = u_dc[bidx];
                    inverse_dct_4x4(&du)
                };
                let iv = if v_zero {
                    [0i32; 16]
                } else {
                    let mut dv = dequant4x4_scaled(&v_ac_q[bidx], qpc_v, sv);
                    dv[0] = v_dc[bidx];
                    inverse_dct_4x4(&dv)
                };
                for dy in 0..4 {
                    let row = base_c + (by_c + by4 * 4 + dy) * stride_c;
                    for dx in 0..4 {
                        let col = bx_c + bx4 * 4 + dx;
                        let p_idx = (by4 * 4 + dy) * 8 + bx4 * 4 + dx;
                        self.u[row + col] = if u_zero {
                            pred_u[p_idx]
                        } else {
                            (i32::from(pred_u[p_idx]) + iu[dy * 4 + dx]).clamp(0, 255) as u8
                        };
                        self.v[row + col] = if v_zero {
                            pred_v[p_idx]
                        } else {
                            (i32::from(pred_v[p_idx]) + iv[dy * 4 + dx]).clamp(0, 255) as u8
                        };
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
        let s4 = &pps.scale4x4[0];
        let dq_dc = dequant_luma_dc_scaled(dc_q, qp, s4[0]);
        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let bidx = blk_y * 4 + blk_x;
                self.measure_ac(qp, true, &ac_q[bidx]);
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
        if sps.chroma_format_idc != 0 && !self.luma_only {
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
                mb_addr, &pred_u, &pred_v, u_dc_zz, v_dc_zz, u_ac_q, v_ac_q, pps, true,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_inter_mb(
        &mut self,
        mb_addr: usize,
        use_8x8: bool,
        luma_4x4_q: Option<&[[i32; 16]; 16]>,
        luma_8x8_q: Option<&[[i32; 64]; 4]>,
        chroma_res: Option<(&[i32; 4], &[i32; 4], &[[i32; 16]; 4], &[[i32; 16]; 4])>,
        sh: &SliceHeader,
        sps: &SpsData,
        pps: &PpsData,
        curr_poc: i32,
        ref_l0: &[usize],
        ref_l1: &[usize],
        dpb: &[RefPic],
    ) {
        let (_, _, bot, is_field_mb) = self.mb_coords(mb_addr);
        let (base_y, stride_y, h_units_y, base_c, stride_c, h_units_c, bx_y, by_y, bx_c, by_c) =
            self.mb_plane_geom(mb_addr);
        let cw = self.coded_w / 2;
        let need_chroma = sps.chroma_format_idc != 0 && !self.luma_only;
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

        let has_luma_res = self.mbs[mb_addr].cbp_luma != 0
            && (if use_8x8 {
                luma_8x8_q.is_some()
            } else {
                luma_4x4_q.is_some()
            });

        // Fast path for uniform unipred L0 integer-pel skip / zero-residual macroblocks
        // (covers most P_Skip and static P_16x16 blocks with direct row copies).
        if !has_luma_res && !sh.has_explicit_weights {
            let r0_first = self.mbs[mb_addr].ref_l0[0];
            let r1_first = self.mbs[mb_addr].ref_l1[0];
            let mv0_first = self.mbs[mb_addr].mv_l0[0];
            if r0_first >= 0
                && r1_first < 0
                && (mv0_first.0 & 3) == 0
                && (mv0_first.1 & 3) == 0
                && self.mbs[mb_addr].ref_l0.iter().all(|&r| r == r0_first)
                && self.mbs[mb_addr].ref_l1.iter().all(|&r| r < 0)
                && self.mbs[mb_addr].mv_l0.iter().all(|&m| m == mv0_first)
            {
                if let Some((pic, by_off, str_y, bc_off, str_c, rpar, _)) =
                    resolve_ref(ref_l0, r0_first)
                {
                    let sx0 = bx_y as i32 + (mv0_first.0 >> 2);
                    let sy0 = by_y as i32 + (mv0_first.1 >> 2);
                    if sx0 >= 0
                        && sy0 >= 0
                        && (sx0 as usize) + 16 <= self.coded_w
                        && (sy0 as usize) + 16 <= h_units_y
                    {
                        let do_fast_chroma = !need_chroma
                            || (self.mbs[mb_addr].cbp_chroma == 0
                                && !pic.u.is_empty()
                                && curr_parity == rpar
                                && (mv0_first.0 & 7) == 0
                                && (mv0_first.1 & 7) == 0
                                && {
                                    let csx = bx_c as i32 + (mv0_first.0 >> 3);
                                    let csy = by_c as i32 + (mv0_first.1 >> 3);
                                    csx >= 0
                                        && csy >= 0
                                        && (csx as usize) + 8 <= cw
                                        && (csy as usize) + 8 <= h_units_c
                                });
                        if do_fast_chroma {
                            self.mbs[mb_addr].ref_id_l0.fill(pic.pic_id);
                            let sx = sx0 as usize;
                            let sy = sy0 as usize;
                            for dy in 0..16usize {
                                let src = by_off + (sy + dy) * str_y + sx;
                                let dst = base_y + (by_y + dy) * stride_y + bx_y;
                                self.y[dst..dst + 16].copy_from_slice(&pic.y[src..src + 16]);
                            }
                            if need_chroma {
                                let csx = (bx_c as i32 + (mv0_first.0 >> 3)) as usize;
                                let csy = (by_c as i32 + (mv0_first.1 >> 3)) as usize;
                                for dy in 0..8usize {
                                    let src = bc_off + (csy + dy) * str_c + csx;
                                    let dst = base_c + (by_c + dy) * stride_c + bx_c;
                                    self.u[dst..dst + 8].copy_from_slice(&pic.u[src..src + 8]);
                                    self.v[dst..dst + 8].copy_from_slice(&pic.v[src..src + 8]);
                                }
                            }
                            return;
                        }
                    }
                }
            }
        }

        let mut pred_y = [128i32; 256];
        let mut pred_u = [128u8; 64];
        let mut pred_v = [128u8; 64];
        let mut blk0 = [0i32; 16];
        let mut blk1 = [0i32; 16];
        let use_implicit_bipred =
            !sh.has_explicit_weights && sh.slice_type == 1 && pps.weighted_bipred_idc == 2;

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

                let px0 = (bx_y + blk_x * 4) as i32;
                let py0 = (by_y + blk_y * 4) as i32;
                match (info0, info1) {
                    (Some((p0, by_off, str_y, _, _, _, idx0)), None) => {
                        mc_luma_block_4x4(
                            &p0.y,
                            by_off,
                            str_y,
                            self.coded_w,
                            h_units_y,
                            px0,
                            py0,
                            mv0.0,
                            mv0.1,
                            &mut blk0,
                        );
                        if sh.has_explicit_weights {
                            if let Some(e0) = sh.weights_l0.get(idx0) {
                                let wd = sh.luma_log2_wd;
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    for dx in 0..4usize {
                                        let v0 = blk0[dy * 4 + dx];
                                        let scaled = if wd >= 1 {
                                            (v0 * e0.luma_weight + (1 << (wd - 1))) >> wd
                                        } else {
                                            v0 * e0.luma_weight
                                        };
                                        pred_y[dst_row + dx] = (scaled + e0.luma_offset).clamp(0, 255);
                                    }
                                }
                            } else {
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    pred_y[dst_row..dst_row + 4]
                                        .copy_from_slice(&blk0[dy * 4..dy * 4 + 4]);
                                }
                            }
                        } else {
                            for dy in 0..4usize {
                                let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                pred_y[dst_row..dst_row + 4]
                                    .copy_from_slice(&blk0[dy * 4..dy * 4 + 4]);
                            }
                        }
                    }
                    (None, Some((p1, by_off, str_y, _, _, _, idx1))) => {
                        mc_luma_block_4x4(
                            &p1.y,
                            by_off,
                            str_y,
                            self.coded_w,
                            h_units_y,
                            px0,
                            py0,
                            mv1.0,
                            mv1.1,
                            &mut blk1,
                        );
                        if sh.has_explicit_weights {
                            if let Some(e1) = sh.weights_l1.get(idx1) {
                                let wd = sh.luma_log2_wd;
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    for dx in 0..4usize {
                                        let v1 = blk1[dy * 4 + dx];
                                        let scaled = if wd >= 1 {
                                            (v1 * e1.luma_weight + (1 << (wd - 1))) >> wd
                                        } else {
                                            v1 * e1.luma_weight
                                        };
                                        pred_y[dst_row + dx] = (scaled + e1.luma_offset).clamp(0, 255);
                                    }
                                }
                            } else {
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    pred_y[dst_row..dst_row + 4]
                                        .copy_from_slice(&blk1[dy * 4..dy * 4 + 4]);
                                }
                            }
                        } else {
                            for dy in 0..4usize {
                                let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                pred_y[dst_row..dst_row + 4]
                                    .copy_from_slice(&blk1[dy * 4..dy * 4 + 4]);
                            }
                        }
                    }
                    (
                        Some((p0, by0, str0, _, _, _, idx0)),
                        Some((p1, by1, str1, _, _, _, idx1)),
                    ) => {
                        mc_luma_block_4x4(
                            &p0.y,
                            by0,
                            str0,
                            self.coded_w,
                            h_units_y,
                            px0,
                            py0,
                            mv0.0,
                            mv0.1,
                            &mut blk0,
                        );
                        mc_luma_block_4x4(
                            &p1.y,
                            by1,
                            str1,
                            self.coded_w,
                            h_units_y,
                            px0,
                            py0,
                            mv1.0,
                            mv1.1,
                            &mut blk1,
                        );
                        if sh.has_explicit_weights {
                            if let (Some(e0), Some(e1)) =
                                (sh.weights_l0.get(idx0), sh.weights_l1.get(idx1))
                            {
                                let wd = sh.luma_log2_wd;
                                let off = (e0.luma_offset + e1.luma_offset + 1) >> 1;
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    for dx in 0..4usize {
                                        let v0 = blk0[dy * 4 + dx];
                                        let v1 = blk1[dy * 4 + dx];
                                        pred_y[dst_row + dx] = (((v0 * e0.luma_weight
                                            + v1 * e1.luma_weight
                                            + (1 << wd))
                                            >> (wd + 1))
                                            + off)
                                            .clamp(0, 255);
                                    }
                                }
                            } else {
                                for dy in 0..4usize {
                                    let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                    for dx in 0..4usize {
                                        pred_y[dst_row + dx] =
                                            (blk0[dy * 4 + dx] + blk1[dy * 4 + dx] + 1) >> 1;
                                    }
                                }
                            }
                        } else if use_implicit_bipred {
                            let (w0, w1) = implicit_weights(p0, p1);
                            for dy in 0..4usize {
                                let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                for dx in 0..4usize {
                                    pred_y[dst_row + dx] =
                                        ((blk0[dy * 4 + dx] * w0 + blk1[dy * 4 + dx] * w1 + 32)
                                            >> 6)
                                            .clamp(0, 255);
                                }
                            }
                        } else {
                            for dy in 0..4usize {
                                let dst_row = (blk_y * 4 + dy) * 16 + blk_x * 4;
                                for dx in 0..4usize {
                                    pred_y[dst_row + dx] =
                                        (blk0[dy * 4 + dx] + blk1[dy * 4 + dx] + 1) >> 1;
                                }
                            }
                        }
                    }
                    (None, None) => {}
                }

                if need_chroma {
                    let c0_ok = info0.filter(|(p, _, _, _, _, _, _)| !p.u.is_empty());
                    let c1_ok = info1.filter(|(p, _, _, _, _, _, _)| !p.u.is_empty());
                    for cdy in 0..2usize {
                        for cdx in 0..2usize {
                            let clx = blk_x * 2 + cdx;
                            let cly = blk_y * 2 + cdy;
                            let cx = (bx_c + clx) as i32;
                            let cy = (by_c + cly) as i32;
                            let idx_c = cly * 8 + clx;
                            match (c0_ok, c1_ok) {
                                (Some((p0, _, _, bc0, sc0, rpar0, idx0)), None) => {
                                    let u0 = sample_chroma_mc_strided(
                                        &p0.u, bc0, sc0, cw, h_units_c, cx, cy, mv0.0, mv0.1,
                                        curr_parity, rpar0,
                                    );
                                    let v0 = sample_chroma_mc_strided(
                                        &p0.v, bc0, sc0, cw, h_units_c, cx, cy, mv0.0, mv0.1,
                                        curr_parity, rpar0,
                                    );
                                    if sh.has_explicit_weights {
                                        if let Some(e0) = sh.weights_l0.get(idx0) {
                                            let wd = sh.chroma_log2_wd;
                                            let su = if wd >= 1 {
                                                (u0 * e0.chroma_weight[0] + (1 << (wd - 1))) >> wd
                                            } else {
                                                u0 * e0.chroma_weight[0]
                                            };
                                            let sv = if wd >= 1 {
                                                (v0 * e0.chroma_weight[1] + (1 << (wd - 1))) >> wd
                                            } else {
                                                v0 * e0.chroma_weight[1]
                                            };
                                            pred_u[idx_c] = (su + e0.chroma_offset[0]).clamp(0, 255) as u8;
                                            pred_v[idx_c] = (sv + e0.chroma_offset[1]).clamp(0, 255) as u8;
                                        } else {
                                            pred_u[idx_c] = u0 as u8;
                                            pred_v[idx_c] = v0 as u8;
                                        }
                                    } else {
                                        pred_u[idx_c] = u0 as u8;
                                        pred_v[idx_c] = v0 as u8;
                                    }
                                }
                                (None, Some((p1, _, _, bc1, sc1, rpar1, idx1))) => {
                                    let u1 = sample_chroma_mc_strided(
                                        &p1.u, bc1, sc1, cw, h_units_c, cx, cy, mv1.0, mv1.1,
                                        curr_parity, rpar1,
                                    );
                                    let v1 = sample_chroma_mc_strided(
                                        &p1.v, bc1, sc1, cw, h_units_c, cx, cy, mv1.0, mv1.1,
                                        curr_parity, rpar1,
                                    );
                                    if sh.has_explicit_weights {
                                        if let Some(e1) = sh.weights_l1.get(idx1) {
                                            let wd = sh.chroma_log2_wd;
                                            let su = if wd >= 1 {
                                                (u1 * e1.chroma_weight[0] + (1 << (wd - 1))) >> wd
                                            } else {
                                                u1 * e1.chroma_weight[0]
                                            };
                                            let sv = if wd >= 1 {
                                                (v1 * e1.chroma_weight[1] + (1 << (wd - 1))) >> wd
                                            } else {
                                                v1 * e1.chroma_weight[1]
                                            };
                                            pred_u[idx_c] = (su + e1.chroma_offset[0]).clamp(0, 255) as u8;
                                            pred_v[idx_c] = (sv + e1.chroma_offset[1]).clamp(0, 255) as u8;
                                        } else {
                                            pred_u[idx_c] = u1 as u8;
                                            pred_v[idx_c] = v1 as u8;
                                        }
                                    } else {
                                        pred_u[idx_c] = u1 as u8;
                                        pred_v[idx_c] = v1 as u8;
                                    }
                                }
                                (
                                    Some((p0, _, _, bc0, sc0, rpar0, idx0)),
                                    Some((p1, _, _, bc1, sc1, rpar1, idx1)),
                                ) => {
                                    let u0 = sample_chroma_mc_strided(
                                        &p0.u, bc0, sc0, cw, h_units_c, cx, cy, mv0.0, mv0.1,
                                        curr_parity, rpar0,
                                    );
                                    let v0 = sample_chroma_mc_strided(
                                        &p0.v, bc0, sc0, cw, h_units_c, cx, cy, mv0.0, mv0.1,
                                        curr_parity, rpar0,
                                    );
                                    let u1 = sample_chroma_mc_strided(
                                        &p1.u, bc1, sc1, cw, h_units_c, cx, cy, mv1.0, mv1.1,
                                        curr_parity, rpar1,
                                    );
                                    let v1 = sample_chroma_mc_strided(
                                        &p1.v, bc1, sc1, cw, h_units_c, cx, cy, mv1.0, mv1.1,
                                        curr_parity, rpar1,
                                    );
                                    if sh.has_explicit_weights {
                                        if let (Some(e0), Some(e1)) = (
                                            sh.weights_l0.get(idx0),
                                            sh.weights_l1.get(idx1),
                                        ) {
                                            let wd = sh.chroma_log2_wd;
                                            pred_u[idx_c] = ((((u0 * e0.chroma_weight[0]
                                                + u1 * e1.chroma_weight[0]
                                                + (1 << wd))
                                                >> (wd + 1))
                                                + ((e0.chroma_offset[0] + e1.chroma_offset[0] + 1)
                                                    >> 1))
                                                .clamp(0, 255)) as u8;
                                            pred_v[idx_c] = ((((v0 * e0.chroma_weight[1]
                                                + v1 * e1.chroma_weight[1]
                                                + (1 << wd))
                                                >> (wd + 1))
                                                + ((e0.chroma_offset[1] + e1.chroma_offset[1] + 1)
                                                    >> 1))
                                                .clamp(0, 255)) as u8;
                                        } else {
                                            pred_u[idx_c] = ((u0 + u1 + 1) >> 1) as u8;
                                            pred_v[idx_c] = ((v0 + v1 + 1) >> 1) as u8;
                                        }
                                    } else if use_implicit_bipred {
                                        let (w0, w1) = implicit_weights(p0, p1);
                                        pred_u[idx_c] = ((u0 * w0 + u1 * w1 + 32) >> 6).clamp(0, 255) as u8;
                                        pred_v[idx_c] = ((v0 * w0 + v1 * w1 + 32) >> 6).clamp(0, 255) as u8;
                                    } else {
                                        pred_u[idx_c] = ((u0 + u1 + 1) >> 1) as u8;
                                        pred_v[idx_c] = ((v0 + v1 + 1) >> 1) as u8;
                                    }
                                }
                                (None, None) => {}
                            }
                        }
                    }
                }
            }
        }

        if !has_luma_res {
            for dy in 0..16usize {
                let row = base_y + (by_y + dy) * stride_y + bx_y;
                let src = dy * 16;
                for dx in 0..16usize {
                    self.y[row + dx] = pred_y[src + dx] as u8;
                }
            }
        } else if use_8x8 {
            let luma_8x8_q = luma_8x8_q.unwrap();
            let qp = self.mbs[mb_addr].qp;
            let s8 = &pps.scale8x8[1];
            let cbp_luma = self.mbs[mb_addr].cbp_luma;
            for sub8 in 0..4usize {
                let sx = (sub8 % 2) * 8;
                let sy = (sub8 / 2) * 8;
                if (cbp_luma & (1 << sub8)) == 0
                    || !luma_8x8_q[sub8].iter().any(|&c| c != 0)
                {
                    for dy in 0..8usize {
                        let row = base_y + (by_y + sy + dy) * stride_y + bx_y + sx;
                        let src = (sy + dy) * 16 + sx;
                        for dx in 0..8usize {
                            self.y[row + dx] = pred_y[src + dx] as u8;
                        }
                    }
                } else {
                    self.measure_ac(qp, false, &luma_8x8_q[sub8]);
                    let idct = inverse_dct_8x8(&dequant8x8_scaled(&luma_8x8_q[sub8], qp, s8));
                    for dy in 0..8usize {
                        let row = base_y + (by_y + sy + dy) * stride_y;
                        for dx in 0..8usize {
                            let col = bx_y + sx + dx;
                            self.y[row + col] = (pred_y[(sy + dy) * 16 + sx + dx]
                                + idct[dy * 8 + dx])
                                .clamp(0, 255)
                                as u8;
                        }
                    }
                }
            }
        } else {
            let luma_4x4_q = luma_4x4_q.unwrap();
            let qp = self.mbs[mb_addr].qp;
            let s4 = &pps.scale4x4[3];
            let cbp_luma = self.mbs[mb_addr].cbp_luma;
            for blk_y in 0..4usize {
                for blk_x in 0..4usize {
                    let quad = (blk_y / 2) * 2 + (blk_x / 2);
                    let bidx = blk_y * 4 + blk_x;
                    if (cbp_luma & (1 << quad)) == 0 || luma_4x4_q[bidx] == [0i32; 16] {
                        for dy in 0..4usize {
                            let row = base_y + (by_y + blk_y * 4 + dy) * stride_y + bx_y + blk_x * 4;
                            let src = (blk_y * 4 + dy) * 16 + blk_x * 4;
                            for dx in 0..4usize {
                                self.y[row + dx] = pred_y[src + dx] as u8;
                            }
                        }
                    } else {
                        self.measure_ac(qp, false, &luma_4x4_q[bidx]);
                        let idct = inverse_dct_4x4(&dequant4x4_scaled(&luma_4x4_q[bidx], qp, s4));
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
        }

        if need_chroma {
            if let Some((u_dc_zz, v_dc_zz, u_ac_q, v_ac_q)) = chroma_res {
                self.reconstruct_chroma_mb(
                    mb_addr, &pred_u, &pred_v, u_dc_zz, v_dc_zz, u_ac_q, v_ac_q, pps, false,
                );
            } else {
                for dy in 0..8usize {
                    let dst = base_c + (by_c + dy) * stride_c + bx_c;
                    let src = dy * 8;
                    self.u[dst..dst + 8].copy_from_slice(&pred_u[src..src + 8]);
                    self.v[dst..dst + 8].copy_from_slice(&pred_v[src..src + 8]);
                }
            }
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
        self.reconstruct_inter_mb(
            mb_addr, false, None, None, None, sh, sps, pps, curr_poc, ref_l0, ref_l1, dpb,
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
            if sps.chroma_format_idc > 1 {
                return Err("Unsupported CABAC PCM chroma format".into());
            }
            let chroma = sps.chroma_format_idc == 1;
            let samples = cabac.pcm_bytes(if chroma { 384 } else { 256 })?;
            let (base_y, stride_y, _, base_c, stride_c, _, bx_y, by_y, bx_c, by_c) =
                buf.mb_plane_geom(mb_addr);
            let mb = &mut buf.mbs[mb_addr];
            mb.is_intra = true;
            mb.is_ipcm = true;
            mb.qp = 0;
            mb.nz_luma.fill(16);
            for (dy, row) in samples[..256].chunks_exact(16).enumerate() {
                let pos = base_y + (by_y + dy) * stride_y + bx_y;
                buf.y[pos..pos + 16].copy_from_slice(row);
            }
            if chroma {
                mb.nz_chroma[0].fill(16);
                mb.nz_chroma[1].fill(16);
                if !buf.luma_only {
                    for dy in 0..8 {
                        let pos = base_c + (by_c + dy) * stride_c + bx_c;
                        let src = 256 + dy * 8;
                        buf.u[pos..pos + 8].copy_from_slice(&samples[src..src + 8]);
                        buf.v[pos..pos + 8].copy_from_slice(&samples[src + 64..src + 72]);
                    }
                }
            }
            prev_qp_delta_nz = false;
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
                    buf.measure_ac(cur_qp, true, &q);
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
                    buf.measure_ac(cur_qp, true, &q);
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
                if !buf.luma_only {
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
                        mb_addr, &pred_u, &pred_v, &u_dc, &v_dc, &u_ac, &v_ac, pps, true,
                    );
                }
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
                Some(&luma_4x4_q),
                Some(&luma_8x8_q),
                Some((&u_dc, &v_dc, &u_ac, &v_ac)),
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
                        let sample = br.read_bits(8)? as u8;
                        if !buf.luma_only {
                            buf.u[row + bx_c + dx] = sample;
                        }
                    }
                }
                for dy in 0..8 {
                    let row = base_c + (by_c + dy) * stride_c;
                    for dx in 0..8 {
                        let sample = br.read_bits(8)? as u8;
                        if !buf.luma_only {
                            buf.v[row + bx_c + dx] = sample;
                        }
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
                    buf.measure_ac(cur_qp, true, &q64);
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
                    buf.measure_ac(cur_qp, true, &q);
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
                if !buf.luma_only {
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
                        mb_addr, &pred_u, &pred_v, &u_dc, &v_dc, &u_ac, &v_ac, pps, true,
                    );
                }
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
                Some(&luma_4x4_q),
                Some(&luma_8x8_q),
                Some((&u_dc, &v_dc, &u_ac, &v_ac)),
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

fn split_annexb_nals(data: &[u8]) -> Vec<&[u8]> {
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
            out.push(&data[start..end]);
        }
        i = end;
    }
    out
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
        let mut bytes = Self::parameter_bytes()
            + (self.dpb.capacity() * std::mem::size_of::<RefPic>()) as u64;
        for pic in &self.dpb {
            bytes += (pic.y.capacity()
                + pic.u.capacity()
                + pic.v.capacity()
                + pic.col_grid.capacity() * std::mem::size_of::<ColSubBlock>())
                as u64;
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
                sps.vui_primaries,
                sps.vui_transfer,
                sps.vui_matrix_coefficients,
                sps.vui_full_range.unwrap_or(false),
            );
        }
        if let Some(sps) = self.sps_list.iter().flatten().next() {
            return (
                sps.vui_primaries,
                sps.vui_transfer,
                sps.vui_matrix_coefficients,
                sps.vui_full_range.unwrap_or(false),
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
        admit: impl FnMut(u64) -> Result<(), String>,
    ) -> Result<(DecodedYuvFrame, i32, bool, bool), String> {
        self.decode_with_coding(sample, annex_b, None, admit)
    }

    /// Collect measurements in the same decode that supplies the picture.
    pub fn decode_with_coding(
        &mut self,
        sample: &[u8],
        annex_b: bool,
        coding: Option<&mut AvcCodingStats>,
        mut admit: impl FnMut(u64) -> Result<(), String>,
    ) -> Result<(DecodedYuvFrame, i32, bool, bool), String> {
        let ls = self.nal_length_size;
        let mut at = 0usize;
        let mut count = 0usize;
        if !annex_b {
            while let Some(size) = sample.get(at..at + ls) {
                let len = size.iter().fold(0usize, |n, b| (n << 8) | usize::from(*b));
                if len == 0 || len > sample.len() - at - ls {
                    break;
                }
                count += 1;
                at += ls + len;
            }
        }
        if at != sample.len() {
            count += sample.windows(3).filter(|b| *b == [0, 0, 1]).count();
        }
        let scratch = (count.max(4) as u64)
            .saturating_mul(6 * std::mem::size_of::<&[u8]>() as u64)
            .saturating_add((sample.len() as u64).saturating_mul(2))
            .saturating_add(16 * 1024);
        let base = self.resident_bytes().saturating_add(scratch);
        admit(base)?;
        let nals = if annex_b {
            split_annexb_nals(sample)
        } else {
            self.sample_nals(sample)?
        };
        for &nal in &nals {
            if nal.first().is_some_and(|v| matches!(v & 31, 7 | 8)) {
                self.ingest_param_nal(nal)?;
            }
        }
        let blocks = self
            .sps_list
            .iter()
            .flatten()
            .map(|s| s.mb_w * s.frame_mb_h)
            .max()
            .ok_or("No AVC sequence parameters")?;
        let block_bytes = 2
            * (std::mem::size_of::<MbSlot>()
                + std::mem::size_of::<DecodedMbDeblock>()
                + 16 * std::mem::size_of::<ColSubBlock>())
            + 12 * 256;
        admit(base.saturating_add((blocks as u64).saturating_mul(block_bytes as u64)))?;
        self.dpb
            .try_reserve_exact(2)
            .map_err(|_| "Cannot allocate AVC reference index")?;
        let (frame, poc, idr) = self.decode_nal_list_impl(&nals, true, false, coding)?;
        let frame = frame.ok_or("H.264 decode produced no picture")?;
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

    /// Nominal frame rate `(num, den)` signalled in the active SPS VUI timing_info, if valid.
    /// Per ITU-T H.264 Annex E, frame rate is `time_scale / (2 * num_units_in_tick)`.
    pub fn vui_fps(&self) -> Option<(u32, u32)> {
        let sps = self
            .sps_list
            .get(self.active_sps_id)
            .and_then(|s| s.as_ref())
            .filter(|sps| sps.vui_num_units_in_tick.is_some() && sps.vui_time_scale.is_some())
            .or_else(|| {
                self.sps_list
                    .iter()
                    .flatten()
                    .find(|sps| sps.vui_num_units_in_tick.is_some() && sps.vui_time_scale.is_some())
            })?;
        let units = u64::from(sps.vui_num_units_in_tick?);
        let scale = u64::from(sps.vui_time_scale?);
        if units == 0 || scale == 0 {
            return None;
        }
        let den = units.checked_mul(2)?;
        let mut a = scale;
        let mut b = den;
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let g = a.max(1);
        let num = u32::try_from(scale / g).ok()?;
        let den = u32::try_from(den / g).ok()?;
        if num > 0 && den > 0 {
            Some((num, den))
        } else {
            None
        }
    }

    /// ITU-T H.273 `matrix_coefficients` signalled in the active SPS VUI, if present.
    pub fn vui_matrix_coefficients(&self) -> Option<u8> {
        self.sps_list
            .get(self.active_sps_id)
            .and_then(|s| s.as_ref())
            .and_then(|sps| sps.vui_matrix_coefficients)
            .or_else(|| {
                self.sps_list
                    .iter()
                    .flatten()
                    .find_map(|sps| sps.vui_matrix_coefficients)
            })
    }

    /// Colour primaries signalled in the active SPS VUI, if present.
    pub fn vui_primaries(&self) -> Option<u8> {
        self.sps_list.get(self.active_sps_id).and_then(|s| s.as_ref())
            .and_then(|sps| sps.vui_primaries)
            .or_else(|| self.sps_list.iter().flatten().find_map(|sps| sps.vui_primaries))
    }

    /// Transfer characteristics signalled in the active SPS VUI, if present.
    pub fn vui_transfer(&self) -> Option<u8> {
        self.sps_list.get(self.active_sps_id).and_then(|s| s.as_ref())
            .and_then(|sps| sps.vui_transfer)
            .or_else(|| self.sps_list.iter().flatten().find_map(|sps| sps.vui_transfer))
    }

    /// `video_full_range_flag` signalled in the active SPS VUI, if present.
    pub fn vui_full_range(&self) -> Option<bool> {
        self.sps_list
            .get(self.active_sps_id)
            .and_then(|s| s.as_ref())
            .and_then(|sps| sps.vui_full_range)
            .or_else(|| {
                self.sps_list
                    .iter()
                    .flatten()
                    .find_map(|sps| sps.vui_full_range)
            })
    }

    fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            nal_length_size: 4,
            sps_list: vec![None; 32],
            pps_list: vec![None; 256],
            active_sps_id: 0,
            dpb: Vec::new(),
            next_pic_id: 1,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            pending_field_frame: None,
        }
    }

    fn ingest_param_nal(&mut self, nal: &[u8]) -> Result<(), String> {
        if nal.is_empty() {
            return Ok(());
        }
        match nal[0] & 0x1F {
            7 => {
                let rbsp = ebsp_to_rbsp(nal);
                let sps = parse_sps_rbsp(&rbsp)?;
                let sps_id = sps.sps_id;
                self.width = sps.width;
                self.height = sps.height;
                self.active_sps_id = sps_id;
                self.sps_list[sps_id] = Some(sps);
            }
            8 => {
                let rbsp = ebsp_to_rbsp(nal);
                let pps = parse_pps_rbsp(&rbsp, &self.sps_list)?;
                let pps_id = pps.pps_id;
                self.pps_list[pps_id] = Some(pps);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn from_annexb(data: &[u8]) -> Result<Self, String> {
        let mut dec = Self::empty();
        for nal in split_annexb_nals(data) {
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
        let mut dec = Self::empty();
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

    fn deblock_picture(&self, buf: &mut PicWorkBuf) {
        let mut infos = Vec::with_capacity(buf.mbs.len());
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
            let mut fy = vec![128u8; buf.coded_w * fh];
            let (mut fu, mut fv) = if buf.luma_only {
                (Vec::new(), Vec::new())
            } else {
                (vec![128u8; cw * fch], vec![128u8; cw * fch])
            };
            for r in 0..fh {
                let src = (2 * r + par) * buf.coded_w;
                fy[r * buf.coded_w..(r + 1) * buf.coded_w]
                    .copy_from_slice(&buf.y[src..src + buf.coded_w]);
            }
            if !buf.luma_only {
                for r in 0..fch {
                    let src = (2 * r + par) * cw;
                    fu[r * cw..(r + 1) * cw].copy_from_slice(&buf.u[src..src + cw]);
                    fv[r * cw..(r + 1) * cw].copy_from_slice(&buf.v[src..src + cw]);
                }
            }
            deblock_decoded_picture(&mut fy, &mut fu, &mut fv, buf.coded_w, fh, &infos, false, true);
            for r in 0..fh {
                let dst = (2 * r + par) * buf.coded_w;
                buf.y[dst..dst + buf.coded_w]
                    .copy_from_slice(&fy[r * buf.coded_w..(r + 1) * buf.coded_w]);
            }
            if !buf.luma_only {
                for r in 0..fch {
                    let dst = (2 * r + par) * cw;
                    buf.u[dst..dst + cw].copy_from_slice(&fu[r * cw..(r + 1) * cw]);
                    buf.v[dst..dst + cw].copy_from_slice(&fv[r * cw..(r + 1) * cw]);
                }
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
    }

    fn build_col_grid(&self, buf: &PicWorkBuf) -> Vec<ColSubBlock> {
        let w4 = buf.mb_w * 4;
        let h4 = buf.coded_h / 4;
        let mut grid = vec![ColSubBlock::default(); w4 * h4];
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
        grid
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
                    if !u.is_empty() && last.u.len() == u.len() {
                        for r in 0..fch {
                            let off = (2 * r + par) * cw;
                            last.u[off..off + cw].copy_from_slice(&u[off..off + cw]);
                            last.v[off..off + cw].copy_from_slice(&v[off..off + cw]);
                        }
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

    fn crop_frame(&self, sps: &SpsData, y: &[u8], u: &[u8], v: &[u8]) -> DecodedYuvFrame {
        let coded_w = sps.mb_w * 16;
        let coded_h = sps.frame_mb_h * 16;
        if sps.crop_x == 0 && sps.crop_y == 0 && sps.width == coded_w && sps.height == coded_h {
            return DecodedYuvFrame::from_8bit_420(
                sps.width,
                sps.height,
                y.to_vec(),
                u.to_vec(),
                v.to_vec(),
                H264FieldOrder::Unknown,
            );
        }
        let w = sps.width;
        let h = sps.height;
        let cw = w / 2;
        let ch = h / 2;
        let coded_cw = coded_w / 2;
        let cx0 = sps.crop_x / 2;
        let cy0 = sps.crop_y / 2;
        let mut out_y = vec![128u8; w * h];
        let mut out_u = vec![128u8; cw * ch];
        let mut out_v = vec![128u8; cw * ch];
        for r in 0..h {
            let src = (sps.crop_y + r) * coded_w + sps.crop_x;
            out_y[r * w..(r + 1) * w].copy_from_slice(&y[src..src + w]);
        }
        for r in 0..ch {
            let src = (cy0 + r) * coded_cw + cx0;
            out_u[r * cw..(r + 1) * cw].copy_from_slice(&u[src..src + cw]);
            out_v[r * cw..(r + 1) * cw].copy_from_slice(&v[src..src + cw]);
        }
        DecodedYuvFrame::from_8bit_420(w, h, out_y, out_u, out_v, H264FieldOrder::Unknown)
    }

    fn crop_luma(&self, sps: &SpsData, y: &[u8]) -> (Vec<u8>, usize, usize) {
        let coded_w = sps.mb_w * 16;
        let coded_h = sps.frame_mb_h * 16;
        if sps.crop_x == 0 && sps.crop_y == 0 && sps.width == coded_w && sps.height == coded_h {
            return (y.to_vec(), sps.width, sps.height);
        }
        let w = sps.width;
        let h = sps.height;
        let mut out_y = Vec::with_capacity(w * h);
        for r in 0..h {
            let src = (sps.crop_y + r) * coded_w + sps.crop_x;
            out_y.extend_from_slice(&y[src..src + w]);
        }
        (out_y, w, h)
    }

    fn decode_nal_list_impl(
        &mut self,
        nals: &[&[u8]],
        materialize: bool,
        luma_only: bool,
        coding: Option<&mut AvcCodingStats>,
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
                6 => sei_nals.push(nal),
                1 | 5 => slice_nals.push(nal),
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
            let rbsp = ebsp_to_rbsp(nal);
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
                    let mut first_coding = b0.coding.take();
                    if let Some(stats) = &mut first_coding {
                        stats.picture(&b0, &sh0);
                    }
                    self.deblock_picture(&mut b0);
                    let cg0 = self.build_col_grid(&b0);
                    let y_copy = b0.y.clone();
                    let u_copy = b0.u.clone();
                    let v_copy = b0.v.clone();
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
                        luma_only,
                    );
                    b1.y = y_copy;
                    b1.u = u_copy;
                    b1.v = v_copy;
                    b1.coding = first_coding;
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
                    luma_only,
                );
                if sh.field_pic {
                    if let Some((_, _, ref py, ref pu, ref pv, prev_bot)) = self.pending_field_frame {
                        if prev_bot != sh.bottom_field && py.len() == b.y.len() {
                            b.y.copy_from_slice(py);
                            if !b.luma_only && pu.len() == b.u.len() && pv.len() == b.v.len() {
                                b.u.copy_from_slice(pu);
                                b.v.copy_from_slice(pv);
                            }
                        }
                    }
                }
                if coding.is_some() {
                    b.coding = Some(Box::default());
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
        if let (Some(out), Some(mut stats)) = (coding, buf.coding.take()) {
            stats.picture(&buf, &sh);
            *out = *stats;
        }
        let sps = self.sps_list[last_sps_id]
            .as_ref()
            .ok_or("missing active SPS")?
            .clone();
        self.deblock_picture(&mut buf);
        let mut sei_pic_struct = None;
        for sei_nal in sei_nals {
            let sei_rbsp = ebsp_to_rbsp(sei_nal);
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
                        buf.y.clone(),
                        buf.u.clone(),
                        buf.v.clone(),
                        buf.bottom_field,
                    ));
                }
            } else {
                self.pending_field_frame = Some((
                    curr_poc,
                    sh.is_idr,
                    buf.y.clone(),
                    buf.u.clone(),
                    buf.v.clone(),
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
        let cropped = if materialize && luma_only {
            let (y, width, height) = self.crop_luma(&sps, &buf.y);
            Some(DecodedYuvFrame::from_8bit_420(
                width,
                height,
                y,
                Vec::new(),
                Vec::new(),
                frame_field_order,
            ))
        } else if materialize {
            let mut cropped = self.crop_frame(&sps, &buf.y, &buf.u, &buf.v);
            cropped.field_order = frame_field_order;
            Some(cropped)
        } else {
            None
        };
        if sh.nal_ref_idc != 0 {
            let col_grid = self.build_col_grid(&buf);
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
        }
        Ok((cropped, out_poc, out_idr))
    }

    fn decode_nal_list(&mut self, nals: &[&[u8]]) -> Result<(DecodedYuvFrame, i32, bool), String> {
        let (frame, poc, idr) = self.decode_nal_list_impl(nals, true, false, None)?;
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
            nals.push(&sample[pos + ls..pos + ls + nlen]);
            pos += ls + nlen;
        }
        if !valid_len_framing || nals.is_empty() {
            nals = split_annexb_nals(sample);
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

    /// Decode an AVCC sample and materialize only its cropped 8-bit luma plane,
    /// avoiding chroma plane allocation and copy work for luma-only analysis.
    pub fn decode_avcc_sample_luma(&mut self, sample: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
        let nals = self.sample_nals(sample)?;
        let (frame, _, _) = self.decode_nal_list_impl(&nals, true, true, None)?;
        let frame = frame.ok_or("H.264 decode produced no picture")?;
        Ok((frame.y, frame.width, frame.height))
    }

    /// Decode one AVCC sample and return `(frame, poc, is_idr)` so container
    /// demuxers can reorder B-frames into presentation order.
    pub fn decode_avcc_sample_with_poc(
        &mut self,
        sample: &[u8],
    ) -> Result<(DecodedYuvFrame, i32, bool), String> {
        let nals = self.sample_nals(sample)?;
        self.decode_nal_list(&nals)
    }

    /// Parse only parameter sets and slice headers in one AVCC sample to compute
    /// its presentation order count `(poc, is_idr)` without decoding macroblocks
    /// or allocating frame buffers.
    pub fn probe_avcc_sample_poc(&mut self, sample: &[u8]) -> Result<(i32, bool), String> {
        let nals = self.sample_nals(sample)?;
        let mut slice_nals = Vec::new();
        for &nal in &nals {
            if nal.is_empty() {
                continue;
            }
            match nal[0] & 0x1F {
                7 | 8 => self.ingest_param_nal(nal)?,
                1 | 5 => slice_nals.push(nal),
                _ => {}
            }
        }
        if slice_nals.is_empty() {
            return Err("no slice NAL in H.264 sample".into());
        }
        let mut first_field: Option<(i32, bool, bool)> = None;
        let mut curr_poc = 0i32;
        let mut curr_idr = false;
        let mut seen_slice = false;
        for nal in slice_nals {
            let is_idr = (nal[0] & 0x1F) == 5;
            let nal_ref_idc = nal[0] >> 5;
            let rbsp = ebsp_to_rbsp(nal);
            let (sh, _) = match parse_slice_header(
                &rbsp,
                is_idr,
                nal_ref_idc,
                &self.pps_list,
                &self.sps_list,
            ) {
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
            if !seen_slice {
                let (p, _, _) = self.compute_poc(&sh, &sps);
                curr_poc = p;
                curr_idr = sh.is_idr;
                first_field = sh.field_pic.then_some((p, sh.is_idr, sh.bottom_field));
                seen_slice = true;
            } else if let Some((fpoc, fidr, fbot)) = first_field {
                if sh.field_pic && sh.bottom_field != fbot {
                    let (p, _, _) = self.compute_poc(&sh, &sps);
                    curr_poc = fpoc.min(p);
                    curr_idr = fidr || sh.is_idr;
                    break;
                }
            }
        }
        if !seen_slice {
            return Err("no decodable H.264 slice".into());
        }
        Ok((curr_poc, curr_idr))
    }

    /// Decode a sample and check every syntax and reconstruction step while
    /// discarding the display frame. Verification only needs to prove that
    /// every picture decodes, so skipping the cropped output copy avoids
    /// moving megabytes per frame without changing decode work or errors.
    pub fn decode_avcc_sample_checked(&mut self, sample: &[u8]) -> Result<(), String> {
        let nals = self.sample_nals(sample)?;
        self.decode_nal_list_impl(&nals, false, false, None).map(|_| ())
    }

    /// Decode an entire Annex-B elementary stream (such as H.264 in MPEG-TS) and return frames in display order.
    pub fn decode_annexb_stream(&mut self, stream: &[u8]) -> Result<Vec<DecodedYuvFrame>, String> {
        let all_nals = split_annexb_nals(stream);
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
                        let rbsp = ebsp_to_rbsp(&nal[..nal.len().min(16)]);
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

/// Streaming Annex-B H.264 decoder that accepts arbitrary byte chunks, decodes
/// one Access Unit at a time, and emits display-ordered frames in bounded
/// O(DPB) memory.
pub struct AnnexBH264StreamDecoder {
    decoder: BaselineH264Decoder,
    has_sps: bool,
    has_pps: bool,
    buf: Vec<u8>,
    cur_au: Vec<Vec<u8>>,
    cur_has_vcl: bool,
    held_half_field: Option<(DecodedYuvFrame, i32, bool)>,
    gop: Vec<(i32, usize, DecodedYuvFrame)>,
    next_seq: usize,
    ready: std::collections::VecDeque<DecodedYuvFrame>,
    max_reorder: usize,
    finished: bool,
}

impl AnnexBH264StreamDecoder {
    /// Create a streaming decoder with a bounded POC reorder window (`0` for
    /// monotonic IPPP/Baseline streams, up to `16` for B-frame streams).
    pub fn new(max_reorder: usize) -> Self {
        Self {
            decoder: BaselineH264Decoder::empty(),
            has_sps: false,
            has_pps: false,
            buf: Vec::new(),
            cur_au: Vec::new(),
            cur_has_vcl: false,
            held_half_field: None,
            gop: Vec::new(),
            next_seq: 0,
            ready: std::collections::VecDeque::new(),
            max_reorder: max_reorder.min(16),
            finished: false,
        }
    }

    fn flush_gop(&mut self) {
        self.gop.sort_by_key(|(poc, seq, _)| (*poc, *seq));
        for (_, _, f) in self.gop.drain(..) {
            self.ready.push_back(f);
        }
    }

    fn push_gop_frame(&mut self, frame: DecodedYuvFrame, poc: i32, is_idr: bool) {
        if is_idr && !self.gop.is_empty() {
            self.flush_gop();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.gop.push((poc, seq, frame));
        while self.gop.len() > self.max_reorder {
            if let Some((min_idx, _)) = self
                .gop
                .iter()
                .enumerate()
                .min_by_key(|(_, (p, s, _))| (*p, *s))
            {
                let (_, _, f) = self.gop.remove(min_idx);
                self.ready.push_back(f);
            } else {
                break;
            }
        }
    }

    fn decode_current_au(&mut self) -> Result<(), String> {
        if !self.cur_has_vcl {
            self.cur_au.clear();
            return Ok(());
        }
        if !self.has_sps || !self.has_pps {
            return Err("H.264 Annex-B stream missing SPS or PPS before picture data".into());
        }
        let refs: Vec<&[u8]> = self.cur_au.iter().map(Vec::as_slice).collect();
        let (frame, poc, is_idr) = self.decoder.decode_nal_list(&refs)?;
        self.cur_au.clear();
        self.cur_has_vcl = false;
        if self.decoder.pending_field_frame.is_some() {
            if let Some((hf, hpoc, hidr)) = self.held_half_field.replace((frame, poc, is_idr)) {
                self.push_gop_frame(hf, hpoc, hidr);
            }
        } else {
            self.held_half_field = None;
            self.push_gop_frame(frame, poc, is_idr);
        }
        Ok(())
    }

    fn feed_nal(&mut self, nal: Vec<u8>) -> Result<(), String> {
        if nal.is_empty() {
            return Ok(());
        }
        let nt = nal[0] & 0x1F;
        let starts_new_au = match nt {
            6 | 7 | 8 | 9 => self.cur_has_vcl,
            1 | 5 => {
                if !self.cur_has_vcl {
                    false
                } else {
                    let rbsp = ebsp_to_rbsp(&nal[..nal.len().min(16)]);
                    let mut br = BitReader::new(&rbsp);
                    br.read_ue().unwrap_or(1) == 0
                }
            }
            _ => false,
        };
        if starts_new_au {
            self.decode_current_au()?;
        }
        match nt {
            7 => {
                self.decoder.ingest_param_nal(&nal)?;
                self.has_sps = true;
            }
            8 => {
                self.decoder.ingest_param_nal(&nal)?;
                self.has_pps = true;
            }
            1 | 5 => {
                self.cur_has_vcl = true;
            }
            _ => {}
        }
        if matches!(nt, 1 | 5 | 6 | 7 | 8) {
            self.cur_au.push(nal);
        }
        Ok(())
    }

    fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
        let mut i = from;
        while i + 3 <= data.len() {
            if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
                return Some((i, 4));
            }
            if data[i..i + 3] == [0, 0, 1] {
                return Some((i, 3));
            }
            i += 1;
        }
        None
    }

    /// Push the next chunk of Annex-B bytes and decode any completed Access Units.
    pub fn push(&mut self, data: &[u8]) -> Result<(), String> {
        if self.finished || data.is_empty() {
            return Ok(());
        }
        self.buf.extend_from_slice(data);
        let Some((mut cur_pos, mut cur_sc)) = Self::find_start_code(&self.buf, 0) else {
            if self.buf.len() > 3 {
                let keep = self.buf.len() - 3;
                self.buf.drain(..keep);
            }
            return Ok(());
        };
        let mut complete_nals: Vec<Vec<u8>> = Vec::new();
        while let Some((next_pos, next_sc)) = Self::find_start_code(&self.buf, cur_pos + cur_sc) {
            let start = cur_pos + cur_sc;
            let mut end = next_pos;
            while end > start && self.buf[end - 1] == 0 {
                end -= 1;
            }
            if end > start {
                complete_nals.push(self.buf[start..end].to_vec());
            }
            cur_pos = next_pos;
            cur_sc = next_sc;
        }
        if cur_pos > 0 {
            self.buf.drain(..cur_pos);
        }
        for nal in complete_nals {
            self.feed_nal(nal)?;
        }
        Ok(())
    }

    /// Signal end of stream and flush any final Access Unit and buffered reorder frames.
    pub fn finish(&mut self) -> Result<(), String> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        if let Some((pos, sc)) = Self::find_start_code(&self.buf, 0) {
            let start = pos + sc;
            let mut end = self.buf.len();
            while end > start && self.buf[end - 1] == 0 {
                end -= 1;
            }
            if end > start {
                let nal = self.buf[start..end].to_vec();
                self.buf.clear();
                self.feed_nal(nal)?;
            }
        }
        self.buf.clear();
        self.decode_current_au()?;
        if let Some((hf, hpoc, hidr)) = self.held_half_field.take() {
            self.push_gop_frame(hf, hpoc, hidr);
        }
        self.flush_gop();
        Ok(())
    }

    /// Pop the next display-ordered decoded frame if one is ready.
    pub fn next_frame(&mut self) -> Option<DecodedYuvFrame> {
        self.ready.pop_front()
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

/// 2x2 box-filter luma downsampler for true quarter-resolution Pass-1 analysis
/// (`MultipassMode::QuarterRes` — 1/4 pixel area).
fn downsample_luma_2x2(y: &[u8], w: usize, h: usize) -> Vec<u8> {
    let pw = (w / 2).max(2);
    let ph = (h / 2).max(2);
    let mut out = vec![0u8; pw * ph];
    for py in 0..ph {
        let y0 = (py * 2).min(h - 1);
        let y1 = (y0 + 1).min(h - 1);
        for px in 0..pw {
            let x0 = (px * 2).min(w - 1);
            let x1 = (x0 + 1).min(w - 1);
            let sum = u32::from(y[y0 * w + x0])
                + u32::from(y[y0 * w + x1])
                + u32::from(y[y1 * w + x0])
                + u32::from(y[y1 * w + x1]);
            out[py * pw + px] = ((sum + 2) >> 2) as u8;
        }
    }
    out
}

/// Measure spatial texture complexity of a luma plane via mean horizontal +
/// vertical first-order gradient magnitude.
fn measure_plane_spatial_complexity(plane: &[u8], w: usize, h: usize) -> f64 {
    if w < 2 || h < 2 || plane.len() < w * h {
        return 1.0;
    }
    let mut grad_sum = 0u64;
    let mut count = 0u64;
    for r in 0..h - 1 {
        let row = &plane[r * w..(r + 1) * w];
        let next = &plane[(r + 1) * w..(r + 2) * w];
        for c in 0..w - 1 {
            let cur = row[c];
            grad_sum += u64::from(cur.abs_diff(row[c + 1])) + u64::from(cur.abs_diff(next[c]));
            count += 2;
        }
    }
    (grad_sum as f64 / count.max(1) as f64).max(1.0)
}

/// Mean absolute difference between two equal-sized luma planes.
fn measure_plane_mad(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let sum: u64 = a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / n as f64
}

/// Global power-law two-pass VBR bit-allocation planner with water-filling
/// redistribution bounded strictly by target and max bitrate (never raising a
/// configured peak cap above what the caller requested).
fn plan_pass2_allocation(
    stats: &mut [Pass1FrameStats],
    target_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    fps: u32,
    qp_min: u8,
    qp_max: u8,
    base_qp: u8,
) -> u64 {
    if stats.is_empty() {
        return 0;
    }
    let n = stats.len();
    let fps_f = f64::from(fps.max(1));
    // Strictly honor max_bitrate_kbps even when max_bitrate_kbps < target_bitrate_kbps.
    let effective_max = max_bitrate_kbps.filter(|&k| k > 0);
    let effective_target = effective_max.map_or(target_bitrate_kbps.max(1), |m| {
        target_bitrate_kbps.max(1).min(m)
    });
    let total_budget_bits = (f64::from(effective_target) * 1000.0 * (n as f64)) / fps_f;

    let weights: Vec<f64> = stats
        .iter()
        .map(|s| s.complexity.max(1.0).powf(0.6))
        .collect();
    let caps: Vec<f64> = stats
        .iter()
        .map(|s| match effective_max {
            Some(max_k) => {
                let avg_max = (f64::from(max_k) * 1000.0) / fps_f;
                let burst = if s.keyframe { 1.8 } else { 1.25 };
                (avg_max * burst).min(f64::from(max_k) * 1000.0)
            }
            None => f64::INFINITY,
        })
        .collect();

    // Iterative water-filling: distribute total_budget_bits proportionally by
    // complexity weight, clamping any frame that exceeds its peak cap and
    // redistributing the clipped surplus among remaining unclamped frames.
    let mut allocs = vec![0.0f64; n];
    let mut clamped = vec![false; n];
    let mut remaining_budget = total_budget_bits;
    let mut clamps = 0u64;

    for _ in 0..8 {
        let active_weight: f64 = weights
            .iter()
            .enumerate()
            .filter(|&(i, _)| !clamped[i])
            .map(|(_, &w)| w)
            .sum();
        if active_weight <= 1e-9 || remaining_budget <= 0.0 {
            break;
        }
        let mut newly_clamped = false;
        for i in 0..n {
            if clamped[i] {
                continue;
            }
            let proposed = remaining_budget * (weights[i] / active_weight);
            if proposed > caps[i] {
                allocs[i] = caps[i];
                remaining_budget = (remaining_budget - caps[i]).max(0.0);
                clamped[i] = true;
                clamps += 1;
                newly_clamped = true;
            } else {
                allocs[i] = proposed;
            }
        }
        if !newly_clamped {
            break;
        }
    }

    // Enforce 1-second sliding-window cap across the entire sequence.
    if let Some(max_k) = effective_max {
        let win = (fps.max(1) as usize).min(n);
        let win_cap = (f64::from(max_k) * 1000.0 * (win as f64)) / fps_f;
        for start in 0..=n.saturating_sub(win) {
            let sum: f64 = allocs[start..start + win].iter().sum();
            if sum > win_cap && sum > 1e-6 {
                let scale = win_cap / sum;
                for slot in &mut allocs[start..start + win] {
                    *slot *= scale;
                }
                clamps += 1;
            }
        }
    }

    let mean_complexity = stats.iter().map(|s| s.complexity).sum::<f64>() / (n as f64);
    let mean_alloc = total_budget_bits / (n as f64);
    for (i, stat) in stats.iter_mut().enumerate() {
        let alloc = if effective_max.is_some() {
            allocs[i].max(0.0)
        } else {
            allocs[i].max(512.0)
        };
        stat.target_bits = alloc.round() as u64;
        // Derive planned QP from both relative complexity and any peak-cap bit reduction.
        let rel_cplx = (stat.complexity / mean_complexity.max(1.0)).clamp(0.25, 4.0);
        let rel_bits = (alloc / mean_alloc.max(1.0)).clamp(0.20, 4.0);
        let complexity_delta = -(rel_cplx.log2() * 2.5).round() as i32;
        let budget_delta = -(rel_bits.log2() * 5.0).round() as i32;
        let kf_bonus = if stat.keyframe && !clamped[i] { -2 } else { 0 };
        let qp = (i32::from(base_qp) + complexity_delta + budget_delta + kf_bonus)
            .clamp(i32::from(qp_min), i32::from(qp_max)) as u8;
        stat.planned_qp = qp;
    }
    clamps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn streaming_workspace_tracks_real_slice_buffers_and_fractional_timing() {
        let mut topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        topo.cpu_cores = 8;
        topo.default_workers = 1;
        let config = H264EncoderConfig::new_rational(64, 258, 30000, 1001, 4000);
        let single = RealH264Encoder::streaming_working_bytes(&config, &topo).unwrap();
        topo.default_workers = 8;
        let parallel = RealH264Encoder::streaming_working_bytes(&config, &topo).unwrap();
        let mut enc = RealH264Encoder::with_config(config);
        let y = vec![96; 64 * 258];
        let c = vec![128; y.len() / 4];
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        for index in 0..2 {
            let (sample, receipt) = enc.try_encode_yuv420p(
                &topo, &y, &c, &c, index * 33367, index == 0,
            ).unwrap();
            assert_eq!(receipt.threads, 2);
            let frame = dec.decode_avcc_sample(&sample.avcc_sample).unwrap();
            assert_eq!((frame.width, frame.height), (64, 258));
        }
        assert_eq!(enc.slice_scratch.len(), 2);
        let second = &enc.slice_scratch[1];
        let planes = second.recon_y.capacity() + second.recon_u.capacity() + second.recon_v.capacity();
        assert!(parallel - single >= (planes + second.nz_luma.capacity()) as u64);
        assert!(single >= (18 * y.len() + 5 * planes) as u64);
        enc.set_frame_rate(24000, 1001);
        assert_eq!(enc.frame_rate(), (24000, 1001));
        assert_eq!(enc.config.resolved_frame_rate(), enc.frame_rate());
        assert_eq!(BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap().vui_fps(), Some(enc.frame_rate()));

        let hd = H264EncoderConfig::new(1920, 1080, 30, 8000);
        let eight = RealH264Encoder::streaming_working_bytes(&hd, &topo).unwrap();
        topo.default_workers = 1;
        let one = RealH264Encoder::streaming_working_bytes(&hd, &topo).unwrap();
        assert!(eight - one >= 7 * 1920 * 1080 * 3 / 2);
    }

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
        // Forbidden non-playback NAL unit type (type 19: auxiliary coded picture).
        let aux = rbsp_to_ebsp(0x13, &[0x80]);
        let sample = build_avcc_sample(&[aux]);
        let err = verify_avcc_sample_clean(&sample).unwrap_err();
        assert!(err.contains("NAL"), "{err}");

        // Malformed filler data carrying non-0xFF bytes (smuggled data) is refused.
        let bad_filler = rbsp_to_ebsp(0x0C, &[0x41, 0x80]);
        let bad_sample = build_avcc_sample(&[bad_filler]);
        let err2 = verify_avcc_sample_clean(&bad_sample).unwrap_err();
        assert!(err2.contains("NAL"), "{err2}");

        // Strict ITU-T H.264 §7.3.2.7 CBR filler (0xFF stuffing + 0x80 stop bit) is allowed.
        let clean_filler = rbsp_to_ebsp(0x0C, &[0xFF, 0xFF, 0x80]);
        let clean_sample = build_avcc_sample(&[clean_filler]);
        verify_avcc_sample_clean(&clean_sample).expect("strict 0xFF CBR filler is playback-safe");
    }

    #[test]
    fn conversion_profiles_cqp_is_fixed_on_idr_motion_and_detail() {
        let mut luma = vec![0; 32 * 16];
        for row in luma.chunks_exact_mut(32) {
            row[16..].fill(235);
            row[17..].iter_mut().step_by(2).for_each(|v| *v = 16);
        }
        for qp in [0, 22, 51] {
            let mut rc = RateController::with_mode(1500, None, 30, RateControlMode::Cqp { qp }, 0, 51);
            for key in [true, false] {
                assert_eq!(rc.select_qp(key), qp);
                assert_eq!(rc.select_qp_for_picture(key, 200., 36.), qp);
                assert_eq!(compute_frame_vaq_qps(&luma, 32, 16, 2, 1, qp, rc.qp_min, &rc), vec![qp; 2]);
            }
        }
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

    #[test]
    fn crf_frame_complexity_modulates_qp_within_the_bitrate_constraint() {
        for mode in [
            RateControlMode::Crf { crf: 22 },
            RateControlMode::CrfTenths { crf_tenths: 220 },
        ] {
            let mut rc = RateController::with_mode(500, None, 30, mode, 4, 46);
            rc.current_qp = 28;
            assert_eq!(rc.select_qp(false), 28);
            rc.set_frame_complexity(1.0);
            assert_eq!(rc.select_qp(false), 21);
            rc.set_frame_complexity(40.0);
            assert_eq!(rc.select_qp(false), 25);
            assert_eq!(rc.select_qp(true), 23);
            rc.max_bitrate_kbps = Some(600);
            assert_eq!(rc.select_qp(false), 28);
            rc.set_next_qp_override(Some(32));
            assert_eq!(rc.select_qp(false), 32);
        }
    }

    #[test]
    fn crf_adapts_qp_to_frame_complexity_while_cqp_remains_fixed() {
        let crf_rc = RateController::with_mode(4_000, None, 30, RateControlMode::Crf { crf: 22 }, 4, 48);
        let cqp_rc = RateController::with_mode(4_000, None, 30, RateControlMode::Cqp { qp: 22 }, 4, 48);

        let crf_flat = crf_rc.select_qp_for_frame(false, 0.25);
        let crf_busy = crf_rc.select_qp_for_frame(false, 3.50);
        let cqp_flat = cqp_rc.select_qp_for_frame(false, 0.25);
        let cqp_busy = cqp_rc.select_qp_for_frame(false, 3.50);

        assert_eq!(cqp_flat, 22, "CQP must stay fixed on flat frames");
        assert_eq!(cqp_busy, 22, "CQP must stay fixed on complex frames");
        assert!(
            crf_busy > crf_flat,
            "CRF must adapt QP by complexity (flat={crf_flat}, busy={crf_busy})"
        );
    }

    #[test]
    fn vbr_max_bitrate_and_two_pass_vbr_plan_allocate_by_complexity_and_respect_cap() {
        // 1. 1-pass VBR enforces max_bitrate_kbps when trailing 1-second window exceeds ceiling.
        let mut rc = RateController::with_mode(2_000, Some(3_000), 10, RateControlMode::Vbr, 8, 48);
        let q0 = rc.select_qp(false);
        for _ in 0..10 {
            rc.update_after_frame(420_000); // 4.2 Mbps > 3.0 Mbps max cap
        }
        let q1 = rc.select_qp(false);
        assert!(
            q1 > q0,
            "VBR max_bitrate_kbps cap must raise QP when 1-second window exceeds ceiling (q0={q0}, q1={q1})"
        );

        // 2. 2-pass VBR allocates more target bits to high-complexity frames and honors max_bitrate_kbps.
        let mut frames = Vec::new();
        for i in 0..20 {
            let high_motion = i >= 10;
            frames.push(TwoPassFrameStat {
                frame_index: i,
                is_keyframe: i == 0 || i == 10,
                complexity: if high_motion { 3.2 } else { 0.4 },
                pass1_qp: 22,
                pass1_bits: if high_motion { 320_000 } else { 80_000 },
            });
        }
        let stats = TwoPassVbrStats {
            width: 1280,
            height: 720,
            fps: 10,
            frames,
        };
        let plan = TwoPassVbrPlan::solve(&stats, 2_000, Some(2_800), 8, 48);
        let low_sum: u64 = plan.frame_target_bits[0..10].iter().sum();
        let high_sum: u64 = plan.frame_target_bits[10..20].iter().sum();
        assert!(
            high_sum > low_sum,
            "2-pass VBR must allocate more bits to complex second half (low={low_sum}, high={high_sum})"
        );
        for w in plan.frame_target_bits.windows(10) {
            let win_sum: u64 = w.iter().sum();
            assert!(
                win_sum <= 2_820_000,
                "every 1-second window must respect max_bitrate_kbps=2800 (got {win_sum} bits)"
            );
        }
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
    fn crf_and_two_pass_vbr_respect_rate_control_and_decode_cleanly() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];

        // Flat low-complexity frame vs textured high-motion frames
        let flat_y = vec![96u8; w * h];
        let mut busy_frames = Vec::new();
        for idx in 0..8usize {
            let mut y = vec![32u8; w * h];
            for py in 0..h {
                for px in 0..w {
                    let v = ((px * 13 + py * 19 + idx * 41) % 200 + 20) as u8;
                    y[py * w + px] = v;
                }
            }
            busy_frames.push(y);
        }

        // 1. Real CRF adapts QP by content complexity (distinct from static CQP).
        let mut crf_cfg = H264EncoderConfig::new(w, h, 24, 4000);
        crf_cfg.rate_control = RateControlMode::Crf { crf: 22 };
        crf_cfg.max_bitrate_kbps = Some(6000);
        let mut crf_enc = RealH264Encoder::with_config(crf_cfg);
        let (f_flat, _) = crf_enc.encode_yuv420p(&topo, &flat_y, &u, &v, 0, true);
        let (f_busy, _) = crf_enc.encode_yuv420p(&topo, &busy_frames[0], &u, &v, 41_667, false);
        assert!(
            f_busy.qp_used > f_flat.qp_used,
            "real CRF must raise QP on high-complexity motion frame ({}) vs flat frame ({})",
            f_busy.qp_used,
            f_flat.qp_used
        );

        // 2. Genuine Two-Pass VBR with target + max bitrate decodes cleanly.
        let mut vbr2_cfg = H264EncoderConfig::new(w, h, 24, 1200);
        vbr2_cfg.max_bitrate_kbps = Some(2000);
        vbr2_cfg.vbr_two_pass = true;
        let frame_refs: Vec<(&[u8], &[u8], &[u8], u64)> = (0..8)
            .map(|i| {
                let y_ref: &[u8] = if i < 4 { &flat_y } else { &busy_frames[i] };
                (y_ref, u.as_slice(), v.as_slice(), i as u64 * 41_667)
            })
            .collect();
        let (avcc, coded, report) = RealH264Encoder::encode_two_pass_vbr(vbr2_cfg, &topo, &frame_refs);
        assert_eq!(coded.len(), 8);
        assert_eq!(report.frame_count, 8);
        assert_eq!(report.target_bitrate_kbps, 1200);
        assert_eq!(report.max_bitrate_kbps, Some(2000));
        assert_eq!(report.planned_qps.len(), 8);
        let mut dec = BaselineH264Decoder::from_avcc(&avcc).expect("2-pass avcc");
        for frame in &coded {
            let pic = dec.decode_avcc_sample(&frame.avcc_sample).expect("decode 2-pass frame");
            assert_eq!((pic.width, pic.height), (w, h));
        }
    }

    #[test]
    fn lossless_ipcm_h264_roundtrips_bit_exact_with_zero_error() {
        let (w, h) = (96usize, 64usize);
        let mut cfg = H264EncoderConfig::new(w, h, 30, 8000);
        cfg.rate_control = RateControlMode::Lossless;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);

        // Rich non-trivial pattern containing 0x00 and 0xFF values (tests EPB escaping too).
        let y: Vec<u8> = (0..w * h).map(|i| ((i * 37 + (i / w) * 13) & 0xFF) as u8).collect();
        let u: Vec<u8> = (0..(w / 2) * (h / 2)).map(|i| ((i * 17) & 0xFF) as u8).collect();
        let v: Vec<u8> = (0..(w / 2) * (h / 2)).map(|i| (255 - ((i * 23) & 0xFF)) as u8).collect();

        let (frame, receipt) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        assert_eq!(frame.qp_used, 0);
        assert_eq!(receipt.operation, "h264_lossless_ipcm_frame");
        let decoded = dec.decode_avcc_sample(&frame.avcc_sample).unwrap();
        assert_eq!(decoded.y, y, "lossless H.264 luma must be 100% bit-exact");
        assert_eq!(decoded.u, u, "lossless H.264 Cb must be 100% bit-exact");
        assert_eq!(decoded.v, v, "lossless H.264 Cr must be 100% bit-exact");
    }

    #[test]
    fn multipass_vbr_quarter_res_and_full_res_run_pass1_and_pass2() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        // Mix of calm flat frames and a high-detail scene-cut burst.
        let calm = vec![80u8; w * h];
        let busy: Vec<u8> = (0..w * h)
            .map(|i| if ((i % w) / 4 + (i / w) / 4) % 2 == 0 { 220 } else { 30 })
            .collect();
        let raw_frames = [
            (&calm[..], &uv[..], &uv[..], 0u64, true),
            (&calm[..], &uv[..], &uv[..], 33_333, false),
            (&busy[..], &uv[..], &uv[..], 66_666, false),
            (&busy[..], &uv[..], &uv[..], 100_000, false),
        ];

        for (mode, exp_pw, exp_ph) in [
            (MultipassMode::QuarterRes, w / 2, h / 2),
            (MultipassMode::FullRes, w, h),
        ] {
            let mut cfg = H264EncoderConfig::new(w, h, 30, 1200);
            cfg.max_bitrate_kbps = Some(1800);
            cfg.rate_control = RateControlMode::Vbr;
            cfg.multipass = mode;
            let mut enc = RealH264Encoder::with_config(cfg);
            let coded = enc.encode_two_pass_window(&topo, &raw_frames).unwrap();
            assert_eq!(coded.len(), raw_frames.len());
            let stats = enc.multipass_stats();
            assert_eq!(stats.mode, mode);
            assert_eq!(stats.pass1_frames, 4);
            assert_eq!(stats.pass2_frames, 4);
            assert_eq!((stats.pass1_width, stats.pass1_height), (exp_pw, exp_ph));
            assert!(stats.total_pass1_complexity > 0.0);
            assert!(stats.pass2_actual_bits > 0);
            assert!(stats.pass2_target_bits > 0);
            // Scene cut at frame 2 must be detected in Pass 1 and emitted as a keyframe in Pass 2.
            assert!(coded[2].0.keyframe, "{mode:?} pass-1 must detect scene cut");
            // Every encoded frame must decode cleanly.
            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
            for (f, _) in &coded {
                let d = dec.decode_avcc_sample(&f.avcc_sample).unwrap();
                assert_eq!((d.width, d.height), (w, h));
            }
        }
    }

    #[test]
    fn two_pass_vbr_honors_max_below_target_and_clamps_both_keyframes_and_inter_frames() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        // 45 frames (longer than any 30-frame window): smooth-scrolling rich texture
        // whose inter-frame MAD stays below scene-cut threshold (producing genuine P-frames)
        // while carrying high spatial/residual detail that forces peak clamping on BOTH
        // keyframes and inter P-frames under a tight max_bitrate_kbps ceiling.
        let mut luma_frames = Vec::with_capacity(45);
        for f in 0..45usize {
            let mut y = vec![0u8; w * h];
            for r in 0..h {
                for c in 0..w {
                    let sx = c + f * 2;
                    let sy = r + f;
                    let grad = ((sx * 5 + sy * 3) % 140) as u8;
                    let ripple = (((sx ^ sy) & 7) * 5) as u8;
                    let pulse = ((f * 13 + (c / 8) * 11 + (r / 8) * 7) % 24) as u8;
                    y[r * w + c] = 32u8.saturating_add(grad).saturating_add(ripple).saturating_add(pulse).min(235);
                }
            }
            luma_frames.push(y);
        }
        let refs: Vec<(&[u8], &[u8], &[u8], u64, bool)> = luma_frames
            .iter()
            .enumerate()
            .map(|(i, y)| (&y[..], &uv[..], &uv[..], (i as u64) * 33_333, i == 0))
            .collect();

        // Configure max_bitrate_kbps BELOW target_bitrate_kbps: planner & encoder MUST
        // strictly honor max_bitrate_kbps instead of raising it to target.
        // At 128x96 @ 30fps, 120 kbps (~4,000 bits/frame) is genuinely tight for
        // textured scrolling motion, exercising both keyframe and inter-frame clamping.
        let mut cfg = H264EncoderConfig::new(w, h, 30, 4_000);
        cfg.max_bitrate_kbps = Some(120);
        cfg.rate_control = RateControlMode::Vbr;
        cfg.multipass = MultipassMode::FullRes;
        let mut enc = RealH264Encoder::with_config(cfg);
        let coded = enc.encode_two_pass_sequence(&topo, &refs).unwrap();
        assert_eq!(coded.len(), 45);
        let stats = enc.multipass_stats();
        assert_eq!(stats.pass1_frames, 45);
        assert_eq!(stats.pass2_frames, 45);
        assert_eq!(
            stats.cap_exceeded_frames, 0,
            "hard peak cap must never emit an over-cap frame: {stats:?}"
        );
        assert!(
            stats.max_bitrate_clamps > 0,
            "tight max_bitrate_kbps must trigger peak clamping: {stats:?}"
        );
        // Verify planned average target honored max_bitrate_kbps (120 kbps), not 4000 kbps.
        let planned_kbps = (stats.pass2_target_bits * 30) / (45 * 1000);
        assert!(
            planned_kbps <= 120,
            "max_bitrate_kbps below target must cap allocation (got {planned_kbps} kbps)"
        );
        // Verify inter frames were also clamped (raised QP when needed) and all frames decode.
        let inter_qps: Vec<u8> = coded
            .iter()
            .filter(|(f, _)| !f.keyframe)
            .map(|(f, _)| f.qp_used)
            .collect();
        assert!(
            inter_qps.len() >= 30,
            "45-frame scrolling sequence must contain >= 30 inter P-frames, got {}",
            inter_qps.len()
        );
        assert!(
            inter_qps.iter().any(|&q| q >= 34),
            "inter frames under tight max_bitrate_kbps must raise QP: {inter_qps:?}"
        );
        // Verify BOTH encoder-tracked peak AND directly measured 1-second sliding
        // windows over the emitted AVCC bitstream stay strictly <= the 120 kbps ceiling.
        assert!(
            stats.peak_window_bitrate_kbps <= 120,
            "peak rolling window bitrate {} kbps exceeded hard 120 kbps ceiling",
            stats.peak_window_bitrate_kbps
        );
        let measured_peak_bits = coded
            .windows(30)
            .map(|win| {
                win.iter()
                    .map(|(f, _)| (f.avcc_sample.len() as u64) * 8)
                    .sum::<u64>()
            })
            .max()
            .unwrap_or(0);
        assert!(
            measured_peak_bits <= 120_000,
            "directly measured 1s sliding window peak {measured_peak_bits} bits exceeded hard 120,000 bit (120 kbps) ceiling"
        );
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        for (f, _) in &coded {
            let d = dec.decode_avcc_sample(&f.avcc_sample).unwrap();
            assert_eq!((d.width, d.height), (w, h));
        }
    }

    #[test]
    fn crf_adapts_qp_to_motion_and_complexity_distinct_from_fixed_cqp() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        // 4 static detailed frames followed by 4 fast-motion high-delta frames.
        let static_y: Vec<u8> = (0..w * h)
            .map(|i| {
                let x = i % w;
                let r = i / w;
                (40 + ((x * 2 + r) % 160)) as u8
            })
            .collect();
        let mut frames = Vec::new();
        for _ in 0..4 {
            frames.push(static_y.clone());
        }
        for f in 0..4usize {
            let moving: Vec<u8> = (0..w * h)
                .map(|i| {
                    let x = (i % w) + f * 23;
                    let r = (i / w) + f * 17;
                    if ((x / 8) + (r / 8)) % 2 == 0 { 225 } else { 30 }
                })
                .collect();
            frames.push(moving);
        }

        let mut cqp_cfg = H264EncoderConfig::new(w, h, 30, 4_000);
        cqp_cfg.rate_control = RateControlMode::Cqp { qp: 24 };
        cqp_cfg.keyframe_interval = 60;
        let mut cqp_enc = RealH264Encoder::with_config(cqp_cfg);

        let mut crf_cfg = H264EncoderConfig::new(w, h, 30, 4_000);
        crf_cfg.rate_control = RateControlMode::Crf { crf: 24 };
        crf_cfg.keyframe_interval = 60;
        let mut crf_enc = RealH264Encoder::with_config(crf_cfg);

        let mut cqp_qps = Vec::new();
        let mut crf_qps = Vec::new();
        let mut cqp_bits = 0usize;
        let mut crf_bits = 0usize;
        for (i, y) in frames.iter().enumerate() {
            let pts = (i as u64) * 33_333;
            let (fc, _) = cqp_enc.encode_yuv420p(&topo, y, &uv, &uv, pts, i == 0);
            let (fr, _) = crf_enc.encode_yuv420p(&topo, y, &uv, &uv, pts, i == 0);
            cqp_qps.push(fc.qp_used);
            crf_qps.push(fr.qp_used);
            cqp_bits += fc.avcc_sample.len();
            crf_bits += fr.avcc_sample.len();
        }
        // CQP stays strictly fixed at QP 24 on every frame.
        assert!(
            cqp_qps.iter().all(|&q| q == 24),
            "CQP must hold fixed QP 24 across all frames: {cqp_qps:?}"
        );
        // CRF adapts QP: static P-frames (indices 1..4) get lower QP than fast-motion P-frames (5..8).
        let avg_static_crf =
            crf_qps[1..4].iter().map(|&q| f64::from(q)).sum::<f64>() / 3.0;
        let avg_motion_crf =
            crf_qps[5..8].iter().map(|&q| f64::from(q)).sum::<f64>() / 3.0;
        assert!(
            avg_motion_crf > avg_static_crf + 2.0,
            "CRF must raise QP on fast motion vs static frames (static={avg_static_crf:.1}, motion={avg_motion_crf:.1}, qps={crf_qps:?})"
        );
        assert_ne!(
            cqp_bits, crf_bits,
            "CRF adaptive rate control must produce distinct bit distribution from fixed CQP"
        );
    }

    #[test]
    fn peak_bitrate_cap_refuses_impossible_frame_truthfully_and_rolls_back_state() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        // High-contrast checkerboard cannot possibly fit in 1 kbps (~33 bits/frame) even at QP 51.
        let busy: Vec<u8> = (0..w * h)
            .map(|i| if ((i % w) / 4 + (i / w) / 4) % 2 == 0 { 235 } else { 20 })
            .collect();

        // 1. Single-pass `try_encode_yuv420p` must fail truthfully without committing over-cap state.
        let mut cfg = H264EncoderConfig::new(w, h, 30, 1);
        cfg.max_bitrate_kbps = Some(1);
        cfg.rate_control = RateControlMode::Vbr;
        let mut enc = RealH264Encoder::with_config(cfg.clone());
        let err = enc
            .try_encode_yuv420p(&topo, &busy, &uv, &uv, 0, true)
            .expect_err("impossible 1 kbps IDR cap must return Err instead of emitting over-cap frame");
        assert!(err.contains("max_bitrate_kbps=1"), "{err}");
        assert_eq!(enc.frame_count, 0, "failed capped encode must roll back frame_count");
        assert!(!enc.has_ref, "failed capped IDR must not commit reference state");
        assert_eq!(enc.rate_ctrl.rolling_window_bitrate_kbps(), 0);
        assert_eq!(enc.multipass_stats().cap_exceeded_frames, 1);

        // 2. Two-pass `encode_two_pass_sequence` must also propagate the error cleanly.
        let mut enc2 = RealH264Encoder::with_config(cfg);
        let frames = [
            (&busy[..], &uv[..], &uv[..], 0u64, true),
            (&busy[..], &uv[..], &uv[..], 33_333, false),
        ];
        let err2 = enc2
            .encode_two_pass_sequence(&topo, &frames)
            .expect_err("two-pass encode must propagate hard peak cap failure");
        assert!(err2.contains("max_bitrate_kbps=1"), "{err2}");
    }

    #[test]
    fn peak_bitrate_cap_uses_pskip_fallback_to_enforce_hard_ceiling_on_inter_frames() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        // Smooth initial IDR followed by abrupt high-contrast noise inter frames
        // under a tight 32 kbps peak ceiling (~1,066 bits/frame at 30 fps) where
        // even QP 51 inter coding can exceed remaining window budget and must
        // engage the spec-compliant all-P_Skip fallback rather than exceeding 32 kbps.
        let calm = vec![96u8; w * h];
        let mut noisy = Vec::new();
        for f in 1..=35usize {
            let y: Vec<u8> = (0..w * h)
                .map(|i| {
                    let x = i % w;
                    let r = i / w;
                    let hash = (x.wrapping_mul(37) ^ r.wrapping_mul(73) ^ f.wrapping_mul(131)) & 0xFF;
                    (32 + (hash % 192)) as u8
                })
                .collect();
            noisy.push(y);
        }

        let mut cfg = H264EncoderConfig::new(w, h, 30, 32);
        cfg.max_bitrate_kbps = Some(32);
        cfg.rate_control = RateControlMode::Vbr;
        cfg.keyframe_interval = 120;
        let mut enc = RealH264Encoder::with_config(cfg);

        let mut samples = Vec::new();
        let (f0, _) = enc.try_encode_yuv420p(&topo, &calm, &uv, &uv, 0, true).unwrap();
        samples.push(f0);
        for (idx, y) in noisy.iter().enumerate() {
            let (f, _) = enc
                .try_encode_yuv420p(&topo, y, &uv, &uv, ((idx + 1) as u64) * 33_333, false)
                .expect("32 kbps ceiling must hold via QP clamp + all-P_Skip fallback");
            samples.push(f);
        }
        assert_eq!(enc.multipass_stats().cap_exceeded_frames, 0);
        assert!(enc.multipass_stats().peak_window_bitrate_kbps <= 32);
        for (win_idx, win) in samples.windows(30).enumerate() {
            let bits: u64 = win.iter().map(|f| (f.avcc_sample.len() as u64) * 8).sum();
            assert!(
                bits <= 32_000,
                "1s window starting at frame {win_idx} emitted {bits} bits (> 32,000 hard cap)"
            );
        }
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        for f in &samples {
            let d = dec.decode_avcc_sample(&f.avcc_sample).unwrap();
            assert_eq!((d.width, d.height), (w, h));
        }
    }

    #[test]
    fn crf_modulates_qp_by_motion_while_cqp_remains_constant() {
        let mut rc_crf =
            RateController::with_mode(4000, None, 30, RateControlMode::Crf { crf: 24 }, 4, 46);
        let mut rc_cqp =
            RateController::with_mode(4000, None, 30, RateControlMode::Cqp { qp: 24 }, 4, 46);

        let crf_static_qp = rc_crf.select_qp_for_picture(false, 6.0, 0.2);
        let crf_high_motion_qp = rc_crf.select_qp_for_picture(false, 48.0, 28.0);
        assert!(
            crf_high_motion_qp > crf_static_qp,
            "CRF must raise QP on high-motion high-complexity scenes ({crf_high_motion_qp} vs {crf_static_qp})"
        );

        let cqp_static_qp = rc_cqp.select_qp_for_picture(false, 6.0, 0.2);
        let cqp_high_motion_qp = rc_cqp.select_qp_for_picture(false, 48.0, 28.0);
        assert_eq!(cqp_static_qp, 24, "CQP must stay fixed at 24");
        assert_eq!(cqp_high_motion_qp, 24, "CQP must stay fixed at 24 under high motion");
    }

    #[test]
    fn two_pass_vbr_allocates_bits_across_scenes_and_decodes_cleanly() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (128usize, 96usize);
        let mut frames: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, u64)> = Vec::new();
        for f in 0..10usize {
            let (mut y, u, v) = moving_picture(w, h, if f < 5 { 0 } else { f * 3 });
            if f >= 5 {
                // Inject high-frequency texture burst in second half of clip
                for py in 0..h {
                    for px in 0..w {
                        if (px + py + f) % 2 == 0 {
                            y[py * w + px] = y[py * w + px].saturating_add(40);
                        }
                    }
                }
            }
            frames.push((y, u, v, f as u64 * 40_000));
        }

        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Vbr2Pass,
            max_bitrate_kbps: Some(1_200),
            keyframe_interval: 10,
            ..H264EncoderConfig::new(w, h, 25, 600)
        };
        let frame_refs: Vec<(&[u8], &[u8], &[u8], u64)> = frames
            .iter()
            .map(|(y, u, v, pts)| (y.as_slice(), u.as_slice(), v.as_slice(), *pts))
            .collect();
        let (avcc, coded, plan) =
            RealH264Encoder::encode_two_pass_yuv420p(&topo, cfg, &frame_refs);
        assert_eq!(plan.len(), frames.len());
        assert_eq!(coded.len(), frames.len());

        // High-complexity second half must receive larger target budgets than static first half
        let static_budget: f64 =
            plan[1..5].iter().map(|p| p.target_bits).sum::<u64>() as f64 / 4.0;
        let complex_budget: f64 =
            plan[5..10].iter().map(|p| p.target_bits).sum::<u64>() as f64 / 5.0;
        assert!(
            complex_budget > static_budget,
            "2-pass allocator must shift bits toward complex scenes ({complex_budget:.1} vs {static_budget:.1})"
        );

        let mut dec = BaselineH264Decoder::from_avcc(&avcc).expect("parse avcc");
        for (i, (cf, _)) in coded.iter().enumerate() {
            let decoded = dec.decode_avcc_sample(&cf.avcc_sample).expect("decode 2-pass frame");
            let psnr = compute_psnr_db(&frames[i].0, &decoded.y);
            assert!(psnr > 26.0, "2-pass frame {i} PSNR too low: {psnr:.2} dB");
        }
    }

    #[test]
    fn h264_hard_max_bitrate_ceiling_enforced_across_every_sliding_window_on_texture_spikes() {
        let (w, h, fps) = (128usize, 96usize, 10u32);
        let max_kbps = 320u32;
        let mut cfg = H264EncoderConfig::new(w, h, fps, 220);
        cfg.max_bitrate_kbps = Some(max_kbps);
        cfg.rate_control = RateControlMode::Vbr;
        cfg.keyframe_interval = 10;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);

        let uv = vec![128u8; (w / 2) * (h / 2)];
        let mut frame_bits = Vec::new();
        let mut state = 0x5EED_CAFE_1234_5678u64;
        for f in 0..24usize {
            let mut y = vec![128u8; w * h];
            if f >= 4 && f <= 18 {
                for idx in 0..y.len() {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let noise = ((state >> 56) as u8) & 0x7F;
                    let pat: u8 = if ((idx / w) / 2 + (idx % w) / 2 + f) % 2 == 0 {
                        180
                    } else {
                        36
                    };
                    y[idx] = pat.saturating_add(noise / 2);
                }
            }
            let (cf, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, f as u64 * 100_000, f == 0);
            dec.decode_avcc_sample_checked(&cf.avcc_sample)
                .expect("hard-capped VBR frame must decode cleanly");
            frame_bits.push((cf.avcc_sample.len() as u64) * 8);
        }

        assert!(
            enc.reencode_passes() > 0,
            "hard max_bitrate_kbps must engage closed-loop per-frame re-encode on texture spikes"
        );
        let max_win_bits = u64::from(max_kbps) * 1000;
        for (idx, win) in frame_bits.windows(fps as usize).enumerate() {
            let sum: u64 = win.iter().sum();
            assert!(
                sum <= max_win_bits,
                "1-second sliding window at frame {idx} breached max_bitrate_kbps={max_kbps}: {sum} bits > {max_win_bits}"
            );
        }
    }

    #[test]
    fn h264_cbr_emits_vui_hrd_and_filler_nals_holding_constant_bitrate() {
        let (w, h, fps) = (128usize, 96usize, 10u32);
        let target_kbps = 400u32;
        let mut cfg = H264EncoderConfig::new(w, h, fps, target_kbps);
        cfg.rate_control = RateControlMode::Cbr;
        cfg.keyframe_interval = 10;
        let mut enc = RealH264Encoder::with_config(cfg);

        // Independently parse SPS VUI HRD fields to verify Annex E conformance.
        let sps_rbsp = ebsp_to_rbsp(enc.sps_nal());
        let parsed_sps = parse_sps_rbsp(&sps_rbsp).expect("SPS with HRD must parse cleanly");
        assert!(
            parsed_sps.cpb_dpb_delays_present,
            "CBR SPS VUI must declare nal_hrd_parameters_present_flag = 1"
        );
        let mut br = BitReader::new(&sps_rbsp);
        let profile_idc = br.read_bits(8).unwrap();
        let _ = br.read_bits(8).unwrap();
        let _ = br.read_bits(8).unwrap();
        let _ = br.read_ue().unwrap();
        if profile_idc == 100 {
            let _ = br.read_ue().unwrap();
            let _ = br.read_ue().unwrap();
            let _ = br.read_ue().unwrap();
            let _ = br.read_bit().unwrap();
            let _ = br.read_bit().unwrap();
        }
        let _ = br.read_ue().unwrap();
        let _ = br.read_ue().unwrap();
        let _ = br.read_ue().unwrap();
        let _ = br.read_ue().unwrap();
        let _ = br.read_bit().unwrap();
        let _ = br.read_ue().unwrap();
        let _ = br.read_ue().unwrap();
        let _ = br.read_bit().unwrap();
        let _ = br.read_bit().unwrap();
        if br.read_bit().unwrap() != 0 {
            for _ in 0..4 {
                let _ = br.read_ue().unwrap();
            }
        }
        assert_eq!(br.read_bit().unwrap(), 1, "vui_parameters_present_flag");
        assert_eq!(br.read_bit().unwrap(), 0, "aspect_ratio_info_present_flag");
        assert_eq!(br.read_bit().unwrap(), 0, "overscan_info_present_flag");
        assert_eq!(br.read_bit().unwrap(), 1, "video_signal_type_present_flag");
        let _ = br.read_bits(3).unwrap();
        let _ = br.read_bit().unwrap();
        assert_eq!(br.read_bit().unwrap(), 1, "colour_description_present_flag");
        let _ = br.read_bits(24).unwrap();
        assert_eq!(br.read_bit().unwrap(), 0, "chroma_loc_info_present_flag");
        assert_eq!(br.read_bit().unwrap(), 1, "timing_info_present_flag");
        let _ = br.read_bits(32).unwrap();
        let _ = br.read_bits(32).unwrap();
        assert_eq!(br.read_bit().unwrap(), 1, "fixed_frame_rate_flag");
        assert_eq!(br.read_bit().unwrap(), 1, "nal_hrd_parameters_present_flag");
        assert_eq!(br.read_ue().unwrap(), 0, "cpb_cnt_minus1");
        let br_scale = br.read_bits(4).unwrap();
        let cpb_scale = br.read_bits(4).unwrap();
        let br_val_m1 = br.read_ue().unwrap();
        let cpb_val_m1 = br.read_ue().unwrap();
        let cbr_flag = br.read_bit().unwrap();
        assert_eq!(cbr_flag, 1, "CBR stream must set HRD cbr_flag[0] = 1");
        let signaled_bps = (u64::from(br_val_m1) + 1) << (6 + br_scale);
        let signaled_cpb = (u64::from(cpb_val_m1) + 1) << (4 + cpb_scale);
        assert!(
            signaled_bps.abs_diff(u64::from(target_kbps) * 1000) <= 64,
            "HRD BitRate[0] mismatch: {signaled_bps}"
        );
        assert!(
            signaled_cpb.abs_diff(u64::from(target_kbps) * 1000) <= 64,
            "HRD CpbSize[0] mismatch: {signaled_cpb}"
        );

        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let flat_y = vec![96u8; w * h];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let mut filler_nal_count = 0usize;
        let mut frame_bits = Vec::new();
        for f in 0..20usize {
            let (cf, _) = enc.encode_yuv420p(&topo, &flat_y, &uv, &uv, f as u64 * 100_000, f == 0);
            dec.decode_avcc_sample_checked(&cf.avcc_sample)
                .expect("CBR frame with Filler Data NAL must decode cleanly");
            let mut pos = 0usize;
            while pos + 4 <= cf.avcc_sample.len() {
                let nlen = u32::from_be_bytes(cf.avcc_sample[pos..pos + 4].try_into().unwrap()) as usize;
                let nal = &cf.avcc_sample[pos + 4..pos + 4 + nlen];
                if (nal[0] & 0x1F) == 12 {
                    assert_eq!(nal[0], 0x0C);
                    assert_eq!(*nal.last().unwrap(), 0x80);
                    assert!(nal[1..nal.len() - 1].iter().all(|&b| b == 0xFF));
                    filler_nal_count += 1;
                }
                pos += 4 + nlen;
            }
            frame_bits.push((cf.avcc_sample.len() as u64) * 8);
        }

        assert!(
            filler_nal_count > 0 && enc.filler_bytes_emitted() > 0,
            "CBR easy scene must emit ITU-T H.264 Filler Data NAL units"
        );
        let avg_kbps = enc.rate_ctrl.average_bitrate_kbps();
        assert!(
            avg_kbps >= target_kbps - 12 && avg_kbps <= target_kbps + 12,
            "CBR wire bitrate must stay pinned to {target_kbps} kbps (got {avg_kbps} kbps)"
        );
        for (idx, win) in frame_bits.windows(fps as usize).enumerate() {
            let win_kbps = (win.iter().sum::<u64>() / 1000) as u32;
            assert!(
                win_kbps <= target_kbps,
                "CBR 1-second window at frame {idx} exceeded {target_kbps} kbps: {win_kbps} kbps"
            );
        }
    }

    /// Generate a deterministic worst-case high-entropy YUV420p picture with
    /// full-swing high-frequency noise on BOTH luma and chroma (which remains
    /// heavily populated at luma QP 51 because H.264 Table 8-15 maps QP 51 -> QPc 39).
    fn worst_case_high_complexity_yuv420p(
        w: usize,
        h: usize,
        seed: u64,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        let mut y = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                let checker: u8 = if (r + c) & 1 == 0 { 248 } else { 8 };
                let n = next_u8();
                y[r * w + c] = if (r / 16 + c / 16) & 1 == 0 {
                    checker ^ (n & 0x3F)
                } else {
                    n
                };
            }
        }
        let cw = w / 2;
        let ch = h / 2;
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for i in 0..cw * ch {
            let n1 = next_u8();
            let n2 = next_u8();
            u[i] = if i & 1 == 0 { 16 + (n1 & 0x7F) } else { 240 - (n1 & 0x7F) };
            v[i] = if i & 1 == 0 { 240 - (n2 & 0x7F) } else { 16 + (n2 & 0x7F) };
        }
        (y, u, v)
    }

    fn avcc_first_nal_type(avcc: &[u8]) -> u8 {
        assert!(avcc.len() >= 5, "AVCC sample too short: {}", avcc.len());
        avcc[4] & 0x1F
    }

    #[test]
    fn h264_worst_case_qp51_idr_enforces_hard_bitrate_ceiling_across_cabac_cavlc_vbr_cbr_crf_and_all_intra() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let (w, h, fps) = (256usize, 192usize, 10u32);
        let (wy, wu, wv) = worst_case_high_complexity_yuv420p(w, h, 0xCAFE_BABE_0001);

        // 1. Prove the test picture genuinely exceeds the ceiling at uncapped QP 51
        //    in BOTH CABAC and CAVLC (so this test catches the exact QP 51 IDR bypass bug).
        let uncapped_cabac_bits = {
            let mut cfg = H264EncoderConfig::new(w, h, fps, 1_000);
            cfg.use_cabac = true;
            cfg.rate_control = RateControlMode::Cqp { qp: 51 };
            cfg.qp_min = 51;
            cfg.qp_max = 51;
            let mut enc = RealH264Encoder::with_config(cfg);
            let (cf, _) = enc.encode_yuv420p(&topo, &wy, &wu, &wv, 0, true);
            assert_eq!(cf.qp_used, 51);
            assert_eq!(avcc_first_nal_type(&cf.avcc_sample), 5);
            (cf.avcc_sample.len() as u64) * 8
        };
        let uncapped_cavlc_bits = {
            let mut cfg = H264EncoderConfig::new(w, h, fps, 1_000);
            cfg.use_cabac = false;
            cfg.rate_control = RateControlMode::Cqp { qp: 51 };
            cfg.qp_min = 51;
            cfg.qp_max = 51;
            let mut enc = RealH264Encoder::with_config(cfg);
            let (cf, _) = enc.encode_yuv420p(&topo, &wy, &wu, &wv, 0, true);
            assert_eq!(cf.qp_used, 51);
            assert_eq!(avcc_first_nal_type(&cf.avcc_sample), 5);
            (cf.avcc_sample.len() as u64) * 8
        };

        // Pick a tight max_bitrate_kbps whose per-frame IDR burst ceiling (3 * max_kbps * 1000 / fps)
        // is strictly BELOW the uncapped QP 51 IDR bit size in both CABAC and CAVLC.
        let min_uncapped = uncapped_cabac_bits.min(uncapped_cavlc_bits);
        assert!(
            min_uncapped > 12_000,
            "worst-case QP 51 IDR must be genuinely large (cabac={uncapped_cabac_bits}, cavlc={uncapped_cavlc_bits})"
        );
        // With fps=10, IDR burst_cap = 3 * (max_kbps * 1000 / 10) = 300 * max_kbps.
        // Choose max_kbps so 300 * max_kbps is strictly less than half of min_uncapped.
        let tight_max_kbps = ((min_uncapped / 600) as u32).clamp(16, 40);
        let tight_idr_burst = u64::from(tight_max_kbps) * 300;
        assert!(
            uncapped_cabac_bits > tight_idr_burst && uncapped_cavlc_bits > tight_idr_burst,
            "uncapped QP 51 IDRs ({uncapped_cabac_bits}, {uncapped_cavlc_bits}) must exceed tight ceiling ({tight_idr_burst})"
        );

        // 2. Test BOTH CABAC (parallel slices) and CAVLC (serial Baseline) under VBR, CBR,
        //    and Constrained CRF starting ALREADY at QP 51 as well as ramping from QP 10..46.
        for use_cabac in [true, false] {
            for (label, mode, qp_min, qp_max, kf_int) in [
                ("vbr_start_qp51", RateControlMode::Vbr, 51u8, 51u8, 10u32),
                ("vbr_ramp_to_qp51", RateControlMode::Vbr, 10u8, 46u8, 10u32),
                ("crf51_capped", RateControlMode::Crf { crf: 51 }, 10u8, 51u8, 10u32),
                ("cbr_tight", RateControlMode::Cbr, 10u8, 46u8, 10u32),
                ("all_intra_vbr", RateControlMode::Vbr, 10u8, 46u8, 1u32),
            ] {
                let target_kbps = if mode == RateControlMode::Cbr {
                    tight_max_kbps
                } else {
                    (tight_max_kbps * 3 / 4).max(12)
                };
                let mut cfg = H264EncoderConfig::new(w, h, fps, target_kbps);
                cfg.use_cabac = use_cabac;
                cfg.rate_control = mode;
                cfg.max_bitrate_kbps = Some(tight_max_kbps);
                cfg.qp_min = qp_min;
                cfg.qp_max = qp_max;
                cfg.keyframe_interval = kf_int;
                let mut enc = RealH264Encoder::with_config(cfg);
                let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();

                let mut frame_bits = Vec::new();
                for f in 0..22usize {
                    let (fy, fu, fv) =
                        worst_case_high_complexity_yuv420p(w, h, 0xCAFE_BABE_0001 + f as u64);
                    let force_kf = f == 0 || kf_int == 1;
                    let predicted_idr =
                        force_kf || f == 0 || (f % (kf_int as usize) == 0);
                    let expected_ceiling = enc
                        .rate_controller()
                        .hard_frame_bit_ceiling(predicted_idr)
                        .expect("hard ceiling must be active");
                    let (cf, _) =
                        enc.encode_yuv420p(&topo, &fy, &fu, &fv, f as u64 * 100_000, force_kf);
                    let bits = (cf.avcc_sample.len() as u64) * 8;
                    if force_kf {
                        assert!(
                            cf.keyframe && avcc_first_nal_type(&cf.avcc_sample) == 5,
                            "[{label} cabac={use_cabac} f={f}] forced IDR must emit valid IDR NAL"
                        );
                    }
                    let coded_bits = {
                        let mut non_filler_bytes = 0usize;
                        let mut pos = 0usize;
                        while pos + 4 <= cf.avcc_sample.len() {
                            let nlen = u32::from_be_bytes(
                                cf.avcc_sample[pos..pos + 4].try_into().unwrap(),
                            ) as usize;
                            let nal = &cf.avcc_sample[pos + 4..pos + 4 + nlen];
                            if (nal[0] & 0x1F) != 12 {
                                non_filler_bytes += 4 + nlen;
                            }
                            pos += 4 + nlen;
                        }
                        (non_filler_bytes as u64) * 8
                    };
                    assert!(
                        coded_bits <= expected_ceiling,
                        "[{label} cabac={use_cabac} f={f}] coded bits {coded_bits} bypassed hard ceiling {expected_ceiling} (idr={}, qp={})",
                        cf.keyframe,
                        cf.qp_used
                    );
                    if mode != RateControlMode::Cbr {
                        assert_eq!(bits, coded_bits);
                    }
                    let decoded = dec
                        .decode_avcc_sample(&cf.avcc_sample)
                        .unwrap_or_else(|e| {
                            panic!("[{label} cabac={use_cabac} f={f}] decoder rejected ceiling-clamped frame: {e}")
                        });
                    // Verify zero encoder/decoder DPB drift on Frame 0 IDR and following P-frame.
                    if f <= 2 {
                        let (ry, ru, rv) = enc.recon_planes();
                        assert_eq!(
                            decoded.y.as_slice(),
                            ry,
                            "[{label} cabac={use_cabac} f={f}] luma DPB drift after ceiling-clamped frame"
                        );
                        assert_eq!(
                            decoded.u.as_slice(),
                            ru,
                            "[{label} cabac={use_cabac} f={f}] Cb DPB drift after ceiling-clamped frame"
                        );
                        assert_eq!(
                            decoded.v.as_slice(),
                            rv,
                            "[{label} cabac={use_cabac} f={f}] Cr DPB drift after ceiling-clamped frame"
                        );
                    }
                    frame_bits.push(bits);
                }

                assert!(
                    enc.reencode_passes() > 0,
                    "[{label} cabac={use_cabac}] hard bitrate ceiling must trigger closed-loop IDR ceiling re-encode passes"
                );
                let max_win_bits = u64::from(tight_max_kbps) * 1000;
                for (idx, win) in frame_bits.windows(fps as usize).enumerate() {
                    let sum: u64 = win.iter().sum();
                    assert!(
                        sum <= max_win_bits,
                        "[{label} cabac={use_cabac}] 1-second sliding window at frame {idx} breached max_bitrate_kbps={tight_max_kbps}: {sum} bits > {max_win_bits}"
                    );
                }
            }
        }
    }

    #[test]
    fn h264_idr_hard_ceiling_uses_progressive_dc_tiers_before_zero_residual_and_handles_ultra_tight_cap() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let (w, h, fps) = (128usize, 96usize, 4u32);
        // Structured high-contrast quadrants overlaid with noise so full QP 51 is large,
        // while DC-only / MeanLumaDc tiers still carry clear contrast across quadrants.
        let (mut y, u, v) = worst_case_high_complexity_yuv420p(w, h, 0xDEAD_BEEF_1337);
        for r in 0..h {
            for c in 0..w {
                let bright = (r < h / 2) ^ (c < w / 2);
                y[r * w + c] = if bright {
                    180 + (y[r * w + c] & 0x3F)
                } else {
                    16 + (y[r * w + c] & 0x3F)
                };
            }
        }

        // Measure uncapped QP 51 size first.
        let uncapped_bits = {
            let mut cfg = H264EncoderConfig::new(w, h, fps, 1_000);
            cfg.rate_control = RateControlMode::Cqp { qp: 51 };
            cfg.qp_min = 51;
            cfg.qp_max = 51;
            let mut enc = RealH264Encoder::with_config(cfg);
            let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
            (cf.avcc_sample.len() as u64) * 8
        };

        // 1. Mid-tier ceiling: tighter than uncapped QP 51, roomy enough for DC-tier IDR.
        //    Must satisfy ceiling AND preserve spatial luminance structure (not flat 128).
        let mid_max_kbps = ((uncapped_bits / 1000) as u32).max(2) / 2;
        let mid_max_kbps = mid_max_kbps.max(3);
        let mut mid_cfg = H264EncoderConfig::new(w, h, fps, mid_max_kbps);
        mid_cfg.max_bitrate_kbps = Some(mid_max_kbps);
        mid_cfg.rate_control = RateControlMode::Vbr;
        mid_cfg.qp_min = 51;
        mid_cfg.qp_max = 51;
        let mut mid_enc = RealH264Encoder::with_config(mid_cfg);
        let mid_ceiling = mid_enc
            .rate_controller()
            .hard_frame_bit_ceiling(true)
            .unwrap();
        assert!(
            uncapped_bits > mid_ceiling,
            "uncapped QP 51 IDR ({uncapped_bits} bits) must exceed mid ceiling ({mid_ceiling} bits)"
        );
        let (mid_cf, _) = mid_enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        let mid_bits = (mid_cf.avcc_sample.len() as u64) * 8;
        assert!(
            mid_bits <= mid_ceiling,
            "mid-tier IDR breached ceiling: {mid_bits} > {mid_ceiling}"
        );
        assert_eq!(avcc_first_nal_type(&mid_cf.avcc_sample), 5);
        let mut mid_dec = BaselineH264Decoder::from_avcc(&mid_enc.avcc_record()).unwrap();
        let mid_decoded = mid_dec
            .decode_avcc_sample(&mid_cf.avcc_sample)
            .expect("mid-tier IDR must decode cleanly");
        let y_min = *mid_decoded.y.iter().min().unwrap();
        let y_max = *mid_decoded.y.iter().max().unwrap();
        assert!(
            y_max.saturating_sub(y_min) >= 40,
            "mid-tier IDR should preserve quadrant brightness contrast rather than collapsing to flat gray (range {y_min}..={y_max})"
        );
        assert_eq!(mid_decoded.y.as_slice(), mid_enc.recon_planes().0);

        // 2. Ultra-tight ceiling (1 kbps at 4 fps -> 250 bits/frame nominal, ~500 bits IDR ceiling
        //    or 1000 bits/s window): exercises ZeroResidual minimum-bit IDR floor on All-Intra!
        let mut tiny_cfg = H264EncoderConfig::new(w, h, fps, 1);
        tiny_cfg.max_bitrate_kbps = Some(1);
        tiny_cfg.rate_control = RateControlMode::Vbr;
        tiny_cfg.keyframe_interval = 1;
        let mut tiny_enc = RealH264Encoder::with_config(tiny_cfg);
        let mut tiny_dec = BaselineH264Decoder::from_avcc(&tiny_enc.avcc_record()).unwrap();
        let mut tiny_bits = Vec::new();
        for f in 0..8usize {
            let ceiling = tiny_enc
                .rate_controller()
                .hard_frame_bit_ceiling(true)
                .unwrap();
            let (cf, _) = tiny_enc.encode_yuv420p(&topo, &y, &u, &v, f as u64 * 250_000, true);
            let bits = (cf.avcc_sample.len() as u64) * 8;
            assert_eq!(avcc_first_nal_type(&cf.avcc_sample), 5);
            assert!(
                bits <= ceiling,
                "ultra-tight ZeroResidual IDR at frame {f} breached ceiling: {bits} > {ceiling}"
            );
            let dec = tiny_dec
                .decode_avcc_sample(&cf.avcc_sample)
                .expect("ultra-tight ZeroResidual IDR must decode cleanly");
            assert_eq!(dec.y.as_slice(), tiny_enc.recon_planes().0);
            assert_eq!(dec.u.as_slice(), tiny_enc.recon_planes().1);
            assert_eq!(dec.v.as_slice(), tiny_enc.recon_planes().2);
            tiny_bits.push(bits);
        }
        for (idx, win) in tiny_bits.windows(fps as usize).enumerate() {
            let sum: u64 = win.iter().sum();
            assert!(
                sum <= 1000,
                "ultra-tight 1 kbps All-Intra window {idx} breached 1000 bits: {sum}"
            );
        }

        // 3. Multi-slice parallel CABAC (`mb_h >= 16`) with non-multiple-of-16 dimensions
        //    (`264x264`, matching 1080p's mod-16=8 crop geometry) under tight hard ceiling.
        let (mw, mh, mfps) = (264usize, 264usize, 10u32);
        let (my, mu, mv) = worst_case_high_complexity_yuv420p(mw, mh, 0xFACE_FEED_0099);
        let mut ms_cfg = H264EncoderConfig::new(mw, mh, mfps, 20);
        ms_cfg.max_bitrate_kbps = Some(24);
        ms_cfg.rate_control = RateControlMode::Vbr;
        ms_cfg.qp_min = 51;
        ms_cfg.qp_max = 51;
        let mut ms_enc = RealH264Encoder::with_config(ms_cfg);
        let mut ms_dec = BaselineH264Decoder::from_avcc(&ms_enc.avcc_record()).unwrap();
        let ms_ceiling = ms_enc
            .rate_controller()
            .hard_frame_bit_ceiling(true)
            .unwrap();
        let (ms_cf, _) = ms_enc.encode_yuv420p(&topo, &my, &mu, &mv, 0, true);
        let ms_bits = (ms_cf.avcc_sample.len() as u64) * 8;
        assert_eq!(avcc_first_nal_type(&ms_cf.avcc_sample), 5);
        assert!(
            ms_bits <= ms_ceiling,
            "multi-slice non-mod16 QP 51 IDR breached ceiling: {ms_bits} > {ms_ceiling}"
        );
        let ms_decoded = ms_dec
            .decode_avcc_sample(&ms_cf.avcc_sample)
            .expect("multi-slice non-mod16 ceiling-clamped IDR must decode cleanly");
        assert_eq!((ms_decoded.width, ms_decoded.height), (mw, mh));
        assert_eq!(ms_decoded.y.as_slice(), ms_enc.recon_planes().0);
        assert_eq!(ms_decoded.u.as_slice(), ms_enc.recon_planes().1);
        assert_eq!(ms_decoded.v.as_slice(), ms_enc.recon_planes().2);
    }

    #[test]
    fn hard_max_bitrate_cap_enforces_strict_1s_sliding_window_under_noisy_vbr_and_crf() {
        let (w, h, fps) = (160usize, 128usize, 24u32);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let total_frames = 60usize; // 2.5 seconds at 24 fps
        let mut frames_yuv = Vec::with_capacity(total_frames);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for f in 0..total_frames {
            let mut y = vec![0u8; w * h];
            let mut u = vec![128u8; (w / 2) * (h / 2)];
            let mut v = vec![128u8; (w / 2) * (h / 2)];
            // High-entropy noise + abrupt scene cuts every 12 frames that would normally
            // blow past 1,500+ kbps without hard per-frame re-encoding!
            for px in &mut y {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *px = if f % 12 == 0 {
                    ((rng >> 33) as u8).wrapping_mul(3)
                } else {
                    ((rng >> 35) as u8) ^ ((f * 29) as u8)
                };
            }
            for px in &mut u {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *px = (96 + ((rng >> 40) % 64)) as u8;
            }
            for px in &mut v {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *px = (96 + ((rng >> 40) % 64)) as u8;
            }
            frames_yuv.push((y, u, v));
        }

        for (label, mode, target_kbps, max_kbps) in [
            ("vbr", RateControlMode::Vbr, 250u32, 400u32),
            ("crf", RateControlMode::Crf { crf: 16 }, 250u32, 350u32),
        ] {
            let mut cfg = H264EncoderConfig::new(w, h, fps, target_kbps);
            cfg.rate_control = mode;
            cfg.max_bitrate_kbps = Some(max_kbps);
            cfg.keyframe_interval = 24;
            let mut enc = RealH264Encoder::with_config(cfg);
            let hrd = parse_sps_hrd_info(enc.sps_nal()).expect("SPS must emit VUI HRD when max_bitrate is set");
            assert!(hrd.nal_hrd_present && hrd.vcl_hrd_present);
            assert!(!hrd.cbr_flag);
            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();

            let mut bit_sizes = Vec::with_capacity(total_frames);
            for (i, (y, u, v)) in frames_yuv.iter().enumerate() {
                let (frame, _) = enc.encode_yuv420p(&topo, y, u, v, (i as u64) * 41_667, i == 0);
                verify_avcc_sample_clean(&frame.avcc_sample).unwrap();
                dec.decode_avcc_sample_checked(&frame.avcc_sample)
                    .unwrap_or_else(|e| panic!("{label} frame {i} failed decode: {e}"));
                bit_sizes.push((frame.avcc_sample.len() as u64) * 8);
            }
            let max_1s_bits = u64::from(max_kbps) * 1000;
            for start in 0..=(total_frames - fps as usize) {
                let win_bits: u64 = bit_sizes[start..start + fps as usize].iter().sum();
                assert!(
                    win_bits <= max_1s_bits,
                    "{label} 1-second sliding window [{start}..{}] hit {win_bits} bits > hard cap {max_1s_bits} bits",
                    start + fps as usize
                );
            }
            assert!(
                enc.rate_ctrl.peak_1s_bitrate_kbps() <= max_kbps,
                "{label} reported peak {} kbps exceeded cap {max_kbps} kbps",
                enc.rate_ctrl.peak_1s_bitrate_kbps()
            );
        }
    }

    #[test]
    fn true_cbr_emits_vui_hrd_filler_data_and_holds_constant_bitrate_across_static_and_noisy_scenes() {
        let (w, h, fps) = (160usize, 128usize, 24u32);
        let target_kbps = 500u32;
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(w, h, fps, target_kbps);
        cfg.rate_control = RateControlMode::Cbr;
        cfg.keyframe_interval = 24;
        let mut enc = RealH264Encoder::with_config(cfg);

        // Verify SPS Annex E VUI HRD parameters signal true CBR.
        let hrd = parse_sps_hrd_info(enc.sps_nal()).expect("CBR SPS must emit Annex E VUI HRD");
        assert!(hrd.nal_hrd_present, "CBR must set nal_hrd_parameters_present_flag");
        assert!(hrd.vcl_hrd_present, "CBR must set vcl_hrd_parameters_present_flag");
        assert!(hrd.cbr_flag, "CBR must set cbr_flag=1");
        assert!(
            hrd.bit_rate_bps.abs_diff(u64::from(target_kbps) * 1000) <= 1024,
            "HRD bit_rate_bps {} must match target {} bps",
            hrd.bit_rate_bps,
            u64::from(target_kbps) * 1000
        );

        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let total_frames = 48usize; // 1s static + 1s high-entropy noise
        let static_y = vec![96u8; w * h];
        let flat_uv = vec![128u8; (w / 2) * (h / 2)];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut bit_sizes = Vec::with_capacity(total_frames);
        let mut filler_nal_frames = 0usize;

        for i in 0..total_frames {
            let y = if i < 24 {
                static_y.clone()
            } else {
                let mut ny = vec![0u8; w * h];
                for px in &mut ny {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *px = (rng >> 33) as u8;
                }
                ny
            };
            let (frame, _) = enc.encode_yuv420p(&topo, &y, &flat_uv, &flat_uv, (i as u64) * 41_667, i == 0);
            verify_avcc_sample_clean(&frame.avcc_sample).unwrap();
            if avcc_nal_units(&frame.avcc_sample)
                .iter()
                .any(|nal| (nal[0] & 0x1F) == 12)
            {
                filler_nal_frames += 1;
            }
            dec.decode_avcc_sample_checked(&frame.avcc_sample)
                .unwrap_or_else(|e| panic!("CBR frame {i} failed decode: {e}"));
            bit_sizes.push((frame.avcc_sample.len() as u64) * 8);
        }

        assert!(
            filler_nal_frames >= 16,
            "CBR static section must emit ITU-T H.264 Filler Data NALs (type 12), saw only {filler_nal_frames}"
        );
        let target_1s_bits = u64::from(target_kbps) * 1000;
        for start in 0..=(total_frames - fps as usize) {
            let win_bits: u64 = bit_sizes[start..start + fps as usize].iter().sum();
            assert!(
                win_bits <= target_1s_bits,
                "CBR 1s window [{start}..{}] overflowed target: {win_bits} > {target_1s_bits}",
                start + fps as usize
            );
            assert!(
                win_bits >= (target_1s_bits * 92) / 100,
                "CBR 1s window [{start}..{}] underflowed target: {win_bits} < 92% of {target_1s_bits}",
                start + fps as usize
            );
        }
    }

    #[test]
    fn hard_max_enforces_strict_first_idr_fallback_in_cabac_and_cavlc() {
        let (w, h, fps) = (160usize, 128usize, 30u32);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut noisy_y = vec![0u8; w * h];
        let mut noisy_u = vec![128u8; (w / 2) * (h / 2)];
        let mut noisy_v = vec![128u8; (w / 2) * (h / 2)];
        for px in &mut noisy_y {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *px = (rng >> 33) as u8;
        }
        for px in &mut noisy_u {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *px = (64 + ((rng >> 40) % 128)) as u8;
        }
        for px in &mut noisy_v {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *px = (64 + ((rng >> 40) % 128)) as u8;
        }

        // Tight cap where normal QP=51 noisy IDR exceeds the per-frame IDR cap,
        // forcing the single-slice minimal I_16x16 IDR fallback on frame 0!
        for use_cabac in [true, false] {
            let max_kbps = if use_cabac { 25u32 } else { 40u32 };
            let mut cfg = H264EncoderConfig::new(w, h, fps, max_kbps);
            cfg.use_cabac = use_cabac;
            cfg.rate_control = RateControlMode::Cbr;
            cfg.max_bitrate_kbps = Some(max_kbps);
            cfg.keyframe_interval = 30;
            let mut enc = RealH264Encoder::with_config(cfg);
            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();

            let first_idr_limit = enc.rate_ctrl.max_allowed_frame_bits(true).unwrap();
            let (idr, _) = enc
                .try_encode_yuv420p(&topo, &noisy_y, &noisy_u, &noisy_v, 0, true)
                .unwrap_or_else(|e| panic!("use_cabac={use_cabac} feasible tight IDR failed: {e}"));
            assert!(idr.keyframe);
            let idr_bits = (idr.avcc_sample.len() as u64) * 8;
            assert!(
                idr_bits <= first_idr_limit,
                "use_cabac={use_cabac} first IDR emitted {idr_bits} bits > hard limit {first_idr_limit} bits"
            );
            verify_avcc_sample_clean(&idr.avcc_sample).unwrap();
            let decoded_idr = dec
                .decode_avcc_sample(&idr.avcc_sample)
                .unwrap_or_else(|e| panic!("use_cabac={use_cabac} minimal IDR decode failed: {e}"));
            assert_eq!(decoded_idr.y.len(), w * h);

            // Follow with P-frames referencing the minimal IDR and verify full 1s window compliance.
            let mut bits = vec![idr_bits];
            for i in 1..30u64 {
                let (pframe, _) = enc
                    .try_encode_yuv420p(&topo, &noisy_y, &noisy_u, &noisy_v, i * 33_333, false)
                    .unwrap_or_else(|e| panic!("use_cabac={use_cabac} P-frame {i} failed: {e}"));
                verify_avcc_sample_clean(&pframe.avcc_sample).unwrap();
                dec.decode_avcc_sample_checked(&pframe.avcc_sample)
                    .unwrap_or_else(|e| panic!("use_cabac={use_cabac} P-frame {i} decode failed: {e}"));
                bits.push((pframe.avcc_sample.len() as u64) * 8);
            }
            let total_1s_bits: u64 = bits.iter().sum();
            assert!(
                total_1s_bits <= u64::from(max_kbps) * 1000,
                "use_cabac={use_cabac} 1s window {total_1s_bits} bits exceeded hard cap {} bits",
                u64::from(max_kbps) * 1000
            );
        }
    }

    #[test]
    fn hard_max_fails_truthfully_on_impossible_cap_without_emitting_oversized_sample() {
        let (w, h, fps) = (160usize, 128usize, 30u32);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let y = vec![180u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];

        // Verify pre-window `max_allowed_frame_bits` never floors above `remaining_window`.
        let mut rc = RateController::with_mode(1, Some(1), 30, RateControlMode::Vbr, 4, 51);
        rc.update_after_frame_with_qp(960, 51); // Only 40 bits left in 1000-bit 1s window!
        let rem_budget = rc.max_allowed_frame_bits(false).unwrap();
        assert!(
            rem_budget <= 40,
            "pre-window max_allowed_frame_bits ({rem_budget}) must never exceed remaining 1s headroom (40)"
        );

        // Impossible cap: 1 kbps at 30 fps CBR -> first IDR budget is 49 bits (< 7 bytes),
        // impossible for any spec-compliant H.264 IDR in CABAC or CAVLC!
        for use_cabac in [true, false] {
            let mut cfg = H264EncoderConfig::new(w, h, fps, 1);
            cfg.use_cabac = use_cabac;
            cfg.rate_control = RateControlMode::Cbr;
            cfg.max_bitrate_kbps = Some(1);
            let mut enc = RealH264Encoder::with_config(cfg);

            let err = enc
                .try_encode_yuv420p(&topo, &y, &u, &v, 0, true)
                .expect_err("impossible 1 kbps CBR cap must fail truthfully instead of emitting oversized IDR");
            assert!(
                err.contains("hard maximum bitrate") && err.contains("IDR"),
                "unexpected error message: {err}"
            );
            // Encoder state must remain clean after failure.
            assert_eq!(enc.frame_count, 0);
            assert_eq!(enc.pictures_coded, 0);
            assert!(!enc.has_ref);
        }

        // Impossible VBR cap on larger frame (640x480 at 1 kbps -> even minimal IDR exceeds 1000 bits).
        let (bw, bh) = (640usize, 480usize);
        let by = vec![120u8; bw * bh];
        let bu = vec![128u8; (bw / 2) * (bh / 2)];
        let bv = vec![128u8; (bw / 2) * (bh / 2)];
        let mut vbr_cfg = H264EncoderConfig::new(bw, bh, 30, 1);
        vbr_cfg.rate_control = RateControlMode::Vbr;
        vbr_cfg.max_bitrate_kbps = Some(1);
        let mut vbr_enc = RealH264Encoder::with_config(vbr_cfg);
        let err = vbr_enc
            .try_encode_yuv420p(&topo, &by, &bu, &bv, 0, true)
            .expect_err("impossible 1 kbps VBR cap on 640x480 must fail truthfully");
        assert!(err.contains("hard maximum bitrate"), "unexpected error: {err}");
        assert_eq!(vbr_enc.frame_count, 0);
    }

    #[test]
    fn rational_frame_rate_preserves_vui_timing_bitrate_control_and_keyframe_cadence() {
        let (w, h) = (64usize, 48usize);
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);

        // 1. VUI timing_info and encoder configuration for NTSC rational rates.
        for (fps_num, fps_den, expected_rounded) in [
            (24_000u32, 1_001u32, 24u32),
            (30_000u32, 1_001u32, 30u32),
            (60_000u32, 1_001u32, 60u32),
        ] {
            let mut cfg = H264EncoderConfig::new_rational(w, h, fps_num, fps_den, 1_000);
            cfg.keyframe_interval = expected_rounded;
            let enc = RealH264Encoder::with_config(cfg);

            assert_eq!(enc.fps, expected_rounded);
            assert_eq!(enc.frame_rate(), (fps_num, fps_den));
            assert_eq!(enc.keyframe_interval(), expected_rounded);
            assert_eq!(enc.rate_ctrl.frame_rate(), (fps_num, fps_den));

            let sps_timing = parse_sps_timing_info(enc.sps_nal())
                .expect("SPS VUI timing info must parse");
            assert!(sps_timing.timing_info_present);
            assert!(sps_timing.fixed_frame_rate);
            assert_eq!(sps_timing.num_units_in_tick, fps_den);
            assert_eq!(sps_timing.time_scale, fps_num * 2);
            assert_eq!(sps_timing.frame_rate(), Some((fps_num, fps_den)));

            let avcc_timing = parse_avcc_timing_info(&enc.avcc_record())
                .expect("avcC SPS VUI timing info must parse");
            assert_eq!(avcc_timing, sps_timing);
        }

        // 2. Exact rational CBR/VBR bitrate math & 1-second GOP cadence at 23.976 fps (24000/1001).
        let (fps_num, fps_den, gop) = (24_000u32, 1_001u32, 24u32);
        let target_kbps = 300u32;
        let mut cfg = H264EncoderConfig::new_rational(w, h, fps_num, fps_den, target_kbps);
        cfg.rate_control = RateControlMode::Cbr;
        cfg.max_bitrate_kbps = Some(target_kbps);
        cfg.keyframe_interval = gop;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();

        let total_frames = 52usize;
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let mut keyframes = Vec::new();
        let mut bit_sizes = Vec::with_capacity(total_frames);
        for idx in 0..total_frames {
            let phase = idx % 80;
            let shift = if phase < 40 { phase } else { 80 - phase };
            let mut y = vec![0u8; w * h];
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = (32 + ((row * 3 + col * 5) % 120) + shift) as u8;
                }
            }
            let pts_us = (u128::from(idx as u64) * 1_000_000 * u128::from(fps_den)
                / u128::from(fps_num)) as u64;
            let (frame, _) = enc
                .try_encode_yuv420p(&topo, &y, &uv, &uv, pts_us, false)
                .unwrap_or_else(|e| panic!("23.976 CBR frame {idx} failed: {e}"));
            verify_avcc_sample_clean(&frame.avcc_sample).unwrap();
            dec.decode_avcc_sample_checked(&frame.avcc_sample)
                .unwrap_or_else(|e| panic!("23.976 CBR frame {idx} decode failed: {e}"));
            if frame.keyframe {
                keyframes.push(idx);
            }
            bit_sizes.push((frame.avcc_sample.len() as u64) * 8);
        }

        assert_eq!(
            keyframes,
            vec![0, 24, 48],
            "23.976 fps stream must place keyframes every 24 pictures, not every 24,000"
        );
        // 24 frames at 24000/1001 fps span 1.001 s -> exact window budget = target_kbps * 1001 bits.
        let win_budget_bits = u64::from(target_kbps) * 1_001;
        for start in 0..=(total_frames - gop as usize) {
            let win_bits: u64 = bit_sizes[start..start + gop as usize].iter().sum();
            assert!(
                win_bits <= win_budget_bits,
                "23.976 CBR window [{start}..{}] hit {win_bits} > {win_budget_bits}",
                start + gop as usize
            );
            assert!(
                win_bits >= (win_budget_bits * 90) / 100,
                "23.976 CBR window [{start}..{}] underflowed: {win_bits} < 90% of {win_budget_bits}",
                start + gop as usize
            );
        }
        assert!(
            enc.rate_ctrl.peak_1s_bitrate_kbps() <= target_kbps,
            "23.976 CBR peak {} kbps exceeded {target_kbps} kbps",
            enc.rate_ctrl.peak_1s_bitrate_kbps()
        );
    }

    #[test]
    fn lossless_ipcm_h264_roundtrips_yuv420p_with_zero_pixel_error() {
        let (w, h) = (64usize, 48usize);
        let mut cfg = H264EncoderConfig::new(w, h, 24, 4000);
        cfg.rate_control = RateControlMode::Lossless;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);

        for frame_idx in 0..3usize {
            let mut y = vec![0u8; w * h];
            let mut u = vec![0u8; (w / 2) * (h / 2)];
            let mut v = vec![0u8; (w / 2) * (h / 2)];
            for r in 0..h {
                for c in 0..w {
                    // Mix sharp edges, extremes (0, 255), and high-frequency patterns
                    y[r * w + c] = if (r + c + frame_idx) % 7 == 0 {
                        255
                    } else if (r + c + frame_idx) % 11 == 0 {
                        0
                    } else {
                        ((r * 19 + c * 37 + frame_idx * 53) % 256) as u8
                    };
                }
            }
            for r in 0..(h / 2) {
                for c in 0..(w / 2) {
                    u[r * (w / 2) + c] = ((r * 23 + c * 41 + frame_idx * 17) % 256) as u8;
                    v[r * (w / 2) + c] = ((255 - (r * 13 + c * 29 + frame_idx * 31) % 256)) as u8;
                }
            }
            let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, frame_idx as u64 * 41_667, false);
            assert!(coded.keyframe, "lossless I_PCM frame {frame_idx} must be an IDR keyframe");
            assert_eq!(coded.qp_used, 0, "lossless I_PCM frame must report qp_used == 0");
            let decoded = dec
                .decode_avcc_sample(&coded.avcc_sample)
                .expect("decode lossless I_PCM H.264");
            assert_eq!(decoded.y, y, "lossless Y plane mismatch on frame {frame_idx}");
            assert_eq!(decoded.u, u, "lossless U plane mismatch on frame {frame_idx}");
            assert_eq!(decoded.v, v, "lossless V plane mismatch on frame {frame_idx}");
        }
    }

    #[test]
    fn parse_sps_rbsp_preserves_level_bit_depth_and_vui_timing_after_merge() {
        let cfg = H264EncoderConfig::new_rational(160, 120, 24000, 1001, 800);
        assert!(!cfg.vbr_two_pass);
        let enc = RealH264Encoder::with_config(cfg);
        let avcc = enc.avcc_record();
        assert!(avcc.len() > 8);
        let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        let sps_nal = &avcc[8..8 + sps_len];
        assert_eq!(sps_nal[0] & 0x1F, 7, "expected SPS NAL unit");
        let rbsp = ebsp_to_rbsp(sps_nal);
        let sps = parse_sps_rbsp(&rbsp).expect("parse encoded SPS RBSP");
        assert!(sps.level_idc > 0);
        assert_eq!(sps.bit_depth_luma, 8);
        assert_eq!(sps.bit_depth_chroma, 8);
        assert_eq!((sps.width, sps.height), (160, 120));
        assert!(sps.vui_timing_present);
        assert_eq!(sps.vui_num_units_in_tick, Some(1001));
        assert_eq!(sps.vui_time_scale, Some(48000));
        assert!(sps.vui_fixed_frame_rate);
    }

    #[test]
    fn parse_sps_rbsp_accepts_emitted_profiles_crops_hrd_and_rejects_invalid_poc() {
        for (profile, use_cabac, width, height, fps_num, fps_den, rate_control) in [
            (66u8, false, 160usize, 120usize, 24000u32, 1001u32, RateControlMode::Crf { crf: 22 }),
            (77u8, true, 192usize, 108usize, 30000u32, 1001u32, RateControlMode::Vbr),
            (100u8, true, 320usize, 180usize, 60000u32, 1001u32, RateControlMode::Cbr),
            (244u8, false, 128usize, 96usize, 25u32, 1u32, RateControlMode::Lossless),
        ] {
            let mut cfg = H264EncoderConfig::new_rational(width, height, fps_num, fps_den, 1200);
            cfg.profile_idc = Some(profile);
            cfg.use_cabac = use_cabac;
            cfg.rate_control = rate_control;
            let enc = RealH264Encoder::with_config(cfg);
            let sps_nal = enc.sps_nal();
            assert_eq!(sps_nal[0] & 0x1F, 7);
            let rbsp = ebsp_to_rbsp(sps_nal);
            let sps = parse_sps_rbsp(&rbsp)
                .unwrap_or_else(|e| panic!("failed to parse emitted profile {profile} SPS: {e}"));
            assert!(sps.level_idc >= 42);
            assert_eq!(sps.bit_depth_luma, 8);
            assert_eq!(sps.bit_depth_chroma, 8);
            assert_eq!((sps.width, sps.height), (width, height));
            assert!(sps.vui_timing_present);
            let (exp_units, exp_scale) = vui_timing_info(fps_num, fps_den);
            assert_eq!(sps.vui_num_units_in_tick, Some(exp_units));
            assert_eq!(sps.vui_time_scale, Some(exp_scale));
            assert!(sps.vui_fixed_frame_rate);
        }

        // Crafted SPS RBSP with invalid pic_order_cnt_type = 3 must still be rejected.
        let mut bw = BitWriter::new();
        bw.write_bits(66, 8); // Baseline profile_idc
        bw.write_bits(0xC0, 8); // constraint flags
        bw.write_bits(42, 8); // level_idc
        bw.write_ue(0); // sps_id
        bw.write_ue(0); // log2_max_frame_num_minus4
        bw.write_ue(3); // invalid pic_order_cnt_type (> 2)
        bw.write_rbsp_trailing_bits();
        let err = parse_sps_rbsp(&bw.into_bytes()).expect_err("invalid POC type must fail");
        assert!(err.contains("pic_order_cnt_type"), "unexpected error: {err}");
    }

    #[test]
    fn luma_only_decode_and_fast_inter_mc_match_full_yuv_bit_exact() {
        // 1. Verify mc_luma_block_4x4 matches sample_luma_qpel_strided across all 16
        // quarter-pel phases in both interior and border coordinates.
        let (w, h) = (32usize, 32usize);
        let plane: Vec<u8> = (0..w * h)
            .map(|i| ((i * 73 + (i / w) * 29 + 17) % 256) as u8)
            .collect();
        for &(bx, by) in &[(0i32, 0i32), (12, 12), (28, 28), (0, 12), (28, 0)] {
            for mvy in -6..=6 {
                for mvx in -6..=6 {
                    let mut fast = [0i32; 16];
                    mc_luma_block_4x4(&plane, 0, w, w, h, bx, by, mvx, mvy, &mut fast);
                    for dy in 0..4usize {
                        for dx in 0..4usize {
                            let ref_val = sample_luma_qpel_strided(
                                &plane,
                                0,
                                w,
                                w,
                                h,
                                bx + dx as i32,
                                by + dy as i32,
                                mvx,
                                mvy,
                            );
                            assert_eq!(
                                fast[dy * 4 + dx],
                                ref_val,
                                "MC mismatch at ({bx},{by}) mv=({mvx},{mvy}) sub=({dx},{dy})"
                            );
                        }
                    }
                }
            }
        }

        // 2. Verify decode_avcc_sample_luma matches full decode_avcc_sample bit-for-bit
        // across IDR, skip, moving inter, and scene-cut frames.
        let (fw, fh) = (128usize, 96usize);
        let cfg = H264EncoderConfig::new(fw, fh, 24, 900);
        let mut enc = RealH264Encoder::with_config(cfg);
        let avcc = enc.avcc_record();
        let mut dec_full = BaselineH264Decoder::from_avcc(&avcc).unwrap();
        let mut dec_luma = BaselineH264Decoder::from_avcc(&avcc).unwrap();
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let u = vec![110u8; (fw / 2) * (fh / 2)];
        let v = vec![145u8; (fw / 2) * (fh / 2)];

        for f in 0..12usize {
            let mut y = vec![0u8; fw * fh];
            let shift_x = if f < 4 { 0 } else { (f - 3) * 3 };
            let shift_y = if f < 4 { 0 } else { (f - 3) * 2 };
            let base = if f >= 8 { 190u8 } else { 40u8 };
            for r in 0..fh {
                for c in 0..fw {
                    let pat = (((r + shift_y) / 8 + (c + shift_x) / 8) * 19) % 64;
                    y[r * fw + c] = base.saturating_add(pat as u8);
                }
            }
            let (coded, _) =
                enc.encode_yuv420p(&topo, &y, &u, &v, f as u64 * 41_667, f == 0 || f == 8);
            let full = dec_full.decode_avcc_sample(&coded.avcc_sample).unwrap();
            let (luma, lw, lh) = dec_luma.decode_avcc_sample_luma(&coded.avcc_sample).unwrap();
            assert_eq!((lw, lh), (full.width, full.height));
            assert_eq!(
                luma, full.y,
                "luma-only decode diverged from full decode on frame {f}"
            );
        }
    }

    #[test]
    fn multi_ref_cabac_and_cropped_non16_roundtrip_have_zero_drift() {
        let topo = ComputeTopology::discover(super::super::types::MemoryPolicy::Standard, false);
        let make_frame = |w: usize, h: usize, f: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let (cw, ch) = (w / 2, h / 2);
            let mut y = vec![0u8; w * h];
            let mut u = vec![128u8; cw * ch];
            let mut v = vec![128u8; cw * ch];
            let bx = (f * 10) % w.saturating_sub(32).max(1);
            let by = (f * 7) % h.saturating_sub(24).max(1);
            for r in 0..h {
                for c in 0..w {
                    let mut l = 36 + ((c * 48 / w) + (r * 48 / h)) / 2;
                    if (c / 4 + r / 4) % 2 == 0 {
                        l += 8;
                    }
                    if c >= bx && c < bx + 32 && r >= by && r < by + 24 {
                        l = 220;
                    }
                    y[r * w + c] = l.clamp(16, 235) as u8;
                }
            }
            for r in 0..ch {
                for c in 0..cw {
                    let p = (c / 8 + r / 8 + f) % 4;
                    u[r * cw + c] = (108 + p * 12) as u8;
                    v[r * cw + c] = (148 - p * 12) as u8;
                }
            }
            (y, u, v)
        };

        // 1. Multi-ref CABAC P-slices (High profile with 8x8 + Main profile) must match bit-for-bit.
        for &(profile, qp) in &[(100u8, 1u8), (100, 20), (77, 1)] {
            let (w, h) = (160usize, 128usize);
            let mut cfg = H264EncoderConfig::new(w, h, 25, 4000);
            cfg.rate_control = RateControlMode::Cqp { qp };
            cfg.profile_idc = Some(profile);
            cfg.use_cabac = true;
            cfg.max_ref_frames = 2;
            cfg.b_frames = 0;
            cfg.keyframe_interval = 12;
            let mut enc = RealH264Encoder::with_config(cfg);
            let avcc = enc.avcc_record();
            let mut dec = BaselineH264Decoder::from_avcc(&avcc).unwrap();
            for f in 0..6usize {
                let (y, u, v) = make_frame(w, h, f);
                let out = enc.encode_picture(&topo, &y, &u, &v, f as u64 * 40_000, f == 0);
                for (cf, _) in out {
                    let d = dec.decode_avcc_sample(&cf.avcc_sample).unwrap();
                    let (ry, ru, rv) = enc.recon_planes();
                    assert_eq!(d.y, ry, "luma drift profile={profile} qp={qp} frame={f}");
                    assert_eq!(d.u, ru, "chroma U drift profile={profile} qp={qp} frame={f}");
                    assert_eq!(d.v, rv, "chroma V drift profile={profile} qp={qp} frame={f}");
                }
            }
        }

        // 2. Non-16-divisible cropped size (190x106) must round-trip with zero encoder/decoder drift.
        {
            let (w, h) = (190usize, 106usize);
            let mut cfg = H264EncoderConfig::new(w, h, 30, 2500);
            cfg.rate_control = RateControlMode::Crf { crf: 23 };
            cfg.profile_idc = Some(100);
            cfg.use_cabac = true;
            let mut enc = RealH264Encoder::with_config(cfg);
            let avcc = enc.avcc_record();
            let mut dec = BaselineH264Decoder::from_avcc(&avcc).unwrap();
            for f in 0..6usize {
                let (y, u, v) = make_frame(w, h, f);
                let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, f as u64 * 33_333, f == 0);
                let d = dec.decode_avcc_sample(&cf.avcc_sample).unwrap();
                let (ry, ru, rv) = enc.recon_planes();
                assert_eq!((d.width, d.height), (w, h));
                assert_eq!(d.y, ry, "cropped luma drift frame={f}");
                assert_eq!(d.u, ru, "cropped U drift frame={f}");
                assert_eq!(d.v, rv, "cropped V drift frame={f}");
            }
        }
    }
}
