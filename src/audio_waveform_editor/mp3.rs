//! Pure-Rust ISO/IEC 11172-3 and ISO/IEC 13818-3 MPEG-1/2/2.5 Layer III (MP3)
//! encoder.
//!
//! Pipeline:
//! 1. 32-band cosine-modulated polyphase analysis filterbank (ISO/IEC 11172-3
//!    Table 3-B.3 512-tap prototype window).
//! 2. Odd-subband frequency inversion on odd time slots.
//! 3. 36-to-18 long-block windowed MDCT with overlap from the previous granule.
//! 4. Orthogonal forward anti-aliasing butterflies (ISO/IEC 11172-3 Table B.9).
//! 5. Non-uniform 3/4-power quantization with binary-search global-gain rate
//!    control, optimal 3-region scalefactor-band partitioning, and full
//!    ISO/IEC 11172-3 Table B.7 Huffman coding (tables 0..31 and count1 A/B).
//! 6. Self-contained CBR syncframe packing (`main_data_begin = 0`) across all
//!    nine standard MPEG-1, MPEG-2, and MPEG-2.5 sample rates (8 kHz–48 kHz) in
//!    mono or stereo, parallelized deterministically across CPU cores.

use std::f64::consts::PI;
use std::path::Path;
use std::sync::OnceLock;

use super::{AudioBuffer, R};

// ---------------------------------------------------------------------------
// Normative ISO/IEC 11172-3 & ISO/IEC 13818-3 constants and tables
// ---------------------------------------------------------------------------

/// ISO/IEC 11172-3 Table 3-B.3 symmetric 512-tap polyphase prototype magnitudes
/// `(|C[i]| * 65536 * 32)` for half-window indices `0..=256`.
const WINDOW_MAG_HALF: [i32; 257] = [
    0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 5,
    5, 6, 7, 7, 8, 9, 10, 11, 13, 14, 16, 17, 19, 21, 24, 26,
    29, 31, 35, 38, 41, 45, 49, 53, 58, 63, 68, 73, 79, 85, 91, 97,
    104, 111, 117, 125, 132, 139, 147, 154, 161, 169, 176, 183, 190, 196, 202, 208,
    213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200, 189, 177, 163,
    146, 127, 106, 83, 57, 29, 2, 36, 72, 111, 153, 197, 244, 294, 347, 401,
    459, 519, 581, 645, 711, 779, 848, 919, 991, 1064, 1137, 1210, 1283, 1356, 1428, 1498,
    1567, 1634, 1698, 1759, 1817, 1870, 1919, 1962, 2001, 2032, 2057, 2075, 2085, 2087, 2080, 2063,
    2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280, 1131, 970, 794, 605, 402, 185,
    45, 288, 545, 814, 1095, 1388, 1692, 2006, 2330, 2663, 3004, 3351, 3705, 4063, 4425, 4788,
    5153, 5517, 5879, 6237, 6589, 6935, 7271, 7597, 7910, 8209, 8491, 8755, 8998, 9219, 9416, 9585,
    9727, 9838, 9916, 9959, 9966, 9935, 9863, 9750, 9592, 9389, 9139, 8840, 8492, 8092, 7640, 7134,
    6574, 5959, 5288, 4561, 3776, 2935, 2037, 1082, 70, 998, 2122, 3300, 4533, 5818, 7154, 8540,
    9975, 11455, 12980, 14548, 16155, 17799, 19478, 21189, 22929, 24694, 26482, 28289, 30112, 31947, 33791, 35640,
    37489, 39336, 41176, 43006, 44821, 46617, 48390, 50137, 51853, 53534, 55178, 56778, 58333, 59838, 61289, 62684,
    64019, 65290, 66494, 67629, 68692, 69679, 70590, 71420, 72169, 72835, 73415, 73908, 74313, 74630, 74856, 74992,
    75038,
];

/// ISO/IEC 11172-3 Table B.9 anti-aliasing butterfly coefficients.
const AA_C: [f64; 8] = [
    -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
];

/// MPEG-1 Layer III valid bitrates (kbps).
const BITRATE_MPEG1: [u32; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];

/// MPEG-2 / MPEG-2.5 LSF Layer III valid bitrates (kbps).
const BITRATE_MPEG2: [u32; 15] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160,
];

/// Long-block scalefactor band starting indices (ISO/IEC 11172-3 Table B.8 and
/// ISO/IEC 13818-3 Table B.2).
const SFB_44100: [usize; 23] = [
    0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418,
    576,
];
const SFB_48000: [usize; 23] = [
    0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384,
    576,
];
const SFB_32000: [usize; 23] = [
    0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550,
    576,
];
const SFB_LSF_22050: [usize; 23] = [
    0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522,
    576,
];
const SFB_LSF_24000: [usize; 23] = [
    0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394, 464, 540,
    576,
];
const SFB_MPEG25_8000: [usize; 23] = [
    0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566, 568, 570, 572,
    574, 576,
];

/// ISO/IEC 11172-3 Table B.7 count1 quadruple Table A codewords and bit lengths.
const HUFF_QUAD_A_CODE: [u8; 16] = [1, 5, 4, 5, 6, 5, 4, 4, 7, 3, 6, 0, 7, 2, 3, 1];
const HUFF_QUAD_A_BITS: [u8; 16] = [1, 4, 4, 5, 4, 6, 5, 6, 4, 5, 5, 6, 5, 6, 6, 6];

/// ISO/IEC 11172-3 Table B.7 pair codebooks (tables 1..31; tables 16..23 share
/// codebook 16 and tables 24..31 share codebook 24).
const HUFF_T1_CODE: [u16; 4] = [1, 1, 1, 0];
const HUFF_T1_BITS: [u8; 4] = [1, 3, 2, 3];

const HUFF_T2_CODE: [u16; 9] = [1, 2, 1, 3, 1, 1, 3, 2, 0];
const HUFF_T2_BITS: [u8; 9] = [1, 3, 6, 3, 3, 5, 5, 5, 6];

const HUFF_T3_CODE: [u16; 9] = [3, 2, 1, 1, 1, 1, 3, 2, 0];
const HUFF_T3_BITS: [u8; 9] = [2, 2, 6, 3, 2, 5, 5, 5, 6];

const HUFF_T5_CODE: [u16; 16] = [1, 2, 6, 5, 3, 1, 4, 4, 7, 5, 7, 1, 6, 1, 1, 0];
const HUFF_T5_BITS: [u8; 16] = [1, 3, 6, 7, 3, 3, 6, 7, 6, 6, 7, 8, 7, 6, 7, 8];

const HUFF_T6_CODE: [u16; 16] = [7, 3, 5, 1, 6, 2, 3, 2, 5, 4, 4, 1, 3, 3, 2, 0];
const HUFF_T6_BITS: [u8; 16] = [3, 3, 5, 7, 3, 2, 4, 5, 4, 4, 5, 6, 6, 5, 6, 7];

const HUFF_T7_CODE: [u16; 36] = [
    1, 2, 10, 19, 16, 10, 3, 3, 7, 10, 5, 3, 11, 4, 13, 17, 8, 4, 12, 11, 18, 15, 11, 2, 7, 6, 9,
    14, 3, 1, 6, 4, 5, 3, 2, 0,
];
const HUFF_T7_BITS: [u8; 36] = [
    1, 3, 6, 8, 8, 9, 3, 4, 6, 7, 7, 8, 6, 5, 7, 8, 8, 9, 7, 7, 8, 9, 9, 9, 7, 7, 8, 9, 9, 10, 8,
    8, 9, 10, 10, 10,
];

const HUFF_T8_CODE: [u16; 36] = [
    3, 4, 6, 18, 12, 5, 5, 1, 2, 16, 9, 3, 7, 3, 5, 14, 7, 3, 19, 17, 15, 13, 10, 4, 13, 5, 8, 11,
    5, 1, 12, 4, 4, 1, 1, 0,
];
const HUFF_T8_BITS: [u8; 36] = [
    2, 3, 6, 8, 8, 9, 3, 2, 4, 8, 8, 8, 6, 4, 6, 8, 8, 9, 8, 8, 8, 9, 9, 10, 8, 7, 8, 9, 10, 10, 9,
    8, 9, 9, 11, 11,
];

const HUFF_T9_CODE: [u16; 36] = [
    7, 5, 9, 14, 15, 7, 6, 4, 5, 5, 6, 7, 7, 6, 8, 8, 8, 5, 15, 6, 9, 10, 5, 1, 11, 7, 9, 6, 4, 1,
    14, 4, 6, 2, 6, 0,
];
const HUFF_T9_BITS: [u8; 36] = [
    3, 3, 5, 6, 8, 9, 3, 3, 4, 5, 6, 8, 4, 4, 5, 6, 7, 8, 6, 5, 6, 7, 7, 8, 7, 6, 7, 7, 8, 9, 8, 7,
    8, 8, 9, 9,
];

const HUFF_T10_CODE: [u16; 64] = [
    1, 2, 10, 23, 35, 30, 12, 17, 3, 3, 8, 12, 18, 21, 12, 7, 11, 9, 15, 21, 32, 40, 19, 6, 14, 13,
    22, 34, 46, 23, 18, 7, 20, 19, 33, 47, 27, 22, 9, 3, 31, 22, 41, 26, 21, 20, 5, 3, 14, 13, 10,
    11, 16, 6, 5, 1, 9, 8, 7, 8, 4, 4, 2, 0,
];
const HUFF_T10_BITS: [u8; 64] = [
    1, 3, 6, 8, 9, 9, 9, 10, 3, 4, 6, 7, 8, 9, 8, 8, 6, 6, 7, 8, 9, 10, 9, 9, 7, 7, 8, 9, 10, 10,
    9, 10, 8, 8, 9, 10, 10, 10, 10, 10, 9, 9, 10, 10, 11, 11, 10, 11, 8, 8, 9, 10, 10, 10, 11, 11,
    9, 8, 9, 10, 10, 11, 11, 11,
];

const HUFF_T11_CODE: [u16; 64] = [
    3, 4, 10, 24, 34, 33, 21, 15, 5, 3, 4, 10, 32, 17, 11, 10, 11, 7, 13, 18, 30, 31, 20, 5, 25,
    11, 19, 59, 27, 18, 12, 5, 35, 33, 31, 58, 30, 16, 7, 5, 28, 26, 32, 19, 17, 15, 8, 14, 14, 12,
    9, 13, 14, 9, 4, 1, 11, 4, 6, 6, 6, 3, 2, 0,
];
const HUFF_T11_BITS: [u8; 64] = [
    2, 3, 5, 7, 8, 9, 8, 9, 3, 3, 4, 6, 8, 8, 7, 8, 5, 5, 6, 7, 8, 9, 8, 8, 7, 6, 7, 9, 8, 10, 8,
    9, 8, 8, 8, 9, 9, 10, 9, 10, 8, 8, 9, 10, 10, 11, 10, 11, 8, 7, 7, 8, 9, 10, 10, 10, 8, 7, 8,
    9, 10, 10, 10, 10,
];

const HUFF_T12_CODE: [u16; 64] = [
    9, 6, 16, 33, 41, 39, 38, 26, 7, 5, 6, 9, 23, 16, 26, 11, 17, 7, 11, 14, 21, 30, 10, 7, 17, 10,
    15, 12, 18, 28, 14, 5, 32, 13, 22, 19, 18, 16, 9, 5, 40, 17, 31, 29, 17, 13, 4, 2, 27, 12, 11,
    15, 10, 7, 4, 1, 27, 12, 8, 12, 6, 3, 1, 0,
];
const HUFF_T12_BITS: [u8; 64] = [
    4, 3, 5, 7, 8, 9, 9, 9, 3, 3, 4, 5, 7, 7, 8, 8, 5, 4, 5, 6, 7, 8, 7, 8, 6, 5, 6, 6, 7, 8, 8, 8,
    7, 6, 7, 7, 8, 8, 8, 9, 8, 7, 8, 8, 8, 9, 8, 9, 8, 7, 7, 8, 8, 9, 9, 10, 9, 8, 8, 9, 9, 9, 9,
    10,
];

const HUFF_T13_CODE: [u16; 256] = [
    1, 5, 14, 21, 34, 51, 46, 71, 42, 52, 68, 52, 67, 44, 43, 19,
    3, 4, 12, 19, 31, 26, 44, 33, 31, 24, 32, 24, 31, 35, 22, 14,
    15, 13, 23, 36, 59, 49, 77, 65, 29, 40, 30, 40, 27, 33, 42, 16,
    22, 20, 37, 61, 56, 79, 73, 64, 43, 76, 56, 37, 26, 31, 25, 14,
    35, 16, 60, 57, 97, 75, 114, 91, 54, 73, 55, 41, 48, 53, 23, 24,
    58, 27, 50, 96, 76, 70, 93, 84, 77, 58, 79, 29, 74, 49, 41, 17,
    47, 45, 78, 74, 115, 94, 90, 79, 69, 83, 71, 50, 59, 38, 36, 15,
    72, 34, 56, 95, 92, 85, 91, 90, 86, 73, 77, 65, 51, 44, 43, 42,
    43, 20, 30, 44, 55, 78, 72, 87, 78, 61, 46, 54, 37, 30, 20, 16,
    53, 25, 41, 37, 44, 59, 54, 81, 66, 76, 57, 54, 37, 18, 39, 11,
    35, 33, 31, 57, 42, 82, 72, 80, 47, 58, 55, 21, 22, 26, 38, 22,
    53, 25, 23, 38, 70, 60, 51, 36, 55, 26, 34, 23, 27, 14, 9, 7,
    34, 32, 28, 39, 49, 75, 30, 52, 48, 40, 52, 28, 18, 17, 9, 5,
    45, 21, 34, 64, 56, 50, 49, 45, 31, 19, 12, 15, 10, 7, 6, 3,
    48, 23, 20, 39, 36, 35, 53, 21, 16, 23, 13, 10, 6, 1, 4, 2,
    16, 15, 17, 27, 25, 20, 29, 11, 17, 12, 16, 8, 1, 1, 0, 1,
];
const HUFF_T13_BITS: [u8; 256] = [
    1, 4, 6, 7, 8, 9, 9, 10, 9, 10, 11, 11, 12, 12, 13, 13,
    3, 4, 6, 7, 8, 8, 9, 9, 9, 9, 10, 10, 11, 12, 12, 12,
    6, 6, 7, 8, 9, 9, 10, 10, 9, 10, 10, 11, 11, 12, 13, 13,
    7, 7, 8, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 13, 13,
    8, 7, 9, 9, 10, 10, 11, 11, 10, 11, 11, 12, 12, 13, 13, 14,
    9, 8, 9, 10, 10, 10, 11, 11, 11, 11, 12, 11, 13, 13, 14, 14,
    9, 9, 10, 10, 11, 11, 11, 11, 11, 12, 12, 12, 13, 13, 14, 14,
    10, 9, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 14, 16, 16,
    9, 8, 9, 10, 10, 11, 11, 12, 12, 12, 12, 13, 13, 14, 15, 15,
    10, 9, 10, 10, 11, 11, 11, 13, 12, 13, 13, 14, 14, 14, 16, 15,
    10, 10, 10, 11, 11, 12, 12, 13, 12, 13, 14, 13, 14, 15, 16, 17,
    11, 10, 10, 11, 12, 12, 12, 12, 13, 13, 13, 14, 15, 15, 15, 16,
    11, 11, 11, 12, 12, 13, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16,
    12, 11, 12, 13, 13, 13, 14, 14, 14, 14, 14, 15, 16, 15, 16, 16,
    13, 12, 12, 13, 13, 13, 15, 14, 14, 17, 15, 15, 15, 17, 16, 16,
    12, 12, 13, 14, 14, 14, 15, 14, 15, 15, 16, 16, 19, 18, 19, 16,
];

const HUFF_T15_CODE: [u16; 256] = [
    7, 12, 18, 53, 47, 76, 124, 108, 89, 123, 108, 119, 107, 81, 122, 63,
    13, 5, 16, 27, 46, 36, 61, 51, 42, 70, 52, 83, 65, 41, 59, 36,
    19, 17, 15, 24, 41, 34, 59, 48, 40, 64, 50, 78, 62, 80, 56, 33,
    29, 28, 25, 43, 39, 63, 55, 93, 76, 59, 93, 72, 54, 75, 50, 29,
    52, 22, 42, 40, 67, 57, 95, 79, 72, 57, 89, 69, 49, 66, 46, 27,
    77, 37, 35, 66, 58, 52, 91, 74, 62, 48, 79, 63, 90, 62, 40, 38,
    125, 32, 60, 56, 50, 92, 78, 65, 55, 87, 71, 51, 73, 51, 70, 30,
    109, 53, 49, 94, 88, 75, 66, 122, 91, 73, 56, 42, 64, 44, 21, 25,
    90, 43, 41, 77, 73, 63, 56, 92, 77, 66, 47, 67, 48, 53, 36, 20,
    71, 34, 67, 60, 58, 49, 88, 76, 67, 106, 71, 54, 38, 39, 23, 15,
    109, 53, 51, 47, 90, 82, 58, 57, 48, 72, 57, 41, 23, 27, 62, 9,
    86, 42, 40, 37, 70, 64, 52, 43, 70, 55, 42, 25, 29, 18, 11, 11,
    118, 68, 30, 55, 50, 46, 74, 65, 49, 39, 24, 16, 22, 13, 14, 7,
    91, 44, 39, 38, 34, 63, 52, 45, 31, 52, 28, 19, 14, 8, 9, 3,
    123, 60, 58, 53, 47, 43, 32, 22, 37, 24, 17, 12, 15, 10, 2, 1,
    71, 37, 34, 30, 28, 20, 17, 26, 21, 16, 10, 6, 8, 6, 2, 0,
];
const HUFF_T15_BITS: [u8; 256] = [
    3, 4, 5, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11, 12, 13,
    4, 3, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11,
    5, 5, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11,
    6, 6, 6, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11,
    7, 6, 7, 7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11,
    8, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 11, 11, 11, 12,
    9, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12,
    9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 12,
    9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 12, 12, 12,
    9, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12,
    10, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 13, 12,
    10, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 13,
    11, 10, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 13, 13,
    11, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13,
    12, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 12, 13,
    12, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13,
];

const HUFF_T16_CODE: [u16; 256] = [
    1, 5, 14, 44, 74, 63, 110, 93, 172, 149, 138, 242, 225, 195, 376, 17,
    3, 4, 12, 20, 35, 62, 53, 47, 83, 75, 68, 119, 201, 107, 207, 9,
    15, 13, 23, 38, 67, 58, 103, 90, 161, 72, 127, 117, 110, 209, 206, 16,
    45, 21, 39, 69, 64, 114, 99, 87, 158, 140, 252, 212, 199, 387, 365, 26,
    75, 36, 68, 65, 115, 101, 179, 164, 155, 264, 246, 226, 395, 382, 362, 9,
    66, 30, 59, 56, 102, 185, 173, 265, 142, 253, 232, 400, 388, 378, 445, 16,
    111, 54, 52, 100, 184, 178, 160, 133, 257, 244, 228, 217, 385, 366, 715, 10,
    98, 48, 91, 88, 165, 157, 148, 261, 248, 407, 397, 372, 380, 889, 884, 8,
    85, 84, 81, 159, 156, 143, 260, 249, 427, 401, 392, 383, 727, 713, 708, 7,
    154, 76, 73, 141, 131, 256, 245, 426, 406, 394, 384, 735, 359, 710, 352, 11,
    139, 129, 67, 125, 247, 233, 229, 219, 393, 743, 737, 720, 885, 882, 439, 4,
    243, 120, 118, 115, 227, 223, 396, 746, 742, 736, 721, 712, 706, 223, 436, 6,
    202, 224, 222, 218, 216, 389, 386, 381, 364, 888, 443, 707, 440, 437, 1728, 4,
    747, 211, 210, 208, 370, 379, 734, 723, 714, 1735, 883, 877, 876, 3459, 865, 2,
    377, 369, 102, 187, 726, 722, 358, 711, 709, 866, 1734, 871, 3458, 870, 434, 0,
    12, 10, 7, 11, 10, 17, 11, 9, 13, 12, 10, 7, 5, 3, 1, 3,
];
const HUFF_T16_BITS: [u8; 256] = [
    1, 4, 6, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 9,
    3, 4, 6, 7, 8, 9, 9, 9, 10, 10, 10, 11, 12, 11, 12, 8,
    6, 6, 7, 8, 9, 9, 10, 10, 11, 10, 11, 11, 11, 12, 12, 9,
    8, 7, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12, 12, 13, 13, 10,
    9, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 9,
    9, 8, 9, 9, 10, 11, 11, 12, 11, 12, 12, 13, 13, 13, 14, 10,
    10, 9, 9, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 14, 10,
    10, 9, 10, 10, 11, 11, 11, 12, 12, 13, 13, 13, 13, 15, 15, 10,
    10, 10, 10, 11, 11, 11, 12, 12, 13, 13, 13, 13, 14, 14, 14, 10,
    11, 10, 10, 11, 11, 12, 12, 13, 13, 13, 13, 14, 13, 14, 13, 11,
    11, 11, 10, 11, 12, 12, 12, 12, 13, 14, 14, 14, 15, 15, 14, 10,
    12, 11, 11, 11, 12, 12, 13, 14, 14, 14, 14, 14, 14, 13, 14, 11,
    12, 12, 12, 12, 12, 13, 13, 13, 13, 15, 14, 14, 14, 14, 16, 11,
    14, 12, 12, 12, 13, 13, 14, 14, 14, 16, 15, 15, 15, 17, 15, 11,
    13, 13, 11, 12, 14, 14, 13, 14, 14, 15, 16, 15, 17, 15, 14, 11,
    9, 8, 8, 9, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 8,
];

const HUFF_T24_CODE: [u16; 256] = [
    15, 13, 46, 80, 146, 262, 248, 434, 426, 669, 653, 649, 621, 517, 1032, 88,
    14, 12, 21, 38, 71, 130, 122, 216, 209, 198, 327, 345, 319, 297, 279, 42,
    47, 22, 41, 74, 68, 128, 120, 221, 207, 194, 182, 340, 315, 295, 541, 18,
    81, 39, 75, 70, 134, 125, 116, 220, 204, 190, 178, 325, 311, 293, 271, 16,
    147, 72, 69, 135, 127, 118, 112, 210, 200, 188, 352, 323, 306, 285, 540, 14,
    263, 66, 129, 126, 119, 114, 214, 202, 192, 180, 341, 317, 301, 281, 262, 12,
    249, 123, 121, 117, 113, 215, 206, 195, 185, 347, 330, 308, 291, 272, 520, 10,
    435, 115, 111, 109, 211, 203, 196, 187, 353, 332, 313, 298, 283, 531, 381, 17,
    427, 212, 208, 205, 201, 193, 186, 177, 169, 320, 303, 286, 268, 514, 377, 16,
    335, 199, 197, 191, 189, 181, 174, 333, 321, 305, 289, 275, 521, 379, 371, 11,
    668, 184, 183, 179, 175, 344, 331, 314, 304, 290, 277, 530, 383, 373, 366, 10,
    652, 346, 171, 168, 164, 318, 309, 299, 287, 276, 263, 513, 375, 368, 362, 6,
    648, 322, 316, 312, 307, 302, 292, 284, 269, 261, 512, 376, 370, 364, 359, 4,
    620, 300, 296, 294, 288, 282, 273, 266, 515, 380, 374, 369, 365, 361, 357, 2,
    1033, 280, 278, 274, 267, 264, 259, 382, 378, 372, 367, 363, 360, 358, 356, 0,
    43, 20, 19, 17, 15, 13, 11, 9, 7, 6, 4, 7, 5, 3, 1, 3,
];
const HUFF_T24_BITS: [u8; 256] = [
    4, 4, 6, 7, 8, 9, 9, 10, 10, 11, 11, 11, 11, 11, 12, 9,
    4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 10, 10, 10, 10, 10, 8,
    6, 5, 6, 7, 7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 7,
    7, 6, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 7,
    8, 7, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 7,
    9, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 7,
    9, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 7,
    10, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 8,
    10, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 8,
    10, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 8,
    11, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 8,
    11, 10, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 8,
    11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 8,
    11, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 8,
    12, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 8,
    8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 4,
];

/// Linbits for tables 16..=23 (shared codebook 16).
const GROUP1_LINBITS: [(u8, u8); 8] = [
    (16, 1),
    (17, 2),
    (18, 3),
    (19, 4),
    (20, 6),
    (21, 8),
    (22, 10),
    (23, 13),
];

/// Linbits for tables 24..=31 (shared codebook 24).
const GROUP2_LINBITS: [(u8, u8); 8] = [
    (24, 4),
    (25, 5),
    (26, 6),
    (27, 7),
    (28, 8),
    (29, 9),
    (30, 11),
    (31, 13),
];

#[derive(Clone, Copy)]
struct HuffTableRef {
    dim: usize,
    linbits: u8,
    code: &'static [u16],
    bits: &'static [u8],
}

fn huff_table(id: u8) -> HuffTableRef {
    match id {
        1 => HuffTableRef { dim: 2, linbits: 0, code: &HUFF_T1_CODE, bits: &HUFF_T1_BITS },
        2 => HuffTableRef { dim: 3, linbits: 0, code: &HUFF_T2_CODE, bits: &HUFF_T2_BITS },
        3 => HuffTableRef { dim: 3, linbits: 0, code: &HUFF_T3_CODE, bits: &HUFF_T3_BITS },
        5 => HuffTableRef { dim: 4, linbits: 0, code: &HUFF_T5_CODE, bits: &HUFF_T5_BITS },
        6 => HuffTableRef { dim: 4, linbits: 0, code: &HUFF_T6_CODE, bits: &HUFF_T6_BITS },
        7 => HuffTableRef { dim: 6, linbits: 0, code: &HUFF_T7_CODE, bits: &HUFF_T7_BITS },
        8 => HuffTableRef { dim: 6, linbits: 0, code: &HUFF_T8_CODE, bits: &HUFF_T8_BITS },
        9 => HuffTableRef { dim: 6, linbits: 0, code: &HUFF_T9_CODE, bits: &HUFF_T9_BITS },
        10 => HuffTableRef { dim: 8, linbits: 0, code: &HUFF_T10_CODE, bits: &HUFF_T10_BITS },
        11 => HuffTableRef { dim: 8, linbits: 0, code: &HUFF_T11_CODE, bits: &HUFF_T11_BITS },
        12 => HuffTableRef { dim: 8, linbits: 0, code: &HUFF_T12_CODE, bits: &HUFF_T12_BITS },
        13 => HuffTableRef { dim: 16, linbits: 0, code: &HUFF_T13_CODE, bits: &HUFF_T13_BITS },
        15 => HuffTableRef { dim: 16, linbits: 0, code: &HUFF_T15_CODE, bits: &HUFF_T15_BITS },
        16..=23 => HuffTableRef {
            dim: 16,
            linbits: GROUP1_LINBITS[(id - 16) as usize].1,
            code: &HUFF_T16_CODE,
            bits: &HUFF_T16_BITS,
        },
        24..=31 => HuffTableRef {
            dim: 16,
            linbits: GROUP2_LINBITS[(id - 24) as usize].1,
            code: &HUFF_T24_CODE,
            bits: &HUFF_T24_BITS,
        },
        _ => HuffTableRef { dim: 0, linbits: 0, code: &[], bits: &[] },
    }
}

// ---------------------------------------------------------------------------
// Precomputed filterbank, MDCT, and anti-aliasing tables
// ---------------------------------------------------------------------------

struct AnalysisTables {
    /// 512-tap ISO/IEC 11172-3 Table 3-B.3 analysis window `C[i]`.
    window_c: [f64; 512],
    /// 32x64 polyphase modulation matrix `M[k][i] = cos((2k + 1)(i - 16) pi / 64)`.
    ana_cos: [[f64; 64]; 32],
    /// 18x36 long-block forward MDCT kernel (windowed and normalized).
    mdct_kernel: [[f64; 36]; 18],
    /// Anti-aliasing rotation cosines and sines.
    aa_cs: [f64; 8],
    aa_ca: [f64; 8],
}

fn analysis_tables() -> &'static AnalysisTables {
    static TABLES: OnceLock<AnalysisTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut c_half = [0i32; 257];
        c_half[256] = WINDOW_MAG_HALF[256];
        c_half[255] = WINDOW_MAG_HALF[255];
        for i in (1..=254).rev() {
            let pred = 2 * c_half[i + 1] - c_half[i + 2];
            let m = WINDOW_MAG_HALF[i];
            c_half[i] = if (m - pred).abs() <= (-m - pred).abs() {
                m
            } else {
                -m
            };
        }
        let mut h = [0.0f64; 512];
        for i in 1..256 {
            let v = f64::from(c_half[i]) / (65536.0 * 32.0);
            h[i] = v;
            h[512 - i] = v;
        }
        h[256] = f64::from(c_half[256]) / (65536.0 * 32.0);

        let mut window_c = [0.0f64; 512];
        for i in 0..512 {
            let sign = if ((i / 64) & 1) != 0 { -1.0 } else { 1.0 };
            window_c[i] = h[i] * sign;
        }

        let mut ana_cos = [[0.0f64; 64]; 32];
        for (k, row) in ana_cos.iter_mut().enumerate() {
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = ((2 * k + 1) as f64 * (i as f64 - 16.0) * PI / 64.0).cos();
            }
        }

        let mut mdct_kernel = [[0.0f64; 36]; 18];
        for (k, row) in mdct_kernel.iter_mut().enumerate() {
            for (n, slot) in row.iter_mut().enumerate() {
                let win = (PI / 36.0 * (n as f64 + 0.5)).sin();
                let basis =
                    (PI / 72.0 * (2.0 * n as f64 + 19.0) * (2.0 * k as f64 + 1.0)).cos();
                *slot = (1.0 / 9.0) * win * basis;
            }
        }

        let mut aa_cs = [0.0f64; 8];
        let mut aa_ca = [0.0f64; 8];
        for i in 0..8 {
            let denom = (1.0 + AA_C[i] * AA_C[i]).sqrt();
            aa_cs[i] = 1.0 / denom;
            aa_ca[i] = AA_C[i] / denom;
        }

        AnalysisTables {
            window_c,
            ana_cos,
            mdct_kernel,
            aa_cs,
            aa_ca,
        }
    })
}

// ---------------------------------------------------------------------------
// Format profile and bit writer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Mp3Profile {
    version_bits: u32,
    is_mpeg1: bool,
    sr_idx: u32,
    sample_rate: u32,
    bitrate_idx: u32,
    bitrate_bps: u32,
    channels: usize,
    granules: usize,
    frame_samples: usize,
    side_info_bytes: usize,
    sfb: &'static [usize; 23],
}

fn select_mp3_profile(sample_rate: u32, channels: usize, target_kbps: u32) -> R<Mp3Profile> {
    if channels == 0 || channels > 2 {
        return Err(format!("MP3 supports 1 or 2 channels, not {channels}"));
    }
    let (version_bits, is_mpeg1, sr_idx, sfb): (u32, bool, u32, &'static [usize; 23]) =
        match sample_rate {
            44_100 => (0b11, true, 0, &SFB_44100),
            48_000 => (0b11, true, 1, &SFB_48000),
            32_000 => (0b11, true, 2, &SFB_32000),
            22_050 => (0b10, false, 0, &SFB_LSF_22050),
            24_000 => (0b10, false, 1, &SFB_LSF_24000),
            16_000 => (0b10, false, 2, &SFB_LSF_22050),
            11_025 => (0b00, false, 0, &SFB_LSF_22050),
            12_000 => (0b00, false, 1, &SFB_LSF_22050),
            8_000 => (0b00, false, 2, &SFB_MPEG25_8000),
            _ => {
                return Err(format!(
                    "MP3 supports standard MPEG sample rates (8000, 11025, 12000, 16000, \
                     22050, 24000, 32000, 44100, 48000 Hz), not {sample_rate} Hz"
                ));
            }
        };

    let bitrates = if is_mpeg1 {
        &BITRATE_MPEG1
    } else {
        &BITRATE_MPEG2
    };
    let granules = if is_mpeg1 { 2 } else { 1 };
    let frame_samples = if is_mpeg1 { 1152 } else { 576 };
    let side_info_bytes = match (is_mpeg1, channels) {
        (true, 1) => 17,
        (true, 2) => 32,
        (false, 1) => 9,
        _ => 17,
    };
    let slot_factor: u32 = if is_mpeg1 { 144 } else { 72 };
    let min_frame_bytes = 4 + side_info_bytes + 16 * channels * granules;

    let mut chosen_idx = 14usize;
    for (idx, &kbps) in bitrates.iter().enumerate().skip(1) {
        let base_bytes = (slot_factor * kbps * 1000 / sample_rate) as usize;
        if base_bytes >= min_frame_bytes && kbps >= target_kbps {
            chosen_idx = idx;
            break;
        }
    }

    let bitrate_bps = bitrates[chosen_idx] * 1000;
    Ok(Mp3Profile {
        version_bits,
        is_mpeg1,
        sr_idx,
        sample_rate,
        bitrate_idx: chosen_idx as u32,
        bitrate_bps,
        channels,
        granules,
        frame_samples,
        side_info_bytes,
        sfb,
    })
}

struct Mp3BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
    total_bits: usize,
}

impl Mp3BitWriter {
    fn with_capacity(bytes_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes_cap),
            cur: 0,
            bits: 0,
            total_bits: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            self.total_bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

// ---------------------------------------------------------------------------
// Per-channel analysis state (PQMF + MDCT overlap)
// ---------------------------------------------------------------------------

struct ChannelAnalyzer {
    fifo: [f64; 512],
    prev_subbands: [[f64; 18]; 32],
}

impl ChannelAnalyzer {
    fn new() -> Self {
        Self {
            fifo: [0.0; 512],
            prev_subbands: [[0.0; 18]; 32],
        }
    }

    /// Feed 32 time-domain samples into the 512-tap polyphase analysis filterbank
    /// and produce 32 subband samples.
    fn analyze_32(&mut self, pcm32: &[f64; 32], tab: &AnalysisTables) -> [f64; 32] {
        self.fifo.copy_within(0..480, 32);
        for j in 0..32 {
            self.fifo[31 - j] = pcm32[j];
        }
        let mut y = [0.0f64; 64];
        for i in 0..64 {
            let mut sum = 0.0;
            for j in 0..8 {
                let idx = i + 64 * j;
                sum += tab.window_c[idx] * self.fifo[idx];
            }
            y[i] = sum;
        }
        let mut out = [0.0f64; 32];
        for k in 0..32 {
            let row = &tab.ana_cos[k];
            let mut sum = 0.0;
            for i in 0..64 {
                sum += row[i] * y[i];
            }
            out[k] = sum;
        }
        out
    }

    /// Advance the filterbank state by 576 samples without computing the MDCT
    /// output, used to prime worker chunks deterministically.
    fn prime_granule(&mut self, pcm576: &[f64; 576], tab: &AnalysisTables) {
        let mut subbands = [[0.0f64; 18]; 32];
        for t in 0..18 {
            let mut block = [0.0f64; 32];
            block.copy_from_slice(&pcm576[t * 32..(t + 1) * 32]);
            let sb_slice = self.analyze_32(&block, tab);
            for sb in 0..32 {
                let mut v = sb_slice[sb];
                if (sb & 1) == 1 && (t & 1) == 1 {
                    v = -v;
                }
                subbands[sb][t] = v;
            }
        }
        self.prev_subbands = subbands;
    }

    /// Analyze one 576-sample granule into 576 frequency-domain MDCT lines with
    /// forward anti-aliasing butterflies applied.
    fn analyze_granule(&mut self, pcm576: &[f64; 576], tab: &AnalysisTables) -> [f64; 576] {
        let mut subbands = [[0.0f64; 18]; 32];
        for t in 0..18 {
            let mut block = [0.0f64; 32];
            block.copy_from_slice(&pcm576[t * 32..(t + 1) * 32]);
            let sb_slice = self.analyze_32(&block, tab);
            for sb in 0..32 {
                let mut v = sb_slice[sb];
                if (sb & 1) == 1 && (t & 1) == 1 {
                    v = -v;
                }
                subbands[sb][t] = v;
            }
        }

        let mut xr = [0.0f64; 576];
        for sb in 0..32 {
            let mut block = [0.0f64; 36];
            block[0..18].copy_from_slice(&self.prev_subbands[sb]);
            block[18..36].copy_from_slice(&subbands[sb]);
            self.prev_subbands[sb] = subbands[sb];

            let base = sb * 18;
            for k in 0..18 {
                let row = &tab.mdct_kernel[k];
                let mut sum = 0.0;
                for n in 0..36 {
                    sum += block[n] * row[n];
                }
                xr[base + k] = sum;
            }
        }

        for sb in 0..31 {
            for i in 0..8 {
                let u = sb * 18 + 17 - i;
                let d = (sb + 1) * 18 + i;
                let bu = xr[u];
                let bd = xr[d];
                xr[u] = bu * tab.aa_cs[i] + bd * tab.aa_ca[i];
                xr[d] = bd * tab.aa_cs[i] - bu * tab.aa_ca[i];
            }
        }

        xr
    }
}

// ---------------------------------------------------------------------------
// Quantization, Huffman region selection, and granule rate control
// ---------------------------------------------------------------------------

struct EncodedGranule {
    part2_3_length: u16,
    big_values: u16,
    global_gain: u8,
    table_select: [u8; 3],
    region0_count: u8,
    region1_count: u8,
    count1_table_b: bool,
    quantized: [i32; 576],
    count1_quads: usize,
}

fn count_pair_table_bits(q: &[i32], start: usize, end: usize, table_id: u8) -> usize {
    if start >= end || table_id == 0 {
        return 0;
    }
    let tbl = huff_table(table_id);
    let mut bits = 0usize;
    let mut i = start;
    while i < end {
        let ax = q[i].unsigned_abs() as usize;
        let ay = q[i + 1].unsigned_abs() as usize;
        let ex = ax.min(15);
        let ey = ay.min(15);
        bits += usize::from(tbl.bits[ex * tbl.dim + ey]);
        if tbl.linbits > 0 && ax >= 15 {
            bits += usize::from(tbl.linbits);
        }
        if ax > 0 {
            bits += 1;
        }
        if tbl.linbits > 0 && ay >= 15 {
            bits += usize::from(tbl.linbits);
        }
        if ay > 0 {
            bits += 1;
        }
        i += 2;
    }
    bits
}

fn best_pair_table(q: &[i32], start: usize, end: usize) -> (u8, usize) {
    if start >= end {
        return (0, 0);
    }
    let mut max_val = 0usize;
    for &v in &q[start..end] {
        let a = v.unsigned_abs() as usize;
        if a > max_val {
            max_val = a;
        }
    }
    if max_val == 0 {
        return (0, 0);
    }
    let candidates: &[u8] = if max_val <= 1 {
        &[1, 2, 3, 5, 6]
    } else if max_val <= 2 {
        &[2, 3, 5, 6]
    } else if max_val <= 3 {
        &[5, 6, 7, 8, 9]
    } else if max_val <= 5 {
        &[7, 8, 9, 10, 11, 12]
    } else if max_val <= 7 {
        &[10, 11, 12, 13, 15]
    } else if max_val <= 15 {
        &[13, 15, 16, 24]
    } else {
        let excess = max_val - 15;
        let t1 = GROUP1_LINBITS
            .iter()
            .find(|&&(_, lb)| (1usize << lb) > excess)
            .map(|&(id, _)| id);
        let t2 = GROUP2_LINBITS
            .iter()
            .find(|&&(_, lb)| (1usize << lb) > excess)
            .map(|&(id, _)| id);
        let mut best_id = 31u8;
        let mut best_bits = usize::MAX;
        for id in [t1, t2].into_iter().flatten() {
            let b = count_pair_table_bits(q, start, end, id);
            if b < best_bits {
                best_bits = b;
                best_id = id;
            }
        }
        return (best_id, best_bits);
    };

    let mut best_id = candidates[0];
    let mut best_bits = usize::MAX;
    for &id in candidates {
        let b = count_pair_table_bits(q, start, end, id);
        if b < best_bits {
            best_bits = b;
            best_id = id;
        }
    }
    (best_id, best_bits)
}

fn plan_huffman_for_quantized(
    q: &[i32; 576],
    sfb: &[usize; 23],
    global_gain: u8,
) -> EncodedGranule {
    let last_gt1 = (0..576).rev().find(|&i| q[i].abs() > 1);
    let mut bv_end = match last_gt1 {
        Some(idx) => (idx + 2) & !1,
        None => 0,
    };

    let last_nz = (bv_end..576).rev().find(|&i| q[i] != 0);
    let mut count1_quads = match last_nz {
        Some(idx) => (idx - bv_end) / 4 + 1,
        None => 0,
    };
    if bv_end + count1_quads * 4 > 576 {
        bv_end = (bv_end + 2).min(576);
        let new_last_nz = (bv_end..576).rev().find(|&i| q[i] != 0);
        count1_quads = match new_last_nz {
            Some(idx) => (idx - bv_end) / 4 + 1,
            None => 0,
        };
    }

    // Score count1 region using Table A vs Table B.
    let mut c1_bits_a = 0usize;
    let mut c1_bits_b = 0usize;
    for quad in 0..count1_quads {
        let base = bv_end + quad * 4;
        let v = usize::from(q[base] != 0);
        let w = usize::from(q[base + 1] != 0);
        let x = usize::from(q[base + 2] != 0);
        let y = usize::from(q[base + 3] != 0);
        let sym = (v << 3) | (w << 2) | (x << 1) | y;
        let signs = v + w + x + y;
        c1_bits_a += usize::from(HUFF_QUAD_A_BITS[sym]) + signs;
        c1_bits_b += 4 + signs;
    }
    let count1_table_b = c1_bits_b < c1_bits_a;
    let count1_bits = c1_bits_a.min(c1_bits_b);

    if bv_end == 0 {
        return EncodedGranule {
            part2_3_length: count1_bits as u16,
            big_values: 0,
            global_gain,
            table_select: [0, 0, 0],
            region0_count: 0,
            region1_count: 0,
            count1_table_b,
            quantized: *q,
            count1_quads,
        };
    }

    // Choose optimal (region0_count, region1_count) along SFB boundaries.
    let bv_sfb = sfb
        .iter()
        .position(|&pos| pos >= bv_end)
        .unwrap_or(22)
        .max(1);

    let mut best_total = usize::MAX;
    let mut best_r0 = 0u8;
    let mut best_r1 = 0u8;
    let mut best_tables = [0u8; 3];

    let max_r0 = (bv_sfb.saturating_sub(1)).min(15);
    // Evaluate compact stride of candidate SFB splits for fast near-optimal coding.
    let mut r0_candidates = [0usize; 6];
    let mut r0_len = 0usize;
    for cand in [
        max_r0 / 4,
        max_r0 / 2,
        (max_r0 * 2) / 3,
        (max_r0 * 3) / 4,
        max_r0,
    ] {
        let c = cand.min(15);
        if !r0_candidates[..r0_len].contains(&c) {
            r0_candidates[r0_len] = c;
            r0_len += 1;
        }
    }

    for &r0 in &r0_candidates[..r0_len] {
        let r1_start = sfb[r0 + 1].min(bv_end);
        let (t0, b0) = best_pair_table(q, 0, r1_start);
        let max_r1 = 7usize.min(20usize.saturating_sub(r0));
        let mut r1_candidates = [0usize; 4];
        let mut r1_len = 0usize;
        let rem_sfb = bv_sfb.saturating_sub(r0 + 2);
        for cand in [0, rem_sfb / 2, rem_sfb, max_r1] {
            let c = cand.min(max_r1);
            if !r1_candidates[..r1_len].contains(&c) {
                r1_candidates[r1_len] = c;
                r1_len += 1;
            }
        }
        for &r1 in &r1_candidates[..r1_len] {
            let r2_start = sfb[r0 + r1 + 2].min(bv_end);
            let (t1, b1) = best_pair_table(q, r1_start, r2_start);
            let (t2, b2) = best_pair_table(q, r2_start, bv_end);
            let total = b0 + b1 + b2;
            if total < best_total {
                best_total = total;
                best_r0 = r0 as u8;
                best_r1 = r1 as u8;
                best_tables = [t0, t1, t2];
            }
        }
    }

    EncodedGranule {
        part2_3_length: (best_total + count1_bits) as u16,
        big_values: (bv_end / 2) as u16,
        global_gain,
        table_select: best_tables,
        region0_count: best_r0,
        region1_count: best_r1,
        count1_table_b,
        quantized: *q,
        count1_quads,
    }
}

fn quantize_granule(xr: &[f64; 576], global_gain: u8) -> Option<[i32; 576]> {
    let inv_step_pow = 2.0f64.powf(-0.1875 * (f64::from(global_gain) - 210.0));
    let mut q = [0i32; 576];
    for i in 0..576 {
        let a = xr[i].abs();
        if a == 0.0 {
            continue;
        }
        let scaled = a.powf(0.75) * inv_step_pow;
        if scaled > 8206.0 {
            return None;
        }
        let mag = (scaled + 0.4054).floor() as i32;
        if mag > 8206 {
            return None;
        }
        q[i] = if xr[i] < 0.0 { -mag } else { mag };
    }
    Some(q)
}

fn encode_granule(xr: &[f64; 576], sfb: &[usize; 23], max_bits: usize) -> EncodedGranule {
    let max_bits = max_bits.min(4095);
    let max_abs = xr.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs < 1e-12 || max_bits == 0 {
        return EncodedGranule {
            part2_3_length: 0,
            big_values: 0,
            global_gain: 210,
            table_select: [0, 0, 0],
            region0_count: 0,
            region1_count: 0,
            count1_table_b: false,
            quantized: [0; 576],
            count1_quads: 0,
        };
    }

    let min_gg_f = 210.0 + (max_abs.powf(0.75) / 8191.0).log2() / 0.1875;
    let mut lo = min_gg_f.ceil().clamp(0.0, 255.0) as u8;
    let mut hi = 255u8;

    let mut best: Option<EncodedGranule> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if let Some(q) = quantize_granule(xr, mid) {
            let plan = plan_huffman_for_quantized(&q, sfb, mid);
            if usize::from(plan.part2_3_length) <= max_bits {
                best = Some(plan);
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
                continue;
            }
        }
        if mid == 255 {
            break;
        }
        lo = mid + 1;
    }

    best.unwrap_or(EncodedGranule {
        part2_3_length: 0,
        big_values: 0,
        global_gain: 255,
        table_select: [0, 0, 0],
        region0_count: 0,
        region1_count: 0,
        count1_table_b: false,
        quantized: [0; 576],
        count1_quads: 0,
    })
}

fn write_granule_main_data(bw: &mut Mp3BitWriter, gr: &EncodedGranule, sfb: &[usize; 23]) {
    let start_bits = bw.total_bits;
    let bv_end = usize::from(gr.big_values) * 2;
    if bv_end > 0 {
        let r1_start = sfb[usize::from(gr.region0_count) + 1].min(bv_end);
        let r2_start =
            sfb[usize::from(gr.region0_count) + usize::from(gr.region1_count) + 2].min(bv_end);
        let regions = [
            (0usize, r1_start, gr.table_select[0]),
            (r1_start, r2_start, gr.table_select[1]),
            (r2_start, bv_end, gr.table_select[2]),
        ];
        for (start, end, table_id) in regions {
            if start >= end || table_id == 0 {
                continue;
            }
            let tbl = huff_table(table_id);
            let mut i = start;
            while i < end {
                let x = gr.quantized[i];
                let y = gr.quantized[i + 1];
                let ax = x.unsigned_abs() as usize;
                let ay = y.unsigned_abs() as usize;
                let ex = ax.min(15);
                let ey = ay.min(15);
                let idx = ex * tbl.dim + ey;
                bw.write_bits(u32::from(tbl.code[idx]), tbl.bits[idx]);
                if tbl.linbits > 0 && ax >= 15 {
                    bw.write_bits((ax - 15) as u32, tbl.linbits);
                }
                if ax > 0 {
                    bw.write_bits(u32::from(x < 0), 1);
                }
                if tbl.linbits > 0 && ay >= 15 {
                    bw.write_bits((ay - 15) as u32, tbl.linbits);
                }
                if ay > 0 {
                    bw.write_bits(u32::from(y < 0), 1);
                }
                i += 2;
            }
        }
    }

    for quad in 0..gr.count1_quads {
        let base = bv_end + quad * 4;
        let vals = [
            gr.quantized[base],
            gr.quantized[base + 1],
            gr.quantized[base + 2],
            gr.quantized[base + 3],
        ];
        let sym = (usize::from(vals[0] != 0) << 3)
            | (usize::from(vals[1] != 0) << 2)
            | (usize::from(vals[2] != 0) << 1)
            | usize::from(vals[3] != 0);
        if gr.count1_table_b {
            bw.write_bits(((!sym) & 0xF) as u32, 4);
        } else {
            bw.write_bits(u32::from(HUFF_QUAD_A_CODE[sym]), HUFF_QUAD_A_BITS[sym]);
        }
        for v in vals {
            if v != 0 {
                bw.write_bits(u32::from(v < 0), 1);
            }
        }
    }

    debug_assert_eq!(bw.total_bits - start_bits, usize::from(gr.part2_3_length));
}

fn pack_mp3_frame(
    profile: &Mp3Profile,
    padding: bool,
    frame_bytes: usize,
    granules: &[EncodedGranule],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame_bytes);

    let channel_mode = if profile.channels == 1 { 3u32 } else { 0u32 };
    let header: u32 = 0xFFE0_0000
        | (profile.version_bits << 19)
        | (0b01 << 17) // Layer III
        | (1 << 16) // no CRC
        | (profile.bitrate_idx << 12)
        | (profile.sr_idx << 10)
        | (u32::from(padding) << 9)
        | (channel_mode << 6)
        | (1 << 2); // original bit
    out.extend_from_slice(&header.to_be_bytes());

    let mut side = Mp3BitWriter::with_capacity(profile.side_info_bytes);
    if profile.is_mpeg1 {
        side.write_bits(0, 9); // main_data_begin = 0 (self-contained frame)
        side.write_bits(0, if profile.channels == 1 { 5 } else { 3 }); // private_bits
        for _ in 0..profile.channels {
            side.write_bits(0, 4); // scfsi
        }
        for gr in granules {
            side.write_bits(u32::from(gr.part2_3_length), 12);
            side.write_bits(u32::from(gr.big_values), 9);
            side.write_bits(u32::from(gr.global_gain), 8);
            side.write_bits(0, 4); // scalefac_compress
            side.write_bits(0, 1); // window_switching_flag
            side.write_bits(u32::from(gr.table_select[0]), 5);
            side.write_bits(u32::from(gr.table_select[1]), 5);
            side.write_bits(u32::from(gr.table_select[2]), 5);
            side.write_bits(u32::from(gr.region0_count), 4);
            side.write_bits(u32::from(gr.region1_count), 3);
            side.write_bits(0, 1); // preflag
            side.write_bits(0, 1); // scalefac_scale
            side.write_bits(u32::from(gr.count1_table_b), 1);
        }
    } else {
        side.write_bits(0, 8); // main_data_begin = 0
        side.write_bits(0, if profile.channels == 1 { 1 } else { 2 }); // private_bits
        for gr in granules {
            side.write_bits(u32::from(gr.part2_3_length), 12);
            side.write_bits(u32::from(gr.big_values), 9);
            side.write_bits(u32::from(gr.global_gain), 8);
            side.write_bits(0, 9); // scalefac_compress
            side.write_bits(0, 1); // window_switching_flag
            side.write_bits(u32::from(gr.table_select[0]), 5);
            side.write_bits(u32::from(gr.table_select[1]), 5);
            side.write_bits(u32::from(gr.table_select[2]), 5);
            side.write_bits(u32::from(gr.region0_count), 4);
            side.write_bits(u32::from(gr.region1_count), 3);
            side.write_bits(0, 1); // scalefac_scale
            side.write_bits(u32::from(gr.count1_table_b), 1);
        }
    }
    let side_bytes = side.finish();
    debug_assert_eq!(side_bytes.len(), profile.side_info_bytes);
    out.extend_from_slice(&side_bytes);

    let main_bytes_cap = frame_bytes - 4 - profile.side_info_bytes;
    let mut main = Mp3BitWriter::with_capacity(main_bytes_cap);
    for gr in granules {
        write_granule_main_data(&mut main, gr, profile.sfb);
    }
    let mut main_bytes = main.finish();
    debug_assert!(main_bytes.len() <= main_bytes_cap);
    main_bytes.resize(main_bytes_cap, 0);
    out.extend_from_slice(&main_bytes);
    out
}

fn sample_channel_slice(
    samples: &[f64],
    total_frames: usize,
    channels: usize,
    scale: f64,
    ch: usize,
    start_frame: isize,
) -> [f64; 576] {
    let mut block = [0.0f64; 576];
    let inv = 1.0 / scale;
    for i in 0..576 {
        let idx = start_frame + i as isize;
        if idx >= 0 && (idx as usize) < total_frames {
            block[i] = (samples[(idx as usize) * channels + ch] * inv).clamp(-1.0, 1.0);
        }
    }
    block
}

fn encode_frame_range(
    profile: &Mp3Profile,
    samples: &[f64],
    total_frames: usize,
    scale: f64,
    paddings: &[bool],
    start_mp3_frame: usize,
    end_mp3_frame: usize,
) -> Vec<u8> {
    let tab = analysis_tables();
    let slot_factor = if profile.is_mpeg1 { 144u64 } else { 72u64 };
    let base_bytes = (slot_factor * u64::from(profile.bitrate_bps) / u64::from(profile.sample_rate))
        as usize;

    let mut analyzers: Vec<ChannelAnalyzer> =
        (0..profile.channels).map(|_| ChannelAnalyzer::new()).collect();

    // Deterministically prime each chunk's 512-tap PQMF + 576-sample MDCT overlap
    // from the two preceding granules (1152 samples > 512 + 576) so chunked
    // multicore output is bit-for-bit identical to single-threaded execution.
    if start_mp3_frame > 0 {
        let chunk_start_sample = (start_mp3_frame * profile.frame_samples) as isize;
        for g_back in [2isize, 1isize] {
            let prime_pos = chunk_start_sample - g_back * 576;
            for (ch, analyzer) in analyzers.iter_mut().enumerate() {
                let pcm = sample_channel_slice(
                    samples,
                    total_frames,
                    profile.channels,
                    scale,
                    ch,
                    prime_pos,
                );
                analyzer.prime_granule(&pcm, tab);
            }
        }
    }

    let mut out = Vec::with_capacity((end_mp3_frame - start_mp3_frame) * (base_bytes + 1));
    let slots = profile.granules * profile.channels;

    for frame_idx in start_mp3_frame..end_mp3_frame {
        let padding = paddings[frame_idx];
        let frame_bytes = base_bytes + usize::from(padding);
        let main_data_bits = (frame_bytes - 4 - profile.side_info_bytes) * 8;
        let frame_sample_start = (frame_idx * profile.frame_samples) as isize;

        let mut spectra: Vec<[f64; 576]> = Vec::with_capacity(slots);
        let mut active = [false; 4];
        for gr in 0..profile.granules {
            let pos = frame_sample_start + (gr * 576) as isize;
            for (ch, analyzer) in analyzers.iter_mut().enumerate() {
                let pcm = sample_channel_slice(
                    samples,
                    total_frames,
                    profile.channels,
                    scale,
                    ch,
                    pos,
                );
                let xr = analyzer.analyze_granule(&pcm, tab);
                let idx = gr * profile.channels + ch;
                active[idx] = xr.iter().any(|v| v.abs() >= 1e-12);
                spectra.push(xr);
            }
        }

        let mut encoded_granules: Vec<EncodedGranule> = Vec::with_capacity(slots);
        let mut remaining_bits = main_data_bits;
        let mut remaining_active = active[..slots].iter().filter(|&&a| a).count();
        for (idx, xr) in spectra.iter().enumerate() {
            let budget = if active[idx] && remaining_active > 0 {
                (remaining_bits / remaining_active).min(4095)
            } else {
                0
            };
            let encoded = encode_granule(xr, profile.sfb, budget);
            remaining_bits = remaining_bits.saturating_sub(usize::from(encoded.part2_3_length));
            if active[idx] {
                remaining_active = remaining_active.saturating_sub(1);
            }
            encoded_granules.push(encoded);
        }

        let frame_data = pack_mp3_frame(profile, padding, frame_bytes, &encoded_granules);
        out.extend_from_slice(&frame_data);
    }

    out
}

/// Build a genuine MPEG-1/2/2.5 Layer III (`.mp3`) bitstream from a decoded
/// `AudioBuffer` at the requested target bitrate (kbps).
pub fn build_mp3(buffer: &AudioBuffer, bitrate_kbps: u32) -> R<Vec<u8>> {
    if buffer.frames() == 0 {
        return Err("the sound holds no frames to encode as MP3".to_string());
    }
    if bitrate_kbps == 0 {
        return Err("the MP3 bitrate must be above zero".to_string());
    }
    let profile = select_mp3_profile(buffer.sample_rate(), buffer.channels(), bitrate_kbps)?;
    let total_frames = buffer.frames() as usize;
    let scale = buffer.format().full_scale_units();
    let samples = buffer.samples();

    // Flush the 528-sample analysis + MDCT overlap delay so the full tail
    // decodes without truncation.
    const ENCODER_FLUSH_SAMPLES: usize = 528;
    let mp3_frame_count = (total_frames + ENCODER_FLUSH_SAMPLES).div_ceil(profile.frame_samples);

    // Exact Bresenham padding schedule for non-integer frame lengths (e.g. 44.1 kHz).
    let slot_factor = if profile.is_mpeg1 { 144u64 } else { 72u64 };
    let rem_per_frame = (slot_factor * u64::from(profile.bitrate_bps)) % u64::from(profile.sample_rate);
    let mut pad_acc = 0u64;
    let mut paddings = Vec::with_capacity(mp3_frame_count);
    for _ in 0..mp3_frame_count {
        pad_acc += rem_per_frame;
        if pad_acc >= u64::from(profile.sample_rate) {
            pad_acc -= u64::from(profile.sample_rate);
            paddings.push(true);
        } else {
            paddings.push(false);
        }
    }

    let workers = super::worker_count(mp3_frame_count.div_ceil(8).max(1));
    if workers <= 1 || mp3_frame_count < 16 {
        return Ok(encode_frame_range(
            &profile,
            samples,
            total_frames,
            scale,
            &paddings,
            0,
            mp3_frame_count,
        ));
    }

    let chunk = mp3_frame_count.div_ceil(workers);
    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut start = 0usize;
        while start < mp3_frame_count {
            let end = (start + chunk).min(mp3_frame_count);
            let paddings_ref = &paddings;
            handles.push(scope.spawn(move || {
                encode_frame_range(&profile, samples, total_frames, scale, paddings_ref, start, end)
            }));
            start = end;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("MP3 encoder worker finishes cleanly"))
            .collect::<Vec<_>>()
    });

    let total_len: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total_len);
    for part in parts {
        out.extend_from_slice(&part);
    }
    Ok(out)
}

/// Encode a decoded `AudioBuffer` as a genuine `.mp3` file on disk.
pub fn write_mp3(path: &Path, buffer: &AudioBuffer, bitrate_kbps: u32) -> R<()> {
    let bytes = build_mp3(buffer, bitrate_kbps)?;
    std::fs::write(path, bytes)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))
}
