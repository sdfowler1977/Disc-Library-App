//! Full ISO/IEC 14496-3 AAC-LC decoder and native MP4 Video/Audio extractor.
//!
//! Supports all 11 spectral Huffman codebooks (`HCB_1..HCB_11`), `ZERO_HCB`,
//! `NOISE_HCB` (PNS), `INTENSITY_HCB`/`INTENSITY_HCB2`, Mid-Side stereo
//! (`ms_mask_present = 1 | 2`), Temporal Noise Shaping (`TNS`), pulse data,
//! Sine and Kaiser-Bessel Derived (`KBD`) windows across `ONLY_LONG`,
//! `LONG_START`, `EIGHT_SHORT`, and `LONG_STOP` window sequences, all standard
//! sample rates (8 kHz .. 96 kHz), and `SCE`/`CPE`/`LFE`/`DSE`/`PCE`/`FIL` elements.

use super::cdda::DecodedPcm;
use crate::media_pipeline::{ac3, h264, hevc, mp4};
use std::f64::consts::PI;
use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

/// One decoded YUV420p video frame in presentation order with exact timing.
#[derive(Debug, Clone)]
pub struct DecodedMp4VideoFrame {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub pts_ms: u64,
    pub duration_ms: u64,
}

/// Complete decoded video + audio extracted natively from an MP4 container.
#[derive(Debug, Clone)]
pub struct DecodedMp4Media {
    pub width: u16,
    pub height: u16,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration_ms: u64,
    pub frames: Vec<DecodedMp4VideoFrame>,
    pub audio: Option<DecodedMp4Audio>,
}

/// Audio extracted from an MP4 container (lossless AC-3 passthrough when 48 kHz AC-3,
/// or decoded floating-point PCM for AAC-LC / non-48k AC-3).
#[derive(Debug, Clone)]
pub enum DecodedMp4Audio {
    Ac3Frames48k {
        raw_bytes: Vec<u8>,
        channels: u8,
    },
    Pcm(DecodedPcm),
}

// ---------------------------------------------------------------------------
// ISO/IEC 14496-3 Tables: Sample Rates & Scalefactor Band Offsets
// ---------------------------------------------------------------------------

const AAC_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

const SWB_1024_96: &[usize] = &[
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132,
    144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
];
const SWB_1024_64: &[usize] = &[
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144,
    160, 176, 192, 212, 236, 260, 288, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672,
    704, 736, 768, 800, 832, 1024,
];
const SWB_1024_48: &[usize] = &[
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 1024,
];
const SWB_1024_32: &[usize] = &[
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 960, 992, 1024,
];
const SWB_1024_24: &[usize] = &[
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136,
    148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652,
    704, 768, 832, 896, 960, 1024,
];
const SWB_1024_16: &[usize] = &[
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 212,
    228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772, 832,
    896, 960, 1024,
];
const SWB_1024_8: &[usize] = &[
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268,
    288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944,
    1024,
];

const SWB_128_96: &[usize] = &[0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128];
const SWB_128_48: &[usize] = &[0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];
const SWB_128_24: &[usize] = &[0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128];
const SWB_128_16: &[usize] = &[0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128];

fn swb_offsets_long(sr_idx: usize) -> &'static [usize] {
    match sr_idx {
        0 | 1 => SWB_1024_96,
        2 => SWB_1024_64,
        3 | 4 => SWB_1024_48,
        5 => SWB_1024_32,
        6 | 7 => SWB_1024_24,
        8..=10 => SWB_1024_16,
        _ => SWB_1024_8,
    }
}

fn swb_offsets_short(sr_idx: usize) -> &'static [usize] {
    match sr_idx {
        0..=2 => SWB_128_96,
        3..=5 => SWB_128_48,
        6 | 7 => SWB_128_24,
        _ => SWB_128_16,
    }
}

pub fn sample_rate_index(sr: u32) -> usize {
    AAC_SAMPLE_RATES
        .iter()
        .position(|&r| r == sr)
        .unwrap_or(3)
}

// ---------------------------------------------------------------------------
// ISO/IEC 14496-3 Huffman Codebooks (SF + HCB_1 .. HCB_11)
// ---------------------------------------------------------------------------

const SF_CODE: [u32; 121] = [
    0x3ffe8, 0x3ffe6, 0x3ffe7, 0x3ffe5, 0x7fff5, 0x7fff1, 0x7ffed, 0x7fff6, 0x7ffee, 0x7ffef,
    0x7fff0, 0x7fffc, 0x7fffd, 0x7ffff, 0x7fffe, 0x7fff7, 0x7fff8, 0x7fffb, 0x7fff9, 0x3ffe4,
    0x7fffa, 0x3ffe3, 0x1ffef, 0x1fff0, 0x0fff5, 0x1ffee, 0x0fff2, 0x0fff3, 0x0fff4, 0x0fff1,
    0x07ff6, 0x07ff7, 0x03ff9, 0x03ff5, 0x03ff7, 0x03ff3, 0x03ff6, 0x03ff2, 0x01ff7, 0x01ff5,
    0x00ff9, 0x00ff7, 0x00ff6, 0x007f9, 0x00ff4, 0x007f8, 0x003f9, 0x003f7, 0x003f5, 0x001f8,
    0x001f7, 0x000fa, 0x000f8, 0x000f6, 0x00079, 0x0003a, 0x00038, 0x0001a, 0x0000b, 0x00004,
    0x00000, 0x0000a, 0x0000c, 0x0001b, 0x00039, 0x0003b, 0x00078, 0x0007a, 0x000f7, 0x000f9,
    0x001f6, 0x001f9, 0x003f4, 0x003f6, 0x003f8, 0x007f5, 0x007f4, 0x007f6, 0x007f7, 0x00ff5,
    0x00ff8, 0x01ff4, 0x01ff6, 0x01ff8, 0x03ff8, 0x03ff4, 0x0fff0, 0x07ff4, 0x0fff6, 0x07ff5,
    0x3ffe2, 0x7ffd9, 0x7ffda, 0x7ffdb, 0x7ffdc, 0x7ffdd, 0x7ffde, 0x7ffd8, 0x7ffd2, 0x7ffd3,
    0x7ffd4, 0x7ffd5, 0x7ffd6, 0x7fff2, 0x7ffdf, 0x7ffe7, 0x7ffe8, 0x7ffe9, 0x7ffea, 0x7ffeb,
    0x7ffe6, 0x7ffe0, 0x7ffe1, 0x7ffe2, 0x7ffe3, 0x7ffe4, 0x7ffe5, 0x7ffd7, 0x7ffec, 0x7fff4,
    0x7fff3,
];

const SF_BITS: [u8; 121] = [
    18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 18, 19, 18, 17, 17,
    16, 17, 16, 16, 16, 16, 15, 15, 14, 14, 14, 14, 14, 14, 13, 13, 12, 12, 12, 11, 12, 11, 10, 10,
    10, 9, 9, 8, 8, 8, 7, 6, 6, 5, 4, 3, 1, 4, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10, 11, 11,
    11, 11, 12, 12, 13, 13, 13, 14, 14, 16, 15, 16, 15, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

const HCB_1: [(u16, u8); 81] = [(0x07f8, 11), (0x01f1, 9), (0x07fd, 11), (0x03f5, 10), (0x0068, 7), (0x03f0, 10), (0x07f7, 11), (0x01ec, 9), (0x07f5, 11), (0x03f1, 10), (0x0072, 7), (0x03f4, 10), (0x0074, 7), (0x0011, 5), (0x0076, 7), (0x01eb, 9), (0x006c, 7), (0x03f6, 10), (0x07fc, 11), (0x01e1, 9), (0x07f1, 11), (0x01f0, 9), (0x0061, 7), (0x01f6, 9), (0x07f2, 11), (0x01ea, 9), (0x07fb, 11), (0x01f2, 9), (0x0069, 7), (0x01ed, 9), (0x0077, 7), (0x0017, 5), (0x006f, 7), (0x01e6, 9), (0x0064, 7), (0x01e5, 9), (0x0067, 7), (0x0015, 5), (0x0062, 7), (0x0012, 5), (0x0000, 1), (0x0014, 5), (0x0065, 7), (0x0016, 5), (0x006d, 7), (0x01e9, 9), (0x0063, 7), (0x01e4, 9), (0x006b, 7), (0x0013, 5), (0x0071, 7), (0x01e3, 9), (0x0070, 7), (0x01f3, 9), (0x07fe, 11), (0x01e7, 9), (0x07f3, 11), (0x01ef, 9), (0x0060, 7), (0x01ee, 9), (0x07f0, 11), (0x01e2, 9), (0x07fa, 11), (0x03f3, 10), (0x006a, 7), (0x01e8, 9), (0x0075, 7), (0x0010, 5), (0x0073, 7), (0x01f4, 9), (0x006e, 7), (0x03f7, 10), (0x07f6, 11), (0x01e0, 9), (0x07f9, 11), (0x03f2, 10), (0x0066, 7), (0x01f5, 9), (0x07ff, 11), (0x01f7, 9), (0x07f4, 11)];
const HCB_2: [(u16, u8); 81] = [(0x01f3, 9), (0x006f, 7), (0x01fd, 9), (0x00eb, 8), (0x0023, 6), (0x00ea, 8), (0x01f7, 9), (0x00e8, 8), (0x01fa, 9), (0x00f2, 8), (0x002d, 6), (0x0070, 7), (0x0020, 6), (0x0006, 5), (0x002b, 6), (0x006e, 7), (0x0028, 6), (0x00e9, 8), (0x01f9, 9), (0x0066, 7), (0x00f8, 8), (0x00e7, 8), (0x001b, 6), (0x00f1, 8), (0x01f4, 9), (0x006b, 7), (0x01f5, 9), (0x00ec, 8), (0x002a, 6), (0x006c, 7), (0x002c, 6), (0x000a, 5), (0x0027, 6), (0x0067, 7), (0x001a, 6), (0x00f5, 8), (0x0024, 6), (0x0008, 5), (0x001f, 6), (0x0009, 5), (0x0000, 3), (0x0007, 5), (0x001d, 6), (0x000b, 5), (0x0030, 6), (0x00ef, 8), (0x001c, 6), (0x0064, 7), (0x001e, 6), (0x000c, 5), (0x0029, 6), (0x00f3, 8), (0x002f, 6), (0x00f0, 8), (0x01fc, 9), (0x0071, 7), (0x01f2, 9), (0x00f4, 8), (0x0021, 6), (0x00e6, 8), (0x00f7, 8), (0x0068, 7), (0x01f8, 9), (0x00ee, 8), (0x0022, 6), (0x0065, 7), (0x0031, 6), (0x0002, 4), (0x0026, 6), (0x00ed, 8), (0x0025, 6), (0x006a, 7), (0x01fb, 9), (0x0072, 7), (0x01fe, 9), (0x0069, 7), (0x002e, 6), (0x00f6, 8), (0x01ff, 9), (0x006d, 7), (0x01f6, 9)];
const HCB_3: [(u16, u8); 81] = [(0x0000, 1), (0x0009, 4), (0x00ef, 8), (0x000b, 4), (0x0019, 5), (0x00f0, 8), (0x01eb, 9), (0x01e6, 9), (0x03f2, 10), (0x000a, 4), (0x0035, 6), (0x01ef, 9), (0x0034, 6), (0x0037, 6), (0x01e9, 9), (0x01ed, 9), (0x01e7, 9), (0x03f3, 10), (0x01ee, 9), (0x03ed, 10), (0x1ffa, 13), (0x01ec, 9), (0x01f2, 9), (0x07f9, 11), (0x07f8, 11), (0x03f8, 10), (0x0ff8, 12), (0x0008, 4), (0x0038, 6), (0x03f6, 10), (0x0036, 6), (0x0075, 7), (0x03f1, 10), (0x03eb, 10), (0x03ec, 10), (0x0ff4, 12), (0x0018, 5), (0x0076, 7), (0x07f4, 11), (0x0039, 6), (0x0074, 7), (0x03ef, 10), (0x01f3, 9), (0x01f4, 9), (0x07f6, 11), (0x01e8, 9), (0x03ea, 10), (0x1ffc, 13), (0x00f2, 8), (0x01f1, 9), (0x0ffb, 12), (0x03f5, 10), (0x07f3, 11), (0x0ffc, 12), (0x00ee, 8), (0x03f7, 10), (0x7ffe, 15), (0x01f0, 9), (0x07f5, 11), (0x7ffd, 15), (0x1ffb, 13), (0x3ffa, 14), (0xffff, 16), (0x00f1, 8), (0x03f0, 10), (0x3ffc, 14), (0x01ea, 9), (0x03ee, 10), (0x3ffb, 14), (0x0ff6, 12), (0x0ffa, 12), (0x7ffc, 15), (0x07f2, 11), (0x0ff5, 12), (0xfffe, 16), (0x03f4, 10), (0x07f7, 11), (0x7ffb, 15), (0x0ff7, 12), (0x0ff9, 12), (0x7ffa, 15)];
const HCB_4: [(u16, u8); 81] = [(0x0007, 4), (0x0016, 5), (0x00f6, 8), (0x0018, 5), (0x0008, 4), (0x00ef, 8), (0x01ef, 9), (0x00f3, 8), (0x07f8, 11), (0x0019, 5), (0x0017, 5), (0x00ed, 8), (0x0015, 5), (0x0001, 4), (0x00e2, 8), (0x00f0, 8), (0x0070, 7), (0x03f0, 10), (0x01ee, 9), (0x00f1, 8), (0x07fa, 11), (0x00ee, 8), (0x00e4, 8), (0x03f2, 10), (0x07f6, 11), (0x03ef, 10), (0x07fd, 11), (0x0005, 4), (0x0014, 5), (0x00f2, 8), (0x0009, 4), (0x0004, 4), (0x00e5, 8), (0x00f4, 8), (0x00e8, 8), (0x03f4, 10), (0x0006, 4), (0x0002, 4), (0x00e7, 8), (0x0003, 4), (0x0000, 4), (0x006b, 7), (0x00e3, 8), (0x0069, 7), (0x01f3, 9), (0x00eb, 8), (0x00e6, 8), (0x03f6, 10), (0x006e, 7), (0x006a, 7), (0x01f4, 9), (0x03ec, 10), (0x01f0, 9), (0x03f9, 10), (0x00f5, 8), (0x00ec, 8), (0x07fb, 11), (0x00ea, 8), (0x006f, 7), (0x03f7, 10), (0x07f9, 11), (0x03f3, 10), (0x0fff, 12), (0x00e9, 8), (0x006d, 7), (0x03f8, 10), (0x006c, 7), (0x0068, 7), (0x01f5, 9), (0x03ee, 10), (0x01f2, 9), (0x07f4, 11), (0x07f7, 11), (0x03f1, 10), (0x0ffe, 12), (0x03ed, 10), (0x01f1, 9), (0x07f5, 11), (0x07fe, 11), (0x03f5, 10), (0x07fc, 11)];
const HCB_5: [(u16, u8); 81] = [(0x1fff, 13), (0x0ff7, 12), (0x07f4, 11), (0x07e8, 11), (0x03f1, 10), (0x07ee, 11), (0x07f9, 11), (0x0ff8, 12), (0x1ffd, 13), (0x0ffd, 12), (0x07f1, 11), (0x03e8, 10), (0x01e8, 9), (0x00f0, 8), (0x01ec, 9), (0x03ee, 10), (0x07f2, 11), (0x0ffa, 12), (0x0ff4, 12), (0x03ef, 10), (0x01f2, 9), (0x00e8, 8), (0x0070, 7), (0x00ec, 8), (0x01f0, 9), (0x03ea, 10), (0x07f3, 11), (0x07eb, 11), (0x01eb, 9), (0x00ea, 8), (0x001a, 5), (0x0008, 4), (0x0019, 5), (0x00ee, 8), (0x01ef, 9), (0x07ed, 11), (0x03f0, 10), (0x00f2, 8), (0x0073, 7), (0x000b, 4), (0x0000, 1), (0x000a, 4), (0x0071, 7), (0x00f3, 8), (0x07e9, 11), (0x07ef, 11), (0x01ee, 9), (0x00ef, 8), (0x0018, 5), (0x0009, 4), (0x001b, 5), (0x00eb, 8), (0x01e9, 9), (0x07ec, 11), (0x07f6, 11), (0x03eb, 10), (0x01f3, 9), (0x00ed, 8), (0x0072, 7), (0x00e9, 8), (0x01f1, 9), (0x03ed, 10), (0x07f7, 11), (0x0ff6, 12), (0x07f0, 11), (0x03e9, 10), (0x01ed, 9), (0x00f1, 8), (0x01ea, 9), (0x03ec, 10), (0x07f8, 11), (0x0ff9, 12), (0x1ffc, 13), (0x0ffc, 12), (0x0ff5, 12), (0x07ea, 11), (0x03f3, 10), (0x03f2, 10), (0x07f5, 11), (0x0ffb, 12), (0x1ffe, 13)];
const HCB_6: [(u16, u8); 81] = [(0x07fe, 11), (0x03fd, 10), (0x01f1, 9), (0x01eb, 9), (0x01f4, 9), (0x01ea, 9), (0x01f0, 9), (0x03fc, 10), (0x07fd, 11), (0x03f6, 10), (0x01e5, 9), (0x00ea, 8), (0x006c, 7), (0x0071, 7), (0x0068, 7), (0x00f0, 8), (0x01e6, 9), (0x03f7, 10), (0x01f3, 9), (0x00ef, 8), (0x0032, 6), (0x0027, 6), (0x0028, 6), (0x0026, 6), (0x0031, 6), (0x00eb, 8), (0x01f7, 9), (0x01e8, 9), (0x006f, 7), (0x002e, 6), (0x0008, 4), (0x0004, 4), (0x0006, 4), (0x0029, 6), (0x006b, 7), (0x01ee, 9), (0x01ef, 9), (0x0072, 7), (0x002d, 6), (0x0002, 4), (0x0000, 4), (0x0003, 4), (0x002f, 6), (0x0073, 7), (0x01fa, 9), (0x01e7, 9), (0x006e, 7), (0x002b, 6), (0x0007, 4), (0x0001, 4), (0x0005, 4), (0x002c, 6), (0x006d, 7), (0x01ec, 9), (0x01f9, 9), (0x00ee, 8), (0x0030, 6), (0x0024, 6), (0x002a, 6), (0x0025, 6), (0x0033, 6), (0x00ec, 8), (0x01f2, 9), (0x03f8, 10), (0x01e4, 9), (0x00ed, 8), (0x006a, 7), (0x0070, 7), (0x0069, 7), (0x0074, 7), (0x00f1, 8), (0x03fa, 10), (0x07ff, 11), (0x03f9, 10), (0x01f6, 9), (0x01ed, 9), (0x01f8, 9), (0x01e9, 9), (0x01f5, 9), (0x03fb, 10), (0x07fc, 11)];
const HCB_7: [(u16, u8); 64] = [(0x0000, 1), (0x0005, 3), (0x0037, 6), (0x0074, 7), (0x00f2, 8), (0x01eb, 9), (0x03ed, 10), (0x07f7, 11), (0x0004, 3), (0x000c, 4), (0x0035, 6), (0x0071, 7), (0x00ec, 8), (0x00ee, 8), (0x01ee, 9), (0x01f5, 9), (0x0036, 6), (0x0034, 6), (0x0072, 7), (0x00ea, 8), (0x00f1, 8), (0x01e9, 9), (0x01f3, 9), (0x03f5, 10), (0x0073, 7), (0x0070, 7), (0x00eb, 8), (0x00f0, 8), (0x01f1, 9), (0x01f0, 9), (0x03ec, 10), (0x03fa, 10), (0x00f3, 8), (0x00ed, 8), (0x01e8, 9), (0x01ef, 9), (0x03ef, 10), (0x03f1, 10), (0x03f9, 10), (0x07fb, 11), (0x01ed, 9), (0x00ef, 8), (0x01ea, 9), (0x01f2, 9), (0x03f3, 10), (0x03f8, 10), (0x07f9, 11), (0x07fc, 11), (0x03ee, 10), (0x01ec, 9), (0x01f4, 9), (0x03f4, 10), (0x03f7, 10), (0x07f8, 11), (0x0ffd, 12), (0x0ffe, 12), (0x07f6, 11), (0x03f0, 10), (0x03f2, 10), (0x03f6, 10), (0x07fa, 11), (0x07fd, 11), (0x0ffc, 12), (0x0fff, 12)];
const HCB_8: [(u16, u8); 64] = [(0x000e, 5), (0x0005, 4), (0x0010, 5), (0x0030, 6), (0x006f, 7), (0x00f1, 8), (0x01fa, 9), (0x03fe, 10), (0x0003, 4), (0x0000, 3), (0x0004, 4), (0x0012, 5), (0x002c, 6), (0x006a, 7), (0x0075, 7), (0x00f8, 8), (0x000f, 5), (0x0002, 4), (0x0006, 4), (0x0014, 5), (0x002e, 6), (0x0069, 7), (0x0072, 7), (0x00f5, 8), (0x002f, 6), (0x0011, 5), (0x0013, 5), (0x002a, 6), (0x0032, 6), (0x006c, 7), (0x00ec, 8), (0x00fa, 8), (0x0071, 7), (0x002b, 6), (0x002d, 6), (0x0031, 6), (0x006d, 7), (0x0070, 7), (0x00f2, 8), (0x01f9, 9), (0x00ef, 8), (0x0068, 7), (0x0033, 6), (0x006b, 7), (0x006e, 7), (0x00ee, 8), (0x00f9, 8), (0x03fc, 10), (0x01f8, 9), (0x0074, 7), (0x0073, 7), (0x00ed, 8), (0x00f0, 8), (0x00f6, 8), (0x01f6, 9), (0x01fd, 9), (0x03fd, 10), (0x00f3, 8), (0x00f4, 8), (0x00f7, 8), (0x01f7, 9), (0x01fb, 9), (0x01fc, 9), (0x03ff, 10)];
const HCB_9: [(u16, u8); 169] = [(0x0000, 1), (0x0005, 3), (0x0037, 6), (0x00e7, 8), (0x01de, 9), (0x03ce, 10), (0x03d9, 10), (0x07c8, 11), (0x07cd, 11), (0x0fc8, 12), (0x0fdd, 12), (0x1fe4, 13), (0x1fec, 13), (0x0004, 3), (0x000c, 4), (0x0035, 6), (0x0072, 7), (0x00ea, 8), (0x00ed, 8), (0x01e2, 9), (0x03d1, 10), (0x03d3, 10), (0x03e0, 10), (0x07d8, 11), (0x0fcf, 12), (0x0fd5, 12), (0x0036, 6), (0x0034, 6), (0x0071, 7), (0x00e8, 8), (0x00ec, 8), (0x01e1, 9), (0x03cf, 10), (0x03dd, 10), (0x03db, 10), (0x07d0, 11), (0x0fc7, 12), (0x0fd4, 12), (0x0fe4, 12), (0x00e6, 8), (0x0070, 7), (0x00e9, 8), (0x01dd, 9), (0x01e3, 9), (0x03d2, 10), (0x03dc, 10), (0x07cc, 11), (0x07ca, 11), (0x07de, 11), (0x0fd8, 12), (0x0fea, 12), (0x1fdb, 13), (0x01df, 9), (0x00eb, 8), (0x01dc, 9), (0x01e6, 9), (0x03d5, 10), (0x03de, 10), (0x07cb, 11), (0x07dd, 11), (0x07dc, 11), (0x0fcd, 12), (0x0fe2, 12), (0x0fe7, 12), (0x1fe1, 13), (0x03d0, 10), (0x01e0, 9), (0x01e4, 9), (0x03d6, 10), (0x07c5, 11), (0x07d1, 11), (0x07db, 11), (0x0fd2, 12), (0x07e0, 11), (0x0fd9, 12), (0x0feb, 12), (0x1fe3, 13), (0x1fe9, 13), (0x07c4, 11), (0x01e5, 9), (0x03d7, 10), (0x07c6, 11), (0x07cf, 11), (0x07da, 11), (0x0fcb, 12), (0x0fda, 12), (0x0fe3, 12), (0x0fe9, 12), (0x1fe6, 13), (0x1ff3, 13), (0x1ff7, 13), (0x07d3, 11), (0x03d8, 10), (0x03e1, 10), (0x07d4, 11), (0x07d9, 11), (0x0fd3, 12), (0x0fde, 12), (0x1fdd, 13), (0x1fd9, 13), (0x1fe2, 13), (0x1fea, 13), (0x1ff1, 13), (0x1ff6, 13), (0x07d2, 11), (0x03d4, 10), (0x03da, 10), (0x07c7, 11), (0x07d7, 11), (0x07e2, 11), (0x0fce, 12), (0x0fdb, 12), (0x1fd8, 13), (0x1fee, 13), (0x3ff0, 14), (0x1ff4, 13), (0x3ff2, 14), (0x07e1, 11), (0x03df, 10), (0x07c9, 11), (0x07d6, 11), (0x0fca, 12), (0x0fd0, 12), (0x0fe5, 12), (0x0fe6, 12), (0x1feb, 13), (0x1fef, 13), (0x3ff3, 14), (0x3ff4, 14), (0x3ff5, 14), (0x0fe0, 12), (0x07ce, 11), (0x07d5, 11), (0x0fc6, 12), (0x0fd1, 12), (0x0fe1, 12), (0x1fe0, 13), (0x1fe8, 13), (0x1ff0, 13), (0x3ff1, 14), (0x3ff8, 14), (0x3ff6, 14), (0x7ffc, 15), (0x0fe8, 12), (0x07df, 11), (0x0fc9, 12), (0x0fd7, 12), (0x0fdc, 12), (0x1fdc, 13), (0x1fdf, 13), (0x1fed, 13), (0x1ff5, 13), (0x3ff9, 14), (0x3ffb, 14), (0x7ffd, 15), (0x7ffe, 15), (0x1fe7, 13), (0x0fcc, 12), (0x0fd6, 12), (0x0fdf, 12), (0x1fde, 13), (0x1fda, 13), (0x1fe5, 13), (0x1ff2, 13), (0x3ffa, 14), (0x3ff7, 14), (0x3ffc, 14), (0x3ffd, 14), (0x7fff, 15)];
const HCB_10: [(u16, u8); 169] = [(0x0022, 6), (0x0008, 5), (0x001d, 6), (0x0026, 6), (0x005f, 7), (0x00d3, 8), (0x01cf, 9), (0x03d0, 10), (0x03d7, 10), (0x03ed, 10), (0x07f0, 11), (0x07f6, 11), (0x0ffd, 12), (0x0007, 5), (0x0000, 4), (0x0001, 4), (0x0009, 5), (0x0020, 6), (0x0054, 7), (0x0060, 7), (0x00d5, 8), (0x00dc, 8), (0x01d4, 9), (0x03cd, 10), (0x03de, 10), (0x07e7, 11), (0x001c, 6), (0x0002, 4), (0x0006, 5), (0x000c, 5), (0x001e, 6), (0x0028, 6), (0x005b, 7), (0x00cd, 8), (0x00d9, 8), (0x01ce, 9), (0x01dc, 9), (0x03d9, 10), (0x03f1, 10), (0x0025, 6), (0x000b, 5), (0x000a, 5), (0x000d, 5), (0x0024, 6), (0x0057, 7), (0x0061, 7), (0x00cc, 8), (0x00dd, 8), (0x01cc, 9), (0x01de, 9), (0x03d3, 10), (0x03e7, 10), (0x005d, 7), (0x0021, 6), (0x001f, 6), (0x0023, 6), (0x0027, 6), (0x0059, 7), (0x0064, 7), (0x00d8, 8), (0x00df, 8), (0x01d2, 9), (0x01e2, 9), (0x03dd, 10), (0x03ee, 10), (0x00d1, 8), (0x0055, 7), (0x0029, 6), (0x0056, 7), (0x0058, 7), (0x0062, 7), (0x00ce, 8), (0x00e0, 8), (0x00e2, 8), (0x01da, 9), (0x03d4, 10), (0x03e3, 10), (0x07eb, 11), (0x01c9, 9), (0x005e, 7), (0x005a, 7), (0x005c, 7), (0x0063, 7), (0x00ca, 8), (0x00da, 8), (0x01c7, 9), (0x01ca, 9), (0x01e0, 9), (0x03db, 10), (0x03e8, 10), (0x07ec, 11), (0x01e3, 9), (0x00d2, 8), (0x00cb, 8), (0x00d0, 8), (0x00d7, 8), (0x00db, 8), (0x01c6, 9), (0x01d5, 9), (0x01d8, 9), (0x03ca, 10), (0x03da, 10), (0x07ea, 11), (0x07f1, 11), (0x01e1, 9), (0x00d4, 8), (0x00cf, 8), (0x00d6, 8), (0x00de, 8), (0x00e1, 8), (0x01d0, 9), (0x01d6, 9), (0x03d1, 10), (0x03d5, 10), (0x03f2, 10), (0x07ee, 11), (0x07fb, 11), (0x03e9, 10), (0x01cd, 9), (0x01c8, 9), (0x01cb, 9), (0x01d1, 9), (0x01d7, 9), (0x01df, 9), (0x03cf, 10), (0x03e0, 10), (0x03ef, 10), (0x07e6, 11), (0x07f8, 11), (0x0ffa, 12), (0x03eb, 10), (0x01dd, 9), (0x01d3, 9), (0x01d9, 9), (0x01db, 9), (0x03d2, 10), (0x03cc, 10), (0x03dc, 10), (0x03ea, 10), (0x07ed, 11), (0x07f3, 11), (0x07f9, 11), (0x0ff9, 12), (0x07f2, 11), (0x03ce, 10), (0x01e4, 9), (0x03cb, 10), (0x03d8, 10), (0x03d6, 10), (0x03e2, 10), (0x03e5, 10), (0x07e8, 11), (0x07f4, 11), (0x07f5, 11), (0x07f7, 11), (0x0ffb, 12), (0x07fa, 11), (0x03ec, 10), (0x03df, 10), (0x03e1, 10), (0x03e4, 10), (0x03e6, 10), (0x03f0, 10), (0x07e9, 11), (0x07ef, 11), (0x0ff8, 12), (0x0ffe, 12), (0x0ffc, 12), (0x0fff, 12)];

const CB11_CODE: [u16; 289] = [
    0x000, 0x006, 0x019, 0x03d, 0x09c, 0x0c6, 0x1a7, 0x390, 0x3c2, 0x3df, 0x7e6, 0x7f3, 0xffb,
    0x7ec, 0xffa, 0xffe, 0x38e, 0x005, 0x001, 0x008, 0x014, 0x037, 0x042, 0x092, 0x0af, 0x191,
    0x1a5, 0x1b5, 0x39e, 0x3c0, 0x3a2, 0x3cd, 0x7d6, 0x0ae, 0x017, 0x007, 0x009, 0x018, 0x039,
    0x040, 0x08e, 0x0a3, 0x0b8, 0x199, 0x1ac, 0x1c1, 0x3b1, 0x396, 0x3be, 0x3ca, 0x09d, 0x03c,
    0x015, 0x016, 0x01a, 0x03b, 0x044, 0x091, 0x0a5, 0x0be, 0x196, 0x1ae, 0x1b9, 0x3a1, 0x391,
    0x3a5, 0x3d5, 0x094, 0x09a, 0x036, 0x038, 0x03a, 0x041, 0x08c, 0x09b, 0x0b0, 0x0c3, 0x19e,
    0x1ab, 0x1bc, 0x39f, 0x38f, 0x3a9, 0x3cf, 0x093, 0x0bf, 0x03e, 0x03f, 0x043, 0x045, 0x09e,
    0x0a7, 0x0b9, 0x194, 0x1a2, 0x1ba, 0x1c3, 0x3a6, 0x3a7, 0x3bb, 0x3d4, 0x09f, 0x1a0, 0x08f,
    0x08d, 0x090, 0x098, 0x0a6, 0x0b6, 0x0c4, 0x19f, 0x1af, 0x1bf, 0x399, 0x3bf, 0x3b4, 0x3c9,
    0x3e7, 0x0a8, 0x1b6, 0x0ab, 0x0a4, 0x0aa, 0x0b2, 0x0c2, 0x0c5, 0x198, 0x1a4, 0x1b8, 0x38c,
    0x3a4, 0x3c4, 0x3c6, 0x3dd, 0x3e8, 0x0ad, 0x3af, 0x192, 0x0bd, 0x0bc, 0x18e, 0x197, 0x19a,
    0x1a3, 0x1b1, 0x38d, 0x398, 0x3b7, 0x3d3, 0x3d1, 0x3db, 0x7dd, 0x0b4, 0x3de, 0x1a9, 0x19b,
    0x19c, 0x1a1, 0x1aa, 0x1ad, 0x1b3, 0x38b, 0x3b2, 0x3b8, 0x3ce, 0x3e1, 0x3e0, 0x7d2, 0x7e5,
    0x0b7, 0x7e3, 0x1bb, 0x1a8, 0x1a6, 0x1b0, 0x1b2, 0x1b7, 0x39b, 0x39a, 0x3ba, 0x3b5, 0x3d6,
    0x7d7, 0x3e4, 0x7d8, 0x7ea, 0x0ba, 0x7e8, 0x3a0, 0x1bd, 0x1b4, 0x38a, 0x1c4, 0x392, 0x3aa,
    0x3b0, 0x3bc, 0x3d7, 0x7d4, 0x7dc, 0x7db, 0x7d5, 0x7f0, 0x0c1, 0x7fb, 0x3c8, 0x3a3, 0x395,
    0x39d, 0x3ac, 0x3ae, 0x3c5, 0x3d8, 0x3e2, 0x3e6, 0x7e4, 0x7e7, 0x7e0, 0x7e9, 0x7f7, 0x190,
    0x7f2, 0x393, 0x1be, 0x1c0, 0x394, 0x397, 0x3ad, 0x3c3, 0x3c1, 0x3d2, 0x7da, 0x7d9, 0x7df,
    0x7eb, 0x7f4, 0x7fa, 0x195, 0x7f8, 0x3bd, 0x39c, 0x3ab, 0x3a8, 0x3b3, 0x3b9, 0x3d0, 0x3e3,
    0x3e5, 0x7e2, 0x7de, 0x7ed, 0x7f1, 0x7f9, 0x7fc, 0x193, 0xffd, 0x3dc, 0x3b6, 0x3c7, 0x3cc,
    0x3cb, 0x3d9, 0x3da, 0x7d3, 0x7e1, 0x7ee, 0x7ef, 0x7f5, 0x7f6, 0xffc, 0xfff, 0x19d, 0x1c2,
    0x0b5, 0x0a1, 0x096, 0x097, 0x095, 0x099, 0x0a0, 0x0a2, 0x0ac, 0x0a9, 0x0b1, 0x0b3, 0x0bb,
    0x0c0, 0x18f, 0x004,
];

const CB11_BITS: [u8; 289] = [
    4, 5, 6, 7, 8, 8, 9, 10, 10, 10, 11, 11, 12, 11, 12, 12, 10, 5, 4, 5, 6, 7, 7, 8, 8, 9, 9, 9,
    10, 10, 10, 10, 11, 8, 6, 5, 5, 6, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 8, 7, 6, 6, 6, 7, 7,
    8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 8, 8, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 8, 8,
    7, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 9, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 10, 10,
    10, 10, 10, 8, 9, 8, 8, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 10, 10, 8, 10, 9, 8, 8, 9, 9, 9,
    9, 9, 10, 10, 10, 10, 10, 10, 11, 8, 10, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11,
    8, 11, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 10, 11, 11, 8, 11, 10, 9, 9, 10, 9, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 11, 8, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    11, 9, 11, 10, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 9, 11, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 9, 12, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,
    11, 12, 12, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 5,
];

struct HuffTree(Vec<[i32; 2]>);

impl HuffTree {
    fn from_pairs(pairs: &[(u16, u8)]) -> Self {
        let mut nodes = vec![[0i32; 2]];
        for (sym, &(code, width)) in pairs.iter().enumerate() {
            let mut at = 0usize;
            for shift in (0..width).rev() {
                let side = ((code >> shift) & 1) as usize;
                if shift == 0 {
                    nodes[at][side] = -(sym as i32) - 1;
                } else {
                    if nodes[at][side] == 0 {
                        nodes[at][side] = nodes.len() as i32;
                        nodes.push([0; 2]);
                    }
                    at = nodes[at][side] as usize;
                }
            }
        }
        Self(nodes)
    }

    fn from_separate<T: Copy + Into<u32>>(codes: &[T], widths: &[u8]) -> Self {
        let mut nodes = vec![[0i32; 2]];
        for (sym, (&code, &width)) in codes.iter().zip(widths).enumerate() {
            let c: u32 = code.into();
            let mut at = 0usize;
            for shift in (0..width).rev() {
                let side = ((c >> shift) & 1) as usize;
                if shift == 0 {
                    nodes[at][side] = -(sym as i32) - 1;
                } else {
                    if nodes[at][side] == 0 {
                        nodes[at][side] = nodes.len() as i32;
                        nodes.push([0; 2]);
                    }
                    at = nodes[at][side] as usize;
                }
            }
        }
        Self(nodes)
    }
}

struct AacTrees {
    sf: HuffTree,
    hcb: [HuffTree; 11],
}

fn aac_trees() -> &'static AacTrees {
    static TREES: OnceLock<AacTrees> = OnceLock::new();
    TREES.get_or_init(|| AacTrees {
        sf: HuffTree::from_separate(&SF_CODE, &SF_BITS),
        hcb: [
            HuffTree::from_pairs(&HCB_1),
            HuffTree::from_pairs(&HCB_2),
            HuffTree::from_pairs(&HCB_3),
            HuffTree::from_pairs(&HCB_4),
            HuffTree::from_pairs(&HCB_5),
            HuffTree::from_pairs(&HCB_6),
            HuffTree::from_pairs(&HCB_7),
            HuffTree::from_pairs(&HCB_8),
            HuffTree::from_pairs(&HCB_9),
            HuffTree::from_pairs(&HCB_10),
            HuffTree::from_separate(&CB11_CODE, &CB11_BITS),
        ],
    })
}

// ---------------------------------------------------------------------------
// Bitstream reader & Ics / TNS / Windowing state
// ---------------------------------------------------------------------------

struct Bits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    #[inline]
    fn take(&mut self, width: usize) -> Result<u32, String> {
        let mut val = 0u32;
        for _ in 0..width {
            let b = *self
                .bytes
                .get(self.bit >> 3)
                .ok_or("Truncated AAC access unit")?;
            val = (val << 1) | u32::from((b >> (7 - (self.bit & 7))) & 1);
            self.bit += 1;
        }
        Ok(val)
    }

    fn byte_align(&mut self) {
        let rem = self.bit & 7;
        if rem != 0 {
            self.bit += 8 - rem;
        }
    }

    fn symbol(&mut self, tree: &HuffTree) -> Result<usize, String> {
        let mut at = 0usize;
        loop {
            let bit = self.take(1)? as usize;
            match tree.0[at][bit] {
                0 => return Err("Invalid AAC Huffman codeword".to_owned()),
                leaf if leaf < 0 => return Ok((-leaf - 1) as usize),
                next => at = next as usize,
            }
        }
    }

    fn skip_fill(&mut self) -> Result<(), String> {
        let mut count = self.take(4)? as usize;
        if count == 15 {
            let extra = self.take(8)? as usize;
            count = count + extra - 1;
        }
        for _ in 0..count {
            self.take(8)?;
        }
        Ok(())
    }

    fn skip_dse(&mut self) -> Result<(), String> {
        let _tag = self.take(4)?;
        let align = self.take(1)?;
        let mut count = self.take(8)? as usize;
        if count == 255 {
            count += self.take(8)? as usize;
        }
        if align != 0 {
            self.byte_align();
        }
        for _ in 0..count {
            self.take(8)?;
        }
        Ok(())
    }

    fn skip_pce(&mut self) -> Result<(), String> {
        let _inst = self.take(4)?;
        let _obj = self.take(2)?;
        let _sr = self.take(4)?;
        let n_front = self.take(4)? as usize;
        let n_side = self.take(4)? as usize;
        let n_back = self.take(4)? as usize;
        let n_lfe = self.take(2)? as usize;
        let n_assoc = self.take(3)? as usize;
        let n_cc = self.take(4)? as usize;
        if self.take(1)? != 0 {
            self.take(4)?;
        }
        if self.take(1)? != 0 {
            self.take(4)?;
        }
        if self.take(1)? != 0 {
            self.take(3)?;
        }
        for _ in 0..(n_front + n_side + n_back) {
            self.take(5)?;
        }
        for _ in 0..n_lfe {
            self.take(4)?;
        }
        for _ in 0..n_assoc {
            self.take(4)?;
        }
        for _ in 0..n_cc {
            self.take(5)?;
        }
        self.byte_align();
        let comment_bytes = self.take(8)? as usize;
        for _ in 0..comment_bytes {
            self.take(8)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct IcsInfo {
    window_sequence: u8,
    window_shape: u8,
    max_sfb: usize,
    num_windows: usize,
    num_window_groups: usize,
    window_group_length: [usize; 8],
}

impl IcsInfo {
    fn parse(br: &mut Bits<'_>, sr_idx: usize) -> Result<Self, String> {
        let reserved = br.take(1)?;
        if reserved != 0 {
            return Err("Non-zero AAC ICS reserved bit".to_owned());
        }
        let window_sequence = br.take(2)? as u8;
        let window_shape = br.take(1)? as u8;
        if window_sequence == 2 {
            // EIGHT_SHORT_SEQUENCE
            let max_sfb = br.take(4)? as usize;
            let max_allowed = swb_offsets_short(sr_idx).len() - 1;
            if max_sfb > max_allowed {
                return Err(format!("AAC short max_sfb {max_sfb} exceeds {max_allowed}"));
            }
            let grouping = br.take(7)? as u8;
            let mut num_groups = 1usize;
            let mut lengths = [0usize; 8];
            lengths[0] = 1;
            for i in 0..7 {
                if (grouping & (1 << (6 - i))) != 0 {
                    lengths[num_groups - 1] += 1;
                } else {
                    num_groups += 1;
                    lengths[num_groups - 1] = 1;
                }
            }
            Ok(Self {
                window_sequence,
                window_shape,
                max_sfb,
                num_windows: 8,
                num_window_groups: num_groups,
                window_group_length: lengths,
            })
        } else {
            let max_sfb = br.take(6)? as usize;
            let max_allowed = swb_offsets_long(sr_idx).len() - 1;
            if max_sfb > max_allowed {
                return Err(format!("AAC long max_sfb {max_sfb} exceeds {max_allowed}"));
            }
            if br.take(1)? != 0 {
                return Err("AAC-Main predictor unsupported in AAC-LC".to_owned());
            }
            let mut lengths = [0usize; 8];
            lengths[0] = 1;
            Ok(Self {
                window_sequence,
                window_shape,
                max_sfb,
                num_windows: 1,
                num_window_groups: 1,
                window_group_length: lengths,
            })
        }
    }
}

#[derive(Clone)]
struct TnsFilter {
    length: usize,
    order: usize,
    direction: u8,
    lpc: [f64; 13], // a[1..=order]
}

struct DecodedChannel {
    info: IcsInfo,
    sfb_cb: [[u8; 64]; 8],
    is_scale: [[f64; 64]; 8],
    spec: [f64; 1024],
    tns: Vec<Vec<TnsFilter>>,
}

fn tns_max_bands(sr_idx: usize, is_short: bool) -> usize {
    if is_short {
        match sr_idx {
            0..=2 => 9,
            3 | 4 => 14,
            5 => 14,
            _ => 15,
        }
    } else {
        match sr_idx {
            0 | 1 => 31,
            2 => 34,
            3 => 40,
            4 => 42,
            5 => 51,
            6 | 7 => 46,
            8..=10 => 42,
            _ => 39,
        }
    }
}

fn decode_ics(
    br: &mut Bits<'_>,
    sr_idx: usize,
    shared_info: Option<IcsInfo>,
    rng_state: &mut u32,
) -> Result<DecodedChannel, String> {
    let trees = aac_trees();
    let global_gain = br.take(8)? as i32;
    let info = match shared_info {
        Some(i) => i,
        None => IcsInfo::parse(br, sr_idx)?,
    };

    // 1. Section data
    let is_short = info.window_sequence == 2;
    let (sect_bits, sect_esc) = if is_short { (3usize, 7usize) } else { (5usize, 31usize) };
    let mut sfb_cb = [[0u8; 64]; 8];
    for g in 0..info.num_window_groups {
        let mut k = 0usize;
        while k < info.max_sfb {
            let cb = br.take(4)? as u8;
            if cb == 12 {
                return Err("Reserved AAC codebook 12".to_owned());
            }
            let mut slen = 0usize;
            loop {
                let inc = br.take(sect_bits)? as usize;
                slen += inc;
                if k + slen > info.max_sfb {
                    return Err("AAC section length exceeds max_sfb".to_owned());
                }
                if inc != sect_esc {
                    break;
                }
            }
            if slen == 0 {
                return Err("Zero-length AAC section".to_owned());
            }
            for item in &mut sfb_cb[g][k..k + slen] {
                *item = cb;
            }
            k += slen;
        }
    }

    // 2. Scale factor data
    let mut sf = global_gain;
    let mut is_pos = 0i32;
    let mut noise_energy = global_gain - 90;
    let mut noise_pcm = true;
    let mut sf_val = [[0.0f64; 64]; 8];
    let mut is_scale = [[0.0f64; 64]; 8];

    for g in 0..info.num_window_groups {
        for sfb in 0..info.max_sfb {
            match sfb_cb[g][sfb] {
                0 => {}
                1..=11 => {
                    sf += trees_sym(br, &trees.sf)? as i32 - 60;
                    if !(0..=255).contains(&sf) {
                        return Err(format!("AAC scalefactor out of range: {sf}"));
                    }
                    sf_val[g][sfb] = 2.0f64.powf(f64::from(sf - 100) * 0.25);
                }
                13 => {
                    if noise_pcm {
                        noise_pcm = false;
                        noise_energy += br.take(9)? as i32 - 256;
                    } else {
                        noise_energy += trees_sym(br, &trees.sf)? as i32 - 60;
                    }
                    sf_val[g][sfb] = 2.0f64.powf(f64::from(noise_energy) * 0.25);
                }
                14 | 15 => {
                    is_pos += trees_sym(br, &trees.sf)? as i32 - 60;
                    is_scale[g][sfb] = 0.5f64.powf(f64::from(is_pos) * 0.25);
                }
                _ => {}
            }
        }
    }

    // 3. Pulse data
    let mut pulses: Vec<(usize, i32)> = Vec::new();
    if br.take(1)? != 0 {
        if is_short {
            return Err("Pulse data is invalid in AAC short blocks".to_owned());
        }
        let n_pulse = br.take(2)? as usize;
        let start_sfb = br.take(6)? as usize;
        let offsets = swb_offsets_long(sr_idx);
        let mut k = *offsets.get(start_sfb).ok_or("Pulse start_sfb out of range")?;
        for _ in 0..=n_pulse {
            k += br.take(5)? as usize;
            let amp = br.take(4)? as i32;
            if k >= 1024 {
                return Err("AAC pulse position exceeds 1024".to_owned());
            }
            pulses.push((k, amp));
        }
    }

    // 4. TNS data
    let mut tns = vec![Vec::new(); info.num_windows];
    if br.take(1)? != 0 {
        let (n_filt_bits, len_bits, order_bits) = if is_short { (1, 4, 3) } else { (2, 6, 5) };
        for w_filters in tns.iter_mut().take(info.num_windows) {
            let n_filt = br.take(n_filt_bits)? as usize;
            let coef_res = if n_filt > 0 { br.take(1)? as usize } else { 0 };
            for _ in 0..n_filt {
                let length = br.take(len_bits)? as usize;
                let order = br.take(order_bits)? as usize;
                if order > 12 {
                    return Err(format!("AAC-LC TNS order {order} exceeds maximum 12"));
                }
                if order > 0 {
                    let direction = br.take(1)? as u8;
                    let compress = br.take(1)? as usize;
                    let bits = 3 + coef_res - compress;
                    let iqfac = ((1 << (3 + coef_res - 1)) as f64) - 0.5;
                    let iqfac_m = ((1 << (3 + coef_res - 1)) as f64) + 0.5;
                    let shift = 1i32 << (bits - 1);
                    let mut rc = [0.0f64; 13];
                    for r in rc.iter_mut().take(order) {
                        let raw = br.take(bits)? as i32;
                        let signed = if raw >= shift { raw - (shift << 1) } else { raw };
                        let fac = if signed >= 0 { iqfac } else { iqfac_m };
                        *r = ((signed as f64) * (PI / 2.0) / fac).sin();
                    }
                    // Convert reflection coefficients rc[0..order] to LPC a[1..=order]
                    let mut a = [0.0f64; 13];
                    let mut b = [0.0f64; 13];
                    a[0] = 1.0;
                    for m in 1..=order {
                        a[m] = rc[m - 1];
                        for i in 1..m {
                            b[i] = a[i] + rc[m - 1] * a[m - i];
                        }
                        a[1..m].copy_from_slice(&b[1..m]);
                    }
                    w_filters.push(TnsFilter {
                        length,
                        order,
                        direction,
                        lpc: a,
                    });
                }
            }
        }
    }

    // 5. Gain control (SSR only, must be 0 in AAC-LC)
    if br.take(1)? != 0 {
        return Err("SSR gain control unsupported in AAC-LC".to_owned());
    }

    // 6. Spectral data
    let mut quant = [0i32; 1024];
    let mut spec = [0.0f64; 1024];
    let swb = if is_short {
        swb_offsets_short(sr_idx)
    } else {
        swb_offsets_long(sr_idx)
    };

    let mut win_base = 0usize;
    for g in 0..info.num_window_groups {
        let g_len = info.window_group_length[g];
        for sfb in 0..info.max_sfb {
            let cb = sfb_cb[g][sfb];
            let s_start = swb[sfb];
            let s_end = swb[sfb + 1];
            for w in 0..g_len {
                let base = (win_base + w) * 128;
                let range_start = if is_short { base + s_start } else { s_start };
                let range_end = if is_short { base + s_end } else { s_end };
                match cb {
                    0 | 14 | 15 => {}
                    13 => {
                        // Perceptual Noise Substitution (PNS)
                        let mut energy = 0.0f64;
                        for slot in &mut spec[range_start..range_end] {
                            *rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
                            let r = (*rng_state as i32) as f64;
                            *slot = r;
                            energy += r * r;
                        }
                        let scale = if energy > 0.0 {
                            sf_val[g][sfb] / energy.sqrt()
                        } else {
                            0.0
                        };
                        for slot in &mut spec[range_start..range_end] {
                            *slot *= scale;
                        }
                    }
                    1 | 2 => {
                        let tree = &trees.hcb[usize::from(cb - 1)];
                        for chunk in quant[range_start..range_end].chunks_exact_mut(4) {
                            let idx = br.symbol(tree)? as i32;
                            chunk[0] = (idx / 27) - 1;
                            chunk[1] = ((idx / 9) % 3) - 1;
                            chunk[2] = ((idx / 3) % 3) - 1;
                            chunk[3] = (idx % 3) - 1;
                        }
                    }
                    3 | 4 => {
                        let tree = &trees.hcb[usize::from(cb - 1)];
                        for chunk in quant[range_start..range_end].chunks_exact_mut(4) {
                            let idx = br.symbol(tree)? as i32;
                            let mut vals = [
                                idx / 27,
                                (idx / 9) % 3,
                                (idx / 3) % 3,
                                idx % 3,
                            ];
                            for v in &mut vals {
                                if *v != 0 && br.take(1)? != 0 {
                                    *v = -*v;
                                }
                            }
                            chunk.copy_from_slice(&vals);
                        }
                    }
                    5 | 6 => {
                        let tree = &trees.hcb[usize::from(cb - 1)];
                        for chunk in quant[range_start..range_end].chunks_exact_mut(2) {
                            let idx = br.symbol(tree)? as i32;
                            chunk[0] = (idx / 9) - 4;
                            chunk[1] = (idx % 9) - 4;
                        }
                    }
                    7..=10 => {
                        let tree = &trees.hcb[usize::from(cb - 1)];
                        let dim = if cb <= 8 { 8i32 } else { 13i32 };
                        for chunk in quant[range_start..range_end].chunks_exact_mut(2) {
                            let idx = br.symbol(tree)? as i32;
                            let mut vals = [idx / dim, idx % dim];
                            for v in &mut vals {
                                if *v != 0 && br.take(1)? != 0 {
                                    *v = -*v;
                                }
                            }
                            chunk.copy_from_slice(&vals);
                        }
                    }
                    11 => {
                        let tree = &trees.hcb[10];
                        for chunk in quant[range_start..range_end].chunks_exact_mut(2) {
                            let idx = br.symbol(tree)?;
                            let mut vals = [(idx / 17) as i32, (idx % 17) as i32];
                            let signs = [
                                vals[0] != 0 && br.take(1)? != 0,
                                vals[1] != 0 && br.take(1)? != 0,
                            ];
                            for k in 0..2 {
                                if vals[k] == 16 {
                                    let mut w_esc = 4usize;
                                    while br.take(1)? != 0 {
                                        w_esc += 1;
                                        if w_esc > 15 {
                                            return Err("AAC escape overflow".to_owned());
                                        }
                                    }
                                    vals[k] = ((1u32 << w_esc) + br.take(w_esc)?) as i32;
                                }
                                if signs[k] {
                                    vals[k] = -vals[k];
                                }
                            }
                            chunk.copy_from_slice(&vals);
                        }
                    }
                    _ => {}
                }
            }
        }
        win_base += g_len;
    }

    // Apply pulse offsets before inverse quantization
    for (k, amp) in pulses {
        if quant[k] >= 0 {
            quant[k] += amp;
        } else {
            quant[k] -= amp;
        }
    }

    // Inverse quantize non-PNS bands
    win_base = 0;
    for g in 0..info.num_window_groups {
        let g_len = info.window_group_length[g];
        for sfb in 0..info.max_sfb {
            let cb = sfb_cb[g][sfb];
            if (1..=11).contains(&cb) {
                let factor = sf_val[g][sfb];
                let s_start = swb[sfb];
                let s_end = swb[sfb + 1];
                for w in 0..g_len {
                    let base = (win_base + w) * 128;
                    let r_start = if is_short { base + s_start } else { s_start };
                    let r_end = if is_short { base + s_end } else { s_end };
                    for i in r_start..r_end {
                        let q = quant[i];
                        if q != 0 {
                            let mag = (q.unsigned_abs() as f64).powf(4.0 / 3.0) * factor;
                            spec[i] = if q < 0 { -mag } else { mag };
                        }
                    }
                }
            }
        }
        win_base += g_len;
    }

    Ok(DecodedChannel {
        info,
        sfb_cb,
        is_scale,
        spec,
        tns,
    })
}

#[inline]
fn trees_sym(br: &mut Bits<'_>, tree: &HuffTree) -> Result<usize, String> {
    br.symbol(tree)
}

fn apply_tns(ch: &mut DecodedChannel, sr_idx: usize) {
    let is_short = ch.info.window_sequence == 2;
    let swb = if is_short {
        swb_offsets_short(sr_idx)
    } else {
        swb_offsets_long(sr_idx)
    };
    let tns_max = tns_max_bands(sr_idx, is_short).min(ch.info.max_sfb);

    for w in 0..ch.info.num_windows {
        let base = if is_short { w * 128 } else { 0 };
        let mut bottom = ch.info.max_sfb;
        for filt in &ch.tns[w] {
            let top = bottom;
            bottom = top.saturating_sub(filt.length);
            if filt.order == 0 {
                continue;
            }
            let s_band = bottom.min(tns_max);
            let e_band = top.min(tns_max);
            if s_band >= e_band {
                continue;
            }
            let start = base + swb[s_band];
            let end = base + swb[e_band];
            let size = end - start;
            let (mut idx, inc): (isize, isize) = if filt.direction != 0 {
                (end as isize - 1, -1)
            } else {
                (start as isize, 1)
            };
            let mut state = [0.0f64; 13];
            for _ in 0..size {
                let ui = idx as usize;
                let mut y = ch.spec[ui];
                for j in 1..=filt.order {
                    y -= filt.lpc[j] * state[j - 1];
                }
                for j in (1..filt.order).rev() {
                    state[j] = state[j - 1];
                }
                state[0] = y;
                ch.spec[ui] = y;
                idx += inc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sine & Kaiser-Bessel Derived (KBD) windows + 2048 & 256 IMDCT filterbank
// ---------------------------------------------------------------------------

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_sq = (x * 0.5) * (x * 0.5);
    for k in 1..=32 {
        term *= half_sq / ((k * k) as f64);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

fn build_kbd_half_window(n_half: usize, alpha: f64) -> Vec<f64> {
    let denom = bessel_i0(PI * alpha);
    let mut cum = vec![0.0f64; n_half + 1];
    let mut acc = 0.0f64;
    for i in 0..=n_half {
        let r = (4.0 * (i as f64) / (n_half as f64 * 2.0)) - 1.0; // wait: 0..=N/2 over N/2+1
        let _ = r;
        let ratio = (2.0 * (i as f64) / (n_half as f64)) - 1.0;
        let arg = (1.0 - ratio * ratio).max(0.0).sqrt();
        acc += bessel_i0(PI * alpha * arg) / denom;
        cum[i] = acc;
    }
    let total = cum[n_half];
    (0..n_half).map(|i| (cum[i] / total).sqrt()).collect()
}

struct WindowTables {
    sine_long: [f64; 1024],
    kbd_long: [f64; 1024],
    sine_short: [f64; 128],
    kbd_short: [f64; 128],
}

fn window_tables() -> &'static WindowTables {
    static W: OnceLock<WindowTables> = OnceLock::new();
    W.get_or_init(|| {
        let mut sine_long = [0.0; 1024];
        for i in 0..1024 {
            sine_long[i] = (PI * (i as f64 + 0.5) / 2048.0).sin();
        }
        let mut sine_short = [0.0; 128];
        for i in 0..128 {
            sine_short[i] = (PI * (i as f64 + 0.5) / 256.0).sin();
        }
        let kl = build_kbd_half_window(1024, 4.0);
        let mut kbd_long = [0.0; 1024];
        kbd_long.copy_from_slice(&kl);
        let ks = build_kbd_half_window(128, 6.0);
        let mut kbd_short = [0.0; 128];
        kbd_short.copy_from_slice(&ks);
        WindowTables {
            sine_long,
            kbd_long,
            sine_short,
            kbd_short,
        }
    })
}

fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let (wlen_im, wlen_re) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Unwindowed 2048-point IMDCT per ISO/IEC 14496-3 §4.6.11.3.1 (normalized to unit [-1, 1] PCM).
fn imdct_2048(spec: &[f64; 1024]) -> [f64; 2048] {
    let mut re = [0.0f64; 2048];
    let mut im = [0.0f64; 2048];
    for (k, &val) in spec.iter().enumerate() {
        let (s, c) = (-PI * 512.5 * (k as f64 + 0.5) / 1024.0).sin_cos();
        re[k] = val * c;
        im[k] = val * s;
    }
    fft_radix2(&mut re, &mut im);
    let mut out = [0.0f64; 2048];
    let scale = 1.0 / (1024.0 * 32768.0);
    for n in 0..2048 {
        let (s, c) = (PI * (n as f64) / 2048.0).sin_cos();
        out[n] = (re[n] * c + im[n] * s) * scale;
    }
    out
}

/// Unwindowed 256-point IMDCT for `EIGHT_SHORT_SEQUENCE` per ISO/IEC 14496-3 §4.6.11.3.1.
fn imdct_256(spec: &[f64]) -> [f64; 256] {
    let mut re = [0.0f64; 256];
    let mut im = [0.0f64; 256];
    for (k, &val) in spec.iter().take(128).enumerate() {
        let (s, c) = (-PI * 64.5 * (k as f64 + 0.5) / 128.0).sin_cos();
        re[k] = val * c;
        im[k] = val * s;
    }
    fft_radix2(&mut re, &mut im);
    let mut out = [0.0f64; 256];
    let scale = 1.0 / (128.0 * 32768.0);
    for n in 0..256 {
        let (s, c) = (PI * (n as f64) / 256.0).sin_cos();
        out[n] = (re[n] * c + im[n] * s) * scale;
    }
    out
}

fn synthesize_channel(
    ch: &DecodedChannel,
    overlap: &mut [f64; 1024],
    prev_shape: &mut u8,
    out: &mut [f32],
    stride: usize,
) {
    let wt = window_tables();
    let w_prev_long = if *prev_shape == 1 { &wt.kbd_long } else { &wt.sine_long };
    let w_curr_long = if ch.info.window_shape == 1 { &wt.kbd_long } else { &wt.sine_long };
    let w_prev_short = if *prev_shape == 1 { &wt.kbd_short } else { &wt.sine_short };
    let w_curr_short = if ch.info.window_shape == 1 { &wt.kbd_short } else { &wt.sine_short };

    let mut time_2048 = [0.0f64; 2048];
    match ch.info.window_sequence {
        0 => {
            // ONLY_LONG_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            for i in 0..1024 {
                time_2048[i] = raw[i] * w_prev_long[i];
                time_2048[1024 + i] = raw[1024 + i] * w_curr_long[1023 - i];
            }
        }
        1 => {
            // LONG_START_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            for i in 0..1024 {
                time_2048[i] = raw[i] * w_prev_long[i];
            }
            for i in 0..448 {
                time_2048[1024 + i] = raw[1024 + i];
            }
            for i in 0..128 {
                time_2048[1472 + i] = raw[1472 + i] * w_curr_short[127 - i];
            }
            // 1600..2048 stays 0.0
        }
        3 => {
            // LONG_STOP_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            // 0..448 stays 0.0
            for i in 0..128 {
                time_2048[448 + i] = raw[448 + i] * w_prev_short[i];
            }
            for i in 576..1024 {
                time_2048[i] = raw[i];
            }
            for i in 0..1024 {
                time_2048[1024 + i] = raw[1024 + i] * w_curr_long[1023 - i];
            }
        }
        2 => {
            // EIGHT_SHORT_SEQUENCE
            for w in 0..8 {
                let raw = imdct_256(&ch.spec[w * 128..(w + 1) * 128]);
                let w_left = if w == 0 { w_prev_short } else { w_curr_short };
                let offset = 448 + w * 128;
                for i in 0..128 {
                    time_2048[offset + i] += raw[i] * w_left[i];
                    time_2048[offset + 128 + i] += raw[128 + i] * w_curr_short[127 - i];
                }
            }
        }
        _ => {}
    }

    for n in 0..1024 {
        out[n * stride] = (overlap[n] + time_2048[n]).clamp(-1.0, 1.0) as f32;
        overlap[n] = time_2048[1024 + n];
    }
    *prev_shape = ch.info.window_shape;
}

/// Decode raw AAC-LC access units into normalized interleaved `f32` PCM.
pub fn decode_aac_lc_track(
    access_units: &[Vec<u8>],
    sample_rate: u32,
    channels: usize,
) -> Result<Vec<f32>, String> {
    if access_units.is_empty() {
        return Err("Empty AAC track".to_owned());
    }
    if !(1..=8).contains(&channels) {
        return Err(format!("Unsupported AAC channel count {channels}"));
    }
    // Fast path: try the product's existing `aac_lc::decode_audio` first if 48/44.1kHz CB11-only.
    if matches!(sample_rate, 48_000 | 44_100) && matches!(channels, 1 | 2 | 6) {
        if let Ok(pcm) = crate::media_pipeline::aac_lc::decode_audio(access_units, channels) {
            return Ok(pcm);
        }
    }

    let sr_idx = sample_rate_index(sample_rate);
    let layout: &[usize] = match channels {
        1 => &[0],
        2 => &[0, 1],
        3 => &[2, 0, 1],
        4 => &[2, 0, 1, 3],
        5 => &[2, 0, 1, 3, 4],
        6 => &[2, 0, 1, 4, 5, 3],
        _ => &[0, 1, 2, 3, 4, 5, 6, 7],
    };

    let mut overlaps = vec![[0.0f64; 1024]; channels];
    let mut prev_shapes = vec![0u8; channels];
    let mut rng_state = 0x1234_5678u32;
    let stride = 1024 * channels;
    let mut output = Vec::with_capacity(access_units.len() * stride);

    for (au_idx, bytes) in access_units.iter().enumerate() {
        // Strip optional 7/9-byte ADTS header if present
        let raw = if bytes.len() >= 7 && bytes[0] == 0xFF && (bytes[1] & 0xF0) == 0xF0 {
            let no_crc = (bytes[1] & 0x01) != 0;
            let hdr_len = if no_crc { 7 } else { 9 };
            if bytes.len() <= hdr_len {
                return Err(format!("Truncated ADTS header in AAC frame {au_idx}"));
            }
            &bytes[hdr_len..]
        } else {
            bytes.as_slice()
        };

        let mut br = Bits::new(raw);
        let frame_out_off = output.len();
        output.resize(frame_out_off + stride, 0.0);
        let mut ch_pos = 0usize;

        loop {
            if br.bit + 3 > raw.len() * 8 {
                break;
            }
            let id_syn_ele = br.take(3)?;
            match id_syn_ele {
                7 => break, // ID_END
                6 => br.skip_fill()?,
                4 => br.skip_dse()?,
                5 => br.skip_pce()?,
                0 | 3 => {
                    // ID_SCE or ID_LFE
                    let _tag = br.take(4)?;
                    let mut dec = decode_ics(&mut br, sr_idx, None, &mut rng_state)?;
                    apply_tns(&mut dec, sr_idx);
                    if ch_pos < channels {
                        let dst_ch = layout.get(ch_pos).copied().unwrap_or(ch_pos);
                        synthesize_channel(
                            &dec,
                            &mut overlaps[dst_ch],
                            &mut prev_shapes[dst_ch],
                            &mut output[frame_out_off + dst_ch..frame_out_off + stride],
                            channels,
                        );
                    }
                    ch_pos += 1;
                }
                1 => {
                    // ID_CPE (Channel Pair Element)
                    let _tag = br.take(4)?;
                    let common_window = br.take(1)? != 0;
                    let mut ms_used = [[false; 64]; 8];
                    let shared_info = if common_window {
                        let info = IcsInfo::parse(&mut br, sr_idx)?;
                        let ms_mask_present = br.take(2)?;
                        if ms_mask_present == 1 {
                            for row in ms_used.iter_mut().take(info.num_window_groups) {
                                for flag in row.iter_mut().take(info.max_sfb) {
                                    *flag = br.take(1)? != 0;
                                }
                            }
                        } else if ms_mask_present == 2 {
                            for row in ms_used.iter_mut().take(info.num_window_groups) {
                                for flag in row.iter_mut().take(info.max_sfb) {
                                    *flag = true;
                                }
                            }
                        } else if ms_mask_present == 3 {
                            return Err("Reserved AAC ms_mask_present = 3".to_owned());
                        }
                        Some(info)
                    } else {
                        None
                    };

                    let mut left = decode_ics(&mut br, sr_idx, shared_info.clone(), &mut rng_state)?;
                    let mut right = decode_ics(&mut br, sr_idx, shared_info, &mut rng_state)?;

                    if common_window {
                        let is_short = left.info.window_sequence == 2;
                        let swb = if is_short {
                            swb_offsets_short(sr_idx)
                        } else {
                            swb_offsets_long(sr_idx)
                        };
                        let mut win_base = 0usize;
                        for g in 0..left.info.num_window_groups {
                            let g_len = left.info.window_group_length[g];
                            for sfb in 0..left.info.max_sfb {
                                let cb_l = left.sfb_cb[g][sfb];
                                let cb_r = right.sfb_cb[g][sfb];
                                let s_start = swb[sfb];
                                let s_end = swb[sfb + 1];

                                if cb_r == 14 || cb_r == 15 {
                                    // Intensity stereo
                                    let invert = if (cb_r == 14) ^ ms_used[g][sfb] { -1.0 } else { 1.0 };
                                    let scale = invert * right.is_scale[g][sfb];
                                    for w in 0..g_len {
                                        let base = (win_base + w) * 128;
                                        let rs = if is_short { base + s_start } else { s_start };
                                        let re = if is_short { base + s_end } else { s_end };
                                        for i in rs..re {
                                            right.spec[i] = left.spec[i] * scale;
                                        }
                                    }
                                } else if ms_used[g][sfb] && cb_l < 13 && cb_r < 13 {
                                    // Mid-Side stereo
                                    for w in 0..g_len {
                                        let base = (win_base + w) * 128;
                                        let rs = if is_short { base + s_start } else { s_start };
                                        let re = if is_short { base + s_end } else { s_end };
                                        for i in rs..re {
                                            let m = left.spec[i];
                                            let s = right.spec[i];
                                            left.spec[i] = m + s;
                                            right.spec[i] = m - s;
                                        }
                                    }
                                }
                            }
                            win_base += g_len;
                        }
                    }

                    apply_tns(&mut left, sr_idx);
                    apply_tns(&mut right, sr_idx);

                    for dec in [&left, &right] {
                        if ch_pos < channels {
                            let dst_ch = layout.get(ch_pos).copied().unwrap_or(ch_pos);
                            synthesize_channel(
                                dec,
                                &mut overlaps[dst_ch],
                                &mut prev_shapes[dst_ch],
                                &mut output[frame_out_off + dst_ch..frame_out_off + stride],
                                channels,
                            );
                        }
                        ch_pos += 1;
                    }
                }
                other => {
                    return Err(format!("Unsupported AAC syntax element {other} in frame {au_idx}"));
                }
            }
        }
        if ch_pos == 0 {
            return Err(format!("AAC frame {au_idx} decoded zero audio channels"));
        }
    }

    Ok(output)
}

// ---------------------------------------------------------------------------
// End-to-End Native Rust MP4 Video + Audio Extractor
// ---------------------------------------------------------------------------

fn parse_aac_asc(asc: [u8; 2], fallback_sr: u32, fallback_ch: u16) -> Result<(u32, usize), String> {
    if asc == [0, 0] {
        let sr = if fallback_sr == 0 { 48_000 } else { fallback_sr };
        let ch = usize::from(fallback_ch.max(1));
        return Ok((sr, ch));
    }
    let aot = asc[0] >> 3;
    if aot != 2 {
        return Err(format!(
            "Unsupported MP4 audio object type {aot} (expected AAC-LC = 2)"
        ));
    }
    let sr_idx = usize::from(((asc[0] & 0x07) << 1) | (asc[1] >> 7));
    let sr = AAC_SAMPLE_RATES
        .get(sr_idx)
        .copied()
        .unwrap_or(if fallback_sr == 0 { 48_000 } else { fallback_sr });
    let ch_cfg = (asc[1] >> 3) & 0x0F;
    let ch = match ch_cfg {
        1..=6 => usize::from(ch_cfg),
        7 => 8,
        _ => usize::from(fallback_ch.max(1)),
    };
    Ok((sr, ch))
}

/// Decode ALL real video frames (in exact presentation order, zero frame drops)
/// AND real audio from an MP4 file using the native Rust media pipeline.
pub fn decode_mp4_media(path: &Path) -> Result<DecodedMp4Media, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("MP4 input {} contains no video track", path.display()))?;

    if video.sizes.is_empty() || video.timescale == 0 {
        return Err(format!(
            "MP4 input {} video track contains zero decodable pictures",
            path.display()
        ));
    }

    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open MP4 input {}: {e}", path.display()))?;

    let raw_frames: Vec<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)> =
        match video.codec.as_str() {
            "avc1" | "avc3" => {
                let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut out = Vec::with_capacity(video.sizes.len());
                for idx in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, idx)?;
                    let f = decoder.decode_avcc_sample(&sample)?;
                    out.push((f.width, f.height, f.y, f.u, f.v));
                }
                out
            }
            "hvc1" | "hev1" => {
                let mut samples = Vec::with_capacity(video.sizes.len());
                for idx in 0..video.sizes.len() {
                    samples.push(mp4::read_sample(&mut file, video, idx)?);
                }
                let (w, h, rgb_frames) = hevc::decode_hvcc_samples(&video.avcc_record, &samples)?;
                let mut out = Vec::with_capacity(rgb_frames.len());
                for rgb in &rgb_frames {
                    let (y, u, v) =
                        crate::media_pipeline::color::rgb24_to_yuv420p(rgb, w, h)?;
                    out.push((w, h, y, u, v));
                }
                out
            }
            other => {
                return Err(format!(
                    "Unsupported MP4 video codec {other:?} in {} (expected H.264 avc1/avc3 or HEVC hvc1/hev1)",
                    path.display()
                ));
            }
        };

    if raw_frames.len() != video.sizes.len() {
        return Err("MP4 video decoder returned fewer frames than sample table".to_owned());
    }

    let width = raw_frames[0].0 as u16;
    let height = raw_frames[0].1 as u16;
    let ts = u128::from(video.timescale.max(1));

    // Reorder decoded frames into exact presentation order via `stts` + `ctts` with zero drops!
    let mut decode_tick = 0i128;
    let mut timed = Vec::with_capacity(raw_frames.len());
    for (idx, (_w, _h, y, u, v)) in raw_frames.into_iter().enumerate() {
        let dur_ticks = video
            .sample_durations
            .get(idx)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        let ctts = i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
        let pts_tick = decode_tick + ctts;
        timed.push((pts_tick, idx, dur_ticks, y, u, v));
        decode_tick += i128::from(dur_ticks.max(1));
    }
    timed.sort_by_key(|(tick, idx, _, _, _, _)| (*tick, *idx));
    let min_tick = timed.first().map_or(0, |t| t.0);

    let mut frames = Vec::with_capacity(timed.len());
    for (pts_tick, _idx, dur_ticks, y, u, v) in timed {
        let rel_ticks = (pts_tick - min_tick).max(0) as u128;
        let pts_ms = ((rel_ticks * 1000 + ts / 2) / ts) as u64;
        let duration_ms = ((u128::from(dur_ticks.max(1)) * 1000 + ts / 2) / ts).max(1) as u64;
        frames.push(DecodedMp4VideoFrame {
            y,
            u,
            v,
            pts_ms,
            duration_ms,
        });
    }

    let total_ticks = if video.duration_ticks > 0 {
        u128::from(video.duration_ticks)
    } else {
        u128::from(video.sample_delta.max(1)) * (frames.len() as u128)
    };
    let duration_ms = ((total_ticks * 1000 + ts / 2) / ts).max(1) as u64;

    // Rational frame rate
    let fps_num = video.timescale.max(1);
    let fps_den = if video.sample_delta > 0 {
        video.sample_delta
    } else {
        (total_ticks / (frames.len().max(1) as u128)).max(1) as u32
    };

    // Extract & decode real audio track when present — NEVER silently drop audio!
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|t| {
        let eng = t.language.eq_ignore_ascii_case(b"eng");
        match (eng, t.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });

    let audio = if let Some(atrack) = sound_tracks.first() {
        if atrack.sizes.is_empty() {
            return Err(format!(
                "MP4 audio track in {} contains zero audio samples",
                path.display()
            ));
        }
        if atrack.is_ac3 {
            let mut raw = Vec::new();
            for idx in 0..atrack.sizes.len() {
                raw.extend(mp4::read_sample(&mut file, atrack, idx)?);
            }
            let decoded = ac3::decode_pcm(&raw)?;
            if decoded.sample_rate == 48_000 {
                Some(DecodedMp4Audio::Ac3Frames48k {
                    raw_bytes: raw,
                    channels: decoded.channels.min(8) as u8,
                })
            } else {
                let n = decoded.planes.first().map_or(0, Vec::len);
                let mut interleaved = Vec::with_capacity(n * decoded.channels);
                for i in 0..n {
                    for plane in &decoded.planes {
                        interleaved.push(f32::from(plane[i]) / 32768.0);
                    }
                }
                Some(DecodedMp4Audio::Pcm(DecodedPcm {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels,
                    samples: interleaved,
                }))
            }
        } else if atrack.codec == "mp4a" {
            let (sr, ch) = parse_aac_asc(
                atrack.audio_specific_config,
                atrack.sample_rate,
                atrack.channels,
            )?;
            let mut access_units = Vec::with_capacity(atrack.sizes.len());
            for idx in 0..atrack.sizes.len() {
                access_units.push(mp4::read_sample(&mut file, atrack, idx)?);
            }
            let samples = decode_aac_lc_track(&access_units, sr, ch)?;
            Some(DecodedMp4Audio::Pcm(DecodedPcm {
                sample_rate: sr,
                channels: ch,
                samples,
            }))
        } else {
            return Err(format!(
                "Unsupported MP4 audio codec {:?} in {} (refusing to silently drop audio)",
                atrack.codec,
                path.display()
            ));
        }
    } else {
        None
    };

    Ok(DecodedMp4Media {
        width,
        height,
        fps_num,
        fps_den,
        duration_ms,
        frames,
        audio,
    })
}
