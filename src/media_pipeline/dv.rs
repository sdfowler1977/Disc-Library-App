//! Pure-Rust IEC 61834 / SMPTE 314M DV25 (80-byte DIF) intra-frame video
//! encoder and decoder.
//!
//! Produces standard 144,000-byte PAL (720x576, 4:2:0, 12 DIF sequences) and
//! 120,000-byte NTSC (720x480, 4:1:1, 10 DIF sequences) DV25 frames with exact
//! SMPTE 314M Table 14 AC VLC coding, 8x8 forward/inverse DCT, adaptive
//! per-segment `qno` rate control, and 3-pass DIF bit redistribution.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::compute::ComputeTopology;
use super::scale::{self, Resampler};
use super::types::MemoryPolicy;

type R<T> = Result<T, String>;

pub const DV_DIF_SIZE: usize = 80;
pub const DV_DIFS_PER_SEQ: usize = 150;
pub const DV_SEQ_BYTES: usize = DV_DIF_SIZE * DV_DIFS_PER_SEQ;
pub const DV_FRAME_BYTES_NTSC: usize = 10 * DV_SEQ_BYTES; // 120,000
pub const DV_FRAME_BYTES_PAL: usize = 12 * DV_SEQ_BYTES; // 144,000

const OFF: [usize; 5] = [2, 6, 8, 0, 4];
const SHUF3: [usize; 5] = [18, 9, 27, 0, 36];
const L_START_SHUF: [usize; 5] = [9, 4, 13, 0, 18];
const SERPENT1: [usize; 27] = [
    0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2,
];
const SERPENT2: [usize; 30] = [
    0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5,
];
const BLOCK_BITS: [usize; 6] = [112, 112, 112, 112, 80, 80];

const DV_ZIGZAG_88: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const DV_ZIGZAG_248: [usize; 64] = [
    0, 8, 1, 9, 16, 24, 2, 10, 17, 25, 32, 40, 48, 56, 33, 41, 18, 26, 3, 11, 4, 12, 19, 27, 34,
    42, 49, 57, 50, 58, 35, 43, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 51, 59, 52, 60, 37, 45, 22,
    30, 7, 15, 23, 31, 38, 46, 53, 61, 54, 62, 39, 47, 55, 63,
];

const DV_IWEIGHT_88: [u32; 64] = [
    32768, 16705, 16705, 17734, 17032, 17734, 18205, 18081, 18081, 18205, 18725, 18562, 19195,
    18562, 18725, 19266, 19091, 19705, 19705, 19091, 19266, 21407, 19643, 20267, 20228, 20267,
    19643, 21407, 22725, 21826, 20853, 20806, 20806, 20853, 21826, 22725, 23170, 23170, 21407,
    21400, 21407, 23170, 23170, 24598, 23786, 22018, 22018, 23786, 24598, 25251, 24465, 22654,
    24465, 25251, 25972, 25172, 25172, 25972, 26722, 27969, 26722, 29692, 29692, 31521,
];

const DV_IWEIGHT_248: [u32; 64] = [
    32768, 16384, 16705, 16705, 17734, 17734, 17734, 17734, 18081, 18081, 18725, 18725, 21407,
    21407, 19091, 19091, 19195, 19195, 18205, 18205, 18725, 18725, 19705, 19705, 20267, 20267,
    21826, 21826, 23170, 23170, 20806, 20806, 20267, 20267, 19266, 19266, 21407, 21407, 20853,
    20853, 21400, 21400, 23786, 23786, 24465, 24465, 22018, 22018, 23170, 23170, 22725, 22725,
    24598, 24598, 24465, 24465, 25172, 25172, 27969, 27969, 25972, 25972, 29692, 29692,
];

const DV_QUANT_SHIFTS: [[u32; 4]; 22] = [
    [3, 3, 4, 4],
    [3, 3, 4, 4],
    [2, 3, 3, 4],
    [2, 3, 3, 4],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
    [1, 2, 2, 3],
    [1, 2, 2, 3],
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
];

const DV_QUANT_OFFSET: [usize; 4] = [6, 3, 0, 1];
const DV_QUANT_AREAS: [usize; 4] = [6, 21, 43, 64];

const DV_VLC_BASE_HEAD: [(u8, u8, u8); 89] = [
    (2, 0, 1),
    (3, 0, 2),
    (4, 127, 0),
    (4, 1, 1),
    (4, 0, 3),
    (4, 0, 4),
    (5, 2, 1),
    (5, 1, 2),
    (5, 0, 5),
    (5, 0, 6),
    (6, 3, 1),
    (6, 4, 1),
    (6, 0, 7),
    (6, 0, 8),
    (7, 5, 1),
    (7, 6, 1),
    (7, 2, 2),
    (7, 1, 3),
    (7, 1, 4),
    (7, 0, 9),
    (7, 0, 10),
    (7, 0, 11),
    (8, 7, 1),
    (8, 8, 1),
    (8, 9, 1),
    (8, 10, 1),
    (8, 3, 2),
    (8, 4, 2),
    (8, 2, 3),
    (8, 1, 5),
    (8, 1, 6),
    (8, 1, 7),
    (8, 0, 12),
    (8, 0, 13),
    (8, 0, 14),
    (8, 0, 15),
    (8, 0, 16),
    (8, 0, 17),
    (9, 11, 1),
    (9, 12, 1),
    (9, 13, 1),
    (9, 14, 1),
    (9, 5, 2),
    (9, 6, 2),
    (9, 3, 3),
    (9, 4, 3),
    (9, 2, 4),
    (9, 2, 5),
    (9, 1, 8),
    (9, 0, 18),
    (9, 0, 19),
    (9, 0, 20),
    (9, 0, 21),
    (9, 0, 22),
    (10, 5, 3),
    (10, 3, 4),
    (10, 3, 5),
    (10, 2, 6),
    (10, 1, 9),
    (10, 1, 10),
    (10, 1, 11),
    (11, 0, 0),
    (11, 1, 0),
    (11, 6, 3),
    (11, 4, 4),
    (11, 3, 6),
    (11, 1, 12),
    (11, 1, 13),
    (11, 1, 14),
    (12, 2, 0),
    (12, 3, 0),
    (12, 4, 0),
    (12, 5, 0),
    (12, 7, 2),
    (12, 8, 2),
    (12, 9, 2),
    (12, 10, 2),
    (12, 7, 3),
    (12, 8, 3),
    (12, 4, 5),
    (12, 3, 7),
    (12, 2, 7),
    (12, 2, 8),
    (12, 2, 9),
    (12, 2, 10),
    (12, 2, 11),
    (12, 1, 15),
    (12, 1, 16),
    (12, 1, 17),
];

#[derive(Clone, Copy)]
struct DvVlcDecEntry {
    len: u8,
    run: u8,
    level: i16,
}

struct DvVlcTables {
    dec: Box<[DvVlcDecEntry; 65536]>,
    enc: HashMap<(u8, i16), (u32, u8)>,
    eob: (u32, u8),
}

fn dv_vlc_tables() -> &'static DvVlcTables {
    static TABLES: OnceLock<DvVlcTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut entries = Vec::<(u8, u8, i16)>::with_capacity(800);
        for &(len, run, level) in &DV_VLC_BASE_HEAD {
            if level == 0 {
                entries.push((len, run, 0));
            } else {
                entries.push((len + 1, run, i16::from(level)));
                entries.push((len + 1, run, -i16::from(level)));
            }
        }
        for run in 0..64u8 {
            entries.push((13, run, 0));
        }
        entries.push((15, 0, 0));
        for level in 1..=255u8 {
            entries.push((16, 0, i16::from(level)));
            entries.push((16, 0, -i16::from(level)));
        }

        let mut by_len: Vec<(u8, u8, i16)> = Vec::with_capacity(entries.len());
        for target_len in 1..=16u8 {
            for &e in &entries {
                if e.0 == target_len {
                    by_len.push(e);
                }
            }
        }

        let mut dec = vec![
            DvVlcDecEntry {
                len: 16,
                run: 128,
                level: 0,
            };
            65536
        ]
        .into_boxed_slice();
        let mut enc = HashMap::with_capacity(by_len.len());
        let mut eob = (0u32, 4u8);

        let mut code: u32 = 0;
        let mut prev_len: u8 = 0;
        for (len, run, level) in by_len {
            if prev_len > 0 {
                code = (code + 1) << (len - prev_len);
            }
            prev_len = len;
            if run == 127 && level == 0 {
                eob = (code, len);
            } else {
                // Keep shortest codeword for any duplicate (run, level)
                enc.entry((run, level)).or_insert((code, len));
            }
            let shift = 16 - u32::from(len);
            let start = (code << shift) as usize;
            let span = 1usize << shift;
            let entry = DvVlcDecEntry {
                len,
                run: run.saturating_add(1),
                level,
            };
            for slot in &mut dec[start..start + span] {
                *slot = entry;
            }
        }

        DvVlcTables {
            dec: dec
                .try_into()
                .unwrap_or_else(|_| unreachable!("table length is 65536")),
            enc,
            eob,
        }
    })
}

struct DvCosTables {
    cos8: [[f64; 8]; 8],
    cos4: [[f64; 4]; 4],
}

fn dv_cos_tables() -> &'static DvCosTables {
    static TABLES: OnceLock<DvCosTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut cos8 = [[0.0f64; 8]; 8];
        for x in 0..8 {
            for u in 0..8 {
                let alpha = if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                cos8[x][u] = 0.5
                    * alpha
                    * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
            }
        }
        let mut cos4 = [[0.0f64; 4]; 4];
        for y in 0..4 {
            for k in 0..4 {
                let alpha = if k == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                cos4[y][k] = std::f64::consts::FRAC_1_SQRT_2
                    * alpha
                    * ((2 * y + 1) as f64 * k as f64 * std::f64::consts::PI / 8.0).cos();
            }
        }
        DvCosTables { cos8, cos4 }
    })
}

fn dv_fdct_88(pixels: &[u8; 64]) -> [f64; 64] {
    let t = dv_cos_tables();
    let mut tmp = [[0.0f64; 8]; 8];
    for y in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for x in 0..8 {
                s += (f64::from(pixels[y * 8 + x]) - 128.0) * t.cos8[x][u];
            }
            tmp[y][u] = s;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for y in 0..8 {
                s += tmp[y][u] * t.cos8[y][v];
            }
            out[v * 8 + u] = s;
        }
    }
    out
}

fn dv_idct_88(coeffs: &[i32; 64]) -> [u8; 64] {
    let t = dv_cos_tables();
    let mut tmp = [[0.0f64; 8]; 8];
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0.0;
            for u in 0..8 {
                let c = coeffs[v * 8 + u];
                if c != 0 {
                    s += f64::from(c) * t.cos8[x][u];
                }
            }
            tmp[v][x] = s;
        }
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0;
            for v in 0..8 {
                s += tmp[v][x] * t.cos8[y][v];
            }
            out[y * 8 + x] = s.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn dv_idct_248(coeffs: &[i32; 64]) -> [u8; 64] {
    let t = dv_cos_tables();
    let mut horiz = [[0.0f64; 8]; 8];
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0.0;
            for u in 0..8 {
                let c = coeffs[v * 8 + u];
                if c != 0 {
                    s += f64::from(c) * t.cos8[x][u];
                }
            }
            horiz[v][x] = s;
        }
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        let mut top_f = [0.0f64; 4];
        let mut bot_f = [0.0f64; 4];
        for k in 0..4 {
            let a = horiz[2 * k][x];
            let b = horiz[2 * k + 1][x];
            top_f[k] = (a + b) * 0.5;
            bot_f[k] = (a - b) * 0.5;
        }
        for y in 0..4 {
            let mut st = 0.0;
            let mut sb = 0.0;
            for k in 0..4 {
                st += top_f[k] * t.cos4[y][k];
                sb += bot_f[k] * t.cos4[y][k];
            }
            out[(2 * y) * 8 + x] = st.round().clamp(0.0, 255.0) as u8;
            out[(2 * y + 1) * 8 + x] = sb.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn dv_dequant_factor(dct_mode: usize, q_idx: usize, class3: bool, pos: usize) -> u32 {
    let iweight = if dct_mode == 0 {
        DV_IWEIGHT_88[pos]
    } else {
        DV_IWEIGHT_248[pos]
    };
    let area = if pos < DV_QUANT_AREAS[0] {
        0
    } else if pos < DV_QUANT_AREAS[1] {
        1
    } else if pos < DV_QUANT_AREAS[2] {
        2
    } else {
        3
    };
    let shift = DV_QUANT_SHIFTS[q_idx.min(21)][area] + 1 + u32::from(class3);
    iweight << shift
}

/// Choose standard IEC 61834 DV25 profile (`pal`: 720x576 vs NTSC 720x480) from edit rate.
pub fn dv_standard_geometry(fps_num: u32, fps_den: u32, src_height: u32) -> (bool, u32, u32) {
    let fps = if fps_den > 0 {
        f64::from(fps_num) / f64::from(fps_den)
    } else {
        25.0
    };
    let pal = (fps - 25.0).abs() < 0.5 || (fps - 50.0).abs() < 0.5 || src_height == 576;
    if pal {
        (true, 720, 576)
    } else {
        (false, 720, 480)
    }
}

fn push_bits(out: &mut Vec<u8>, val: u32, len: u8) {
    for shift in (0..len).rev() {
        out.push(((val >> shift) & 1) as u8);
    }
}

fn encode_ac_vlc_pair(out: &mut Vec<u8>, run: u8, level: i16) {
    let tables = dv_vlc_tables();
    let clamped = level.clamp(-255, 255);
    if let Some(&(code, len)) = tables.enc.get(&(run, clamped)) {
        push_bits(out, code, len);
        return;
    }
    // Split into zero-run codeword (run-1, level=0) + (0, clamped)
    if run > 0 {
        if let Some(&(rcode, rlen)) = tables.enc.get(&(run - 1, 0)) {
            push_bits(out, rcode, rlen);
        }
    }
    if let Some(&(lcode, llen)) = tables.enc.get(&(0, clamped)) {
        push_bits(out, lcode, llen);
    }
}

fn encode_dv_block_bits(dct: &[f64; 64], qno: usize, class: usize) -> (i32, Vec<u8>) {
    let tables = dv_vlc_tables();
    // Decoder reconstructs coeffs[0] = dc * 4 + 1024, and idct subtracts 1024 -> dc * 4 = dct[0]
    let dc = (dct[0] / 4.0).round().clamp(-256.0, 255.0) as i32;
    let q_idx = qno + DV_QUANT_OFFSET[class];
    let class3 = class == 3;

    let mut ac_bits = Vec::with_capacity(96);
    let mut run = 0u8;
    for pos in 1..64usize {
        let coeff = dct[DV_ZIGZAG_88[pos]];
        let factor = f64::from(dv_dequant_factor(0, q_idx, class3, pos));
        // Decoder: scaled = (|level| * factor + 8192) >> 14
        let q = (coeff * 16384.0 / factor).round().clamp(-255.0, 255.0) as i16;
        if q == 0 {
            run += 1;
        } else {
            encode_ac_vlc_pair(&mut ac_bits, run, q);
            run = 0;
        }
    }
    push_bits(&mut ac_bits, tables.eob.0, tables.eob.1);
    (dc, ac_bits)
}

fn extract_block_8x8(plane: &[u8], stride: usize, h: usize, x0: usize, y0: usize) -> [u8; 64] {
    let mut blk = [0u8; 64];
    let max_x = stride.saturating_sub(1);
    let max_y = h.saturating_sub(1);
    for r in 0..8 {
        let sy = (y0 + r).min(max_y);
        for c in 0..8 {
            let sx = (x0 + c).min(max_x);
            blk[r * 8 + c] = plane[sy * stride + sx];
        }
    }
    blk
}

fn pack_bits_into_bytes(bits: &[u8], dst: &mut [u8]) {
    dst.fill(0);
    for (i, &b) in bits.iter().enumerate() {
        let byte_idx = i >> 3;
        if byte_idx >= dst.len() {
            break;
        }
        if b != 0 {
            dst[byte_idx] |= 1 << (7 - (i & 7));
        }
    }
}

/// Encode an 8-bit planar YUV420p frame into a standard IEC 61834 / SMPTE 314M
/// DV25 DIF frame (144,000 bytes PAL 720x576 or 120,000 bytes NTSC 720x480).
/// Non-DV input dimensions are cleanly scaled via Lanczos resampling.
pub fn encode_dv_frame_yuv420p(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
) -> R<(Vec<u8>, u32, u32)> {
    let (pal, dst_w_u32, dst_h_u32) = dv_standard_geometry(fps_num, fps_den, height as u32);
    let dst_w = dst_w_u32 as usize;
    let dst_h = dst_h_u32 as usize;

    let (sy, su, sv): (Vec<u8>, Vec<u8>, Vec<u8>) = if width == dst_w && height == dst_h {
        (y.to_vec(), u.to_vec(), v.to_vec())
    } else {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        scale::rescale_yuv420p(&topo, Resampler::Lanczos, y, u, v, width, height, dst_w, dst_h)
    };

    let is_420 = pal;
    let num_seqs = if pal { 12usize } else { 10usize };
    let mut frame = vec![0u8; num_seqs * DV_SEQ_BYTES];

    // Prepare 4:1:1 chroma planes for NTSC (dst_w/4 x dst_h = 180 x 480)
    let (cb_411, cr_411) = if is_420 {
        (Vec::new(), Vec::new())
    } else {
        let cw420 = dst_w / 2;
        let ch420 = dst_h / 2;
        let cw411 = dst_w / 4;
        let mut cb = vec![128u8; cw411 * dst_h];
        let mut cr = vec![128u8; cw411 * dst_h];
        for row in 0..dst_h {
            let crow = (row / 2).min(ch420 - 1);
            for cx in 0..cw411 {
                let x0 = (cx * 2).min(cw420 - 1);
                let x1 = (x0 + 1).min(cw420 - 1);
                cb[row * cw411 + cx] = ((u16::from(su[crow * cw420 + x0])
                    + u16::from(su[crow * cw420 + x1])
                    + 1)
                    / 2) as u8;
                cr[row * cw411 + cx] = ((u16::from(sv[crow * cw420 + x0])
                    + u16::from(sv[crow * cw420 + x1])
                    + 1)
                    / 2) as u8;
            }
        }
        (cb, cr)
    };

    // Initialize DIF sequence headers, subcode, VAUX, and muted audio blocks
    for seq in 0..num_seqs {
        let seq_base = seq * DV_SEQ_BYTES;
        // Block 0: Header DIF
        let hdr = &mut frame[seq_base..seq_base + DV_DIF_SIZE];
        hdr.fill(0xFF);
        hdr[0] = 0x1F; // SCT=0 (Header)
        hdr[1] = ((seq as u8) << 4) | 0x07;
        hdr[2] = 0x00;
        hdr[3] = if pal { 0xBF } else { 0x3F }; // DSF=1 for PAL, 0 for NTSC
        hdr[4] = 0x78; // APT = 0 (IEC 61834: PAL=4:2:0, NTSC=4:1:1)
        hdr[5] = 0x78;
        hdr[6] = 0x78;
        hdr[7] = 0x78;

        // Blocks 1..2: Subcode DIF
        for sc in 0..2usize {
            let off = seq_base + (1 + sc) * DV_DIF_SIZE;
            let blk = &mut frame[off..off + DV_DIF_SIZE];
            blk.fill(0xFF);
            blk[0] = 0x3F; // SCT=1 (Subcode)
            blk[1] = ((seq as u8) << 4) | 0x07;
            blk[2] = sc as u8;
        }
        // Blocks 3..5: VAUX DIF (neutral video source + source control packs)
        for va in 0..3usize {
            let off = seq_base + (3 + va) * DV_DIF_SIZE;
            let blk = &mut frame[off..off + DV_DIF_SIZE];
            blk.fill(0xFF);
            blk[0] = 0x5F; // SCT=2 (VAUX)
            blk[1] = ((seq as u8) << 4) | 0x07;
            blk[2] = va as u8;
            if va == 0 {
                // Pack 0x60: VAUX Source
                blk[3] = 0x60;
                blk[4] = 0xFF;
                blk[5] = 0xFF;
                blk[6] = if pal { 0x20 } else { 0x00 }; // 50/60 field flag
                blk[7] = 0xFF;
                // Pack 0x61: VAUX Source Control
                blk[8] = 0x61;
                blk[9] = 0xFF;
                blk[10] = 0xC8; // 16:9 / standard display
                blk[11] = 0xFC;
                blk[12] = 0xFF;
            }
        }
        // Audio DIF blocks (9 per sequence at indices 6, 22, 38, ..., 134): neutral muted
        for a_idx in 0..9usize {
            let off = seq_base + (6 + a_idx * 16) * DV_DIF_SIZE;
            let blk = &mut frame[off..off + DV_DIF_SIZE];
            blk.fill(0x00);
            blk[0] = 0x7F; // SCT=3 (Audio)
            blk[1] = ((seq as u8) << 4) | 0x07;
            blk[2] = a_idx as u8;
            blk[3..8].fill(0xFF); // No AAUX pack (MXF carries separate sound essence tracks)
        }
    }

    // Encode all video segments (num_seqs * 27 segments, 5 macroblocks per segment)
    for seq in 0..num_seqs {
        let mut dif_idx = seq * DV_DIFS_PER_SEQ + 6;
        for slot in 0..27usize {
            if slot % 3 == 0 {
                dif_idx += 1; // skip audio DIF block
            }

            // Gather 5 macroblocks' 6 8x8 DCT blocks
            let mut seg_dcts = [[[0.0f64; 64]; 6]; 5];
            let mut seg_classes = [[0usize; 6]; 5];
            for m in 0..5usize {
                let (mb_x, mb_y) = if is_420 {
                    let x = (SHUF3[m] + slot / 3) << 1;
                    let y = (SERPENT1[slot] + ((seq + OFF[m]) % num_seqs) * 3) << 1;
                    (x, y)
                } else {
                    let i = (seq + OFF[m]) % num_seqs;
                    let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                    let x = L_START_SHUF[m] + k / 6;
                    let mut y = SERPENT2[k] + i * 6;
                    if x > 21 {
                        y = y * 2 - i * 6;
                    }
                    (x << 2, y)
                };

                let px = mb_x * 8;
                let py = mb_y * 8;
                let right_edge_411 = !is_420 && mb_x >= 88;
                let y_blks: [[u8; 64]; 4] = if is_420 || right_edge_411 {
                    [
                        extract_block_8x8(&sy, dst_w, dst_h, px, py),
                        extract_block_8x8(&sy, dst_w, dst_h, px + 8, py),
                        extract_block_8x8(&sy, dst_w, dst_h, px, py + 8),
                        extract_block_8x8(&sy, dst_w, dst_h, px + 8, py + 8),
                    ]
                } else {
                    [
                        extract_block_8x8(&sy, dst_w, dst_h, px, py),
                        extract_block_8x8(&sy, dst_w, dst_h, px + 8, py),
                        extract_block_8x8(&sy, dst_w, dst_h, px + 16, py),
                        extract_block_8x8(&sy, dst_w, dst_h, px + 24, py),
                    ]
                };
                // Block 4 = Cr (V), Block 5 = Cb (U)
                let (cr_blk, cb_blk) = if is_420 {
                    let cw = dst_w / 2;
                    let ch = dst_h / 2;
                    let cx = (mb_x >> 1) * 8;
                    let cy = (mb_y >> 1) * 8;
                    (
                        extract_block_8x8(&sv, cw, ch, cx, cy),
                        extract_block_8x8(&su, cw, ch, cx, cy),
                    )
                } else {
                    let cw411 = dst_w / 4;
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    if right_edge_411 {
                        // Top 8x8 -> right-edge 4x16 mapping used by IEC 61834
                        let mut cr_b = [128u8; 64];
                        let mut cb_b = [128u8; 64];
                        for r in 0..8 {
                            for c in 0..4 {
                                let dy0 = (cy + r).min(dst_h - 1);
                                let dy1 = (cy + 8 + r).min(dst_h - 1);
                                let dx = (cx + c).min(cw411 - 1);
                                cr_b[r * 8 + c] = cr_411[dy0 * cw411 + dx];
                                cr_b[r * 8 + c + 4] = cr_411[dy1 * cw411 + dx];
                                cb_b[r * 8 + c] = cb_411[dy0 * cw411 + dx];
                                cb_b[r * 8 + c + 4] = cb_411[dy1 * cw411 + dx];
                            }
                        }
                        (cr_b, cb_b)
                    } else {
                        (
                            extract_block_8x8(&cr_411, cw411, dst_h, cx, cy),
                            extract_block_8x8(&cb_411, cw411, dst_h, cx, cy),
                        )
                    }
                };

                let all_blks = [y_blks[0], y_blks[1], y_blks[2], y_blks[3], cr_blk, cb_blk];
                for j in 0..6 {
                    let dct = dv_fdct_88(&all_blks[j]);
                    let max_ac = dct[1..]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f64, f64::max);
                    let cls = if max_ac < 64.0 {
                        0
                    } else if max_ac < 160.0 {
                        1
                    } else if max_ac < 320.0 {
                        2
                    } else {
                        3
                    };
                    seg_dcts[m][j] = dct;
                    seg_classes[m][j] = cls;
                }
            }

            // Pick highest-quality qno (15 down to 0) whose 5 MBs fit inside 5 * (4*100 + 2*68) = 2680 AC bits
            let total_ac_budget: usize = 5 * BLOCK_BITS.iter().map(|&b| b - 12).sum::<usize>();
            let mut chosen_qno = 0usize;
            let mut chosen_encoded: [[(i32, Vec<u8>); 6]; 5] =
                std::array::from_fn(|_| std::array::from_fn(|_| (0i32, Vec::new())));

            for qno in (0..=15usize).rev() {
                let mut total_bits = 0usize;
                let mut candidate: [[(i32, Vec<u8>); 6]; 5] =
                    std::array::from_fn(|_| std::array::from_fn(|_| (0i32, Vec::new())));
                for m in 0..5 {
                    for j in 0..6 {
                        let enc = encode_dv_block_bits(&seg_dcts[m][j], qno, seg_classes[m][j]);
                        total_bits += enc.1.len();
                        candidate[m][j] = enc;
                    }
                }
                chosen_qno = qno;
                chosen_encoded = candidate;
                if total_bits <= total_ac_budget {
                    break;
                }
            }

            // 3-pass bit packing into the 5 video DIF blocks (exact inverse of 3-pass decoder!)
            let mut block_slots: [[Vec<u8>; 6]; 5] =
                std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
            let mut overflow: [[Vec<u8>; 6]; 5] =
                std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));

            // Pass 1: per-block allocation
            for m in 0..5 {
                for j in 0..6 {
                    let (dc, ref ac_bits) = chosen_encoded[m][j];
                    let cap = BLOCK_BITS[j];
                    let mut slot_bits = Vec::with_capacity(cap);
                    // 9-bit signed DC + 1-bit dct_mode(0) + 2-bit class
                    push_bits(&mut slot_bits, (dc as u32) & 0x1FF, 9);
                    slot_bits.push(0); // dct_mode = 8x8
                    push_bits(&mut slot_bits, (seg_classes[m][j] as u32) & 0x3, 2);

                    let ac_cap = cap - 12;
                    let take = ac_bits.len().min(ac_cap);
                    slot_bits.extend_from_slice(&ac_bits[..take]);
                    if ac_bits.len() > take {
                        overflow[m][j].extend_from_slice(&ac_bits[take..]);
                    }
                    block_slots[m][j] = slot_bits;
                }
            }

            // Pass 2: intra-macroblock redistribution into spare space of sibling blocks
            let mut seg_overflow: Vec<u8> = Vec::new();
            for m in 0..5 {
                let mut mb_overflow = Vec::new();
                for j in 0..6 {
                    mb_overflow.append(&mut overflow[m][j]);
                }
                let mut cursor = 0usize;
                for j in 0..6 {
                    let cap = BLOCK_BITS[j];
                    let spare = cap.saturating_sub(block_slots[m][j].len());
                    if spare > 0 && cursor < mb_overflow.len() {
                        let take = spare.min(mb_overflow.len() - cursor);
                        block_slots[m][j].extend_from_slice(&mb_overflow[cursor..cursor + take]);
                        cursor += take;
                    }
                }
                if cursor < mb_overflow.len() {
                    seg_overflow.extend_from_slice(&mb_overflow[cursor..]);
                }
            }

            // Pass 3: segment-wide redistribution across remaining spare space in all 5 macroblocks
            let mut seg_cursor = 0usize;
            for m in 0..5 {
                for j in 0..6 {
                    let cap = BLOCK_BITS[j];
                    let spare = cap.saturating_sub(block_slots[m][j].len());
                    if spare > 0 && seg_cursor < seg_overflow.len() {
                        let take = spare.min(seg_overflow.len() - seg_cursor);
                        block_slots[m][j].extend_from_slice(&seg_overflow[seg_cursor..seg_cursor + take]);
                        seg_cursor += take;
                    }
                    // Pad remaining bits with 1s
                    while block_slots[m][j].len() < cap {
                        block_slots[m][j].push(1);
                    }
                }
            }

            // Write 5 video DIF blocks (80 bytes each)
            for m in 0..5 {
                let dif = &mut frame[(dif_idx + m) * DV_DIF_SIZE..][..DV_DIF_SIZE];
                dif[0] = 0x9F; // SCT=4 (Video)
                dif[1] = ((seq as u8) << 4) | 0x07;
                dif[2] = ((slot * 5 + m) & 0xFF) as u8;
                dif[3] = (chosen_qno as u8) & 0x0F; // STA=0, QNO=chosen_qno
                let mut byte_pos = 4usize;
                for j in 0..6 {
                    let bbytes = BLOCK_BITS[j] / 8;
                    pack_bits_into_bytes(&block_slots[m][j], &mut dif[byte_pos..byte_pos + bbytes]);
                    byte_pos += bbytes;
                }
            }

            dif_idx += 5;
        }
    }

    Ok((frame, dst_w_u32, dst_h_u32))
}

#[derive(Default)]
struct BitStream {
    bits: Vec<u8>,
    pos: usize,
}

impl BitStream {
    fn from_bytes(bytes: &[u8], bit_count: usize) -> Self {
        let mut bits = Vec::with_capacity(bit_count);
        for i in 0..bit_count {
            bits.push((bytes[i >> 3] >> (7 - (i & 7))) & 1);
        }
        Self { bits, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bits.len().saturating_sub(self.pos)
    }

    fn read_u32(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(*self.bits.get(self.pos).unwrap_or(&0));
            self.pos = (self.pos + 1).min(self.bits.len());
        }
        v
    }

    fn read_s32(&mut self, n: usize) -> i32 {
        let raw = self.read_u32(n);
        let sign_bit = 1u32 << (n - 1);
        if raw & sign_bit != 0 {
            (raw | !((1u32 << n) - 1)) as i32
        } else {
            raw as i32
        }
    }

    fn push_remaining_to(&mut self, dest: &mut Vec<u8>) {
        if self.pos < self.bits.len() {
            dest.extend_from_slice(&self.bits[self.pos..]);
            self.pos = self.bits.len();
        }
    }
}

struct DvBlockState {
    dct_mode: usize,
    q_idx: usize,
    class3: bool,
    pos: usize,
    partial: Vec<u8>,
    coeffs: [i32; 64],
}

fn dv_decode_ac_stream(stream: &mut BitStream, blk: &mut DvBlockState) {
    let table = &dv_vlc_tables().dec;
    let scan = if blk.dct_mode == 0 {
        &DV_ZIGZAG_88
    } else {
        &DV_ZIGZAG_248
    };
    let mut combined_pos = 0usize;
    let combined_len = blk.partial.len() + stream.remaining();
    if combined_len == 0 {
        return;
    }
    let partial_len = blk.partial.len();
    let peek16 = |offset: usize, partial: &[u8], stream: &BitStream| -> u16 {
        let mut v = 0u16;
        for k in 0..16 {
            let idx = offset + k;
            let bit = if idx < partial.len() {
                partial[idx]
            } else {
                *stream.bits.get(stream.pos + (idx - partial.len())).unwrap_or(&0)
            };
            v = (v << 1) | u16::from(bit);
        }
        v
    };
    while blk.pos < 64 {
        let avail = combined_len - combined_pos;
        if avail == 0 {
            break;
        }
        let entry = table[peek16(combined_pos, &blk.partial, stream) as usize];
        let len = usize::from(entry.len);
        if len > avail {
            let mut next_partial = Vec::with_capacity(avail);
            for k in 0..avail {
                let idx = combined_pos + k;
                let bit = if idx < partial_len {
                    blk.partial[idx]
                } else {
                    stream.bits[stream.pos + (idx - partial_len)]
                };
                next_partial.push(bit);
            }
            blk.partial = next_partial;
            stream.pos = stream.bits.len();
            return;
        }
        combined_pos += len;
        blk.pos += usize::from(entry.run);
        if blk.pos >= 64 {
            break;
        }
        if entry.level != 0 {
            let factor = dv_dequant_factor(blk.dct_mode, blk.q_idx, blk.class3, blk.pos);
            let mag = i64::from(entry.level.unsigned_abs()) * i64::from(factor);
            let scaled = ((mag + (1 << 13)) >> 14) as i32;
            blk.coeffs[scan[blk.pos]] = if entry.level < 0 { -scaled } else { scaled };
        }
    }
    if combined_pos <= partial_len {
        blk.partial.drain(..combined_pos);
    } else {
        let from_stream = combined_pos - partial_len;
        blk.partial.clear();
        stream.pos = (stream.pos + from_stream).min(stream.bits.len());
    }
}

/// Decoded IEC 61834 / SMPTE 314M DV25 frame in 8-bit planar YUV420p.
#[derive(Clone, Debug)]
pub struct DecodedDvFrame {
    pub width: usize,
    pub height: usize,
    pub pal: bool,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Decode one IEC 61834 / SMPTE 314M DV25 frame (120,000 bytes NTSC or 144,000 bytes PAL).
pub fn decode_dv_frame(frame: &[u8]) -> R<DecodedDvFrame> {
    if frame.len() < 320 || frame[0] != 0x1F || frame[1] != 0x07 {
        return Err("Invalid IEC 61834 / SMPTE 314M DV25 DIF header".into());
    }
    let pal = (frame[3] & 0x80) != 0;
    let apt = frame[4] & 7;
    let is_420 = pal && apt == 0;
    let (width, height, num_seqs, expected_bytes) = if pal {
        (720usize, 576usize, 12usize, DV_FRAME_BYTES_PAL)
    } else {
        (720usize, 480usize, 10usize, DV_FRAME_BYTES_NTSC)
    };
    if frame.len() < expected_bytes {
        return Err(format!(
            "DV25 frame truncated ({} < {expected_bytes} bytes)",
            frame.len()
        ));
    }

    let mut y_plane = vec![16u8; width * height];
    let mut cb_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cr_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cb_411 = if is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };
    let mut cr_411 = if is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };

    for seq in 0..num_seqs {
        let mut dif_idx = seq * DV_DIFS_PER_SEQ + 6;
        for slot in 0..27usize {
            if slot % 3 == 0 {
                dif_idx += 1;
            }
            let mut mb_states: Vec<[DvBlockState; 6]> = Vec::with_capacity(5);
            let mut vs_extra_bits: Vec<u8> = Vec::new();
            let mut vs_damaged = false;

            for m in 0..5usize {
                let dif = &frame[(dif_idx + m) * DV_DIF_SIZE..][..DV_DIF_SIZE];
                let qno = usize::from(dif[3] & 0x0F);
                let mut byte_pos = 4usize;
                let mut mb_extra_bits: Vec<u8> = Vec::new();
                let mut mb_damaged = false;
                let mut blocks: [DvBlockState; 6] = std::array::from_fn(|_| DvBlockState {
                    dct_mode: 0,
                    q_idx: 0,
                    class3: false,
                    pos: 0,
                    partial: Vec::new(),
                    coeffs: [0; 64],
                });
                for j in 0..6usize {
                    let bbits = BLOCK_BITS[j];
                    let bbytes = bbits / 8;
                    let mut bs = BitStream::from_bytes(&dif[byte_pos..byte_pos + bbytes], bbits);
                    byte_pos += bbytes;
                    let dc = bs.read_s32(9);
                    let dct_mode = bs.read_u32(1) as usize;
                    let class1 = bs.read_u32(2) as usize;
                    let blk = &mut blocks[j];
                    blk.dct_mode = dct_mode;
                    blk.q_idx = qno + DV_QUANT_OFFSET[class1];
                    blk.class3 = class1 == 3;
                    blk.coeffs[0] = dc * 4 + 1024;
                    dv_decode_ac_stream(&mut bs, blk);
                    if blk.pos >= 64 {
                        bs.push_remaining_to(&mut mb_extra_bits);
                    }
                    if blk.pos >= 64 && blk.pos < 127 {
                        mb_damaged = true;
                        vs_damaged = true;
                    }
                }
                if !mb_damaged && !mb_extra_bits.is_empty() {
                    let mut mb_stream = BitStream {
                        bits: mb_extra_bits,
                        pos: 0,
                    };
                    let mut finished_all = true;
                    for blk in &mut blocks {
                        if blk.pos < 64 && mb_stream.remaining() > 0 {
                            dv_decode_ac_stream(&mut mb_stream, blk);
                            if blk.pos < 64 {
                                finished_all = false;
                                break;
                            }
                            if blk.pos < 127 {
                                vs_damaged = true;
                            }
                        } else if blk.pos < 64 {
                            finished_all = false;
                        }
                    }
                    if finished_all {
                        mb_stream.push_remaining_to(&mut vs_extra_bits);
                    }
                }
                mb_states.push(blocks);
            }

            if !vs_damaged && !vs_extra_bits.is_empty() {
                let mut vs_stream = BitStream {
                    bits: vs_extra_bits,
                    pos: 0,
                };
                for blocks in &mut mb_states {
                    for blk in blocks.iter_mut() {
                        if blk.pos < 64 && vs_stream.remaining() > 0 {
                            dv_decode_ac_stream(&mut vs_stream, blk);
                        }
                    }
                }
            }

            for (m, blocks) in mb_states.iter().enumerate() {
                let (mb_x, mb_y) = if is_420 {
                    let x = (SHUF3[m] + slot / 3) << 1;
                    let y = (SERPENT1[slot] + ((seq + OFF[m]) % num_seqs) * 3) << 1;
                    (x, y)
                } else {
                    let i = (seq + OFF[m]) % num_seqs;
                    let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                    let x = L_START_SHUF[m] + k / 6;
                    let mut y = SERPENT2[k] + i * 6;
                    if x > 21 {
                        y = y * 2 - i * 6;
                    }
                    (x << 2, y)
                };

                let put_8x8 = |plane: &mut [u8], stride: usize, px: usize, py: usize, b: &[u8; 64]| {
                    for r in 0..8 {
                        let dy = py + r;
                        if dy >= height {
                            continue;
                        }
                        let dst = dy * stride + px;
                        let len = 8.min(stride.saturating_sub(px));
                        plane[dst..dst + len].copy_from_slice(&b[r * 8..r * 8 + len]);
                    }
                };

                let y_blocks: [[u8; 64]; 4] = std::array::from_fn(|idx| {
                    if blocks[idx].dct_mode == 0 {
                        dv_idct_88(&blocks[idx].coeffs)
                    } else {
                        dv_idct_248(&blocks[idx].coeffs)
                    }
                });
                let px = mb_x * 8;
                let py = mb_y * 8;
                let right_edge_411 = !is_420 && mb_x >= 88;
                if is_420 || right_edge_411 {
                    put_8x8(&mut y_plane, width, px, py, &y_blocks[0]);
                    put_8x8(&mut y_plane, width, px + 8, py, &y_blocks[1]);
                    put_8x8(&mut y_plane, width, px, py + 8, &y_blocks[2]);
                    put_8x8(&mut y_plane, width, px + 8, py + 8, &y_blocks[3]);
                } else {
                    for idx in 0..4 {
                        put_8x8(&mut y_plane, width, px + idx * 8, py, &y_blocks[idx]);
                    }
                }

                let cr_pix = if blocks[4].dct_mode == 0 {
                    dv_idct_88(&blocks[4].coeffs)
                } else {
                    dv_idct_248(&blocks[4].coeffs)
                };
                let cb_pix = if blocks[5].dct_mode == 0 {
                    dv_idct_88(&blocks[5].coeffs)
                } else {
                    dv_idct_248(&blocks[5].coeffs)
                };

                if is_420 {
                    let cx = (mb_x >> 1) * 8;
                    let cy = (mb_y >> 1) * 8;
                    put_8x8(&mut cr_420, width / 2, cx, cy, &cr_pix);
                    put_8x8(&mut cb_420, width / 2, cx, cy, &cb_pix);
                } else {
                    let cw411 = width / 4;
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    if right_edge_411 {
                        for r in 0..8 {
                            for c in 0..4 {
                                if cy + r < height && cx + c < cw411 {
                                    cr_411[(cy + r) * cw411 + cx + c] = cr_pix[r * 8 + c];
                                    cb_411[(cy + r) * cw411 + cx + c] = cb_pix[r * 8 + c];
                                }
                                if cy + 8 + r < height && cx + c < cw411 {
                                    cr_411[(cy + 8 + r) * cw411 + cx + c] = cr_pix[r * 8 + c + 4];
                                    cb_411[(cy + 8 + r) * cw411 + cx + c] = cb_pix[r * 8 + c + 4];
                                }
                            }
                        }
                    } else {
                        put_8x8(&mut cr_411, cw411, cx, cy, &cr_pix);
                        put_8x8(&mut cb_411, cw411, cx, cy, &cb_pix);
                    }
                }
            }
            dif_idx += 5;
        }
    }

    if !is_420 {
        let cw411 = width / 4;
        let cw420 = width / 2;
        let ch420 = height / 2;
        for row in 0..ch420 {
            let r0 = row * 2;
            let r1 = (r0 + 1).min(height - 1);
            for cx in 0..cw411 {
                let b = ((u16::from(cb_411[r0 * cw411 + cx])
                    + u16::from(cb_411[r1 * cw411 + cx])
                    + 1)
                    / 2) as u8;
                let r = ((u16::from(cr_411[r0 * cw411 + cx])
                    + u16::from(cr_411[r1 * cw411 + cx])
                    + 1)
                    / 2) as u8;
                cb_420[row * cw420 + cx * 2] = b;
                cb_420[row * cw420 + cx * 2 + 1] = b;
                cr_420[row * cw420 + cx * 2] = r;
                cr_420[row * cw420 + cx * 2 + 1] = r;
            }
        }
    }

    Ok(DecodedDvFrame {
        width,
        height,
        pal,
        y: y_plane,
        u: cb_420,
        v: cr_420,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dv25_pal_and_ntsc_spatial_round_trip_preserves_image_structure() {
        for &(fps_num, fps_den, expected_w, expected_h, expected_len) in &[
            (25u32, 1u32, 720usize, 576usize, DV_FRAME_BYTES_PAL),
            (30000u32, 1001u32, 720usize, 480usize, DV_FRAME_BYTES_NTSC),
        ] {
            let mut y = vec![0u8; expected_w * expected_h];
            let mut u = vec![128u8; (expected_w / 2) * (expected_h / 2)];
            let mut v = vec![128u8; (expected_w / 2) * (expected_h / 2)];
            for row in 0..expected_h {
                for col in 0..expected_w {
                    let stripe = if ((col / 48) + (row / 48)) % 2 == 0 { 40 } else { -40 };
                    let grad = ((col * 160 / expected_w) + 48) as i32 + stripe;
                    y[row * expected_w + col] = grad.clamp(16, 235) as u8;
                }
            }
            for row in 0..(expected_h / 2) {
                for col in 0..(expected_w / 2) {
                    u[row * (expected_w / 2) + col] = (80 + col * 96 / (expected_w / 2)) as u8;
                    v[row * (expected_w / 2) + col] = (176 - row * 96 / (expected_h / 2)) as u8;
                }
            }
            let (dif, w, h) =
                encode_dv_frame_yuv420p(&y, &u, &v, expected_w, expected_h, fps_num, fps_den)
                    .expect("encode dv");
            assert_eq!(dif.len(), expected_len);
            assert_eq!((w as usize, h as usize), (expected_w, expected_h));

            let dec = decode_dv_frame(&dif).expect("decode dv");
            assert_eq!((dec.width, dec.height), (expected_w, expected_h));
            let mse: f64 = y
                .iter()
                .zip(dec.y.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / y.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
            assert!(psnr > 30.0, "DV25 {expected_w}x{expected_h} PSNR too low: {psnr:.2} dB");
        }
    }
}
