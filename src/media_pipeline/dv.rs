//! IEC 61834 / SMPTE 314M DV25 video and audio decoder in pure Rust.
//!
//! Shared across legacy tape restoration and ingest workflows with zero
//! external dependencies and zero unsafe code.

use std::sync::OnceLock;

type R<T> = Result<T, String>;

pub const DV_DIF_SIZE: usize = 80;
pub const DV_SEQ_BYTES: usize = 150 * DV_DIF_SIZE; // 12,000 bytes per DIF sequence

const DV_AUDIO_SHUFFLE_525: [[usize; 9]; 10] = [
    [0, 30, 60, 20, 50, 80, 10, 40, 70],
    [6, 36, 66, 26, 56, 86, 16, 46, 76],
    [12, 42, 72, 2, 32, 62, 22, 52, 82],
    [18, 48, 78, 8, 38, 68, 28, 58, 88],
    [24, 54, 84, 14, 44, 74, 4, 34, 64],
    [1, 31, 61, 21, 51, 81, 11, 41, 71],
    [7, 37, 67, 27, 57, 87, 17, 47, 77],
    [13, 43, 73, 3, 33, 63, 23, 53, 83],
    [19, 49, 79, 9, 39, 69, 29, 59, 89],
    [25, 55, 85, 15, 45, 75, 5, 35, 65],
];

const DV_AUDIO_SHUFFLE_625: [[usize; 9]; 12] = [
    [0, 36, 72, 26, 62, 98, 16, 52, 88],
    [6, 42, 78, 32, 68, 104, 22, 58, 94],
    [12, 48, 84, 2, 38, 74, 28, 64, 100],
    [18, 54, 90, 8, 44, 80, 34, 70, 106],
    [24, 60, 96, 14, 50, 86, 4, 40, 76],
    [30, 66, 102, 20, 56, 92, 10, 46, 82],
    [1, 37, 73, 27, 63, 99, 17, 53, 89],
    [7, 43, 79, 33, 69, 105, 23, 59, 95],
    [13, 49, 85, 3, 39, 75, 29, 65, 101],
    [19, 55, 91, 9, 45, 81, 35, 71, 107],
    [25, 61, 97, 15, 51, 87, 5, 41, 77],
    [31, 67, 103, 21, 57, 93, 11, 47, 83],
];

const DV_ZIGZAG_88: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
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
struct DvVlcEntry {
    len: u8,
    run: u8,
    level: i16,
}

fn dv_vlc_table() -> &'static [DvVlcEntry; 65536] {
    static TABLE: OnceLock<Box<[DvVlcEntry; 65536]>> = OnceLock::new();
    TABLE.get_or_init(|| {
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
        let mut table = vec![
            DvVlcEntry {
                len: 16,
                run: 128,
                level: 0,
            };
            65536
        ]
        .into_boxed_slice();
        let mut code: u32 = 0;
        let mut prev_len: u8 = 0;
        for (len, run, level) in by_len {
            if prev_len > 0 {
                code = (code + 1) << (len - prev_len);
            }
            prev_len = len;
            let shift = 16 - u32::from(len);
            let start = (code << shift) as usize;
            let span = 1usize << shift;
            let entry = DvVlcEntry {
                len,
                run: run.saturating_add(1),
                level,
            };
            for slot in &mut table[start..start + span] {
                *slot = entry;
            }
        }
        table
            .try_into()
            .unwrap_or_else(|_| unreachable!("table length is 65536"))
    })
}

struct DvIdctTables {
    cos8: [[f64; 8]; 8],
    cos4: [[f64; 4]; 4],
}

fn dv_idct_tables() -> &'static DvIdctTables {
    static TABLES: OnceLock<DvIdctTables> = OnceLock::new();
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
        DvIdctTables { cos8, cos4 }
    })
}

fn dv_idct_88(block: &[i32; 64]) -> [u8; 64] {
    let t = dv_idct_tables();
    let mut horiz = [0.0f64; 64];
    for r in 0..8 {
        let row = r * 8;
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let v = block[row + u];
                if v != 0 {
                    sum += v as f64 * t.cos8[x][u];
                }
            }
            horiz[row + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += horiz[v * 8 + x] * t.cos8[y][v];
            }
            out[y * 8 + x] = sum.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn dv_idct_248(block: &[i32; 64]) -> [u8; 64] {
    let t = dv_idct_tables();
    let mut horiz = [0.0f64; 64];
    for r in 0..8 {
        let row = r * 8;
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let v = block[row + u];
                if v != 0 {
                    sum += v as f64 * t.cos8[x][u];
                }
            }
            horiz[row + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        let mut top_f = [0.0f64; 4];
        let mut bot_f = [0.0f64; 4];
        for k in 0..4 {
            let even = horiz[(2 * k) * 8 + x];
            let odd = horiz[(2 * k + 1) * 8 + x];
            top_f[k] = (even + odd) * std::f64::consts::FRAC_1_SQRT_2;
            bot_f[k] = (even - odd) * std::f64::consts::FRAC_1_SQRT_2;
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

#[derive(Default)]
struct BitStream {
    bits: Vec<u8>,
    pos: usize,
}

impl BitStream {
    fn from_bytes(bytes: &[u8], bit_count: usize) -> Self {
        let mut bits = Vec::with_capacity(bit_count);
        for i in 0..bit_count {
            let b = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
            bits.push(b);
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

fn dv_decode_ac_stream(stream: &mut BitStream, blk: &mut DvBlockState) {
    let table = dv_vlc_table();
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
                let s_idx = stream.pos + (idx - partial.len());
                *stream.bits.get(s_idx).unwrap_or(&0)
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
        let key = peek16(combined_pos, &blk.partial, stream) as usize;
        let entry = table[key];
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

/// True when `head` looks like a standard IEC 61834 / SMPTE 314M DV25 frame.
pub fn is_iec_dv_frame(head: &[u8]) -> bool {
    if head.len() < 320 {
        return false;
    }
    head[0] == 0x1F
        && head[1] == 0x07
        && (head[DV_DIF_SIZE] >> 5) == 1
        && (head[3 * DV_DIF_SIZE] >> 5) == 2
}

/// Metadata extracted from one real IEC 61834 / SMPTE 314M DV25 frame.
#[derive(Clone, Debug)]
pub struct DvStreamInfo {
    pub pal: bool,
    pub is_420: bool,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub frame_bytes: usize,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
    pub audio_bits: Option<u16>,
    pub audio_tracks: usize,
    pub timecode: Option<(u32, u32, u32, u32, bool)>,
}

/// One decoded DV25 8-bit 4:2:0 planar picture.
#[derive(Clone, Debug)]
pub struct DecodedDvFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

fn bcd_byte(b: u8, mask: u8) -> u32 {
    let v = b & mask;
    u32::from((v >> 4) * 10 + (v & 0x0F))
}

/// Inspect an IEC 61834 / SMPTE 314M DV25 frame header, subcode, and AAUX packs.
pub fn probe_iec_dv(frame: &[u8]) -> R<DvStreamInfo> {
    if !is_iec_dv_frame(frame) {
        return Err("Not a standard IEC 61834 DV25 frame".into());
    }
    let pal = (frame[3] & 0x80) != 0;
    let apt = frame[4] & 7;
    let is_420 = pal && apt == 0;
    let (width, height, fps, frame_bytes) = if pal {
        (720, 576, (25, 1), 12 * DV_SEQ_BYTES)
    } else {
        (720, 480, (30000, 1001), 10 * DV_SEQ_BYTES)
    };
    let mut timecode = None;
    for blk_idx in 1..=2 {
        let base = blk_idx * DV_DIF_SIZE;
        if base + DV_DIF_SIZE > frame.len() {
            break;
        }
        let blk = &frame[base..base + DV_DIF_SIZE];
        for ssyb in 0..6 {
            let off = 3 + ssyb * 8 + 3;
            if off + 5 <= DV_DIF_SIZE && blk[off] == 0x13 {
                let frames = bcd_byte(blk[off + 1], 0x3F);
                let drop_frame = (blk[off + 1] & 0x40) != 0;
                let seconds = bcd_byte(blk[off + 2], 0x7F);
                let minutes = bcd_byte(blk[off + 3], 0x7F);
                let hours = bcd_byte(blk[off + 4], 0x3F);
                if hours < 100 && minutes < 60 && seconds < 60 && frames < 30 {
                    timecode = Some((hours, minutes, seconds, frames, drop_frame));
                    break;
                }
            }
        }
        if timecode.is_some() {
            break;
        }
    }
    let (mut audio_sample_rate, mut audio_channels, mut audio_bits, mut audio_tracks) =
        (None, None, None, 0usize);
    let num_seqs = if pal { 12 } else { 10 };
    let seq_limit = (frame.len() / DV_SEQ_BYTES).min(num_seqs);
    let mut quant_mode = None;
    for seq in 0..seq_limit {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let blk_off = seq_base + (6 + a * 16) * DV_DIF_SIZE;
            if blk_off + 8 > frame.len() {
                break;
            }
            if frame[blk_off + 3] == 0x50 {
                let smp = (frame[blk_off + 7] >> 3) & 7;
                let qu = frame[blk_off + 7] & 7;
                let rate = match smp {
                    0 => Some(48_000),
                    1 => Some(44_100),
                    2 => Some(32_000),
                    _ => None,
                };
                if let Some(sr) = rate {
                    audio_sample_rate = Some(sr);
                    quant_mode = Some(qu);
                    audio_bits = Some(if qu == 1 { 12 } else { 16 });
                    audio_channels = Some(2);
                    break;
                }
            }
        }
        if audio_sample_rate.is_some() {
            break;
        }
    }
    if audio_sample_rate.is_some() {
        audio_tracks = 1;
        if quant_mode == Some(1) && seq_limit >= num_seqs {
            let half = num_seqs / 2;
            let mut has_second = false;
            for seq in half..num_seqs {
                let blk_off = seq * DV_SEQ_BYTES + 6 * DV_DIF_SIZE;
                if blk_off + 8 <= frame.len() && frame[blk_off + 3] == 0x50 {
                    has_second = true;
                    break;
                }
            }
            if has_second {
                audio_tracks = 2;
            }
        }
    }
    Ok(DvStreamInfo {
        pal,
        is_420,
        width,
        height,
        fps,
        frame_bytes,
        audio_sample_rate,
        audio_channels,
        audio_bits,
        audio_tracks,
        timecode,
    })
}

fn dv_audio_12to16(sample: u16) -> i16 {
    let sample = sample & 0x0FFF;
    if sample == 0x0800 {
        return 0;
    }
    let shift = (sample >> 8) & 0x0F;
    let s = sample as i32;
    let out = if shift < 0x02 {
        s
    } else if shift < 0x08 {
        let sh = (shift - 1) as i32;
        (s - 256 * sh) << sh
    } else if shift < 0x0E {
        let sh = (0x0E - shift) as i32;
        (((s - 0x1000) + (256 * sh + 1)) << sh) - 1
    } else {
        s - 0x1000
    };
    out.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// Extract PCM audio track(s) from one IEC 61834 DV25 frame.
/// Returns one interleaved stereo `Vec<f32>` per stereo track (1 track for 16-bit,
/// up to 2 tracks for 12-bit 4ch) plus sample rate.
pub fn decode_dv_frame_audio(frame: &[u8], pal: bool) -> Option<(u32, Vec<Vec<f32>>)> {
    let num_seqs = if pal { 12 } else { 10 };
    if frame.len() < num_seqs * DV_SEQ_BYTES {
        return None;
    }
    let half = num_seqs / 2;
    let stride = if pal { 108usize } else { 90usize };
    let mut found_pack: Option<[u8; 5]> = None;
    for seq in 0..num_seqs {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let off = seq_base + (6 + a * 16) * DV_DIF_SIZE;
            if frame[off + 3] == 0x50 {
                found_pack = Some([
                    frame[off + 3],
                    frame[off + 4],
                    frame[off + 5],
                    frame[off + 6],
                    frame[off + 7],
                ]);
                break;
            }
        }
        if found_pack.is_some() {
            break;
        }
    }
    let pack = found_pack?;
    let smp = (pack[4] >> 3) & 7;
    let quant = pack[4] & 7;
    if quant > 1 {
        return None;
    }
    let (sample_rate, min_samples) = match (pal, smp) {
        (false, 0) => (48_000u32, 1580usize),
        (false, 1) => (44_100, 1452),
        (false, 2) => (32_000, 1053),
        (true, 0) => (48_000, 1896),
        (true, 1) => (44_100, 1742),
        (true, 2) => (32_000, 1264),
        _ => return None,
    };
    let af_size = usize::from(pack[1] & 0x3F);
    let samples_per_ch = min_samples + af_size;
    let track_count = if quant == 1 {
        let has_second =
            (half..num_seqs).any(|seq| frame[seq * DV_SEQ_BYTES + 6 * DV_DIF_SIZE + 3] == 0x50);
        if has_second {
            2
        } else {
            1
        }
    } else {
        1
    };
    let mut tracks = vec![vec![0.0f32; samples_per_ch * 2]; track_count];
    for seq in 0..num_seqs {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let blk = &frame[seq_base + (6 + a * 16) * DV_DIF_SIZE..][..DV_DIF_SIZE];
            if quant == 0 {
                let base_slot = if pal {
                    DV_AUDIO_SHUFFLE_625[seq][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq][a]
                };
                for k in 0..36 {
                    let off = base_slot + k * stride;
                    if off >= samples_per_ch * 2 {
                        continue;
                    }
                    let hi = blk[8 + k * 2];
                    let lo = blk[8 + k * 2 + 1];
                    let raw = i16::from_be_bytes([hi, lo]);
                    let val = if raw == i16::MIN { 0 } else { raw };
                    tracks[0][off] = f32::from(val) / 32768.0;
                }
            } else {
                let track_idx = if seq >= half { 1 } else { 0 };
                if track_idx >= track_count {
                    continue;
                }
                let sh_l = if pal {
                    DV_AUDIO_SHUFFLE_625[seq % half][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq % half][a]
                };
                let sh_r = if pal {
                    DV_AUDIO_SHUFFLE_625[seq % half + half][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq % half + half][a]
                };
                for k in 0..24 {
                    let d = 8 + k * 3;
                    let lc = (u16::from(blk[d]) << 4) | u16::from(blk[d + 2] >> 4);
                    let rc = (u16::from(blk[d + 1]) << 4) | u16::from(blk[d + 2] & 0x0F);
                    let ls = if lc == 0x800 { 0 } else { dv_audio_12to16(lc) };
                    let rs = if rc == 0x800 { 0 } else { dv_audio_12to16(rc) };
                    let off_l = sh_l + k * stride;
                    let off_r = sh_r + k * stride;
                    if off_l < samples_per_ch * 2 {
                        tracks[track_idx][off_l] = f32::from(ls) / 32768.0;
                    }
                    if off_r < samples_per_ch * 2 {
                        tracks[track_idx][off_r] = f32::from(rs) / 32768.0;
                    }
                }
            }
        }
    }
    Some((sample_rate, tracks))
}

/// Decode one IEC 61834 / SMPTE 314M DV25 video frame into 8-bit 4:2:0 planar YUV.
pub fn decode_dv_frame_video(frame: &[u8]) -> R<DecodedDvFrame> {
    let info = probe_iec_dv(frame)?;
    if frame.len() < info.frame_bytes {
        return Err("DV frame is truncated".into());
    }
    let width = info.width as usize;
    let height = info.height as usize;
    let num_seqs = if info.pal { 12usize } else { 10usize };
    let mut y_plane = vec![16u8; width * height];
    let mut cb_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cr_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cb_411 = if info.is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };
    let mut cr_411 = if info.is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };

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

    for seq in 0..num_seqs {
        let mut dif_idx = seq * 150 + 6;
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
                let (mb_x, mb_y) = if info.is_420 {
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

                let put_8x8 =
                    |plane: &mut [u8], stride: usize, px: usize, py: usize, b: &[u8; 64]| {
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
                let right_edge_411 = !info.is_420 && mb_x >= 88;
                if info.is_420 || right_edge_411 {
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

                if info.is_420 {
                    let cx = (mb_x >> 1) * 8;
                    let cy = (mb_y >> 1) * 8;
                    let cstride = width / 2;
                    for r in 0..8 {
                        let dy = cy + r;
                        if dy >= height / 2 {
                            continue;
                        }
                        let dst = dy * cstride + cx;
                        let len = 8.min(cstride.saturating_sub(cx));
                        cr_420[dst..dst + len].copy_from_slice(&cr_pix[r * 8..r * 8 + len]);
                        cb_420[dst..dst + len].copy_from_slice(&cb_pix[r * 8..r * 8 + len]);
                    }
                } else if right_edge_411 {
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    let cstride = width / 4;
                    for r in 0..8 {
                        if cy + r < height && cx + 4 <= cstride {
                            let d0 = (cy + r) * cstride + cx;
                            cr_411[d0..d0 + 4].copy_from_slice(&cr_pix[r * 8..r * 8 + 4]);
                            cb_411[d0..d0 + 4].copy_from_slice(&cb_pix[r * 8..r * 8 + 4]);
                        }
                        if cy + 8 + r < height && cx + 4 <= cstride {
                            let d1 = (cy + 8 + r) * cstride + cx;
                            cr_411[d1..d1 + 4].copy_from_slice(&cr_pix[r * 8 + 4..r * 8 + 8]);
                            cb_411[d1..d1 + 4].copy_from_slice(&cb_pix[r * 8 + 4..r * 8 + 8]);
                        }
                    }
                } else {
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    let cstride = width / 4;
                    for r in 0..8 {
                        let dy = cy + r;
                        if dy >= height {
                            continue;
                        }
                        let dst = dy * cstride + cx;
                        let len = 8.min(cstride.saturating_sub(cx));
                        cr_411[dst..dst + len].copy_from_slice(&cr_pix[r * 8..r * 8 + len]);
                        cb_411[dst..dst + len].copy_from_slice(&cb_pix[r * 8..r * 8 + len]);
                    }
                }
            }

            dif_idx += 5;
        }
    }

    if !info.is_420 {
        let cw411 = width / 4;
        let cw420 = width / 2;
        let ch420 = height / 2;
        for cy in 0..ch420 {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(height - 1);
            for cx in 0..cw420 {
                let sx0 = cx / 2;
                let sx1 = (sx0 + 1).min(cw411 - 1);
                let sample = |plane: &[u8]| -> u8 {
                    let a0 = u32::from(plane[y0 * cw411 + sx0]);
                    let a1 = u32::from(plane[y1 * cw411 + sx0]);
                    let avg0 = (a0 + a1 + 1) / 2;
                    if cx % 2 == 0 {
                        avg0 as u8
                    } else {
                        let b0 = u32::from(plane[y0 * cw411 + sx1]);
                        let b1 = u32::from(plane[y1 * cw411 + sx1]);
                        let avg1 = (b0 + b1 + 1) / 2;
                        ((avg0 + avg1 + 1) / 2) as u8
                    }
                };
                cb_420[cy * cw420 + cx] = sample(&cb_411);
                cr_420[cy * cw420 + cx] = sample(&cr_411);
            }
        }
    }

    Ok(DecodedDvFrame {
        width,
        height,
        y: y_plane,
        u: cb_420,
        v: cr_420,
    })
}
