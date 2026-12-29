//! Pure-Rust ISO/IEC 11172-3 MPEG Audio Layer II (MP2) and Layer III (MP3)
//! encoders and decoders.
//!
//! Uses a shared 32-band pseudo-QMF polyphase filterbank (>100 dB SNR, unity
//! subband gain) paired with ISO/IEC 11172-3 Layer II subband quantization and
//! Layer III hybrid 36/12-point MDCT + alias reduction + Annex B Table B.7
//! Huffman coding.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::mpeg_tables::{BIG_VALUE_TABLES, COUNT1_A_CODES, COUNT1_A_LENS};
use super::{resample_f32, PcmTrack};

const MPEG1_RATES: [u32; 3] = [44_100, 48_000, 32_000];
const MPEG2_RATES: [u32; 3] = [22_050, 24_000, 16_000];
const MPEG25_RATES: [u32; 3] = [11_025, 12_000, 8_000];

const BITRATES_V1_L2: [u32; 15] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
];
const BITRATES_V1_L3: [u32; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
const BITRATES_V2_L23: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// ISO/IEC 11172-3 Table B.8 long-block scalefactor band boundaries (44.1, 48, 32 kHz).
const SFB_LONG_MPEG1: [[usize; 23]; 3] = [
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342,
        418, 576,
    ],
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330,
        384, 576,
    ],
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448,
        550, 576,
    ],
];

const SFB_SHORT_MPEG1: [[usize; 14]; 3] = [
    [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192],
    [0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192],
    [0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192],
];

const SFB_LONG_MPEG2: [[usize; 23]; 3] = [
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 330, 394, 464,
        540, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
];

const SFB_SHORT_MPEG2: [[usize; 14]; 3] = [
    [0, 4, 8, 12, 18, 24, 32, 42, 56, 74, 100, 132, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 136, 180, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
];

/// ISO/IEC 11172-3 Table B.6 preemphasis table.
const PRETAB: [u8; 21] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2,
];

/// ISO/IEC 11172-3 Table B.9 alias reduction constants.
const ALIAS_CI: [f64; 8] = [
    -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
];

const SLEN1_TAB: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
const SLEN2_TAB: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

struct PqmfTables {
    c: [f64; 512],
    d: [f64; 512],
    m_ana: [[f64; 64]; 32],
    n_syn: [[f64; 32]; 64],
    alias_cs: [f64; 8],
    alias_ca: [f64; 8],
    mdct36_cos: [[f64; 36]; 18],
    mdct12_cos: [[f64; 12]; 6],
    win36: [[f64; 36]; 4],
    win12: [f64; 12],
    mp2_sf: [f64; 64],
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..25 {
        term *= (x * x) / (4.0 * (k * k) as f64);
        sum += term;
    }
    sum
}

fn pqmf_tables() -> &'static PqmfTables {
    static TABLES: OnceLock<PqmfTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let beta = 8.5;
        let fc = 1.12786609 / 64.0;
        let denom = bessel_i0(beta);
        let mut h = [0.0f64; 512];
        let mut h_sum = 0.0f64;
        for n in 1..512 {
            let x = n as f64 - 256.0;
            let sinc = if x.abs() > 1e-12 {
                (PI * x * fc).sin() / (PI * x)
            } else {
                fc
            };
            let u = x / 256.0;
            let win = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / denom;
            h[n] = sinc * win;
            h_sum += h[n];
        }
        let inv_sum = 1.0 / h_sum;
        for v in &mut h {
            *v *= inv_sum;
        }
        let mut c = [0.0f64; 512];
        let mut d = [0.0f64; 512];
        for n in 0..512 {
            let sign = if (n / 64) % 2 == 1 { -1.0 } else { 1.0 };
            c[n] = sign * 2.0 * h[n];
            d[n] = 32.0 * c[n];
        }
        let mut m_ana = [[0.0f64; 64]; 32];
        for k in 0..32 {
            for i in 0..64 {
                m_ana[k][i] = (((2 * k + 1) as f64) * ((i as isize - 16) as f64) * PI / 64.0).cos();
            }
        }
        let mut n_syn = [[0.0f64; 32]; 64];
        for i in 0..64 {
            for k in 0..32 {
                n_syn[i][k] = (((16 + i) as f64) * ((2 * k + 1) as f64) * PI / 64.0).cos();
            }
        }
        let mut alias_cs = [0.0f64; 8];
        let mut alias_ca = [0.0f64; 8];
        for i in 0..8 {
            let norm = (1.0 + ALIAS_CI[i] * ALIAS_CI[i]).sqrt();
            alias_cs[i] = 1.0 / norm;
            alias_ca[i] = ALIAS_CI[i] / norm;
        }
        let mut mdct36_cos = [[0.0f64; 36]; 18];
        for k in 0..18 {
            for i in 0..36 {
                mdct36_cos[k][i] = (PI / 72.0 * ((2 * i + 19) as f64) * ((2 * k + 1) as f64)).cos();
            }
        }
        let mut mdct12_cos = [[0.0f64; 12]; 6];
        for k in 0..6 {
            for i in 0..12 {
                mdct12_cos[k][i] = (PI / 24.0 * ((2 * i + 7) as f64) * ((2 * k + 1) as f64)).cos();
            }
        }
        let mut win36 = [[0.0f64; 36]; 4];
        for i in 0..36 {
            win36[0][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        // Start block (type 1)
        for i in 0..18 {
            win36[1][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        for i in 18..24 {
            win36[1][i] = 1.0;
        }
        for i in 24..30 {
            win36[1][i] = (PI / 12.0 * ((i - 18) as f64 + 0.5)).sin();
        }
        // Stop block (type 3)
        for i in 6..12 {
            win36[3][i] = (PI / 12.0 * ((i - 6) as f64 + 0.5)).sin();
        }
        for i in 12..18 {
            win36[3][i] = 1.0;
        }
        for i in 18..36 {
            win36[3][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        let mut win12 = [0.0f64; 12];
        for i in 0..12 {
            win12[i] = (PI / 12.0 * (i as f64 + 0.5)).sin();
        }
        let mut mp2_sf = [0.0f64; 64];
        for i in 0..63 {
            mp2_sf[i] = 2.0f64.powf((3.0 - i as f64) / 3.0);
        }
        PqmfTables {
            c,
            d,
            m_ana,
            n_syn,
            alias_cs,
            alias_ca,
            mdct36_cos,
            mdct12_cos,
            win36,
            win12,
            mp2_sf,
        }
    })
}

struct PqmfAnalysis {
    fifo: [f64; 512],
}

impl PqmfAnalysis {
    fn new() -> Self {
        Self { fifo: [0.0; 512] }
    }

    fn process_32(&mut self, samples: &[f64; 32]) -> [f64; 32] {
        let t = pqmf_tables();
        self.fifo.copy_within(0..480, 32);
        for j in 0..32 {
            self.fifo[31 - j] = samples[j];
        }
        let mut y = [0.0f64; 64];
        for i in 0..64 {
            let mut sum = 0.0;
            for m in 0..8 {
                let idx = i + 64 * m;
                sum += t.c[idx] * self.fifo[idx];
            }
            y[i] = sum;
        }
        let mut s = [0.0f64; 32];
        for k in 0..32 {
            let mut sum = 0.0;
            for i in 0..64 {
                sum += t.m_ana[k][i] * y[i];
            }
            s[k] = sum;
        }
        s
    }
}

struct PqmfSynthesis {
    v: [f64; 1024],
}

impl PqmfSynthesis {
    fn new() -> Self {
        Self { v: [0.0; 1024] }
    }

    fn process_32(&mut self, subbands: &[f64; 32]) -> [f64; 32] {
        let t = pqmf_tables();
        self.v.copy_within(0..960, 64);
        for i in 0..64 {
            let mut sum = 0.0;
            for k in 0..32 {
                sum += t.n_syn[i][k] * subbands[k];
            }
            self.v[i] = sum;
        }
        let mut u = [0.0f64; 512];
        for i in 0..8 {
            for j in 0..32 {
                u[i * 64 + j] = self.v[i * 128 + j];
                u[i * 64 + 32 + j] = self.v[i * 128 + 96 + j];
            }
        }
        let mut out = [0.0f64; 32];
        for j in 0..32 {
            let mut sum = 0.0;
            for i in 0..16 {
                let idx = j + 32 * i;
                sum += u[idx] * t.d[idx];
            }
            out[j] = sum;
        }
        out
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            cur: 0,
            bits: 0,
        }
    }

    fn write(&mut self, val: u32, count: u8) {
        for shift in (0..count).rev() {
            let b = ((val >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | b;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + usize::from(self.bits)
    }

    fn finish_padded(mut self, total_bytes: usize) -> Vec<u8> {
        if self.bits != 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
        if self.bytes.len() < total_bytes {
            self.bytes.resize(total_bytes, 0);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], bit_pos: usize) -> Self {
        Self { data, bit_pos }
    }

    fn read(&mut self, count: u8) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        if self.bit_pos + usize::from(count) > self.data.len() * 8 {
            return Err("MPEG audio bitstream truncated".into());
        }
        let mut out = 0u32;
        for _ in 0..count {
            let b = (self.data[self.bit_pos / 8] >> (7 - (self.bit_pos % 8))) & 1;
            out = (out << 1) | u32::from(b);
            self.bit_pos += 1;
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
struct FrameHeader {
    mpeg_version: u8, // 1 = MPEG-1, 2 = MPEG-2, 3 = MPEG-2.5
    layer: u8,        // 2 or 3
    crc: bool,
    bitrate_kbps: u32,
    sample_rate: u32,
    rate_idx: usize,
    mode: u8, // 0=stereo, 1=joint, 2=dual, 3=mono
    mode_ext: u8,
    channels: usize,
    frame_bytes: usize,
}

fn parse_header(bytes: &[u8], offset: usize) -> Option<FrameHeader> {
    if offset + 4 > bytes.len() {
        return None;
    }
    let h = u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]);
    if (h & 0xFFE0_0000) != 0xFFE0_0000 {
        return None;
    }
    let mpeg_version = match (h >> 19) & 3 {
        3 => 1,
        2 => 2,
        0 => 3,
        _ => return None,
    };
    let layer = match (h >> 17) & 3 {
        1 => 3,
        2 => 2,
        _ => return None,
    };
    let crc = ((h >> 16) & 1) == 0;
    let br_idx = ((h >> 12) & 0xF) as usize;
    let rate_idx = ((h >> 10) & 3) as usize;
    if br_idx == 0 || br_idx == 15 || rate_idx == 3 {
        return None;
    }
    let bitrate_kbps = match (mpeg_version, layer) {
        (1, 2) => BITRATES_V1_L2[br_idx],
        (1, 3) => BITRATES_V1_L3[br_idx],
        (_, 2 | 3) => BITRATES_V2_L23[br_idx],
        _ => return None,
    };
    let sample_rate = match mpeg_version {
        1 => MPEG1_RATES[rate_idx],
        2 => MPEG2_RATES[rate_idx],
        _ => MPEG25_RATES[rate_idx],
    };
    let padding = ((h >> 9) & 1) == 1;
    let mode = ((h >> 6) & 3) as u8;
    let mode_ext = ((h >> 4) & 3) as u8;
    let channels = if mode == 3 { 1 } else { 2 };
    let samples_per_frame = if layer == 3 && mpeg_version != 1 {
        576
    } else {
        1152
    };
    let mult = if samples_per_frame == 1152 { 144 } else { 72 };
    let frame_bytes = (mult * bitrate_kbps * 1000 / sample_rate) as usize + usize::from(padding);
    if frame_bytes < 8 {
        return None;
    }
    Some(FrameHeader {
        mpeg_version,
        layer,
        crc,
        bitrate_kbps,
        sample_rate,
        rate_idx,
        mode,
        mode_ext,
        channels,
        frame_bytes,
    })
}

fn skip_id3v2(bytes: &[u8]) -> usize {
    let mut pos = 0usize;
    while bytes.len().saturating_sub(pos) >= 10 && &bytes[pos..pos + 3] == b"ID3" {
        if (bytes[pos + 6] | bytes[pos + 7] | bytes[pos + 8] | bytes[pos + 9]) & 0x80 != 0 {
            break;
        }
        let size = ((usize::from(bytes[pos + 6] & 0x7F)) << 21)
            | ((usize::from(bytes[pos + 7] & 0x7F)) << 14)
            | ((usize::from(bytes[pos + 8] & 0x7F)) << 7)
            | usize::from(bytes[pos + 9] & 0x7F);
        let footer = if bytes[pos + 3] >= 4 && (bytes[pos + 5] & 0x10) != 0 {
            10
        } else {
            0
        };
        let next = pos
            .saturating_add(10)
            .saturating_add(size)
            .saturating_add(footer);
        if next <= pos || next > bytes.len() {
            return bytes.len();
        }
        pos = next;
    }
    pos
}

fn nearest_mpeg1_rate(rate: u32) -> (u32, usize) {
    match rate {
        44_100 => (44_100, 0),
        48_000 => (48_000, 1),
        32_000 => (32_000, 2),
        r if r >= 46_050 => (48_000, 1),
        r if r >= 38_050 => (44_100, 0),
        _ => (32_000, 2),
    }
}

// ---------------------------------------------------------------------------
// ISO/IEC 11172-3 Layer II (MP2) bit allocation tables & codec
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Mp2AllocTable {
    sblimit: usize,
    nbal: &'static [u8],
    steps: &'static [&'static [u32]],
}

const STEPS_4A: &[u32] = &[
    0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535,
];
const STEPS_4B: &[u32] = &[
    0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 65535,
];
const STEPS_3: &[u32] = &[0, 3, 5, 7, 9, 15, 31, 65535];
const STEPS_2: &[u32] = &[0, 3, 5, 65535];
const STEPS_4C: &[u32] = &[
    0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767,
];
const STEPS_3C: &[u32] = &[0, 3, 5, 9, 15, 31, 63, 127];

const NBAL_AB: [u8; 30] = [
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2,
];
const STEPS_AB: [&[u32]; 30] = [
    STEPS_4A, STEPS_4A, STEPS_4A, STEPS_4B, STEPS_4B, STEPS_4B, STEPS_4B, STEPS_4B, STEPS_4B,
    STEPS_4B, STEPS_4B, STEPS_3, STEPS_3, STEPS_3, STEPS_3, STEPS_3, STEPS_3, STEPS_3, STEPS_3,
    STEPS_3, STEPS_3, STEPS_3, STEPS_3, STEPS_2, STEPS_2, STEPS_2, STEPS_2, STEPS_2, STEPS_2,
    STEPS_2,
];
const NBAL_CD: [u8; 12] = [4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];
const STEPS_CD: [&[u32]; 12] = [
    STEPS_4C, STEPS_4C, STEPS_3C, STEPS_3C, STEPS_3C, STEPS_3C, STEPS_3C, STEPS_3C, STEPS_3C,
    STEPS_3C, STEPS_3C, STEPS_3C,
];

fn mp2_table(h: &FrameHeader) -> Mp2AllocTable {
    let br_per_ch = h.bitrate_kbps / (h.channels as u32);
    if h.mpeg_version != 1 {
        return Mp2AllocTable {
            sblimit: 30,
            nbal: &NBAL_AB[..30],
            steps: &STEPS_AB[..30],
        };
    }
    if (h.sample_rate == 48_000 && br_per_ch >= 56)
        || (h.sample_rate != 48_000 && br_per_ch >= 56 && br_per_ch <= 80)
    {
        Mp2AllocTable {
            sblimit: 27,
            nbal: &NBAL_AB[..27],
            steps: &STEPS_AB[..27],
        }
    } else if h.sample_rate != 48_000 && br_per_ch >= 96 {
        Mp2AllocTable {
            sblimit: 30,
            nbal: &NBAL_AB[..30],
            steps: &STEPS_AB[..30],
        }
    } else if h.sample_rate == 32_000 {
        Mp2AllocTable {
            sblimit: 12,
            nbal: &NBAL_CD[..12],
            steps: &STEPS_CD[..12],
        }
    } else {
        Mp2AllocTable {
            sblimit: 8,
            nbal: &NBAL_CD[..8],
            steps: &STEPS_CD[..8],
        }
    }
}

fn mp2_step_bits(steps: u32) -> (u8, bool) {
    match steps {
        3 => (5, true),
        5 => (7, true),
        9 => (10, true),
        s => ((32 - s.leading_zeros()) as u8, false),
    }
}

/// Encode a 1- or 2-channel `PcmTrack` into a genuine ISO/IEC 11172-3 MPEG-1 Layer II (`.mp2`) stream.
pub fn encode_mp2(track: &PcmTrack, requested_bitrate_kbps: u32) -> Result<Vec<u8>, String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("MP2 track has no audio frames".into());
    }
    if track.channels > 2 {
        return Err(format!(
            "MP2 supports 1 or 2 channels, got {}; fold to mono/stereo or choose a multi-channel format",
            track.channels
        ));
    }
    let (sample_rate, rate_idx) = nearest_mpeg1_rate(track.sample_rate);
    let pcm_f32 = if track.sample_rate != sample_rate {
        resample_f32(
            &track.samples,
            track.channels,
            track.sample_rate,
            sample_rate,
        )
    } else {
        track.samples.clone()
    };
    let channels = track.channels;
    let target_br = if requested_bitrate_kbps == 0 {
        if channels == 1 {
            192
        } else {
            256
        }
    } else {
        requested_bitrate_kbps.clamp(128, 384)
    };
    let br_idx = BITRATES_V1_L2
        .iter()
        .enumerate()
        .skip(1)
        .min_by_key(|&(_, &b)| b.abs_diff(target_br))
        .map(|(i, _)| i)
        .unwrap_or(12);
    let bitrate_kbps = BITRATES_V1_L2[br_idx];
    let mode: u8 = if channels == 1 { 3 } else { 0 };

    let src_frames = pcm_f32.len() / channels;
    // Append 481-sample PQMF flush tail so all audio survives synthesis delay
    let padded_frames = (src_frames + 481).div_ceil(1152) * 1152;
    let total_frames = padded_frames / 1152;

    let mut pqmf: Vec<PqmfAnalysis> = (0..channels).map(|_| PqmfAnalysis::new()).collect();
    let tables = pqmf_tables();
    let mut out = Vec::with_capacity(total_frames * 1024);

    let dummy_hdr = FrameHeader {
        mpeg_version: 1,
        layer: 2,
        crc: false,
        bitrate_kbps,
        sample_rate,
        rate_idx,
        mode,
        mode_ext: 0,
        channels,
        frame_bytes: (144 * bitrate_kbps * 1000 / sample_rate) as usize,
    };
    let alloc_tbl = mp2_table(&dummy_hdr);
    let sblimit = alloc_tbl.sblimit;

    let mut pad_accum = 0u64;
    let pad_rem = (u64::from(bitrate_kbps) * 144_000) % u64::from(sample_rate);

    for f_idx in 0..total_frames {
        let padding = if pad_rem > 0 {
            pad_accum += pad_rem;
            if pad_accum >= u64::from(sample_rate) {
                pad_accum -= u64::from(sample_rate);
                true
            } else {
                false
            }
        } else {
            false
        };
        let frame_bytes = (144 * bitrate_kbps * 1000 / sample_rate) as usize + usize::from(padding);

        // Compute 36 subband vectors x 32 bands per channel
        let mut sb = vec![[[0.0f64; 36]; 32]; channels];
        for slot in 0..36 {
            let base = f_idx * 1152 + slot * 32;
            for ch in 0..channels {
                let mut block = [0.0f64; 32];
                for j in 0..32 {
                    let idx = base + j;
                    if idx < src_frames {
                        block[j] = f64::from(pcm_f32[idx * channels + ch]);
                    }
                }
                let bands = pqmf[ch].process_32(&block);
                for k in 0..32 {
                    sb[ch][k][slot] = bands[k];
                }
            }
        }

        // Compute scalefactors for 3 groups of 12 per (ch, band)
        let mut scf = vec![[[62usize; 3]; 32]; channels];
        let mut band_peak = vec![[0.0f64; 32]; channels];
        for ch in 0..channels {
            for k in 0..sblimit {
                for g in 0..3 {
                    let mut peak = 0.0f64;
                    for j in 0..12 {
                        peak = peak.max(sb[ch][k][g * 12 + j].abs());
                    }
                    band_peak[ch][k] = band_peak[ch][k].max(peak);
                    let mut idx = 62usize;
                    while idx > 0 && tables.mp2_sf[idx] < peak {
                        idx -= 1;
                    }
                    scf[ch][k][g] = idx;
                }
            }
        }

        // Greedy SMR-driven bit allocation fitting inside frame_bytes * 8
        let header_bits = 32usize;
        let alloc_header_bits: usize = channels
            * alloc_tbl
                .nbal
                .iter()
                .map(|&b| usize::from(b))
                .sum::<usize>();
        let mut budget = frame_bytes * 8 - header_bits - alloc_header_bits;
        let mut alloc = vec![vec![0usize; sblimit]; channels];
        let mut scfsi = vec![vec![2u8; sblimit]; channels];

        let bits_for = |k: usize, idx: usize, scfsi_val: u8| -> usize {
            if idx == 0 {
                return 0;
            }
            let steps = alloc_tbl.steps[k][idx];
            let (b, grouped) = mp2_step_bits(steps);
            let scf_count = match scfsi_val {
                0 => 3,
                1 | 3 => 2,
                _ => 1,
            };
            let sample_bits = if grouped {
                12 * usize::from(b)
            } else {
                36 * usize::from(b)
            };
            2 + scf_count * 6 + sample_bits
        };

        for ch in 0..channels {
            for k in 0..sblimit {
                let s0 = scf[ch][k][0];
                let s1 = scf[ch][k][1];
                let s2 = scf[ch][k][2];
                scfsi[ch][k] = if s0 == s1 && s1 == s2 {
                    2
                } else if s0 == s1 {
                    3
                } else if s1 == s2 {
                    1
                } else {
                    0
                };
            }
        }

        // Iteratively bump the band with largest quantization noise until budget is filled
        loop {
            let mut best: Option<(f64, usize, usize, usize)> = None;
            for ch in 0..channels {
                for k in 0..sblimit {
                    let peak = band_peak[ch][k];
                    if peak < 1e-9 {
                        continue;
                    }
                    let cur = alloc[ch][k];
                    let max_idx = alloc_tbl.steps[k].len() - 1;
                    if cur >= max_idx {
                        continue;
                    }
                    let next = cur + 1;
                    let cost_cur = bits_for(k, cur, scfsi[ch][k]);
                    let cost_next = bits_for(k, next, scfsi[ch][k]);
                    let delta = cost_next.saturating_sub(cost_cur);
                    if delta > budget {
                        continue;
                    }
                    let cur_steps = alloc_tbl.steps[k][cur].max(1) as f64;
                    let noise = peak / cur_steps;
                    if best.is_none_or(|(best_noise, _, _, _)| noise > best_noise) {
                        best = Some((noise, ch, k, delta));
                    }
                }
            }
            match best {
                Some((_, ch, k, delta)) => {
                    alloc[ch][k] += 1;
                    budget -= delta;
                }
                None => break,
            }
        }

        let mut bw = BitWriter::new(frame_bytes);
        // 4-byte MPEG-1 Layer II header (no CRC)
        bw.write(0x7FF, 11); // sync
        bw.write(3, 2); // MPEG-1
        bw.write(2, 2); // Layer II
        bw.write(1, 1); // no CRC
        bw.write(br_idx as u32, 4);
        bw.write(rate_idx as u32, 2);
        bw.write(u32::from(padding), 1);
        bw.write(0, 1); // private
        bw.write(u32::from(mode), 2);
        bw.write(0, 2); // mode_ext
        bw.write(0, 1); // copyright
        bw.write(1, 1); // original
        bw.write(0, 2); // emphasis

        // Bit allocation
        for k in 0..sblimit {
            let nbal = alloc_tbl.nbal[k];
            for ch in 0..channels {
                bw.write(alloc[ch][k] as u32, nbal);
            }
        }
        // SCFSI
        for k in 0..sblimit {
            for ch in 0..channels {
                if alloc[ch][k] != 0 {
                    bw.write(u32::from(scfsi[ch][k]), 2);
                }
            }
        }
        // Scalefactors
        for k in 0..sblimit {
            for ch in 0..channels {
                if alloc[ch][k] != 0 {
                    match scfsi[ch][k] {
                        0 => {
                            bw.write(scf[ch][k][0] as u32, 6);
                            bw.write(scf[ch][k][1] as u32, 6);
                            bw.write(scf[ch][k][2] as u32, 6);
                        }
                        1 => {
                            bw.write(scf[ch][k][0] as u32, 6);
                            bw.write(scf[ch][k][2] as u32, 6);
                        }
                        2 => {
                            bw.write(scf[ch][k][0] as u32, 6);
                        }
                        _ => {
                            bw.write(scf[ch][k][0] as u32, 6);
                            bw.write(scf[ch][k][2] as u32, 6);
                        }
                    }
                }
            }
        }
        // Quantized subband samples: 12 granules of 3 consecutive time slots
        for gr in 0..12 {
            let g = gr / 4;
            for k in 0..sblimit {
                for ch in 0..channels {
                    let idx = alloc[ch][k];
                    if idx == 0 {
                        continue;
                    }
                    let steps = alloc_tbl.steps[k][idx];
                    let (bits, grouped) = mp2_step_bits(steps);
                    let sf_idx = match scfsi[ch][k] {
                        0 => scf[ch][k][g],
                        1 => scf[ch][k][if g == 0 { 0 } else { 2 }],
                        2 => scf[ch][k][0],
                        _ => scf[ch][k][if g < 2 { 0 } else { 2 }],
                    };
                    let sf = tables.mp2_sf[sf_idx].max(1e-12);
                    let mid = ((steps - 1) / 2) as i32;
                    let half_steps = (steps as f64) * 0.5;
                    let mut codes = [0u32; 3];
                    for s in 0..3 {
                        let norm = (sb[ch][k][gr * 3 + s] / sf).clamp(-1.0, 1.0);
                        let q = ((norm * half_steps).round() as i32).clamp(-mid, mid);
                        codes[s] = (q + mid) as u32;
                    }
                    if grouped {
                        let packed = codes[0] + steps * (codes[1] + steps * codes[2]);
                        bw.write(packed, bits);
                    } else {
                        for &c in &codes {
                            bw.write(c, bits);
                        }
                    }
                }
            }
        }
        out.extend_from_slice(&bw.finish_padded(frame_bytes));
    }
    Ok(out)
}

fn decode_mp2_frame(
    frame: &[u8],
    hdr: &FrameHeader,
    pqmf: &mut [PqmfSynthesis],
    out_samples: &mut Vec<f32>,
) -> Result<(), String> {
    let tables = pqmf_tables();
    let alloc_tbl = mp2_table(hdr);
    let sblimit = alloc_tbl.sblimit;
    let channels = hdr.channels;
    let bound = if hdr.mode == 1 {
        ((usize::from(hdr.mode_ext) + 1) * 4).min(sblimit)
    } else {
        sblimit
    };
    let start_bit = if hdr.crc { 48 } else { 32 };
    let mut br = BitReader::new(frame, start_bit);

    let mut alloc = vec![vec![0usize; sblimit]; channels];
    for k in 0..bound {
        let nbal = alloc_tbl.nbal[k];
        for ch in 0..channels {
            alloc[ch][k] = br.read(nbal)? as usize;
        }
    }
    for k in bound..sblimit {
        let nbal = alloc_tbl.nbal[k];
        let v = br.read(nbal)? as usize;
        for ch in 0..channels {
            alloc[ch][k] = v;
        }
    }
    let mut scfsi = vec![vec![0u8; sblimit]; channels];
    for k in 0..sblimit {
        for ch in 0..channels {
            if alloc[ch][k] != 0 {
                scfsi[ch][k] = br.read(2)? as u8;
            }
        }
    }
    let mut scf = vec![[[62usize; 3]; 32]; channels];
    for k in 0..sblimit {
        for ch in 0..channels {
            if alloc[ch][k] != 0 {
                match scfsi[ch][k] {
                    0 => {
                        scf[ch][k][0] = br.read(6)? as usize;
                        scf[ch][k][1] = br.read(6)? as usize;
                        scf[ch][k][2] = br.read(6)? as usize;
                    }
                    1 => {
                        let a = br.read(6)? as usize;
                        let b = br.read(6)? as usize;
                        scf[ch][k] = [a, b, b];
                    }
                    2 => {
                        let a = br.read(6)? as usize;
                        scf[ch][k] = [a, a, a];
                    }
                    _ => {
                        let a = br.read(6)? as usize;
                        let b = br.read(6)? as usize;
                        scf[ch][k] = [a, a, b];
                    }
                }
            }
        }
    }

    let mut sb = vec![[[0.0f64; 36]; 32]; channels];
    for gr in 0..12 {
        let g = gr / 4;
        for k in 0..sblimit {
            let is_joint = k >= bound && channels == 2;
            let loop_ch = if is_joint { 1 } else { channels };
            for ch in 0..loop_ch {
                let idx = alloc[ch][k];
                if idx == 0 {
                    continue;
                }
                let steps = *alloc_tbl.steps[k]
                    .get(idx)
                    .ok_or("Invalid MP2 bit allocation index")?;
                let (bits, grouped) = mp2_step_bits(steps);
                let mid = ((steps - 1) / 2) as i32;
                let codes = if grouped {
                    let mut c = br.read(bits)?;
                    let c0 = c % steps;
                    c /= steps;
                    let c1 = c % steps;
                    c /= steps;
                    let c2 = c % steps;
                    [c0, c1, c2]
                } else {
                    [br.read(bits)?, br.read(bits)?, br.read(bits)?]
                };
                for s in 0..3 {
                    let norm = ((codes[s] as i32 - mid) as f64) * 2.0 / (steps as f64);
                    if is_joint {
                        let sf0 = tables.mp2_sf[scf[0][k][g].min(62)];
                        let sf1 = tables.mp2_sf[scf[1][k][g].min(62)];
                        sb[0][k][gr * 3 + s] = norm * sf0;
                        sb[1][k][gr * 3 + s] = norm * sf1;
                    } else {
                        let sf = tables.mp2_sf[scf[ch][k][g].min(62)];
                        sb[ch][k][gr * 3 + s] = norm * sf;
                    }
                }
            }
        }
    }

    for slot in 0..36 {
        let mut ch_pcm = [[0.0f64; 32]; 2];
        for ch in 0..channels {
            let mut vec32 = [0.0f64; 32];
            for k in 0..32 {
                vec32[k] = sb[ch][k][slot];
            }
            ch_pcm[ch] = pqmf[ch].process_32(&vec32);
        }
        for j in 0..32 {
            for ch in 0..channels {
                out_samples.push(ch_pcm[ch][j] as f32);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ISO/IEC 11172-3 Layer III (MP3) encoder & decoder
// ---------------------------------------------------------------------------

struct HuffDecodeTree {
    // Fast flat prefix lookup via bit-by-bit trie nodes: (left, right, leaf_val)
    // leaf_val >= 0 means leaf with symbol = leaf_val
    nodes: Vec<(usize, usize, i32)>,
}

impl HuffDecodeTree {
    fn build(codes: &[u16], lens: &[u8]) -> Self {
        let mut nodes = vec![(0usize, 0usize, -1i32)];
        for (sym, (&code, &len)) in codes.iter().zip(lens.iter()).enumerate() {
            let mut cur = 0usize;
            for shift in (0..len).rev() {
                let bit = ((u32::from(code) >> shift) & 1) as usize;
                let next = if bit == 0 { nodes[cur].0 } else { nodes[cur].1 };
                if next == 0 {
                    let idx = nodes.len();
                    nodes.push((0, 0, -1));
                    if bit == 0 {
                        nodes[cur].0 = idx;
                    } else {
                        nodes[cur].1 = idx;
                    }
                    cur = idx;
                } else {
                    cur = next;
                }
            }
            nodes[cur].2 = sym as i32;
        }
        Self { nodes }
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize, String> {
        let mut cur = 0usize;
        loop {
            let sym = self.nodes[cur].2;
            if sym >= 0 {
                return Ok(sym as usize);
            }
            let bit = br.read(1)?;
            let next = if bit == 0 {
                self.nodes[cur].0
            } else {
                self.nodes[cur].1
            };
            if next == 0 {
                return Err("Invalid MP3 Huffman code".into());
            }
            cur = next;
        }
    }
}

struct HuffDecoders {
    big: Vec<Option<HuffDecodeTree>>,
    count1_a: HuffDecodeTree,
}

fn huff_decoders() -> &'static HuffDecoders {
    static DEC: OnceLock<HuffDecoders> = OnceLock::new();
    DEC.get_or_init(|| {
        let mut big = Vec::with_capacity(32);
        for tbl in &BIG_VALUE_TABLES {
            if tbl.dim == 0 {
                big.push(None);
            } else {
                big.push(Some(HuffDecodeTree::build(tbl.codes, tbl.lens)));
            }
        }
        let count1_a = HuffDecodeTree::build(COUNT1_A_CODES, COUNT1_A_LENS);
        HuffDecoders { big, count1_a }
    })
}

fn select_best_big_table(pairs: &[(u32, u32)]) -> (usize, usize) {
    let max_val = pairs.iter().map(|&(a, b)| a.max(b)).max().unwrap_or(0);
    if max_val == 0 {
        return (0, 0);
    }
    let candidates: &[usize] = if max_val <= 1 {
        &[1]
    } else if max_val <= 2 {
        &[2, 3]
    } else if max_val <= 3 {
        &[5, 6]
    } else if max_val <= 5 {
        &[7, 8, 9]
    } else if max_val <= 7 {
        &[10, 11, 12]
    } else if max_val <= 15 {
        &[13, 15]
    } else {
        // Choose minimal linbits >= ceil(log2(max_val - 14))
        let excess = max_val - 15;
        let needed_bits = (32 - excess.leading_zeros()) as u8;
        let t16 = match needed_bits {
            0..=1 => 16,
            2 => 17,
            3 => 18,
            4 => 19,
            5..=6 => 20,
            7..=8 => 21,
            9..=10 => 22,
            _ => 23,
        };
        let t24 = match needed_bits {
            0..=4 => 24,
            5 => 25,
            6 => 26,
            7 => 27,
            8 => 28,
            9 => 29,
            10..=11 => 30,
            _ => 31,
        };
        let c1 = count_big_bits(pairs, t16);
        let c2 = count_big_bits(pairs, t24);
        return if c1 <= c2 { (t16, c1) } else { (t24, c2) };
    };
    let mut best_t = candidates[0];
    let mut best_bits = usize::MAX;
    for &t in candidates {
        let bits = count_big_bits(pairs, t);
        if bits < best_bits {
            best_bits = bits;
            best_t = t;
        }
    }
    (best_t, best_bits)
}

fn count_big_bits(pairs: &[(u32, u32)], tid: usize) -> usize {
    if tid == 0 {
        return 0;
    }
    let tbl = &BIG_VALUE_TABLES[tid];
    let dim = tbl.dim;
    let linbits = usize::from(tbl.linbits);
    let mut total = 0usize;
    for &(x, y) in pairs {
        let cx = x.min(15) as usize;
        let cy = y.min(15) as usize;
        total += usize::from(tbl.lens[cx * dim + cy]);
        if x >= 15 {
            total += linbits;
        }
        if x != 0 {
            total += 1;
        }
        if y >= 15 {
            total += linbits;
        }
        if y != 0 {
            total += 1;
        }
    }
    total
}

fn write_big_pairs(bw: &mut BitWriter, vals: &[i32], tid: usize) {
    if tid == 0 {
        return;
    }
    let tbl = &BIG_VALUE_TABLES[tid];
    let dim = tbl.dim;
    let linbits = tbl.linbits;
    for pair in vals.chunks_exact(2) {
        let x = pair[0].unsigned_abs();
        let y = pair[1].unsigned_abs();
        let cx = x.min(15) as usize;
        let cy = y.min(15) as usize;
        let idx = cx * dim + cy;
        bw.write(u32::from(tbl.codes[idx]), tbl.lens[idx]);
        if x >= 15 && linbits > 0 {
            bw.write(x - 15, linbits);
        }
        if x != 0 {
            bw.write(u32::from(pair[0] < 0), 1);
        }
        if y >= 15 && linbits > 0 {
            bw.write(y - 15, linbits);
        }
        if y != 0 {
            bw.write(u32::from(pair[1] < 0), 1);
        }
    }
}

struct QuantizedGranule {
    global_gain: u8,
    big_values: u16,
    region0_count: u8,
    region1_count: u8,
    table_select: [u8; 3],
    count1_table: u8,
    count1_quads: usize,
    total_bits: usize,
    ix: [i32; 576],
}

fn quantize_and_measure(
    xr: &[f64; 576],
    global_gain: u8,
    sfb: &[usize; 23],
) -> Option<QuantizedGranule> {
    let step = 2.0f64.powf(0.25 * (f64::from(global_gain) - 210.0));
    let inv_step = 1.0 / step;
    let mut ix = [0i32; 576];
    let mut last_nonzero = 0usize;
    for i in 0..576 {
        let mag = xr[i].abs();
        if mag > 0.0 {
            let scaled = (mag * inv_step).powf(0.75) + 0.4054;
            if scaled > 8191.5 {
                return None; // overflows MP3 max quantized value 8191
            }
            let q = scaled.floor() as i32;
            if q > 0 {
                ix[i] = if xr[i] < 0.0 { -q } else { q };
                last_nonzero = i + 1;
            }
        }
    }

    // Round end of active spectrum up to even boundary, then peel trailing count1 quads (|v| <= 1)
    let mut end = (last_nonzero + 1) & !1;
    let mut count1_quads = 0usize;
    while end >= 4
        && ix[end - 4].abs() <= 1
        && ix[end - 3].abs() <= 1
        && ix[end - 2].abs() <= 1
        && ix[end - 1].abs() <= 1
    {
        end -= 4;
        count1_quads += 1;
    }
    let big_end = end;
    let big_values = (big_end / 2) as u16;

    // Pick region0/region1 boundaries on SFB boundaries for best compression
    let mut r0 = 7usize;
    while r0 > 0 && sfb[r0 + 1] > big_end {
        r0 -= 1;
    }
    let r1_start = sfb[r0 + 1].min(big_end);
    let mut r1 = 3usize;
    while r1 > 0 && sfb[(r0 + r1 + 2).min(22)] > big_end {
        r1 -= 1;
    }
    let r2_start = sfb[(r0 + r1 + 2).min(22)].min(big_end);

    let pairs_of = |slice: &[i32]| -> Vec<(u32, u32)> {
        slice
            .chunks_exact(2)
            .map(|p| (p[0].unsigned_abs(), p[1].unsigned_abs()))
            .collect()
    };
    let (t0, b0) = select_best_big_table(&pairs_of(&ix[0..r1_start]));
    let (t1, b1) = select_best_big_table(&pairs_of(&ix[r1_start..r2_start]));
    let (t2, b2) = select_best_big_table(&pairs_of(&ix[r2_start..big_end]));

    // Measure count1 bits for Table A vs Table B
    let mut bits_a = 0usize;
    let mut bits_b = 0usize;
    for q in 0..count1_quads {
        let base = big_end + q * 4;
        let v = usize::from(ix[base] != 0);
        let w = usize::from(ix[base + 1] != 0);
        let x = usize::from(ix[base + 2] != 0);
        let y = usize::from(ix[base + 3] != 0);
        let sym = (v << 3) | (w << 2) | (x << 1) | y;
        let signs = v + w + x + y;
        bits_a += usize::from(COUNT1_A_LENS[sym]) + signs;
        bits_b += 4 + signs;
    }
    let (count1_table, count1_bits) = if bits_a <= bits_b {
        (0u8, bits_a)
    } else {
        (1u8, bits_b)
    };

    Some(QuantizedGranule {
        global_gain,
        big_values,
        region0_count: r0 as u8,
        region1_count: r1 as u8,
        table_select: [t0 as u8, t1 as u8, t2 as u8],
        count1_table,
        count1_quads,
        total_bits: b0 + b1 + b2 + count1_bits,
        ix,
    })
}

fn encode_granule_bits(bw: &mut BitWriter, q: &QuantizedGranule, sfb: &[usize; 23]) {
    let big_end = usize::from(q.big_values) * 2;
    let r1_start = sfb[usize::from(q.region0_count) + 1].min(big_end);
    let r2_start =
        sfb[(usize::from(q.region0_count) + usize::from(q.region1_count) + 2).min(22)].min(big_end);

    write_big_pairs(bw, &q.ix[0..r1_start], usize::from(q.table_select[0]));
    write_big_pairs(
        bw,
        &q.ix[r1_start..r2_start],
        usize::from(q.table_select[1]),
    );
    write_big_pairs(bw, &q.ix[r2_start..big_end], usize::from(q.table_select[2]));

    for quad in 0..q.count1_quads {
        let base = big_end + quad * 4;
        let v = usize::from(q.ix[base] != 0);
        let w = usize::from(q.ix[base + 1] != 0);
        let x = usize::from(q.ix[base + 2] != 0);
        let y = usize::from(q.ix[base + 3] != 0);
        let sym = (v << 3) | (w << 2) | (x << 1) | y;
        if q.count1_table == 0 {
            bw.write(u32::from(COUNT1_A_CODES[sym]), COUNT1_A_LENS[sym]);
        } else {
            bw.write((!sym as u32) & 0xF, 4);
        }
        for idx in base..base + 4 {
            if q.ix[idx] != 0 {
                bw.write(u32::from(q.ix[idx] < 0), 1);
            }
        }
    }
}

/// Encode a 1- or 2-channel `PcmTrack` into a genuine ISO/IEC 11172-3 MPEG-1 Layer III (`.mp3`) stream.
pub fn encode_mp3(track: &PcmTrack, requested_bitrate_kbps: u32) -> Result<Vec<u8>, String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("MP3 track has no audio frames".into());
    }
    if track.channels > 2 {
        return Err(format!(
            "MP3 supports 1 or 2 channels, got {}; fold to mono/stereo or choose a multi-channel format",
            track.channels
        ));
    }
    let (sample_rate, rate_idx) = nearest_mpeg1_rate(track.sample_rate);
    let pcm_f32 = if track.sample_rate != sample_rate {
        resample_f32(
            &track.samples,
            track.channels,
            track.sample_rate,
            sample_rate,
        )
    } else {
        track.samples.clone()
    };
    let channels = track.channels;
    let target_br = if requested_bitrate_kbps == 0 {
        if channels == 1 {
            160
        } else {
            256
        }
    } else {
        requested_bitrate_kbps.clamp(128, 320)
    };
    let br_idx = BITRATES_V1_L3
        .iter()
        .enumerate()
        .skip(1)
        .min_by_key(|&(_, &b)| b.abs_diff(target_br))
        .map(|(i, _)| i)
        .unwrap_or(13);
    let bitrate_kbps = BITRATES_V1_L3[br_idx];
    let mode: u8 = if channels == 1 { 3 } else { 0 };
    let side_bytes = if channels == 1 { 17 } else { 32 };
    let sfb = &SFB_LONG_MPEG1[rate_idx];
    let tables = pqmf_tables();

    let src_frames = pcm_f32.len() / channels;
    // Append hybrid filterbank flush tail (481 PQMF + 576 MDCT overlap = 1057 samples)
    let total_mp3_frames = (src_frames + 1152).div_ceil(1152);
    let mut pqmf: Vec<PqmfAnalysis> = (0..channels).map(|_| PqmfAnalysis::new()).collect();
    let mut mdct_prev = vec![[[0.0f64; 18]; 32]; channels];
    let mut out = Vec::with_capacity(total_mp3_frames * 1024);

    let mut pad_accum = 0u64;
    let pad_rem = (u64::from(bitrate_kbps) * 144_000) % u64::from(sample_rate);

    for f_idx in 0..total_mp3_frames {
        let padding = if pad_rem > 0 {
            pad_accum += pad_rem;
            if pad_accum >= u64::from(sample_rate) {
                pad_accum -= u64::from(sample_rate);
                true
            } else {
                false
            }
        } else {
            false
        };
        let frame_bytes = (144 * bitrate_kbps * 1000 / sample_rate) as usize + usize::from(padding);
        let main_data_bits = (frame_bytes - 4 - side_bytes) * 8;
        let max_bits_per_gr_ch = (main_data_bits / (2 * channels)).min(4095);

        // Compute both granules (2 x 576 samples) for every channel
        let mut granules: Vec<Vec<QuantizedGranule>> = Vec::with_capacity(2);
        for gr in 0..2 {
            let mut gr_chs = Vec::with_capacity(channels);
            for ch in 0..channels {
                // Run 18 PQMF steps (= 576 time samples)
                let mut cur_sb = [[0.0f64; 18]; 32];
                for slot in 0..18 {
                    let base = f_idx * 1152 + gr * 576 + slot * 32;
                    let mut block = [0.0f64; 32];
                    for j in 0..32 {
                        let idx = base + j;
                        if idx < src_frames {
                            block[j] = f64::from(pcm_f32[idx * channels + ch]);
                        }
                    }
                    let bands = pqmf[ch].process_32(&block);
                    for sb in 0..32 {
                        let sign = if (sb % 2 == 1) && (slot % 2 == 1) {
                            -1.0
                        } else {
                            1.0
                        };
                        cur_sb[sb][slot] = bands[sb] * sign;
                    }
                }
                // 36-point windowed MDCT per subband
                let mut xr = [0.0f64; 576];
                for sb in 0..32 {
                    let mut x36 = [0.0f64; 36];
                    for i in 0..18 {
                        x36[i] = mdct_prev[ch][sb][i] * tables.win36[0][i];
                        x36[i + 18] = cur_sb[sb][i] * tables.win36[0][i + 18];
                    }
                    mdct_prev[ch][sb] = cur_sb[sb];
                    for k in 0..18 {
                        let mut sum = 0.0;
                        for i in 0..36 {
                            sum += x36[i] * tables.mdct36_cos[k][i];
                        }
                        xr[sb * 18 + k] = sum / 9.0;
                    }
                }
                // Forward alias reduction butterflies
                for sb in 1..32 {
                    for i in 0..8 {
                        let a_idx = sb * 18 - 1 - i;
                        let b_idx = sb * 18 + i;
                        let a = xr[a_idx];
                        let b = xr[b_idx];
                        xr[a_idx] = a * tables.alias_cs[i] + b * tables.alias_ca[i];
                        xr[b_idx] = b * tables.alias_cs[i] - a * tables.alias_ca[i];
                    }
                }

                // Binary search minimum global_gain (highest precision) that fits max_bits_per_gr_ch
                let mut lo = 0u16;
                let mut hi = 255u16;
                let mut best_q = quantize_and_measure(&xr, 255, sfb).unwrap();
                while lo <= hi {
                    let mid = (lo + hi) / 2;
                    match quantize_and_measure(&xr, mid as u8, sfb) {
                        Some(q) if q.total_bits <= max_bits_per_gr_ch => {
                            best_q = q;
                            if mid == 0 {
                                break;
                            }
                            hi = mid - 1;
                        }
                        _ => {
                            lo = mid + 1;
                        }
                    }
                }
                gr_chs.push(best_q);
            }
            granules.push(gr_chs);
        }

        let mut bw = BitWriter::new(frame_bytes);
        // 4-byte MPEG-1 Layer III header (no CRC)
        bw.write(0x7FF, 11);
        bw.write(3, 2); // MPEG-1
        bw.write(1, 2); // Layer III
        bw.write(1, 1); // no CRC
        bw.write(br_idx as u32, 4);
        bw.write(rate_idx as u32, 2);
        bw.write(u32::from(padding), 1);
        bw.write(0, 1);
        bw.write(u32::from(mode), 2);
        bw.write(0, 2);
        bw.write(0, 1);
        bw.write(1, 1);
        bw.write(0, 2);

        // Side information (17 bytes mono, 32 bytes stereo)
        bw.write(0, 9); // main_data_begin = 0
        if channels == 1 {
            bw.write(0, 5); // private_bits
            bw.write(0, 4); // scfsi[0]
        } else {
            bw.write(0, 3); // private_bits
            bw.write(0, 4); // scfsi[0]
            bw.write(0, 4); // scfsi[1]
        }
        for gr in 0..2 {
            for ch in 0..channels {
                let q = &granules[gr][ch];
                bw.write(q.total_bits as u32, 12); // part2_3_length
                bw.write(u32::from(q.big_values), 9);
                bw.write(u32::from(q.global_gain), 8);
                bw.write(0, 4); // scalefac_compress = 0 (zero scalefactor bits)
                bw.write(0, 1); // window_switching_flag = 0 (long blocks)
                bw.write(u32::from(q.table_select[0]), 5);
                bw.write(u32::from(q.table_select[1]), 5);
                bw.write(u32::from(q.table_select[2]), 5);
                bw.write(u32::from(q.region0_count), 4);
                bw.write(u32::from(q.region1_count), 3);
                bw.write(0, 1); // preflag
                bw.write(0, 1); // scalefac_scale
                bw.write(u32::from(q.count1_table), 1);
            }
        }
        debug_assert_eq!(bw.bit_len(), (4 + side_bytes) * 8);

        // Main data: exact Huffman bits for each granule/channel
        for gr in 0..2 {
            for ch in 0..channels {
                let before = bw.bit_len();
                encode_granule_bits(&mut bw, &granules[gr][ch], sfb);
                debug_assert_eq!(bw.bit_len() - before, granules[gr][ch].total_bits);
            }
        }
        out.extend_from_slice(&bw.finish_padded(frame_bytes));
    }

    Ok(out)
}

#[derive(Clone, Default)]
struct GranuleSideInfo {
    part2_3_length: usize,
    big_values: usize,
    global_gain: u8,
    scalefac_compress: u16,
    window_switching: bool,
    block_type: u8,
    mixed_block: bool,
    table_select: [usize; 3],
    subblock_gain: [u8; 3],
    region0_count: usize,
    region1_count: usize,
    preflag: bool,
    scalefac_scale: bool,
    count1_table: u8,
}

fn read_side_info_mpeg1(
    br: &mut BitReader<'_>,
    channels: usize,
) -> Result<(usize, [[u8; 4]; 2], Vec<Vec<GranuleSideInfo>>), String> {
    let main_data_begin = br.read(9)? as usize;
    let _private = br.read(if channels == 1 { 5 } else { 3 })?;
    let mut scfsi = [[0u8; 4]; 2];
    for ch in 0..channels {
        for band in 0..4 {
            scfsi[ch][band] = br.read(1)? as u8;
        }
    }
    let mut grs = Vec::with_capacity(2);
    for _ in 0..2 {
        let mut chs = Vec::with_capacity(channels);
        for _ in 0..channels {
            let part2_3_length = br.read(12)? as usize;
            let big_values = (br.read(9)? as usize).min(288);
            let global_gain = br.read(8)? as u8;
            let scalefac_compress = br.read(4)? as u16;
            let window_switching = br.read(1)? != 0;
            let (block_type, mixed_block, table_select, subblock_gain, r0, r1) = if window_switching
            {
                let bt = br.read(2)? as u8;
                let mb = br.read(1)? != 0;
                let t0 = br.read(5)? as usize;
                let t1 = br.read(5)? as usize;
                let s0 = br.read(3)? as u8;
                let s1 = br.read(3)? as u8;
                let s2 = br.read(3)? as u8;
                let r0 = if bt == 2 && !mb { 8 } else { 7 };
                (bt, mb, [t0, t1, 0], [s0, s1, s2], r0, 20 - r0)
            } else {
                let t0 = br.read(5)? as usize;
                let t1 = br.read(5)? as usize;
                let t2 = br.read(5)? as usize;
                let r0 = br.read(4)? as usize;
                let r1 = br.read(3)? as usize;
                (0, false, [t0, t1, t2], [0, 0, 0], r0, r1)
            };
            let preflag = br.read(1)? != 0;
            let scalefac_scale = br.read(1)? != 0;
            let count1_table = br.read(1)? as u8;
            chs.push(GranuleSideInfo {
                part2_3_length,
                big_values,
                global_gain,
                scalefac_compress,
                window_switching,
                block_type,
                mixed_block,
                table_select,
                subblock_gain,
                region0_count: r0,
                region1_count: r1,
                preflag,
                scalefac_scale,
                count1_table,
            });
        }
        grs.push(chs);
    }
    Ok((main_data_begin, scfsi, grs))
}

fn read_side_info_mpeg2(
    br: &mut BitReader<'_>,
    channels: usize,
) -> Result<(usize, Vec<Vec<GranuleSideInfo>>), String> {
    let main_data_begin = br.read(8)? as usize;
    let _private = br.read(if channels == 1 { 1 } else { 2 })?;
    let mut chs = Vec::with_capacity(channels);
    for _ in 0..channels {
        let part2_3_length = br.read(12)? as usize;
        let big_values = (br.read(9)? as usize).min(288);
        let global_gain = br.read(8)? as u8;
        let scalefac_compress = br.read(9)? as u16;
        let window_switching = br.read(1)? != 0;
        let (block_type, mixed_block, table_select, subblock_gain, r0, r1) = if window_switching {
            let bt = br.read(2)? as u8;
            let mb = br.read(1)? != 0;
            let t0 = br.read(5)? as usize;
            let t1 = br.read(5)? as usize;
            let s0 = br.read(3)? as u8;
            let s1 = br.read(3)? as u8;
            let s2 = br.read(3)? as u8;
            let r0 = if bt == 2 && !mb { 8 } else { 7 };
            (bt, mb, [t0, t1, 0], [s0, s1, s2], r0, 20 - r0)
        } else {
            let t0 = br.read(5)? as usize;
            let t1 = br.read(5)? as usize;
            let t2 = br.read(5)? as usize;
            let r0 = br.read(4)? as usize;
            let r1 = br.read(3)? as usize;
            (0, false, [t0, t1, t2], [0, 0, 0], r0, r1)
        };
        let scalefac_scale = br.read(1)? != 0;
        let count1_table = br.read(1)? as u8;
        chs.push(GranuleSideInfo {
            part2_3_length,
            big_values,
            global_gain,
            scalefac_compress,
            window_switching,
            block_type,
            mixed_block,
            table_select,
            subblock_gain,
            region0_count: r0,
            region1_count: r1,
            preflag: false,
            scalefac_scale,
            count1_table,
        });
    }
    Ok((main_data_begin, vec![chs]))
}

#[derive(Clone, Default)]
struct ScaleFactors {
    long: [u8; 22],
    short: [[u8; 3]; 13],
}

fn read_scalefactors_mpeg1(
    br: &mut BitReader<'_>,
    gr: usize,
    scfsi: &[u8; 4],
    si: &GranuleSideInfo,
    sf: &mut ScaleFactors,
) -> Result<(), String> {
    let s1 = SLEN1_TAB[(si.scalefac_compress as usize) & 0xF];
    let s2 = SLEN2_TAB[(si.scalefac_compress as usize) & 0xF];
    if si.window_switching && si.block_type == 2 {
        if si.mixed_block {
            for sfb in 0..8 {
                sf.long[sfb] = br.read(s1)? as u8;
            }
            for sfb in 3..6 {
                for win in 0..3 {
                    sf.short[sfb][win] = br.read(s1)? as u8;
                }
            }
            for sfb in 6..12 {
                for win in 0..3 {
                    sf.short[sfb][win] = br.read(s2)? as u8;
                }
            }
        } else {
            for sfb in 0..6 {
                for win in 0..3 {
                    sf.short[sfb][win] = br.read(s1)? as u8;
                }
            }
            for sfb in 6..12 {
                for win in 0..3 {
                    sf.short[sfb][win] = br.read(s2)? as u8;
                }
            }
        }
    } else {
        let ranges = [
            (0, 6, s1, 0),
            (6, 11, s1, 1),
            (11, 16, s2, 2),
            (16, 21, s2, 3),
        ];
        for (start, end, bits, band) in ranges {
            if gr == 0 || scfsi[band] == 0 {
                for sfb in start..end {
                    sf.long[sfb] = br.read(bits)? as u8;
                }
            }
        }
    }
    Ok(())
}

fn read_scalefactors_mpeg2(
    br: &mut BitReader<'_>,
    si: &mut GranuleSideInfo,
    sf: &mut ScaleFactors,
    is_intensity_right: bool,
) -> Result<(), String> {
    let sfc = usize::from(si.scalefac_compress);
    let (nr, slen): ([usize; 4], [u8; 4]) = if !is_intensity_right {
        let (sl, idx) = if sfc < 400 {
            (
                [
                    ((sfc >> 4) / 5) as u8,
                    ((sfc >> 4) % 5) as u8,
                    ((sfc & 0xF) >> 2) as u8,
                    (sfc & 3) as u8,
                ],
                0usize,
            )
        } else if sfc < 500 {
            let v = sfc - 400;
            (
                [((v >> 2) / 5) as u8, ((v >> 2) % 5) as u8, (v & 3) as u8, 0],
                1usize,
            )
        } else {
            let v = sfc - 500;
            si.preflag = true;
            ([(v / 3) as u8, (v % 3) as u8, 0, 0], 2usize)
        };
        let nr_tab: [[[usize; 4]; 3]; 3] = [
            [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
            [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
            [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
        ];
        let kind = if si.window_switching && si.block_type == 2 {
            if si.mixed_block {
                2
            } else {
                1
            }
        } else {
            0
        };
        (nr_tab[idx][kind], sl)
    } else {
        let s = sfc >> 1;
        let (sl, idx) = if s < 180 {
            (
                [(s / 36) as u8, ((s % 36) / 6) as u8, (s % 6) as u8, 0],
                0usize,
            )
        } else if s < 244 {
            let v = s - 180;
            (
                [
                    ((v & 0x3F) >> 4) as u8,
                    ((v & 0xF) >> 2) as u8,
                    (v & 3) as u8,
                    0,
                ],
                1usize,
            )
        } else {
            let v = s - 244;
            ([(v / 3) as u8, (v % 3) as u8, 0, 0], 2usize)
        };
        let nr_tab: [[[usize; 4]; 3]; 3] = [
            [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
            [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
            [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
        ];
        let kind = if si.window_switching && si.block_type == 2 {
            if si.mixed_block {
                2
            } else {
                1
            }
        } else {
            0
        };
        (nr_tab[idx][kind], sl)
    };
    let mut flat = Vec::with_capacity(40);
    for p in 0..4 {
        for _ in 0..nr[p] {
            flat.push(br.read(slen[p])? as u8);
        }
    }
    let mut cur = 0usize;
    if si.window_switching && si.block_type == 2 {
        if si.mixed_block {
            for sfb in 0..6 {
                sf.long[sfb] = *flat.get(cur).unwrap_or(&0);
                cur += 1;
            }
            for sfb in 3..12 {
                for win in 0..3 {
                    sf.short[sfb][win] = *flat.get(cur).unwrap_or(&0);
                    cur += 1;
                }
            }
        } else {
            for sfb in 0..12 {
                for win in 0..3 {
                    sf.short[sfb][win] = *flat.get(cur).unwrap_or(&0);
                    cur += 1;
                }
            }
        }
    } else {
        for sfb in 0..21 {
            sf.long[sfb] = *flat.get(cur).unwrap_or(&0);
            cur += 1;
        }
    }
    Ok(())
}

fn decode_huffman_granule(
    br: &mut BitReader<'_>,
    part2_3_end: usize,
    si: &GranuleSideInfo,
    sfb_long: &[usize; 23],
) -> Result<[i32; 576], String> {
    let dec = huff_decoders();
    let mut is = [0i32; 576];
    let big_end = (si.big_values * 2).min(576);
    let r1_start = if si.window_switching && si.block_type == 2 {
        if si.mixed_block {
            sfb_long[8].min(big_end)
        } else {
            36.min(big_end)
        }
    } else {
        sfb_long[(si.region0_count + 1).min(22)].min(big_end)
    };
    let r2_start = if si.window_switching && si.block_type == 2 {
        big_end
    } else {
        sfb_long[(si.region0_count + si.region1_count + 2).min(22)].min(big_end)
    };

    let regions = [
        (0, r1_start, si.table_select[0]),
        (r1_start, r2_start, si.table_select[1]),
        (r2_start, big_end, si.table_select[2]),
    ];
    for (start, end, tid) in regions {
        if tid == 0 || start >= end {
            continue;
        }
        let tbl = &BIG_VALUE_TABLES[tid];
        let tree = dec.big[tid]
            .as_ref()
            .ok_or_else(|| format!("Reserved MP3 Huffman table {tid}"))?;
        let mut i = start;
        while i + 1 < end && br.bit_pos < part2_3_end {
            let sym = tree.decode(br)?;
            let mut x = (sym / tbl.dim) as i32;
            let mut y = (sym % tbl.dim) as i32;
            if x == 15 && tbl.linbits > 0 {
                x += br.read(tbl.linbits)? as i32;
            }
            if x != 0 && br.read(1)? != 0 {
                x = -x;
            }
            if y == 15 && tbl.linbits > 0 {
                y += br.read(tbl.linbits)? as i32;
            }
            if y != 0 && br.read(1)? != 0 {
                y = -y;
            }
            is[i] = x;
            is[i + 1] = y;
            i += 2;
        }
    }

    let mut i = big_end;
    while i + 3 < 576 && br.bit_pos < part2_3_end {
        let sym = if si.count1_table == 0 {
            dec.count1_a.decode(br)?
        } else {
            (!br.read(4)? as usize) & 0xF
        };
        let vals = [(sym >> 3) & 1, (sym >> 2) & 1, (sym >> 1) & 1, sym & 1];
        for (offset, &v) in vals.iter().enumerate() {
            if v != 0 && br.bit_pos < part2_3_end {
                let neg = br.read(1)? != 0;
                is[i + offset] = if neg { -1 } else { 1 };
            }
        }
        i += 4;
    }

    br.bit_pos = part2_3_end;
    Ok(is)
}

fn requantize_and_reorder(
    is: &[i32; 576],
    si: &GranuleSideInfo,
    sf: &ScaleFactors,
    sfb_long: &[usize; 23],
    sfb_short: &[usize; 14],
) -> [f64; 576] {
    let mut xr = [0.0f64; 576];
    let global = 0.25 * (f64::from(si.global_gain) - 210.0);
    let sf_mult = if si.scalefac_scale { 1.0 } else { 0.5 };

    if si.window_switching && si.block_type == 2 {
        let mut sfb_start = 0usize;
        if si.mixed_block {
            for sfb in 0..8 {
                let pre = if si.preflag {
                    f64::from(PRETAB[sfb])
                } else {
                    0.0
                };
                let gain = 2.0f64.powf(global - sf_mult * (f64::from(sf.long[sfb]) + pre));
                for i in sfb_long[sfb]..sfb_long[sfb + 1] {
                    let v = is[i];
                    if v != 0 {
                        let mag = f64::from(v.unsigned_abs()).powf(4.0 / 3.0) * gain;
                        xr[i] = if v < 0 { -mag } else { mag };
                    }
                }
            }
            sfb_start = 3;
        }
        let mut src = if si.mixed_block { sfb_long[8] } else { 0 };
        let mut reordered = [0.0f64; 576];
        if si.mixed_block {
            reordered[..src].copy_from_slice(&xr[..src]);
        }
        for sfb in sfb_start..13 {
            let width = sfb_short[sfb + 1] - sfb_short[sfb];
            for win in 0..3 {
                let sub_gain = -2.0 * f64::from(si.subblock_gain[win]);
                let sf_val = if sfb < 12 {
                    f64::from(sf.short[sfb][win])
                } else {
                    0.0
                };
                let gain = 2.0f64.powf(global + sub_gain - sf_mult * sf_val);
                for j in 0..width {
                    if src < 576 {
                        let v = is[src];
                        let dst = (sfb_short[sfb] + j) * 3 + win;
                        if v != 0 && dst < 576 {
                            let mag = f64::from(v.unsigned_abs()).powf(4.0 / 3.0) * gain;
                            reordered[dst] = if v < 0 { -mag } else { mag };
                        }
                        src += 1;
                    }
                }
            }
        }
        return reordered;
    }

    for sfb in 0..22 {
        let sf_val = if sfb < 21 {
            f64::from(sf.long[sfb])
        } else {
            0.0
        };
        let pre = if si.preflag && sfb < 21 {
            f64::from(PRETAB[sfb])
        } else {
            0.0
        };
        let gain = 2.0f64.powf(global - sf_mult * (sf_val + pre));
        for i in sfb_long[sfb]..sfb_long[sfb + 1] {
            let v = is[i];
            if v != 0 {
                let mag = f64::from(v.unsigned_abs()).powf(4.0 / 3.0) * gain;
                xr[i] = if v < 0 { -mag } else { mag };
            }
        }
    }
    xr
}

fn imdct_and_synth(
    xr: &mut [f64; 576],
    si: &GranuleSideInfo,
    overlap: &mut [[f64; 18]; 32],
    pqmf: &mut PqmfSynthesis,
) -> [f64; 576] {
    let tables = pqmf_tables();
    // Inverse alias reduction on long blocks (and bottom 2 subbands of mixed blocks)
    let alias_end = if si.window_switching && si.block_type == 2 {
        if si.mixed_block {
            2
        } else {
            0
        }
    } else {
        32
    };
    for sb in 1..alias_end {
        for i in 0..8 {
            let a_idx = sb * 18 - 1 - i;
            let b_idx = sb * 18 + i;
            let a = xr[a_idx];
            let b = xr[b_idx];
            xr[a_idx] = a * tables.alias_cs[i] - b * tables.alias_ca[i];
            xr[b_idx] = b * tables.alias_cs[i] + a * tables.alias_ca[i];
        }
    }

    let mut sb_time = [[0.0f64; 18]; 32];
    for sb in 0..32 {
        let is_short = si.window_switching && si.block_type == 2 && (!si.mixed_block || sb >= 2);
        let mut raw = [0.0f64; 36];
        if is_short {
            for win in 0..3 {
                for i in 0..12 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += xr[sb * 18 + k * 3 + win] * tables.mdct12_cos[k][i];
                    }
                    raw[6 + win * 6 + i] += sum * tables.win12[i];
                }
            }
        } else {
            let win = &tables.win36[usize::from(si.block_type & 3)];
            for i in 0..36 {
                let mut sum = 0.0;
                for k in 0..18 {
                    sum += xr[sb * 18 + k] * tables.mdct36_cos[k][i];
                }
                raw[i] = sum * win[i];
            }
        }
        for i in 0..18 {
            let val = raw[i] + overlap[sb][i];
            overlap[sb][i] = raw[i + 18];
            let sign = if (sb % 2 == 1) && (i % 2 == 1) {
                -1.0
            } else {
                1.0
            };
            sb_time[sb][i] = val * sign;
        }
    }

    let mut out = [0.0f64; 576];
    for slot in 0..18 {
        let mut bands = [0.0f64; 32];
        for sb in 0..32 {
            bands[sb] = sb_time[sb][slot];
        }
        let pcm32 = pqmf.process_32(&bands);
        out[slot * 32..slot * 32 + 32].copy_from_slice(&pcm32);
    }
    out
}

/// Stateful streaming MPEG Audio Layer II/III decoder that decodes frames as
/// packets arrive under the R16 memory budget without buffering the full track
/// or retaining decoded PCM.
pub struct MpegAudioStreamDecoder {
    channels: usize,
    sample_rate: u32,
    pqmf: Vec<PqmfSynthesis>,
    overlap: Vec<[[f64; 18]; 32]>,
    reservoir: Vec<u8>,
    sf_state: Vec<ScaleFactors>,
    pending: Vec<u8>,
    pending_lease: crate::memory_budget::BudgetLease,
    scratch: Vec<f32>,
    id3_skip_remaining: Option<usize>,
    done: bool,
}

impl Default for MpegAudioStreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegAudioStreamDecoder {
    pub fn new() -> Self {
        Self {
            channels: 0,
            sample_rate: 0,
            pqmf: Vec::new(),
            overlap: Vec::new(),
            reservoir: Vec::new(),
            sf_state: Vec::new(),
            pending: Vec::new(),
            pending_lease: crate::memory_budget::BudgetLease::empty(),
            scratch: Vec::new(),
            id3_skip_remaining: None,
            done: false,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Feed one packet of MPEG audio bytes, decode every complete frame now
    /// available into a temporary frame buffer, and return the decoded PCM
    /// sample-frame count.
    pub fn push_packet_frame_count(&mut self, pkt: &[u8]) -> Result<u64, String> {
        self.decode_chunk(pkt, None)
    }

    pub fn push_bytes(&mut self, chunk: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        self.decode_chunk(chunk, Some(out)).map(|_| ())
    }

    fn decode_chunk(
        &mut self,
        chunk: &[u8],
        mut out: Option<&mut Vec<f32>>,
    ) -> Result<u64, String> {
        if self.done || chunk.is_empty() {
            return Ok(0);
        }
        let mut slice = chunk;
        if let Some(rem) = self.id3_skip_remaining {
            if rem > 0 {
                if slice.len() <= rem {
                    self.id3_skip_remaining = Some(rem - slice.len());
                    return Ok(0);
                }
                slice = &slice[rem..];
                self.id3_skip_remaining = Some(0);
            }
        }
        let required = self
            .pending
            .len()
            .checked_add(slice.len())
            .ok_or("MPEG audio streaming buffer overflow")?;
        if required > self.pending.capacity() {
            self.pending_lease
                .resize("mkv-audio-mpeg-pending", required as u64, false)?;
            self.pending
                .try_reserve_exact(slice.len())
                .map_err(|_| "Unable to allocate MPEG audio streaming buffer")?;
            self.pending_lease.resize(
                "mkv-audio-mpeg-pending",
                self.pending.capacity() as u64,
                false,
            )?;
        }
        self.pending.extend_from_slice(slice);
        if self.id3_skip_remaining.is_none() {
            if self.pending.len() < 10 {
                return Ok(0);
            }
            if &self.pending[..3] == b"ID3" {
                let tag_len = skip_id3v2(&self.pending);
                if tag_len <= self.pending.len() {
                    self.pending.drain(..tag_len);
                    self.id3_skip_remaining = Some(0);
                } else {
                    let rem = tag_len - self.pending.len();
                    self.pending.clear();
                    self.id3_skip_remaining = Some(rem);
                    return Ok(0);
                }
            } else {
                self.id3_skip_remaining = Some(0);
            }
        }

        let mut pos = 0usize;
        let mut decoded_pcm_frames = 0u64;
        while pos + 4 <= self.pending.len() {
            if self.pending.len() - pos >= 128 && &self.pending[pos..pos + 3] == b"TAG" {
                self.done = true;
                pos = self.pending.len();
                break;
            }
            let Some(h) = parse_header(&self.pending, pos) else {
                pos += 1;
                continue;
            };
            if pos + h.frame_bytes > self.pending.len() {
                break;
            }
            if self.channels == 0 {
                self.channels = h.channels;
                self.sample_rate = h.sample_rate;
                self.pqmf = (0..self.channels).map(|_| PqmfSynthesis::new()).collect();
                self.overlap = vec![[[0.0f64; 18]; 32]; self.channels];
                self.sf_state = vec![ScaleFactors::default(); self.channels];
                self.reservoir
                    .try_reserve(4096)
                    .map_err(|_| "Unable to allocate MPEG audio bit reservoir")?;
            }
            if h.channels != self.channels || h.sample_rate != self.sample_rate {
                pos += h.frame_bytes;
                continue;
            }
            let frame = &self.pending[pos..pos + h.frame_bytes];
            pos += h.frame_bytes;

            if h.layer == 2 {
                self.scratch.clear();
                decode_mp2_frame(frame, &h, &mut self.pqmf, &mut self.scratch)?;
                let frames = (self.scratch.len() / self.channels.max(1)) as u64;
                if let Some(out) = &mut out {
                    out.extend_from_slice(&self.scratch);
                }
                self.scratch.clear();
                decoded_pcm_frames = decoded_pcm_frames
                    .checked_add(frames)
                    .ok_or("MPEG audio frame count overflow")?;
                continue;
            }

            let side_offset = if h.crc { 6 } else { 4 };
            let side_len = match (h.mpeg_version, self.channels) {
                (1, 1) => 17,
                (1, _) => 32,
                (_, 1) => 9,
                (_, _) => 17,
            };
            if side_offset + side_len > frame.len() {
                continue;
            }
            let mut sbr = BitReader::new(frame, side_offset * 8);
            let (main_data_begin, scfsi, mut grs) = if h.mpeg_version == 1 {
                read_side_info_mpeg1(&mut sbr, self.channels)?
            } else {
                let (mdb, grs) = read_side_info_mpeg2(&mut sbr, self.channels)?;
                (mdb, [[0u8; 4]; 2], grs)
            };

            let main_chunk = &frame[side_offset + side_len..];
            let reservoir_len = self.reservoir.len();
            self.reservoir.extend_from_slice(main_chunk);
            if main_data_begin > reservoir_len {
                if self.reservoir.len() > 2048 {
                    let drop_n = self.reservoir.len() - 2048;
                    self.reservoir.drain(..drop_n);
                }
                continue;
            }
            let data_start_byte = reservoir_len - main_data_begin;
            let mut mbr = BitReader::new(&self.reservoir, data_start_byte * 8);

            let sfb_long = if h.mpeg_version == 1 {
                &SFB_LONG_MPEG1[h.rate_idx]
            } else {
                &SFB_LONG_MPEG2[h.rate_idx]
            };
            let sfb_short = if h.mpeg_version == 1 {
                &SFB_SHORT_MPEG1[h.rate_idx]
            } else {
                &SFB_SHORT_MPEG2[h.rate_idx]
            };

            for (gr_idx, gr_chs) in grs.iter_mut().enumerate() {
                let mut xr_ch = [[0.0f64; 576]; 2];
                for ch in 0..self.channels {
                    let part2_start = mbr.bit_pos;
                    let part2_3_end =
                        (part2_start + gr_chs[ch].part2_3_length).min(self.reservoir.len() * 8);
                    if h.mpeg_version == 1 {
                        read_scalefactors_mpeg1(
                            &mut mbr,
                            gr_idx,
                            &scfsi[ch],
                            &gr_chs[ch],
                            &mut self.sf_state[ch],
                        )?;
                    } else {
                        let is_int =
                            self.channels == 2 && ch == 1 && h.mode == 1 && (h.mode_ext & 1) != 0;
                        read_scalefactors_mpeg2(
                            &mut mbr,
                            &mut gr_chs[ch],
                            &mut self.sf_state[ch],
                            is_int,
                        )?;
                    }
                    let is = decode_huffman_granule(&mut mbr, part2_3_end, &gr_chs[ch], sfb_long)?;
                    xr_ch[ch] = requantize_and_reorder(
                        &is,
                        &gr_chs[ch],
                        &self.sf_state[ch],
                        sfb_long,
                        sfb_short,
                    );
                }
                if self.channels == 2 && h.mode == 1 && (h.mode_ext & 2) != 0 {
                    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
                    for i in 0..576 {
                        let m = xr_ch[0][i];
                        let s = xr_ch[1][i];
                        xr_ch[0][i] = (m + s) * inv_sqrt2;
                        xr_ch[1][i] = (m - s) * inv_sqrt2;
                    }
                }
                let mut pcm = [[0.0f64; 576]; 2];
                for ch in 0..self.channels {
                    pcm[ch] = imdct_and_synth(
                        &mut xr_ch[ch],
                        &gr_chs[ch],
                        &mut self.overlap[ch],
                        &mut self.pqmf[ch],
                    );
                }
                if let Some(out) = &mut out {
                    for i in 0..576 {
                        for channel in &pcm[..self.channels] {
                            out.push(channel[i] as f32);
                        }
                    }
                }
                decoded_pcm_frames = decoded_pcm_frames
                    .checked_add(576)
                    .ok_or("MPEG audio frame count overflow")?;
            }

            if self.reservoir.len() > 511 {
                let drop_n = self.reservoir.len() - 511;
                self.reservoir.drain(..drop_n);
            }
        }

        if pos > 0 {
            self.pending.drain(..pos);
        }
        Ok(decoded_pcm_frames)
    }
}

/// Decode an MPEG Audio Layer II or Layer III bitstream (`.mp2` or `.mp3`) into a `PcmTrack`.
pub fn decode_mpeg_audio(bytes: &[u8]) -> Result<PcmTrack, String> {
    let mut pos = skip_id3v2(bytes);
    let mut first_hdr: Option<FrameHeader> = None;
    while pos + 4 <= bytes.len() {
        if let Some(h) = parse_header(bytes, pos) {
            if pos + h.frame_bytes <= bytes.len() {
                first_hdr = Some(h);
                break;
            }
        }
        pos += 1;
    }
    let first = first_hdr.ok_or("No valid MPEG audio frames found")?;
    let channels = first.channels;
    let sample_rate = first.sample_rate;
    let mut pqmf: Vec<PqmfSynthesis> = (0..channels).map(|_| PqmfSynthesis::new()).collect();
    let mut overlap = vec![[[0.0f64; 18]; 32]; channels];
    let mut reservoir: Vec<u8> = Vec::with_capacity(4096);
    let mut samples: Vec<f32> = Vec::new();
    let mut sf_state = vec![ScaleFactors::default(); channels];
    let mut frames_decoded = 0usize;

    while pos + 4 <= bytes.len() {
        if bytes.len() - pos >= 128 && &bytes[pos..pos + 3] == b"TAG" {
            break;
        }
        let Some(h) = parse_header(bytes, pos) else {
            pos += 1;
            continue;
        };
        if pos + h.frame_bytes > bytes.len() {
            break;
        }
        if h.channels != channels || h.sample_rate != sample_rate {
            pos += h.frame_bytes;
            continue;
        }
        let frame = &bytes[pos..pos + h.frame_bytes];
        pos += h.frame_bytes;

        if h.layer == 2 {
            decode_mp2_frame(frame, &h, &mut pqmf, &mut samples)?;
            frames_decoded += 1;
            continue;
        }

        let side_offset = if h.crc { 6 } else { 4 };
        let side_len = match (h.mpeg_version, channels) {
            (1, 1) => 17,
            (1, _) => 32,
            (_, 1) => 9,
            (_, _) => 17,
        };
        if side_offset + side_len > frame.len() {
            continue;
        }
        let mut sbr = BitReader::new(frame, side_offset * 8);
        let (main_data_begin, scfsi, mut grs) = if h.mpeg_version == 1 {
            read_side_info_mpeg1(&mut sbr, channels)?
        } else {
            let (mdb, grs) = read_side_info_mpeg2(&mut sbr, channels)?;
            (mdb, [[0u8; 4]; 2], grs)
        };

        let main_chunk = &frame[side_offset + side_len..];
        let reservoir_len = reservoir.len();
        reservoir.extend_from_slice(main_chunk);
        if main_data_begin > reservoir_len {
            // Bit reservoir underflow on first frame (e.g. truncated stream) -> skip safely
            if reservoir.len() > 2048 {
                let drop_n = reservoir.len() - 2048;
                reservoir.drain(..drop_n);
            }
            continue;
        }
        let data_start_byte = reservoir_len - main_data_begin;
        let mut mbr = BitReader::new(&reservoir, data_start_byte * 8);

        let sfb_long = if h.mpeg_version == 1 {
            &SFB_LONG_MPEG1[h.rate_idx]
        } else {
            &SFB_LONG_MPEG2[h.rate_idx]
        };
        let sfb_short = if h.mpeg_version == 1 {
            &SFB_SHORT_MPEG1[h.rate_idx]
        } else {
            &SFB_SHORT_MPEG2[h.rate_idx]
        };

        for (gr_idx, gr_chs) in grs.iter_mut().enumerate() {
            let mut xr_ch = [[0.0f64; 576]; 2];
            for ch in 0..channels {
                let part2_start = mbr.bit_pos;
                let part2_3_end =
                    (part2_start + gr_chs[ch].part2_3_length).min(reservoir.len() * 8);
                if h.mpeg_version == 1 {
                    read_scalefactors_mpeg1(
                        &mut mbr,
                        gr_idx,
                        &scfsi[ch],
                        &gr_chs[ch],
                        &mut sf_state[ch],
                    )?;
                } else {
                    let is_int = channels == 2 && ch == 1 && h.mode == 1 && (h.mode_ext & 1) != 0;
                    read_scalefactors_mpeg2(&mut mbr, &mut gr_chs[ch], &mut sf_state[ch], is_int)?;
                }
                let is = decode_huffman_granule(&mut mbr, part2_3_end, &gr_chs[ch], sfb_long)?;
                xr_ch[ch] =
                    requantize_and_reorder(&is, &gr_chs[ch], &sf_state[ch], sfb_long, sfb_short);
            }
            // MS stereo decoding when joint stereo with MS bit set
            if channels == 2 && h.mode == 1 && (h.mode_ext & 2) != 0 {
                let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
                for i in 0..576 {
                    let m = xr_ch[0][i];
                    let s = xr_ch[1][i];
                    xr_ch[0][i] = (m + s) * inv_sqrt2;
                    xr_ch[1][i] = (m - s) * inv_sqrt2;
                }
            }
            let mut pcm_ch = [[0.0f64; 576]; 2];
            for ch in 0..channels {
                pcm_ch[ch] =
                    imdct_and_synth(&mut xr_ch[ch], &gr_chs[ch], &mut overlap[ch], &mut pqmf[ch]);
            }
            for i in 0..576 {
                for ch in 0..channels {
                    samples.push(pcm_ch[ch][i] as f32);
                }
            }
        }
        frames_decoded += 1;

        // Keep up to 511 trailing bytes in bit reservoir for next frame
        if reservoir.len() > 511 {
            let drop_n = reservoir.len() - 511;
            reservoir.drain(..drop_n);
        }
    }

    if frames_decoded == 0 || samples.is_empty() {
        return Err("MPEG audio file decoded zero frames".into());
    }
    let mut track = PcmTrack::new(sample_rate, channels, samples);
    track.bit_depth = 16;
    Ok(track)
}

/// Identify the MPEG audio layer (`2` for MP2, `3` for MP3) of the first
/// validated frame near the head of a buffer.
pub fn detect_mpeg_layer(bytes: &[u8]) -> Option<u8> {
    let start = skip_id3v2(bytes);
    let limit = bytes.len().min(start.saturating_add(4096));
    let mut pos = start;
    while pos + 4 <= limit {
        if let Some(h) = parse_header(bytes, pos) {
            let next = pos + h.frame_bytes;
            if next <= bytes.len()
                && (next + 4 > bytes.len()
                    || (bytes.len() - next >= 128 && &bytes[next..next + 3] == b"TAG")
                    || parse_header(bytes, next)
                        .is_some_and(|n| n.layer == h.layer && n.sample_rate == h.sample_rate))
            {
                return Some(h.layer);
            }
        }
        pos += 1;
    }
    None
}

/// True when a buffer carries a complete MPEG audio frame near its head with
/// a consistent following frame while more data remains.
pub fn has_mpeg_frame(bytes: &[u8]) -> bool {
    detect_mpeg_layer(bytes).is_some()
}

/// Verify that bytes form a real MPEG Layer III (`.mp3`) or Layer II (`.mp2`) stream.
pub fn verify_mpeg_audio(bytes: &[u8], expected_layer: u8) -> Result<(), String> {
    let mut pos = skip_id3v2(bytes);
    let mut count = 0usize;
    while pos + 4 <= bytes.len() {
        if bytes.len() - pos >= 128 && &bytes[pos..pos + 3] == b"TAG" {
            break;
        }
        let Some(h) = parse_header(bytes, pos) else {
            return Err(format!(
                "MPEG Layer {expected_layer} verification failed: invalid frame sync at byte {pos}"
            ));
        };
        if h.layer != expected_layer {
            return Err(format!(
                "MPEG verification failed: expected Layer {expected_layer}, found Layer {}",
                h.layer
            ));
        }
        if pos + h.frame_bytes > bytes.len() {
            return Err(format!(
                "MPEG Layer {expected_layer} verification failed: truncated frame at byte {pos}"
            ));
        }
        pos += h.frame_bytes;
        count += 1;
    }
    if count == 0 {
        return Err(format!(
            "MPEG Layer {expected_layer} verification failed: zero valid frames"
        ));
    }
    let decoded = decode_mpeg_audio(bytes)?;
    if decoded.frames() == 0 {
        return Err(format!(
            "MPEG Layer {expected_layer} verification failed: zero decoded samples"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp2_roundtrip_reproduces_signal_with_high_fidelity() {
        let rate = 48_000u32;
        let frames = 48_000usize; // 1 second
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                [
                    (2.0 * PI * 440.0 * t).sin() as f32 * 0.4,
                    (2.0 * PI * 660.0 * t).sin() as f32 * 0.3,
                ]
            })
            .collect();
        let src = PcmTrack::new(rate, 2, samples);
        let encoded = encode_mp2(&src, 256).unwrap();
        verify_mpeg_audio(&encoded, 2).unwrap();
        let decoded = decode_mpeg_audio(&encoded).unwrap();
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 2);
        assert!(decoded.frames() >= frames);
        let rms_in = (src
            .samples
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / src.samples.len() as f64)
            .sqrt();
        let rms_out = (decoded.samples[4096..frames * 2]
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (frames * 2 - 4096) as f64)
            .sqrt();
        let db_diff = (20.0 * (rms_out / rms_in).log10()).abs();
        assert!(
            db_diff < 0.25,
            "MP2 RMS drift {db_diff} dB (rms_in={rms_in}, rms_out={rms_out}, ratio={})",
            rms_out / rms_in
        );
    }

    #[test]
    fn mp3_roundtrip_reproduces_signal_with_high_fidelity() {
        let rate = 48_000u32;
        let frames = 48_000usize;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                [
                    (2.0 * PI * 440.0 * t).sin() as f32 * 0.4,
                    (2.0 * PI * 880.0 * t).sin() as f32 * 0.35,
                ]
            })
            .collect();
        let src = PcmTrack::new(rate, 2, samples);
        let encoded = encode_mp3(&src, 256).unwrap();
        verify_mpeg_audio(&encoded, 3).unwrap();
        let decoded = decode_mpeg_audio(&encoded).unwrap();
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 2);
        assert!(decoded.frames() >= frames);
        let rms_in = (src
            .samples
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / src.samples.len() as f64)
            .sqrt();
        let rms_out = (decoded.samples[4096..frames * 2]
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (frames * 2 - 4096) as f64)
            .sqrt();
        let db_diff = (20.0 * (rms_out / rms_in).log10()).abs();
        assert!(db_diff < 0.35, "MP3 RMS drift {db_diff} dB");
    }
}
