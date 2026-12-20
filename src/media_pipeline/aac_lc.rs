//! Owned ISO/IEC 14496-3 AAC-LC encoder (2048-point windowed MDCT via radix-2 FFT,
//! per-SFB scalefactor selection, non-linear 3/4 quantization, Huffman scalefactor
//! DPCM + Codebook 11 spectral coding with escape values, mono/stereo/5.1 support).

use std::f64::consts::PI;

/// ISO/IEC 14496-3 long-window scalefactor band boundaries (1024 lines).
/// The sampling-frequency index selects one of six prescribed band layouts.
const SWB_OFFSET_1024_96: [usize; 42] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132,
    144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
];
const SWB_OFFSET_1024_64: [usize; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140,
    156, 172, 192, 216, 240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744, 784,
    824, 864, 904, 944, 984, 1024,
];
/// 48/44.1 kHz: 49 bands.
const SWB_OFFSET_1024_48: [usize; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 1024,
];
const SWB_OFFSET_1024_32: [usize; 52] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 960, 992, 1024,
];
const SWB_OFFSET_1024_24: [usize; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136,
    148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652,
    704, 768, 832, 896, 960, 1024,
];
const SWB_OFFSET_1024_16: [usize; 44] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 212,
    228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772, 832,
    896, 960, 1024,
];
const SWB_OFFSET_1024_8: [usize; 41] = [
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268,
    288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944,
    1024,
];

fn swb_offsets(sample_rate: u32) -> &'static [usize] {
    match sample_rate {
        96_000 | 88_200 => &SWB_OFFSET_1024_96,
        64_000 => &SWB_OFFSET_1024_64,
        48_000 | 44_100 => &SWB_OFFSET_1024_48,
        32_000 => &SWB_OFFSET_1024_32,
        24_000 | 22_050 => &SWB_OFFSET_1024_24,
        16_000 | 12_000 | 11_025 => &SWB_OFFSET_1024_16,
        8_000 | 7_350 => &SWB_OFFSET_1024_8,
        _ => panic!("unsupported AAC-LC sampling rate: {sample_rate}"),
    }
}

/// ISO/IEC 14496-3 Table 4.A.1: Huffman scalefactor codes (index = dpcm + 60, range 0..=120).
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

/// ISO/IEC 14496-3 Table 4.A.12: Huffman Codebook 11 (unsigned 2-tuple 0..=16 with ESC).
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

struct AacBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl AacBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(512),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, b: bool) {
        self.cur = (self.cur << 1) | u8::from(b);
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

    fn into_bytes(mut self) -> Vec<u8> {
        while self.bits != 0 {
            self.write_bit(false);
        }
        self.bytes
    }
}

/// In-place radix-2 Cooley-Tukey complex FFT of length 2048.
fn fft_2048(re: &mut [f64; 2048], im: &mut [f64; 2048]) {
    let n = 2048usize;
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
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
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

/// 2048-point windowed MDCT (ISO/IEC 14496-3 sine window, 1024 output spectral lines).
/// Scaled so AAC-LC IMDCT recovers 16-bit PCM with 1.0x gain.
fn mdct_2048_sine(prev: &[f64; 1024], cur: &[f64; 1024]) -> [f64; 1024] {
    let mut re = [0.0f64; 2048];
    let mut im = [0.0f64; 2048];
    for n in 0..2048 {
        let sample = if n < 1024 { prev[n] } else { cur[n - 1024] };
        let win = (PI * (n as f64 + 0.5) / 2048.0).sin();
        let y = sample * win;
        let pre_ang = -PI * (n as f64) / 2048.0;
        re[n] = y * pre_ang.cos();
        im[n] = y * pre_ang.sin();
    }
    fft_2048(&mut re, &mut im);

    let mut out = [0.0f64; 1024];
    for k in 0..1024 {
        let post_ang = -2.0 * PI * 512.5 * (k as f64 + 0.5) / 2048.0;
        let pr = post_ang.cos();
        let pi_v = post_ang.sin();
        out[k] = 2.0 * (re[k] * pr - im[k] * pi_v);
    }
    out
}

struct QuantizedChannel {
    max_sfb: usize,
    global_gain: u8,
    sfb_cb: [u8; 51],
    sfb_sf: [u8; 51],
    quants: [i32; 1024],
}

fn quantize_channel(mdct: &[f64; 1024], target_bits: usize, offsets: &[usize]) -> QuantizedChannel {
    let num_swb = offsets.len() - 1;
    let mut peak = 0.0f64;
    for &x in mdct.iter() {
        peak = peak.max(x.abs());
    }
    if peak < 1e-3 {
        return QuantizedChannel {
            max_sfb: 0,
            global_gain: 0,
            sfb_cb: [0; 51],
            sfb_sf: [0; 51],
            quants: [0; 1024],
        };
    }

    let min_sf = (100.0 + 4.0 * (peak / (2048.0f64.powf(4.0 / 3.0))).log2())
        .ceil()
        .clamp(60.0, 220.0) as i32;

    let start_sf = if target_bits >= 3200 {
        min_sf.max(108)
    } else if target_bits >= 2000 {
        min_sf.max(118)
    } else {
        min_sf.max(128)
    };

    let mut base_sf = start_sf;
    let mut best = QuantizedChannel {
        max_sfb: 0,
        global_gain: base_sf.clamp(0, 255) as u8,
        sfb_cb: [0; 51],
        sfb_sf: [0; 51],
        quants: [0; 1024],
    };

    for _iter in 0..6 {
        let mut quants = [0i32; 1024];
        let mut sfb_cb = [0u8; 51];
        let mut sfb_sf = [0u8; 51];
        let mut max_sfb = 0usize;
        let mut est_bits = 48usize;

        for sfb in 0..num_swb {
            let start = offsets[sfb];
            let end = offsets[sfb + 1];
            let mut band_peak = 0.0f64;
            for &x in &mdct[start..end] {
                band_peak = band_peak.max(x.abs());
            }
            if band_peak < 1e-3 {
                continue;
            }
            let hf_bump = if sfb >= 36 {
                4
            } else if sfb >= 28 {
                2
            } else {
                0
            };
            let sf = (base_sf + hf_bump).clamp(min_sf, 235);
            let scale = 2.0f64.powf(-0.25 * f64::from(sf - 100));

            let mut any_nz = false;
            for k in start..end {
                let mag = (mdct[k].abs() * scale).powf(0.75);
                let q = (mag + 0.4054).floor() as i32;
                let q_clamped = q.min(8191);
                if q_clamped != 0 {
                    quants[k] = if mdct[k] < 0.0 { -q_clamped } else { q_clamped };
                    any_nz = true;
                }
            }
            if any_nz {
                sfb_cb[sfb] = 11; // ESC_HCB
                sfb_sf[sfb] = sf as u8;
                max_sfb = sfb + 1;
                let mut k = start;
                while k < end {
                    let ax = quants[k].unsigned_abs().min(16) as usize;
                    let ay = quants[k + 1].unsigned_abs().min(16) as usize;
                    est_bits += usize::from(CB11_BITS[ax * 17 + ay]);
                    if ax != 0 {
                        est_bits += 1;
                    }
                    if ay != 0 {
                        est_bits += 1;
                    }
                    if ax == 16 {
                        est_bits += 14;
                    }
                    if ay == 16 {
                        est_bits += 14;
                    }
                    k += 2;
                }
            }
        }

        let first_sf = (0..max_sfb)
            .find(|&s| sfb_cb[s] != 0)
            .map(|s| sfb_sf[s])
            .unwrap_or(base_sf.clamp(0, 255) as u8);

        best = QuantizedChannel {
            max_sfb,
            global_gain: first_sf,
            sfb_cb,
            sfb_sf,
            quants,
        };

        if est_bits <= target_bits || base_sf >= 225 {
            break;
        }
        base_sf = (base_sf + 6).min(225);
    }

    best
}

fn write_ics_info(bw: &mut AacBitWriter, max_sfb: usize) {
    bw.write_bit(false); // ics_reserved_bit
    bw.write_bits(0, 2); // window_sequence = ONLY_LONG_SEQUENCE
    bw.write_bit(false); // window_shape = sine (0)
    bw.write_bits(max_sfb as u32, 6);
    bw.write_bit(false); // predictor_data_present = 0
}

fn write_escape_val(bw: &mut AacBitWriter, abs_val: u32) {
    let msb = 31 - abs_val.leading_zeros();
    let n = msb - 4;
    for _ in 0..n {
        bw.write_bit(true);
    }
    bw.write_bit(false);
    let base = 1u32 << (n + 4);
    bw.write_bits(abs_val - base, (n + 4) as u8);
}

fn write_ics(
    bw: &mut AacBitWriter,
    qc: &QuantizedChannel,
    common_window: bool,
    max_sfb: usize,
    offsets: &[usize],
) {
    bw.write_bits(u32::from(qc.global_gain), 8);
    if !common_window {
        write_ics_info(bw, max_sfb);
    }

    // 1. section_data (ONLY_LONG_SEQUENCE: 5-bit sect_len_incr, esc = 31)
    let mut i = 0usize;
    while i < max_sfb {
        let cb = qc.sfb_cb[i];
        let mut len = 1usize;
        while i + len < max_sfb && qc.sfb_cb[i + len] == cb {
            len += 1;
        }
        bw.write_bits(u32::from(cb), 4);
        let mut rem = len;
        while rem >= 31 {
            bw.write_bits(31, 5);
            rem -= 31;
        }
        bw.write_bits(rem as u32, 5);
        i += len;
    }

    // 2. scale_factor_data
    let mut prev_sf = i32::from(qc.global_gain);
    for sfb in 0..max_sfb {
        if qc.sfb_cb[sfb] != 0 {
            let sf = i32::from(qc.sfb_sf[sfb]);
            let delta = (sf - prev_sf).clamp(-60, 60);
            let idx = (delta + 60) as usize;
            bw.write_bits(SF_CODE[idx], SF_BITS[idx]);
            prev_sf += delta;
        }
    }

    // 3. pulse / tns / gain_control flags
    bw.write_bit(false);
    bw.write_bit(false);
    bw.write_bit(false);

    // 4. spectral_data (Codebook 11)
    for sfb in 0..max_sfb {
        if qc.sfb_cb[sfb] == 11 {
            let start = offsets[sfb];
            let end = offsets[sfb + 1];
            let mut k = start;
            while k < end {
                let x = qc.quants[k];
                let y = qc.quants[k + 1];
                let ax = x.unsigned_abs().min(8191);
                let ay = y.unsigned_abs().min(8191);
                let cx = ax.min(16) as usize;
                let cy = ay.min(16) as usize;
                let idx = cx * 17 + cy;
                bw.write_bits(u32::from(CB11_CODE[idx]), CB11_BITS[idx]);
                if cx != 0 {
                    bw.write_bit(x < 0);
                }
                if cy != 0 {
                    bw.write_bit(y < 0);
                }
                if cx == 16 {
                    write_escape_val(bw, ax);
                }
                if cy == 16 {
                    write_escape_val(bw, ay);
                }
                k += 2;
            }
        }
    }
}

fn write_sce(bw: &mut AacBitWriter, tag: u32, qc: &QuantizedChannel, offsets: &[usize]) {
    bw.write_bits(0, 3); // ID_SCE
    bw.write_bits(tag & 0xF, 4);
    write_ics(bw, qc, false, qc.max_sfb, offsets);
}

fn write_cpe(
    bw: &mut AacBitWriter,
    tag: u32,
    left: &QuantizedChannel,
    right: &QuantizedChannel,
    offsets: &[usize],
) {
    let max_sfb = left.max_sfb.max(right.max_sfb);
    bw.write_bits(1, 3); // ID_CPE
    bw.write_bits(tag & 0xF, 4);
    bw.write_bit(true); // common_window = 1
    write_ics_info(bw, max_sfb);
    bw.write_bits(0, 2); // ms_mask_present = 0
    write_ics(bw, left, true, max_sfb, offsets);
    write_ics(bw, right, true, max_sfb, offsets);
}

fn write_lfe(bw: &mut AacBitWriter, tag: u32, qc: &QuantizedChannel, offsets: &[usize]) {
    bw.write_bits(3, 3); // ID_LFE
    bw.write_bits(tag & 0xF, 4);
    write_ics(bw, qc, false, qc.max_sfb, offsets);
}

/// Encode one 1024-sample frame of interleaved PCM using overlap-add MDCT state prev_pcm.
pub(crate) fn encode_aac_lc_frame(
    chunk: &[i16],
    prev_pcm: &mut [[f64; 1024]],
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
) -> Vec<u8> {
    let offsets = swb_offsets(sample_rate);
    let sr = sample_rate as usize;
    // The configured bitrate passes through: the old 64 kbps frame floor and
    // the 400-bit per-channel floor were artificial and silently rewrote every
    // lower choice. Only the division guards stay.
    let total_frame_bits = ((bitrate_kbps as usize) * 1000 * 1024) / sr;
    let per_ch_bits = total_frame_bits / channels.max(1);

    let mut qcs = Vec::with_capacity(channels);
    for c in 0..channels {
        let mut cur = [0.0f64; 1024];
        for i in 0..1024 {
            cur[i] = f64::from(chunk[i * channels + c]);
        }
        let mdct = mdct_2048_sine(&prev_pcm[c], &cur);
        prev_pcm[c] = cur;
        qcs.push(quantize_channel(&mdct, per_ch_bits, offsets));
    }

    let mut bw = AacBitWriter::new();
    match channels {
        1 => {
            write_sce(&mut bw, 0, &qcs[0], offsets);
        }
        6 => {
            // ISO 14496-3 5.1 channel order: C (SCE), L/R (CPE 0), Ls/Rs (CPE 1), LFE
            write_sce(&mut bw, 0, &qcs[2], offsets);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1], offsets);
            write_cpe(&mut bw, 1, &qcs[4], &qcs[5], offsets);
            write_lfe(&mut bw, 0, &qcs[3], offsets);
        }
        _ => {
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1], offsets);
        }
    }
    bw.write_bits(7, 3); // ID_END
    bw.into_bytes()
}

#[cfg(test)]
mod tests {
    use crate::media_pipeline::aac::{wrap_ac3_passthrough, AacEncoder, AacEncoderConfig};

    #[test]
    fn aac_lc_encodes_audible_spectral_data_for_stereo_and_51() {
        let sr = 48_000u32;
        let samples = 4096usize;
        let mut stereo = Vec::with_capacity(samples * 2);
        for i in 0..samples {
            let t = (i as f64) / f64::from(sr);
            let l = (0.4 * (std::f64::consts::TAU * 440.0 * t).sin() * 32767.0) as i16;
            let r = (0.4 * (std::f64::consts::TAU * 880.0 * t).sin() * 32767.0) as i16;
            stereo.push(l);
            stereo.push(r);
        }
        let enc = AacEncoder::with_config(AacEncoderConfig {
            sample_rate: sr,
            channels: 2,
            bitrate_kbps: 192,
        })
        .unwrap();
        let frames = enc.encode_pcm(&stereo, 0);
        assert_eq!(frames.len(), 4);
        assert!(
            frames[1].data.len() > 30,
            "expected real spectral data, got {} bytes",
            frames[1].data.len()
        );

        let mut ch6 = Vec::with_capacity(samples * 6);
        for i in 0..samples {
            let t = (i as f64) / f64::from(sr);
            let s = (0.3 * (std::f64::consts::TAU * 500.0 * t).sin() * 32767.0) as i16;
            for _ in 0..6 {
                ch6.push(s);
            }
        }
        let enc51 = AacEncoder::new(sr, 6, 384).unwrap();
        let f51 = enc51.encode_pcm(&ch6, 0);
        assert_eq!(f51.len(), 4);
        assert!(f51[1].data.len() > 60);
    }

    #[test]
    fn ac3_passthrough_is_bit_exact() {
        let raw = vec![
            vec![0x0B, 0x77, 0x11, 0x22, 0x33, 0x44],
            vec![0x0B, 0x77, 0x55, 0x66, 0x77, 0x88],
        ];
        let wrapped = wrap_ac3_passthrough(&raw, 48_000, 0);
        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].data, raw[0]);
        assert_eq!(wrapped[1].data, raw[1]);
        assert_eq!(wrapped[0].samples_per_channel, 1536);
        assert_eq!(wrapped[1].pts_us, 32_000);
    }

    #[test]
    fn a_low_bitrate_is_not_silently_raised_to_the_old_floor() {
        // A loud stereo tone pushes enough spectral energy that 32 kbps and
        // 64 kbps must quantize differently. The old frame floor raised every
        // bitrate below 64 kbps to 64, which made the two outputs identical.
        let sr = 48_000u32;
        let chunk: Vec<i16> = (0..1024)
            .flat_map(|i| {
                let t = (i as f64) / f64::from(sr);
                let l = (0.9 * (std::f64::consts::TAU * 440.0 * t).sin() * 32767.0) as i16;
                let r = (0.9 * (std::f64::consts::TAU * 880.0 * t).sin() * 32767.0) as i16;
                [l, r]
            })
            .collect();
        let frame = |kbps: u32| {
            let mut prev = vec![[0.0f64; 1024]; 2];
            super::encode_aac_lc_frame(&chunk, &mut prev, 2, sr, kbps)
        };
        let at_32 = frame(32);
        let at_64 = frame(64);
        assert!(!at_32.is_empty() && !at_64.is_empty());
        assert_ne!(at_32, at_64, "32 kbps must encode differently than 64 kbps");
        // Determinism control: identical state and settings reproduce identically.
        assert_eq!(at_64, frame(64));
    }
}
/// Reader for the long-window AAC-LC stream produced by this encoder.
/// Unsupported coding tools must not be mistaken for empty bands.
struct AudioBits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

struct Prefixes(Vec<[i32; 2]>);

impl Prefixes {
    fn new<T: Copy + Into<u32>>(codes: &[T], lengths: &[u8]) -> Self {
        let mut nodes = vec![[0; 2]];
        for (symbol, (&code, &width)) in codes.iter().zip(lengths).enumerate() {
            let mut at = 0;
            for shift in (0..width).rev() {
                let side = (code.into() >> shift & 1) as usize;
                if shift == 0 {
                    nodes[at][side] = -(symbol as i32) - 1;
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

impl AudioBits<'_> {
    fn take(&mut self, width: usize) -> Result<u32, String> {
        let mut value = 0;
        for _ in 0..width {
            let byte = self
                .bytes
                .get(self.bit / 8)
                .ok_or("Truncated AAC access unit")?;
            value = (value << 1) | u32::from(byte >> (7 - self.bit % 8) & 1);
            self.bit += 1;
        }
        Ok(value)
    }

    fn symbol(&mut self, tree: &Prefixes) -> Result<usize, String> {
        let mut at = 0;
        loop {
            match tree.0[at][self.take(1)? as usize] {
                0 => return Err("Invalid AAC prefix".into()),
                leaf if leaf < 0 => return Ok((-leaf - 1) as usize),
                next => at = next as usize,
            }
        }
    }

    fn skip_fill(&mut self) -> Result<(), String> {
        let mut count = self.take(4)? as usize;
        if count == 15 {
            let extra = self.take(8)? as usize;
            count = count
                .checked_add(extra)
                .and_then(|value| value.checked_sub(1))
                .ok_or("Invalid AAC fill length")?;
        }
        for _ in 0..count {
            self.take(8)?;
        }
        Ok(())
    }

    fn bands(&mut self) -> Result<usize, String> {
        let reserved = self.take(1)?;
        let sequence = self.take(2)?;
        let shape = self.take(1)?;
        if reserved != 0 || sequence != 0 || shape != 0 {
            return Err(format!(
                "Unsupported AAC window sequence {sequence}, shape {shape}, reserved {reserved}"
            ));
        }
        let bands = self.take(6)? as usize;
        if bands >= SWB_OFFSET_1024_48.len() || self.take(1)? != 0 {
            return Err("Invalid AAC bands or unsupported predictor".into());
        }
        Ok(bands)
    }

    fn spectral(&mut self, shared: Option<usize>) -> Result<[f64; 1024], String> {
        static SCALE: std::sync::OnceLock<Prefixes> = std::sync::OnceLock::new();
        static PAIRS: std::sync::OnceLock<Prefixes> = std::sync::OnceLock::new();
        let scale = SCALE.get_or_init(|| Prefixes::new(&SF_CODE, &SF_BITS));
        let pairs = PAIRS.get_or_init(|| Prefixes::new(&CB11_CODE, &CB11_BITS));
        let mut gain = self.take(8)? as i32;
        let bands = match shared {
            Some(n) => n,
            None => self.bands()?,
        };
        let mut factors = vec![0.0; bands];
        let mut start = 0;
        while start < bands {
            let book = self.take(4)?;
            if !matches!(book, 0 | 11) {
                return Err(format!("Unsupported AAC codebook {book}"));
            }
            let mut end = start;
            loop {
                let length = self.take(5)? as usize;
                end += length;
                if end > bands {
                    return Err("AAC section exceeds band count".into());
                }
                if length != 31 {
                    break;
                }
            }
            if start == end {
                return Err("Empty AAC section".into());
            }
            if book == 11 {
                factors[start..end].fill(1.0);
            }
            start = end;
        }
        for factor in &mut factors {
            if *factor != 0.0 {
                gain += self.symbol(scale)? as i32 - 60;
                if !(0..=255).contains(&gain) {
                    return Err("Invalid AAC scale factor".into());
                }
                *factor = 2.0f64.powf(f64::from(gain - 100) * 0.25);
            }
        }
        if self.take(3)? != 0 {
            return Err("Unsupported AAC pulse, noise shaping or gain control".into());
        }
        let mut spectrum = [0.0; 1024];
        for (band, factor) in factors.into_iter().enumerate() {
            if factor == 0.0 {
                continue;
            }
            let line = SWB_OFFSET_1024_48[band]..SWB_OFFSET_1024_48[band + 1];
            for pair in spectrum[line].chunks_exact_mut(2) {
                let index = self.symbol(pairs)?;
                let values = [index / 17, index % 17];
                let negative = [
                    values[0] != 0 && self.take(1)? != 0,
                    values[1] != 0 && self.take(1)? != 0,
                ];
                for k in 0..2 {
                    let mut magnitude = values[k] as u32;
                    if magnitude == 16 {
                        let mut width = 4;
                        while self.take(1)? != 0 {
                            width += 1;
                            if width > 12 {
                                return Err("Invalid AAC escape coefficient".into());
                            }
                        }
                        magnitude = (1 << width) + self.take(width)?;
                    }
                    let value = f64::from(magnitude).powf(4.0 / 3.0) * factor;
                    pair[k] = if negative[k] { -value } else { value };
                }
            }
        }
        Ok(spectrum)
    }
}

fn synthesis(spectrum: &[f64; 1024], overlap: &mut [f64; 1024], out: &mut [f32], channels: usize) {
    let mut re = [0.0; 2048];
    let mut im = [0.0; 2048];
    for (k, value) in spectrum.iter().enumerate() {
        let (s, c) = (-PI * 512.5 * (k as f64 + 0.5) / 1024.0).sin_cos();
        re[k] = value * c;
        im[k] = value * s;
    }
    fft_2048(&mut re, &mut im);
    for n in 0..2048 {
        let (s, c) = (PI * n as f64 / 2048.0).sin_cos();
        let win = (PI * (n as f64 + 0.5) / 2048.0).sin();
        let value = (re[n] * c + im[n] * s) * win / (1024.0 * 32768.0);
        if n < 1024 {
            out[n * channels] = (value + overlap[n]) as f32;
        } else {
            overlap[n - 1024] = value;
        }
    }
}

pub(crate) fn decode_audio(samples: &[Vec<u8>], channels: usize) -> Result<Vec<f32>, String> {
    let layout: &[usize] = match channels {
        1 => &[0],
        2 => &[0, 1],
        6 => &[2, 0, 1, 4, 5, 3],
        _ => return Err("Unsupported AAC channel layout".into()),
    };
    if samples.is_empty() {
        return Err("Empty AAC track".into());
    }
    let mut overlap = vec![[0.0; 1024]; channels];
    let mut output = Vec::new();
    let stride = 1024 * channels;
    output
        .try_reserve_exact(
            samples
                .len()
                .checked_mul(stride)
                .ok_or("AAC length overflow")?,
        )
        .map_err(|_| "Unable to allocate AAC samples")?;
    for bytes in samples {
        let mut reader = AudioBits { bytes, bit: 0 };
        let offset = output.len();
        output.resize(offset + stride, 0.0);
        let mut channel = 0;
        loop {
            let element = reader.take(3)?;
            if element == 7 {
                break;
            }
            if element == 6 {
                reader.skip_fill()?;
                continue;
            }
            if !matches!(element, 0 | 1 | 3) {
                return Err(format!("Unsupported AAC element {element}"));
            }
            reader.take(4)?;
            let pair = element == 1;
            let common = if pair && reader.take(1)? != 0 {
                let bands = reader.bands()?;
                if reader.take(2)? != 0 {
                    return Err("Unsupported mid-side AAC".into());
                }
                Some(bands)
            } else {
                None
            };
            for _ in 0..if pair { 2 } else { 1 } {
                let index = *layout.get(channel).ok_or("Excess AAC channels")?;
                synthesis(
                    &reader.spectral(common)?,
                    &mut overlap[index],
                    &mut output[offset + index..],
                    channels,
                );
                channel += 1;
            }
        }
        if channel != channels {
            return Err("Incomplete AAC channel layout".into());
        }
    }
    Ok(output)
}

#[cfg(test)]
#[test]
fn audio_roundtrip_retains_signal_and_channel_order() {
    for channels in [1, 2, 6] {
        let mut history = vec![[0.0; 1024]; channels];
        let input: Vec<i16> = (0..4096 * channels)
            .map(|i| {
                (12000.0 * ((i / channels) as f64 * (1 + i % channels) as f64 * 0.06).sin()) as i16
            })
            .collect();
        let frames: Vec<_> = input
            .chunks_exact(1024 * channels)
            .map(|chunk| encode_aac_lc_frame(chunk, &mut history, channels, 48000, 256))
            .collect();
        let pcm = decode_audio(&frames, channels).unwrap();
        assert_eq!(pcm.len(), input.len());
        let error = pcm[1024 * channels..]
            .iter()
            .zip(&input)
            .map(|(&a, &b)| (a - f32::from(b) / 32768.0).powi(2))
            .sum::<f32>()
            / (3072 * channels) as f32;
        assert!(
            error < 0.01,
            "mean squared error {error}, {channels} channels"
        );
        assert!(decode_audio(&[vec![0]], channels).is_err());
    }
}

#[cfg(test)]
#[test]
fn fill_element_preserves_following_audio_bits() {
    let mut bits = AacBitWriter::new();
    bits.write_bits(6, 3);
    bits.write_bits(2, 4);
    bits.write_bits(0xab, 8);
    bits.write_bits(0xcd, 8);
    bits.write_bits(7, 3);
    let bytes = bits.into_bytes();
    let mut reader = AudioBits { bytes: &bytes, bit: 0 };
    assert_eq!(reader.take(3).unwrap(), 6);
    reader.skip_fill().unwrap();
    assert_eq!(reader.take(3).unwrap(), 7);

    let mut truncated = AudioBits { bytes: &[0xff], bit: 3 };
    assert!(truncated.skip_fill().is_err());
}
