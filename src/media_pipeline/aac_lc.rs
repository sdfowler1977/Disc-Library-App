//! Owned ISO/IEC 14496-3 AAC-LC encoder (2048-point windowed MDCT via radix-2 FFT,
//! per-SFB scalefactor selection, non-linear 3/4 quantization, Huffman scalefactor
//! DPCM + Codebook 11 spectral coding with escape values, mono/stereo/5.1 support).

use std::f64::consts::PI;

/// ISO/IEC 14496-3 Table 4.111: long-block scalefactor band offsets for 48/44.1 kHz (49 bands).
const SWB_OFFSET_1024_48: [usize; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28,
    32, 36, 40, 48, 56, 64, 72, 80,
    88, 96, 108, 120, 132, 144, 160, 176,
    196, 216, 240, 264, 292, 320, 352, 384,
    416, 448, 480, 512, 544, 576, 608, 640,
    672, 704, 736, 768, 800, 832, 864, 896,
    928, 1024,
];

/// ISO/IEC 14496-3 Table 4.A.1: Huffman scalefactor codes (index = dpcm + 60, range 0..=120).
const SF_CODE: [u32; 121] = [
    0x3ffe8, 0x3ffe6, 0x3ffe7, 0x3ffe5, 0x7fff5, 0x7fff1, 0x7ffed, 0x7fff6,
    0x7ffee, 0x7ffef, 0x7fff0, 0x7fffc, 0x7fffd, 0x7ffff, 0x7fffe, 0x7fff7,
    0x7fff8, 0x7fffb, 0x7fff9, 0x3ffe4, 0x7fffa, 0x3ffe3, 0x1ffef, 0x1fff0,
    0x0fff5, 0x1ffee, 0x0fff2, 0x0fff3, 0x0fff4, 0x0fff1, 0x07ff6, 0x07ff7,
    0x03ff9, 0x03ff5, 0x03ff7, 0x03ff3, 0x03ff6, 0x03ff2, 0x01ff7, 0x01ff5,
    0x00ff9, 0x00ff7, 0x00ff6, 0x007f9, 0x00ff4, 0x007f8, 0x003f9, 0x003f7,
    0x003f5, 0x001f8, 0x001f7, 0x000fa, 0x000f8, 0x000f6, 0x00079, 0x0003a,
    0x00038, 0x0001a, 0x0000b, 0x00004, 0x00000, 0x0000a, 0x0000c, 0x0001b,
    0x00039, 0x0003b, 0x00078, 0x0007a, 0x000f7, 0x000f9, 0x001f6, 0x001f9,
    0x003f4, 0x003f6, 0x003f8, 0x007f5, 0x007f4, 0x007f6, 0x007f7, 0x00ff5,
    0x00ff8, 0x01ff4, 0x01ff6, 0x01ff8, 0x03ff8, 0x03ff4, 0x0fff0, 0x07ff4,
    0x0fff6, 0x07ff5, 0x3ffe2, 0x7ffd9, 0x7ffda, 0x7ffdb, 0x7ffdc, 0x7ffdd,
    0x7ffde, 0x7ffd8, 0x7ffd2, 0x7ffd3, 0x7ffd4, 0x7ffd5, 0x7ffd6, 0x7fff2,
    0x7ffdf, 0x7ffe7, 0x7ffe8, 0x7ffe9, 0x7ffea, 0x7ffeb, 0x7ffe6, 0x7ffe0,
    0x7ffe1, 0x7ffe2, 0x7ffe3, 0x7ffe4, 0x7ffe5, 0x7ffd7, 0x7ffec, 0x7fff4,
    0x7fff3,
];

const SF_BITS: [u8; 121] = [
    18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 18, 19, 18, 17, 17, 16, 17, 16, 16, 16, 16, 15, 15,
    14, 14, 14, 14, 14, 14, 13, 13, 12, 12, 12, 11, 12, 11, 10, 10,
    10,  9,  9,  8,  8,  8,  7,  6,  6,  5,  4,  3,  1,  4,  4,  5,
     6,  6,  7,  7,  8,  8,  9,  9, 10, 10, 10, 11, 11, 11, 11, 12,
    12, 13, 13, 13, 14, 14, 16, 15, 16, 15, 18, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/// ISO/IEC 14496-3 Table 4.A.12: Huffman Codebook 11 (unsigned 2-tuple 0..=16 with ESC).
const CB11_CODE: [u16; 289] = [
    0x000, 0x006, 0x019, 0x03d, 0x09c, 0x0c6, 0x1a7, 0x390,
    0x3c2, 0x3df, 0x7e6, 0x7f3, 0xffb, 0x7ec, 0xffa, 0xffe,
    0x38e, 0x005, 0x001, 0x008, 0x014, 0x037, 0x042, 0x092,
    0x0af, 0x191, 0x1a5, 0x1b5, 0x39e, 0x3c0, 0x3a2, 0x3cd,
    0x7d6, 0x0ae, 0x017, 0x007, 0x009, 0x018, 0x039, 0x040,
    0x08e, 0x0a3, 0x0b8, 0x199, 0x1ac, 0x1c1, 0x3b1, 0x396,
    0x3be, 0x3ca, 0x09d, 0x03c, 0x015, 0x016, 0x01a, 0x03b,
    0x044, 0x091, 0x0a5, 0x0be, 0x196, 0x1ae, 0x1b9, 0x3a1,
    0x391, 0x3a5, 0x3d5, 0x094, 0x09a, 0x036, 0x038, 0x03a,
    0x041, 0x08c, 0x09b, 0x0b0, 0x0c3, 0x19e, 0x1ab, 0x1bc,
    0x39f, 0x38f, 0x3a9, 0x3cf, 0x093, 0x0bf, 0x03e, 0x03f,
    0x043, 0x045, 0x09e, 0x0a7, 0x0b9, 0x194, 0x1a2, 0x1ba,
    0x1c3, 0x3a6, 0x3a7, 0x3bb, 0x3d4, 0x09f, 0x1a0, 0x08f,
    0x08d, 0x090, 0x098, 0x0a6, 0x0b6, 0x0c4, 0x19f, 0x1af,
    0x1bf, 0x399, 0x3bf, 0x3b4, 0x3c9, 0x3e7, 0x0a8, 0x1b6,
    0x0ab, 0x0a4, 0x0aa, 0x0b2, 0x0c2, 0x0c5, 0x198, 0x1a4,
    0x1b8, 0x38c, 0x3a4, 0x3c4, 0x3c6, 0x3dd, 0x3e8, 0x0ad,
    0x3af, 0x192, 0x0bd, 0x0bc, 0x18e, 0x197, 0x19a, 0x1a3,
    0x1b1, 0x38d, 0x398, 0x3b7, 0x3d3, 0x3d1, 0x3db, 0x7dd,
    0x0b4, 0x3de, 0x1a9, 0x19b, 0x19c, 0x1a1, 0x1aa, 0x1ad,
    0x1b3, 0x38b, 0x3b2, 0x3b8, 0x3ce, 0x3e1, 0x3e0, 0x7d2,
    0x7e5, 0x0b7, 0x7e3, 0x1bb, 0x1a8, 0x1a6, 0x1b0, 0x1b2,
    0x1b7, 0x39b, 0x39a, 0x3ba, 0x3b5, 0x3d6, 0x7d7, 0x3e4,
    0x7d8, 0x7ea, 0x0ba, 0x7e8, 0x3a0, 0x1bd, 0x1b4, 0x38a,
    0x1c4, 0x392, 0x3aa, 0x3b0, 0x3bc, 0x3d7, 0x7d4, 0x7dc,
    0x7db, 0x7d5, 0x7f0, 0x0c1, 0x7fb, 0x3c8, 0x3a3, 0x395,
    0x39d, 0x3ac, 0x3ae, 0x3c5, 0x3d8, 0x3e2, 0x3e6, 0x7e4,
    0x7e7, 0x7e0, 0x7e9, 0x7f7, 0x190, 0x7f2, 0x393, 0x1be,
    0x1c0, 0x394, 0x397, 0x3ad, 0x3c3, 0x3c1, 0x3d2, 0x7da,
    0x7d9, 0x7df, 0x7eb, 0x7f4, 0x7fa, 0x195, 0x7f8, 0x3bd,
    0x39c, 0x3ab, 0x3a8, 0x3b3, 0x3b9, 0x3d0, 0x3e3, 0x3e5,
    0x7e2, 0x7de, 0x7ed, 0x7f1, 0x7f9, 0x7fc, 0x193, 0xffd,
    0x3dc, 0x3b6, 0x3c7, 0x3cc, 0x3cb, 0x3d9, 0x3da, 0x7d3,
    0x7e1, 0x7ee, 0x7ef, 0x7f5, 0x7f6, 0xffc, 0xfff, 0x19d,
    0x1c2, 0x0b5, 0x0a1, 0x096, 0x097, 0x095, 0x099, 0x0a0,
    0x0a2, 0x0ac, 0x0a9, 0x0b1, 0x0b3, 0x0bb, 0x0c0, 0x18f,
    0x004,
];

const CB11_BITS: [u8; 289] = [
     4,  5,  6,  7,  8,  8,  9, 10, 10, 10, 11, 11, 12, 11, 12, 12,
    10,  5,  4,  5,  6,  7,  7,  8,  8,  9,  9,  9, 10, 10, 10, 10,
    11,  8,  6,  5,  5,  6,  7,  7,  8,  8,  8,  9,  9,  9, 10, 10,
    10, 10,  8,  7,  6,  6,  6,  7,  7,  8,  8,  8,  9,  9,  9, 10,
    10, 10, 10,  8,  8,  7,  7,  7,  7,  8,  8,  8,  8,  9,  9,  9,
    10, 10, 10, 10,  8,  8,  7,  7,  7,  7,  8,  8,  8,  9,  9,  9,
     9, 10, 10, 10, 10,  8,  9,  8,  8,  8,  8,  8,  8,  8,  9,  9,
     9, 10, 10, 10, 10, 10,  8,  9,  8,  8,  8,  8,  8,  8,  9,  9,
     9, 10, 10, 10, 10, 10, 10,  8, 10,  9,  8,  8,  9,  9,  9,  9,
     9, 10, 10, 10, 10, 10, 10, 11,  8, 10,  9,  9,  9,  9,  9,  9,
     9, 10, 10, 10, 10, 10, 10, 11, 11,  8, 11,  9,  9,  9,  9,  9,
     9, 10, 10, 10, 10, 10, 11, 10, 11, 11,  8, 11, 10,  9,  9, 10,
     9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,  8, 11, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,  9, 11, 10,  9,
     9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11,  9, 11, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11,  9, 12,
    10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12,  9,
     9,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  9,
     5,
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

    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + usize::from(self.bits)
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
    sfb_cb: [u8; 49],
    sfb_sf: [u8; 49],
    quants: [i32; 1024],
}

fn evaluate_quantize(mdct: &[f64; 1024], base_sf: i32, min_sf: i32) -> (QuantizedChannel, usize) {
    let mut quants = [0i32; 1024];
    let mut sfb_cb = [0u8; 49];
    let mut sfb_sf = [0u8; 49];
    let mut max_sfb = 0usize;
    let mut spectral_bits = 0usize;

    for sfb in 0..49 {
        let start = SWB_OFFSET_1024_48[sfb];
        let end = SWB_OFFSET_1024_48[sfb + 1];
        let mut band_peak = 0.0f64;
        for &x in &mdct[start..end] {
            band_peak = band_peak.max(x.abs());
        }
        if band_peak < 1e-3 {
            continue;
        }
        let hf_bump = if sfb >= 36 { 4 } else if sfb >= 28 { 2 } else { 0 };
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
                let ax = quants[k].unsigned_abs().min(8191);
                let ay = quants[k + 1].unsigned_abs().min(8191);
                let cx = ax.min(16) as usize;
                let cy = ay.min(16) as usize;
                spectral_bits += usize::from(CB11_BITS[cx * 17 + cy]);
                if cx != 0 {
                    spectral_bits += 1;
                }
                if cy != 0 {
                    spectral_bits += 1;
                }
                if cx == 16 {
                    let msb = 31 - ax.leading_zeros();
                    let n = (msb - 4) as usize;
                    spectral_bits += n + 1 + n + 4;
                }
                if cy == 16 {
                    let msb = 31 - ay.leading_zeros();
                    let n = (msb - 4) as usize;
                    spectral_bits += n + 1 + n + 4;
                }
                k += 2;
            }
        }
    }

    let first_sf = (0..max_sfb)
        .find(|&s| sfb_cb[s] != 0)
        .map(|s| sfb_sf[s])
        .unwrap_or(base_sf.clamp(0, 255) as u8);

    // Exact ICS header + section_data + scale_factor_data + spectral_data bit count
    let mut total_bits = 8 + 11 + 3 + spectral_bits;
    let mut i = 0usize;
    while i < max_sfb {
        let cb = sfb_cb[i];
        let mut len = 1usize;
        while i + len < max_sfb && sfb_cb[i + len] == cb {
            len += 1;
        }
        total_bits += 4 + (len / 31 + 1) * 5;
        i += len;
    }
    let mut prev_sf = i32::from(first_sf);
    for sfb in 0..max_sfb {
        if sfb_cb[sfb] != 0 {
            let sf = i32::from(sfb_sf[sfb]);
            let delta = (sf - prev_sf).clamp(-60, 60);
            total_bits += usize::from(SF_BITS[(delta + 60) as usize]);
            prev_sf += delta;
        }
    }

    (
        QuantizedChannel {
            max_sfb,
            global_gain: first_sf,
            sfb_cb,
            sfb_sf,
            quants,
        },
        total_bits,
    )
}

fn quantize_channel(mdct: &[f64; 1024], target_bits: usize) -> QuantizedChannel {
    let mut peak = 0.0f64;
    for &x in mdct.iter() {
        peak = peak.max(x.abs());
    }
    if peak < 1e-3 {
        return QuantizedChannel {
            max_sfb: 0,
            global_gain: 0,
            sfb_cb: [0; 49],
            sfb_sf: [0; 49],
            quants: [0; 1024],
        };
    }

    let min_sf = (100.0 + 4.0 * (peak / (2048.0f64.powf(4.0 / 3.0))).log2())
        .ceil()
        .clamp(60.0, 225.0) as i32;

    // Binary search [min_sf, 235] for the smallest scalefactor (highest spectral fidelity)
    // whose exact ICS bit count fits within `target_bits`.
    let mut lo = min_sf;
    let mut hi = 235i32;
    let (mut best, _) = evaluate_quantize(mdct, hi, min_sf);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let (qc, bits) = evaluate_quantize(mdct, mid, min_sf);
        if bits <= target_bits {
            best = qc;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    best
}

fn write_ics_info(bw: &mut AacBitWriter, max_sfb: usize) {
    bw.write_bit(false); // ics_reserved_bit
    bw.write_bits(0, 2); // window_sequence = ONLY_LONG_SEQUENCE
    bw.write_bit(false); // window_shape = sine (0)
    bw.write_bits((max_sfb.min(49)) as u32, 6);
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

fn write_ics(bw: &mut AacBitWriter, qc: &QuantizedChannel, common_window: bool, max_sfb: usize) {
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
            let start = SWB_OFFSET_1024_48[sfb];
            let end = SWB_OFFSET_1024_48[sfb + 1];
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

fn write_sce(bw: &mut AacBitWriter, tag: u32, qc: &QuantizedChannel) {
    bw.write_bits(0, 3); // ID_SCE
    bw.write_bits(tag & 0xF, 4);
    write_ics(bw, qc, false, qc.max_sfb);
}

fn write_cpe(bw: &mut AacBitWriter, tag: u32, left: &QuantizedChannel, right: &QuantizedChannel) {
    let max_sfb = left.max_sfb.max(right.max_sfb);
    bw.write_bits(1, 3); // ID_CPE
    bw.write_bits(tag & 0xF, 4);
    bw.write_bit(true); // common_window = 1
    write_ics_info(bw, max_sfb);
    bw.write_bits(0, 2); // ms_mask_present = 0
    write_ics(bw, left, true, max_sfb);
    write_ics(bw, right, true, max_sfb);
}

fn write_lfe(bw: &mut AacBitWriter, tag: u32, qc: &QuantizedChannel) {
    bw.write_bits(3, 3); // ID_LFE
    bw.write_bits(tag & 0xF, 4);
    write_ics(bw, qc, false, qc.max_sfb);
}

/// Pad an AAC raw_data_block up to `target_frame_bytes` using ISO/IEC 14496-3 §4.4.2.7
/// `ID_FIL` (`EXT_FILL` `0x00` and `EXT_FILL_DATA` `0x10` + `0xA5` fill bytes) before `ID_END`.
fn write_aac_fill_to_target(bw: &mut AacBitWriter, target_frame_bytes: usize) {
    let min_bytes = (bw.bit_len() + 3).div_ceil(8);
    if target_frame_bytes <= min_bytes {
        return;
    }
    let mut rem_bits = target_frame_bytes * 8 - (bw.bit_len() + 3);
    while rem_bits >= 7 {
        if rem_bits >= 15 + 15 * 8 {
            let cnt = ((rem_bits - 15) / 8).min(269);
            bw.write_bits(6, 3); // ID_FIL
            bw.write_bits(15, 4); // count = 15 (escape)
            bw.write_bits((cnt - 14) as u32, 8); // esc_count
            bw.write_bits(0x10, 8); // EXT_FILL_DATA (0b0001) | fill_nibble (0b0000)
            for _ in 1..cnt {
                bw.write_bits(0xA5, 8); // ISO 14496-3 Table 4.57 fill_byte (10100101)
            }
            rem_bits -= 15 + 8 * cnt;
        } else if rem_bits >= 7 + 8 {
            let cnt = ((rem_bits - 7) / 8).min(14);
            bw.write_bits(6, 3); // ID_FIL
            bw.write_bits(cnt as u32, 4);
            if cnt == 1 {
                bw.write_bits(0x00, 8); // EXT_FILL (0b0000) | fill_nibble (0b0000)
            } else {
                bw.write_bits(0x10, 8); // EXT_FILL_DATA (0b0001) | fill_nibble (0b0000)
                for _ in 1..cnt {
                    bw.write_bits(0xA5, 8);
                }
            }
            rem_bits -= 7 + 8 * cnt;
        } else {
            bw.write_bits(6, 3); // ID_FIL
            bw.write_bits(0, 4); // count = 0
            rem_bits -= 7;
        }
    }
}

/// Strip leading non-playback `ID_FIL` (fill elements carrying encoder strings
/// such as `Lavc...`, excluding SBR/PS `0xD`/`0xE`) and `ID_DSE` (data stream
/// elements) from a raw ISO/IEC 14496-3 AAC-LC `raw_data_block`, shifting the
/// remaining audio bitstream cleanly to bit 0 without re-encoding.
pub fn strip_aac_non_playback_fill(packet: &[u8]) -> Vec<u8> {
    if packet.is_empty() {
        return Vec::new();
    }
    let total_bits = packet.len() * 8;
    let mut bits = AudioBits {
        bytes: packet,
        bit: 0,
    };
    let mut start_bit = 0usize;
    loop {
        if bits.bit + 3 > total_bits {
            break;
        }
        let Ok(id) = bits.take(3) else {
            break;
        };
        match id {
            6 => {
                // ID_FIL: skip unless it is implicit SBR/PS (0x0D / 0x0E)
                let Ok(mut count) = bits.take(4).map(|v| v as usize) else {
                    break;
                };
                if count == 15 {
                    let Ok(extra) = bits.take(8).map(|v| v as usize) else {
                        break;
                    };
                    let Some(adj) = count.checked_add(extra).and_then(|v| v.checked_sub(1)) else {
                        break;
                    };
                    count = adj;
                }
                if count > 0 {
                    let Ok(first) = bits.take(8) else {
                        break;
                    };
                    let ext_type = first >> 4;
                    if ext_type == 0x0D || ext_type == 0x0E {
                        break;
                    }
                    let rem_bits = (count - 1) * 8;
                    if bits.bit + rem_bits > total_bits {
                        break;
                    }
                    bits.bit += rem_bits;
                }
                start_bit = bits.bit;
            }
            4 => {
                // ID_DSE: non-playback data stream element
                if bits.skip_dse().is_err() {
                    break;
                }
                start_bit = bits.bit;
            }
            _ => {
                break;
            }
        }
    }
    if start_bit == 0 || start_bit >= total_bits {
        return packet.to_vec();
    }
    let rem_bits = total_bits - start_bit;
    let out_len = rem_bits.div_ceil(8);
    let mut out = vec![0u8; out_len];
    let byte_shift = start_bit / 8;
    let bit_shift = start_bit % 8;
    if bit_shift == 0 {
        out[..packet.len() - byte_shift].copy_from_slice(&packet[byte_shift..]);
    } else {
        let inv = 8 - bit_shift;
        for i in 0..out_len {
            let s0 = byte_shift + i;
            let hi = packet.get(s0).copied().unwrap_or(0) << bit_shift;
            let lo = packet.get(s0 + 1).copied().unwrap_or(0) >> inv;
            out[i] = hi | lo;
        }
    }
    out
}

/// Encode one 1024-sample frame of interleaved PCM using overlap-add MDCT state `prev_pcm`.
pub(crate) fn encode_aac_lc_frame(
    chunk: &[i16],
    prev_pcm: &mut [[f64; 1024]],
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
) -> Vec<u8> {
    let sr = sample_rate.max(8_000) as usize;
    let total_frame_bits = ((bitrate_kbps as usize) * 1000 * 1024) / sr;
    encode_aac_lc_frame_with_target_bits(chunk, prev_pcm, channels, total_frame_bits)
}

/// Encode one 1024-sample AAC-LC frame targeting `total_frame_bits` (with ISO 14496-3 `ID_FIL`
/// CBR/ABR padding when spectral coding uses fewer bits than `total_frame_bits`).
pub(crate) fn encode_aac_lc_frame_with_target_bits(
    chunk: &[i16],
    prev_pcm: &mut [[f64; 1024]],
    channels: usize,
    total_frame_bits: usize,
) -> Vec<u8> {
    let target_frame_bytes = total_frame_bits / 8;
    let element_overhead = 16 * channels.max(1);
    let per_ch_bits = total_frame_bits
        .saturating_sub(element_overhead)
        / channels.max(1);

    let mut qcs = Vec::with_capacity(channels);
    for c in 0..channels {
        let mut cur = [0.0f64; 1024];
        for i in 0..1024 {
            cur[i] = f64::from(chunk[i * channels + c]);
        }
        let mdct = mdct_2048_sine(&prev_pcm[c], &cur);
        prev_pcm[c] = cur;
        qcs.push(quantize_channel(&mdct, per_ch_bits));
    }

    let mut bw = AacBitWriter::new();
    match channels {
        1 => {
            write_sce(&mut bw, 0, &qcs[0]);
        }
        2 => {
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
        }
        3 => {
            // ISO 14496-3 3.0: C (SCE), L/R (CPE)
            write_sce(&mut bw, 0, &qcs[2]);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
        }
        4 => {
            // ISO 14496-3 4.0: C (SCE 0), L/R (CPE 0), Cs (SCE 1)
            write_sce(&mut bw, 0, &qcs[2]);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
            write_sce(&mut bw, 1, &qcs[3]);
        }
        5 => {
            // ISO 14496-3 5.0: C (SCE), L/R (CPE 0), Ls/Rs (CPE 1)
            write_sce(&mut bw, 0, &qcs[2]);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
            write_cpe(&mut bw, 1, &qcs[3], &qcs[4]);
        }
        6 => {
            // ISO 14496-3 5.1 channel order: C (SCE), L/R (CPE 0), Ls/Rs (CPE 1), LFE
            write_sce(&mut bw, 0, &qcs[2]);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
            write_cpe(&mut bw, 1, &qcs[4], &qcs[5]);
            write_lfe(&mut bw, 0, &qcs[3]);
        }
        8 => {
            // ISO 14496-3 7.1 channel order: C (SCE), L/R (CPE 0), Ls/Rs (CPE 1), Lb/Rb (CPE 2), LFE
            write_sce(&mut bw, 0, &qcs[2]);
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
            write_cpe(&mut bw, 1, &qcs[6], &qcs[7]);
            write_cpe(&mut bw, 2, &qcs[4], &qcs[5]);
            write_lfe(&mut bw, 0, &qcs[3]);
        }
        _ => {
            write_cpe(&mut bw, 0, &qcs[0], &qcs[1]);
        }
    }
    write_aac_fill_to_target(&mut bw, target_frame_bytes);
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
        });
        let frames = enc.encode_pcm(&stereo, 0);
        assert_eq!(frames.len(), 4);
        assert!(frames[1].data.len() > 30, "expected real spectral data, got {} bytes", frames[1].data.len());

        let mut ch6 = Vec::with_capacity(samples * 6);
        for i in 0..samples {
            let t = (i as f64) / f64::from(sr);
            let s = (0.3 * (std::f64::consts::TAU * 500.0 * t).sin() * 32767.0) as i16;
            for _ in 0..6 {
                ch6.push(s);
            }
        }
        let enc51 = AacEncoder::new(sr, 6, 384);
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
/// ISO/IEC 14496-3 Tables 4.111–4.122 long-window (1024-line) scale-factor band offsets.
const SWB_OFFSET_1024_96: [usize; 42] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132,
    144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960,
    1024,
];
const SWB_OFFSET_1024_64: [usize; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140,
    156, 172, 192, 216, 240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744,
    784, 824, 864, 904, 944, 984, 1024,
];
const SWB_OFFSET_1024_32: [usize; 52] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672,
    704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024,
];
const SWB_OFFSET_1024_24: [usize; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136,
    148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600,
    652, 704, 768, 832, 896, 960, 1024,
];
const SWB_OFFSET_1024_16: [usize; 44] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196,
    212, 228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716,
    772, 832, 896, 960, 1024,
];
const SWB_OFFSET_1024_8: [usize; 41] = [
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252,
    268, 288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820,
    880, 944, 1024,
];

/// ISO/IEC 14496-3 Tables 4.111–4.122 short-window (128-line) scale-factor band offsets.
const SWB_OFFSET_128_96: [usize; 13] = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128];
const SWB_OFFSET_128_48: [usize; 15] = [0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];
const SWB_OFFSET_128_24: [usize; 16] = [
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128,
];
const SWB_OFFSET_128_16: [usize; 16] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128,
];

/// ISO/IEC 14496-3 Tables 4.A.2–4.A.11 spectral Huffman codebooks 1–10.
const CB1_CODE: [u16; 81] = [
    2040, 497, 2045, 1013, 104, 1008, 2039, 492, 2037, 1009, 114, 1012, 116, 17, 118, 491, 108,
    1014, 2044, 481, 2033, 496, 97, 502, 2034, 490, 2043, 498, 105, 493, 119, 23, 111, 486, 100,
    485, 103, 21, 98, 18, 0, 20, 101, 22, 109, 489, 99, 484, 107, 19, 113, 483, 112, 499, 2046,
    487, 2035, 495, 96, 494, 2032, 482, 2042, 1011, 106, 488, 117, 16, 115, 500, 110, 1015, 2038,
    480, 2041, 1010, 102, 501, 2047, 503, 2036,
];
const CB1_BITS: [u8; 81] = [
    11, 9, 11, 10, 7, 10, 11, 9, 11, 10, 7, 10, 7, 5, 7, 9, 7, 10, 11, 9, 11, 9, 7, 9, 11, 9, 11,
    9, 7, 9, 7, 5, 7, 9, 7, 9, 7, 5, 7, 5, 1, 5, 7, 5, 7, 9, 7, 9, 7, 5, 7, 9, 7, 9, 11, 9, 11, 9,
    7, 9, 11, 9, 11, 10, 7, 9, 7, 5, 7, 9, 7, 10, 11, 9, 11, 10, 7, 9, 11, 9, 11,
];
const CB2_CODE: [u16; 81] = [
    499, 111, 509, 235, 35, 234, 503, 232, 506, 242, 45, 112, 32, 6, 43, 110, 40, 233, 505, 102,
    248, 231, 27, 241, 500, 107, 501, 236, 42, 108, 44, 10, 39, 103, 26, 245, 36, 8, 31, 9, 0, 7,
    29, 11, 48, 239, 28, 100, 30, 12, 41, 243, 47, 240, 508, 113, 498, 244, 33, 230, 247, 104,
    504, 238, 34, 101, 49, 2, 38, 237, 37, 106, 507, 114, 510, 105, 46, 246, 511, 109, 502,
];
const CB2_BITS: [u8; 81] = [
    9, 7, 9, 8, 6, 8, 9, 8, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 9, 7, 8, 8, 6, 8, 9, 7, 9, 8, 6, 7, 6,
    5, 6, 7, 6, 8, 6, 5, 6, 5, 3, 5, 6, 5, 6, 8, 6, 7, 6, 5, 6, 8, 6, 8, 9, 7, 9, 8, 6, 8, 8, 7,
    9, 8, 6, 7, 6, 4, 6, 8, 6, 7, 9, 7, 9, 7, 6, 8, 9, 7, 9,
];
const CB3_CODE: [u16; 81] = [
    0, 9, 239, 11, 25, 240, 491, 486, 1010, 10, 53, 495, 52, 55, 489, 493, 487, 1011, 494, 1005,
    8186, 492, 498, 2041, 2040, 1016, 4088, 8, 56, 1014, 54, 117, 1009, 1003, 1004, 4084, 24,
    118, 2036, 57, 116, 1007, 499, 500, 2038, 488, 1002, 8188, 242, 497, 4091, 1013, 2035, 4092,
    238, 1015, 32766, 496, 2037, 32765, 8187, 16378, 65535, 241, 1008, 16380, 490, 1006, 16379,
    4086, 4090, 32764, 2034, 4085, 65534, 1012, 2039, 32763, 4087, 4089, 32762,
];
const CB3_BITS: [u8; 81] = [
    1, 4, 8, 4, 5, 8, 9, 9, 10, 4, 6, 9, 6, 6, 9, 9, 9, 10, 9, 10, 13, 9, 9, 11, 11, 10, 12, 4, 6,
    10, 6, 7, 10, 10, 10, 12, 5, 7, 11, 6, 7, 10, 9, 9, 11, 9, 10, 13, 8, 9, 12, 10, 11, 12, 8,
    10, 15, 9, 11, 15, 13, 14, 16, 8, 10, 14, 9, 10, 14, 12, 12, 15, 11, 12, 16, 10, 11, 15, 12,
    12, 15,
];
const CB4_CODE: [u16; 81] = [
    7, 22, 246, 24, 8, 239, 495, 243, 2040, 25, 23, 237, 21, 1, 226, 240, 112, 1008, 494, 241,
    2042, 238, 228, 1010, 2038, 1007, 2045, 5, 20, 242, 9, 4, 229, 244, 232, 1012, 6, 2, 231, 3,
    0, 107, 227, 105, 499, 235, 230, 1014, 110, 106, 500, 1004, 496, 1017, 245, 236, 2043, 234,
    111, 1015, 2041, 1011, 4095, 233, 109, 1016, 108, 104, 501, 1006, 498, 2036, 2039, 1009,
    4094, 1005, 497, 2037, 2046, 1013, 2044,
];
const CB4_BITS: [u8; 81] = [
    4, 5, 8, 5, 4, 8, 9, 8, 11, 5, 5, 8, 5, 4, 8, 8, 7, 10, 9, 8, 11, 8, 8, 10, 11, 10, 11, 4, 5,
    8, 4, 4, 8, 8, 8, 10, 4, 4, 8, 4, 4, 7, 8, 7, 9, 8, 8, 10, 7, 7, 9, 10, 9, 10, 8, 8, 11, 8, 7,
    10, 11, 10, 12, 8, 7, 10, 7, 7, 9, 10, 9, 11, 11, 10, 12, 10, 9, 11, 11, 10, 11,
];
const CB5_CODE: [u16; 81] = [
    8191, 4087, 2036, 2024, 1009, 2030, 2041, 4088, 8189, 4093, 2033, 1000, 488, 240, 492, 1006,
    2034, 4090, 4084, 1007, 498, 232, 112, 236, 496, 1002, 2035, 2027, 491, 234, 26, 8, 25, 238,
    495, 2029, 1008, 242, 115, 11, 0, 10, 113, 243, 2025, 2031, 494, 239, 24, 9, 27, 235, 489,
    2028, 2038, 1003, 499, 237, 114, 233, 497, 1005, 2039, 4086, 2032, 1001, 493, 241, 490, 1004,
    2040, 4089, 8188, 4092, 4085, 2026, 1011, 1010, 2037, 4091, 8190,
];
const CB5_BITS: [u8; 81] = [
    13, 12, 11, 11, 10, 11, 11, 12, 13, 12, 11, 10, 9, 8, 9, 10, 11, 12, 12, 10, 9, 8, 7, 8, 9,
    10, 11, 11, 9, 8, 5, 4, 5, 8, 9, 11, 10, 8, 7, 4, 1, 4, 7, 8, 11, 11, 9, 8, 5, 4, 5, 8, 9, 11,
    11, 10, 9, 8, 7, 8, 9, 10, 11, 12, 11, 10, 9, 8, 9, 10, 11, 12, 13, 12, 12, 11, 10, 10, 11,
    12, 13,
];
const CB6_CODE: [u16; 81] = [
    2046, 1021, 497, 491, 500, 490, 496, 1020, 2045, 1014, 485, 234, 108, 113, 104, 240, 486,
    1015, 499, 239, 50, 39, 40, 38, 49, 235, 503, 488, 111, 46, 8, 4, 6, 41, 107, 494, 495, 114,
    45, 2, 0, 3, 47, 115, 506, 487, 110, 43, 7, 1, 5, 44, 109, 492, 505, 238, 48, 36, 42, 37, 51,
    236, 498, 1016, 484, 237, 106, 112, 105, 116, 241, 1018, 2047, 1017, 502, 493, 504, 489, 501,
    1019, 2044,
];
const CB6_BITS: [u8; 81] = [
    11, 10, 9, 9, 9, 9, 9, 10, 11, 10, 9, 8, 7, 7, 7, 8, 9, 10, 9, 8, 6, 6, 6, 6, 6, 8, 9, 9, 7,
    6, 4, 4, 4, 6, 7, 9, 9, 7, 6, 4, 4, 4, 6, 7, 9, 9, 7, 6, 4, 4, 4, 6, 7, 9, 9, 8, 6, 6, 6, 6,
    6, 8, 9, 10, 9, 8, 7, 7, 7, 7, 8, 10, 11, 10, 9, 9, 9, 9, 9, 10, 11,
];
const CB7_CODE: [u16; 64] = [
    0, 5, 55, 116, 242, 491, 1005, 2039, 4, 12, 53, 113, 236, 238, 494, 501, 54, 52, 114, 234,
    241, 489, 499, 1013, 115, 112, 235, 240, 497, 496, 1004, 1018, 243, 237, 488, 495, 1007,
    1009, 1017, 2043, 493, 239, 490, 498, 1011, 1016, 2041, 2044, 1006, 492, 500, 1012, 1015,
    2040, 4093, 4094, 2038, 1008, 1010, 1014, 2042, 2045, 4092, 4095,
];
const CB7_BITS: [u8; 64] = [
    1, 3, 6, 7, 8, 9, 10, 11, 3, 4, 6, 7, 8, 8, 9, 9, 6, 6, 7, 8, 8, 9, 9, 10, 7, 7, 8, 8, 9, 9,
    10, 10, 8, 8, 9, 9, 10, 10, 10, 11, 9, 8, 9, 9, 10, 10, 11, 11, 10, 9, 9, 10, 10, 11, 12, 12,
    11, 10, 10, 10, 11, 11, 12, 12,
];
const CB8_CODE: [u16; 64] = [
    14, 5, 16, 48, 111, 241, 506, 1022, 3, 0, 4, 18, 44, 106, 117, 248, 15, 2, 6, 20, 46, 105,
    114, 245, 47, 17, 19, 42, 50, 108, 236, 250, 113, 43, 45, 49, 109, 112, 242, 505, 239, 104,
    51, 107, 110, 238, 249, 1020, 504, 116, 115, 237, 240, 246, 502, 509, 1021, 243, 244, 247,
    503, 507, 508, 1023,
];
const CB8_BITS: [u8; 64] = [
    5, 4, 5, 6, 7, 8, 9, 10, 4, 3, 4, 5, 6, 7, 7, 8, 5, 4, 4, 5, 6, 7, 7, 8, 6, 5, 5, 6, 6, 7, 8,
    8, 7, 6, 6, 6, 7, 7, 8, 9, 8, 7, 6, 7, 7, 8, 8, 10, 9, 7, 7, 8, 8, 8, 9, 9, 10, 8, 8, 8, 9, 9,
    9, 10,
];
const CB9_CODE: [u16; 169] = [
    0, 5, 55, 231, 478, 974, 985, 1992, 1997, 4040, 4061, 8164, 8172, 4, 12, 53, 114, 234, 237,
    482, 977, 979, 992, 2008, 4047, 4053, 54, 52, 113, 232, 236, 481, 975, 989, 987, 2000, 4039,
    4052, 4068, 230, 112, 233, 477, 483, 978, 988, 1996, 1994, 2014, 4056, 4074, 8155, 479, 235,
    476, 486, 981, 990, 1995, 2013, 2012, 4045, 4066, 4071, 8161, 976, 480, 484, 982, 1989, 2001,
    2011, 4050, 2016, 4057, 4075, 8163, 8169, 1988, 485, 983, 1990, 1999, 2010, 4043, 4058, 4067,
    4073, 8166, 8179, 8183, 2003, 984, 993, 2004, 2009, 4051, 4062, 8157, 8153, 8162, 8170, 8177,
    8182, 2002, 980, 986, 1991, 2007, 2018, 4046, 4059, 8152, 8174, 16368, 8180, 16370, 2017,
    991, 1993, 2006, 4042, 4048, 4069, 4070, 8171, 8175, 16371, 16372, 16373, 4064, 1998, 2005,
    4038, 4049, 4065, 8160, 8168, 8176, 16369, 16376, 16374, 32764, 4072, 2015, 4041, 4055, 4060,
    8156, 8159, 8173, 8181, 16377, 16379, 32765, 32766, 8167, 4044, 4054, 4063, 8158, 8154, 8165,
    8178, 16378, 16375, 16380, 16381, 32767,
];
const CB9_BITS: [u8; 169] = [
    1, 3, 6, 8, 9, 10, 10, 11, 11, 12, 12, 13, 13, 3, 4, 6, 7, 8, 8, 9, 10, 10, 10, 11, 12, 12, 6,
    6, 7, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 8, 7, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 13, 9, 8,
    9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 10, 9, 9, 10, 11, 11, 11, 12, 11, 12, 12, 13, 13, 11,
    9, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 11, 10, 10, 11, 11, 12, 12, 13, 13, 13, 13, 13,
    13, 11, 10, 10, 11, 11, 11, 12, 12, 13, 13, 14, 13, 14, 11, 10, 11, 11, 12, 12, 12, 12, 13, 13,
    14, 14, 14, 12, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 12, 11, 12, 12, 12, 13, 13, 13,
    13, 14, 14, 15, 15, 13, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15,
];
const CB10_CODE: [u16; 169] = [
    34, 8, 29, 38, 95, 211, 463, 976, 983, 1005, 2032, 2038, 4093, 7, 0, 1, 9, 32, 84, 96, 213,
    220, 468, 973, 990, 2023, 28, 2, 6, 12, 30, 40, 91, 205, 217, 462, 476, 985, 1009, 37, 11, 10,
    13, 36, 87, 97, 204, 221, 460, 478, 979, 999, 93, 33, 31, 35, 39, 89, 100, 216, 223, 466, 482,
    989, 1006, 209, 85, 41, 86, 88, 98, 206, 224, 226, 474, 980, 995, 2027, 457, 94, 90, 92, 99,
    202, 218, 455, 458, 480, 987, 1000, 2028, 483, 210, 203, 208, 215, 219, 454, 469, 472, 970,
    986, 2026, 2033, 481, 212, 207, 214, 222, 225, 464, 470, 977, 981, 1010, 2030, 2043, 1001, 461,
    456, 459, 465, 471, 479, 975, 992, 1007, 2022, 2040, 4090, 1003, 477, 467, 473, 475, 978, 972,
    988, 1002, 2029, 2035, 2041, 4089, 2034, 974, 484, 971, 984, 982, 994, 997, 2024, 2036, 2037,
    2039, 4091, 2042, 1004, 991, 993, 996, 998, 1008, 2025, 2031, 4088, 4094, 4092, 4095,
];
const CB10_BITS: [u8; 169] = [
    6, 5, 6, 6, 7, 8, 9, 10, 10, 10, 11, 11, 12, 5, 4, 4, 5, 6, 7, 7, 8, 8, 9, 10, 10, 11, 6, 4, 5,
    5, 6, 6, 7, 8, 8, 9, 9, 10, 10, 6, 5, 5, 5, 6, 7, 7, 8, 8, 9, 9, 10, 10, 7, 6, 6, 6, 6, 7, 7,
    8, 8, 9, 9, 10, 10, 8, 7, 6, 7, 7, 7, 8, 8, 8, 9, 10, 10, 11, 9, 7, 7, 7, 7, 8, 8, 9, 9, 9, 10,
    10, 11, 9, 8, 8, 8, 8, 8, 9, 9, 9, 10, 10, 11, 11, 9, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11,
    10, 9, 9, 9, 9, 9, 9, 10, 10, 10, 11, 11, 12, 10, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 12,
    11, 10, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 11, 10, 10, 10, 10, 10, 10, 11, 11, 12, 12,
    12, 12,
];

/// Return `(swb_long, swb_short, tns_max_bands_long, tns_max_bands_short)` per ISO/IEC 14496-3.
fn swb_tables_for_rate(sample_rate: u32) -> (&'static [usize], &'static [usize], usize, usize) {
    if sample_rate >= 76_100 {
        (&SWB_OFFSET_1024_96, &SWB_OFFSET_128_96, 31, 9)
    } else if sample_rate >= 56_000 {
        (&SWB_OFFSET_1024_64, &SWB_OFFSET_128_96, 34, 10)
    } else if sample_rate >= 46_050 {
        (&SWB_OFFSET_1024_48, &SWB_OFFSET_128_48, 40, 14)
    } else if sample_rate >= 38_050 {
        (&SWB_OFFSET_1024_48, &SWB_OFFSET_128_48, 42, 14)
    } else if sample_rate >= 28_000 {
        (&SWB_OFFSET_1024_32, &SWB_OFFSET_128_48, 51, 14)
    } else if sample_rate >= 19_025 {
        (&SWB_OFFSET_1024_24, &SWB_OFFSET_128_24, 46, 14)
    } else if sample_rate >= 9_512 {
        (&SWB_OFFSET_1024_16, &SWB_OFFSET_128_16, 42, 14)
    } else {
        (&SWB_OFFSET_1024_8, &SWB_OFFSET_128_16, 39, 14)
    }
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

struct AacTables {
    sf: Prefixes,
    cb: [Prefixes; 11],
    sine_long: [f64; 1024],
    kbd_long: [f64; 1024],
    sine_short: [f64; 128],
    kbd_short: [f64; 128],
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let hx = x * 0.5;
    for k in 1..=25 {
        term *= (hx / k as f64) * (hx / k as f64);
        sum += term;
    }
    sum
}

fn build_kbd_half(half_n: usize, alpha: f64) -> Vec<f64> {
    let mut w = vec![0.0f64; half_n + 1];
    let mut sum = 0.0f64;
    let denom = bessel_i0(PI * alpha);
    for (n, slot) in w.iter_mut().enumerate().take(half_n + 1) {
        let t = (2.0 * n as f64) / half_n as f64 - 1.0;
        let arg = PI * alpha * (1.0 - t * t).max(0.0).sqrt();
        sum += bessel_i0(arg) / denom;
        *slot = sum;
    }
    let total = w[half_n];
    (0..half_n).map(|n| (w[n] / total).sqrt()).collect()
}

fn tables() -> &'static AacTables {
    static TABLES: std::sync::OnceLock<AacTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut sine_long = [0.0f64; 1024];
        for (i, s) in sine_long.iter_mut().enumerate() {
            *s = (PI * (i as f64 + 0.5) / 2048.0).sin();
        }
        let mut sine_short = [0.0f64; 128];
        for (i, s) in sine_short.iter_mut().enumerate() {
            *s = (PI * (i as f64 + 0.5) / 256.0).sin();
        }
        let kbd_l = build_kbd_half(1024, 4.0);
        let kbd_s = build_kbd_half(128, 6.0);
        let mut kbd_long = [0.0f64; 1024];
        kbd_long.copy_from_slice(&kbd_l);
        let mut kbd_short = [0.0f64; 128];
        kbd_short.copy_from_slice(&kbd_s);
        AacTables {
            sf: Prefixes::new(&SF_CODE, &SF_BITS),
            cb: [
                Prefixes::new(&CB1_CODE, &CB1_BITS),
                Prefixes::new(&CB2_CODE, &CB2_BITS),
                Prefixes::new(&CB3_CODE, &CB3_BITS),
                Prefixes::new(&CB4_CODE, &CB4_BITS),
                Prefixes::new(&CB5_CODE, &CB5_BITS),
                Prefixes::new(&CB6_CODE, &CB6_BITS),
                Prefixes::new(&CB7_CODE, &CB7_BITS),
                Prefixes::new(&CB8_CODE, &CB8_BITS),
                Prefixes::new(&CB9_CODE, &CB9_BITS),
                Prefixes::new(&CB10_CODE, &CB10_BITS),
                Prefixes::new(&CB11_CODE, &CB11_BITS),
            ],
            sine_long,
            kbd_long,
            sine_short,
            kbd_short,
        }
    })
}

/// Bitstream reader for ISO/IEC 14496-3 AAC-LC raw data blocks.
struct AudioBits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl AudioBits<'_> {
    fn take(&mut self, width: usize) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..width {
            let byte = self
                .bytes
                .get(self.bit >> 3)
                .ok_or("Truncated AAC access unit")?;
            value = (value << 1) | u32::from((byte >> (7 - (self.bit & 7))) & 1);
            self.bit += 1;
        }
        Ok(value)
    }

    fn symbol(&mut self, tree: &Prefixes) -> Result<usize, String> {
        let mut at = 0usize;
        loop {
            match tree.0[at][self.take(1)? as usize] {
                0 => return Err("Invalid AAC prefix".into()),
                leaf if leaf < 0 => return Ok((-leaf - 1) as usize),
                next => at = next as usize,
            }
        }
    }

    fn byte_align(&mut self) {
        let rem = self.bit & 7;
        if rem != 0 {
            self.bit += 8 - rem;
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
        if count > 0 {
            let first = self.take(8)?;
            let ext_type = first >> 4;
            // ISO/IEC 14496-3 Table 4.109: EXT_SBR_DATA (0xD) and EXT_SBR_DATA_CRC (0xE)
            // carry implicit SBR (and embedded PS) that an AAC-LC decoder would drop.
            if ext_type == 0x0D || ext_type == 0x0E {
                return Err("Only AAC-LC audio is decodable".into());
            }
            for _ in 1..count {
                self.take(8)?;
            }
        }
        Ok(())
    }

    fn skip_dse(&mut self) -> Result<(), String> {
        let _tag = self.take(4)?;
        let align = self.take(1)? != 0;
        let mut count = self.take(8)? as usize;
        if count == 255 {
            count += self.take(8)? as usize;
        }
        if align {
            self.byte_align();
        }
        for _ in 0..count {
            self.take(8)?;
        }
        Ok(())
    }

    fn skip_pce(&mut self) -> Result<(), String> {
        let _tag = self.take(4)?;
        let _object_type = self.take(2)?;
        let _freq_index = self.take(4)?;
        let num_front = self.take(4)? as usize;
        let num_side = self.take(4)? as usize;
        let num_back = self.take(4)? as usize;
        let num_lfe = self.take(2)? as usize;
        let num_assoc = self.take(3)? as usize;
        let num_cc = self.take(4)? as usize;
        if self.take(1)? != 0 {
            let _ = self.take(4)?;
        }
        if self.take(1)? != 0 {
            let _ = self.take(4)?;
        }
        if self.take(1)? != 0 {
            let _ = self.take(3)?;
        }
        for _ in 0..(num_front + num_side + num_back) {
            let _ = self.take(5)?;
        }
        for _ in 0..(num_lfe + num_assoc) {
            let _ = self.take(4)?;
        }
        for _ in 0..num_cc {
            let _ = self.take(5)?;
        }
        self.byte_align();
        let comment_bytes = self.take(8)? as usize;
        for _ in 0..comment_bytes {
            let _ = self.take(8)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct IcsInfo {
    window_sequence: u8,
    window_shape: u8,
    max_sfb: usize,
    num_window_groups: usize,
    group_len: [usize; 8],
}

#[derive(Clone, Default)]
struct TnsFilter {
    length: usize,
    order: usize,
    direction: bool,
    lpc: [f64; 21],
}

#[derive(Clone, Default)]
struct TnsData {
    present: bool,
    filters: Vec<Vec<TnsFilter>>,
}

struct IcsChannel {
    info: IcsInfo,
    sfb_cb: [[u8; 64]; 8],
    is_pos: [[i32; 64]; 8],
    spec: [f64; 1024],
    tns: TnsData,
}

fn read_ics_info(
    br: &mut AudioBits<'_>,
    swb_long: &[usize],
    swb_short: &[usize],
) -> Result<IcsInfo, String> {
    let reserved = br.take(1)?;
    if reserved != 0 {
        return Err("Invalid AAC ICS reserved bit".into());
    }
    let window_sequence = br.take(2)? as u8;
    let window_shape = br.take(1)? as u8;
    let mut group_len = [0usize; 8];
    let (max_sfb, num_window_groups) = if window_sequence == 2 {
        let msfb = br.take(4)? as usize;
        if msfb >= swb_short.len() {
            return Err("Invalid AAC short max_sfb".into());
        }
        let grouping = br.take(7)?;
        let mut g = 0usize;
        group_len[0] = 1;
        for bit in (0..7).rev() {
            if ((grouping >> bit) & 1) != 0 {
                group_len[g] += 1;
            } else {
                g += 1;
                group_len[g] = 1;
            }
        }
        (msfb, g + 1)
    } else {
        let msfb = br.take(6)? as usize;
        if msfb >= swb_long.len() {
            return Err("Invalid AAC long max_sfb".into());
        }
        if br.take(1)? != 0 {
            return Err("AAC main-profile predictor is not supported".into());
        }
        group_len[0] = 1;
        (msfb, 1)
    };
    Ok(IcsInfo {
        window_sequence,
        window_shape,
        max_sfb,
        num_window_groups,
        group_len,
    })
}

fn read_tns_data(br: &mut AudioBits<'_>, info: &IcsInfo) -> Result<TnsData, String> {
    let is_short = info.window_sequence == 2;
    let n_wins = if is_short { 8 } else { 1 };
    let n_filt_bits = if is_short { 1 } else { 2 };
    let len_bits = if is_short { 4 } else { 6 };
    let order_bits = if is_short { 3 } else { 5 };

    let mut filters = Vec::with_capacity(n_wins);
    for _ in 0..n_wins {
        let n_filt = br.take(n_filt_bits)? as usize;
        let mut w_filts = Vec::with_capacity(n_filt);
        if n_filt > 0 {
            let coef_res = br.take(1)? as usize;
            let res_bits = if coef_res != 0 { 4 } else { 3 };
            for _ in 0..n_filt {
                let length = br.take(len_bits)? as usize;
                let order = br.take(order_bits)? as usize;
                if order > 20 {
                    return Err("Invalid AAC TNS filter order".into());
                }
                let mut f = TnsFilter {
                    length,
                    order,
                    direction: false,
                    lpc: [0.0; 21],
                };
                if order > 0 {
                    f.direction = br.take(1)? != 0;
                    let compress = br.take(1)? as usize;
                    let cbits = res_bits - compress;
                    let s_mask = 1u32 << (cbits - 1);
                    let neg_bias = 1i32 << cbits;
                    let iqfac = ((1 << (res_bits - 1)) as f64 - 0.5) / (PI * 0.5);
                    let iqfac_m = ((1 << (res_bits - 1)) as f64 + 0.5) / (PI * 0.5);
                    let mut k_coef = [0.0f64; 21];
                    for k_slot in k_coef.iter_mut().take(order + 1).skip(1) {
                        let raw = br.take(cbits)?;
                        let signed = if (raw & s_mask) != 0 {
                            raw as i32 - neg_bias
                        } else {
                            raw as i32
                        };
                        let q = if signed >= 0 { iqfac } else { iqfac_m };
                        *k_slot = (f64::from(signed) / q).sin();
                    }
                    let mut a = [0.0f64; 21];
                    let mut b = [0.0f64; 21];
                    for m in 1..=order {
                        for i in 1..m {
                            b[i] = a[i] + k_coef[m] * a[m - i];
                        }
                        a[1..m].copy_from_slice(&b[1..m]);
                        a[m] = k_coef[m];
                    }
                    f.lpc = a;
                }
                w_filts.push(f);
            }
        }
        filters.push(w_filts);
    }
    Ok(TnsData {
        present: true,
        filters,
    })
}

fn apply_tns(
    ch: &mut IcsChannel,
    swb_long: &[usize],
    swb_short: &[usize],
    tns_max_long: usize,
    tns_max_short: usize,
) {
    if !ch.tns.present {
        return;
    }
    let is_short = ch.info.window_sequence == 2;
    let swb = if is_short { swb_short } else { swb_long };
    let num_swb = swb.len() - 1;
    let tns_max_bands = if is_short { tns_max_short } else { tns_max_long };
    let n_wins = if is_short { 8 } else { 1 };
    let win_size = if is_short { 128 } else { 1024 };

    for w in 0..n_wins {
        let mut bottom = num_swb;
        for f in &ch.tns.filters[w] {
            let top = bottom;
            bottom = bottom.saturating_sub(f.length);
            if f.order == 0 {
                continue;
            }
            let start_sfb = bottom.min(tns_max_bands).min(ch.info.max_sfb);
            let end_sfb = top.min(tns_max_bands).min(ch.info.max_sfb);
            if end_sfb <= start_sfb {
                continue;
            }
            let start = swb[start_sfb];
            let end = swb[end_sfb];
            if end <= start {
                continue;
            }
            let slice = &mut ch.spec[w * win_size..(w + 1) * win_size];
            let mut state = [0.0f64; 20];
            if !f.direction {
                for slot in slice.iter_mut().take(end).skip(start) {
                    let mut y = *slot;
                    for j in 0..f.order {
                        y -= f.lpc[j + 1] * state[j];
                    }
                    for j in (1..f.order).rev() {
                        state[j] = state[j - 1];
                    }
                    state[0] = y;
                    *slot = y;
                }
            } else {
                for idx in (start..end).rev() {
                    let mut y = slice[idx];
                    for j in 0..f.order {
                        y -= f.lpc[j + 1] * state[j];
                    }
                    for j in (1..f.order).rev() {
                        state[j] = state[j - 1];
                    }
                    state[0] = y;
                    slice[idx] = y;
                }
            }
        }
    }
}

fn read_ics(
    br: &mut AudioBits<'_>,
    shared: Option<&IcsInfo>,
    swb_long: &[usize],
    swb_short: &[usize],
    rng: &mut u32,
) -> Result<IcsChannel, String> {
    let tab = tables();
    let global_gain = br.take(8)? as i32;
    let info = match shared {
        Some(i) => i.clone(),
        None => read_ics_info(br, swb_long, swb_short)?,
    };
    let is_short = info.window_sequence == 2;
    let sect_bits = if is_short { 3 } else { 5 };
    let sect_esc = (1usize << sect_bits) - 1;

    let mut sfb_cb = [[0u8; 64]; 8];
    for sfb_row in sfb_cb.iter_mut().take(info.num_window_groups) {
        let mut sfb = 0usize;
        while sfb < info.max_sfb {
            let cb = br.take(4)? as u8;
            let mut len = 0usize;
            loop {
                let inc = br.take(sect_bits)? as usize;
                len += inc;
                if inc != sect_esc {
                    break;
                }
            }
            if len == 0 || sfb + len > info.max_sfb {
                return Err("AAC section exceeds band count".into());
            }
            sfb_row[sfb..sfb + len].fill(cb);
            sfb += len;
        }
    }

    let mut sf_val = [[0i32; 64]; 8];
    let mut is_pos = [[0i32; 64]; 8];
    let mut noise_nrg = [[0i32; 64]; 8];
    let mut cur_sf = global_gain;
    let mut cur_is = 0i32;
    let mut cur_pns = global_gain - 90;
    let mut first_pns = true;
    for g in 0..info.num_window_groups {
        for sfb in 0..info.max_sfb {
            let cb = sfb_cb[g][sfb];
            match cb {
                0 => {}
                14 | 15 => {
                    let dpcm = br.symbol(&tab.sf)? as i32 - 60;
                    cur_is += dpcm;
                    is_pos[g][sfb] = cur_is;
                }
                13 => {
                    if first_pns {
                        first_pns = false;
                        cur_pns += br.take(9)? as i32 - 256;
                    } else {
                        cur_pns += br.symbol(&tab.sf)? as i32 - 60;
                    }
                    noise_nrg[g][sfb] = cur_pns;
                }
                1..=11 => {
                    cur_sf += br.symbol(&tab.sf)? as i32 - 60;
                    if !(0..=255).contains(&cur_sf) {
                        return Err("Invalid AAC scale factor".into());
                    }
                    sf_val[g][sfb] = cur_sf;
                }
                _ => return Err(format!("Unsupported AAC codebook {cb}")),
            }
        }
    }

    let mut pulses: Vec<(usize, i32)> = Vec::new();
    if br.take(1)? != 0 {
        if is_short {
            return Err("AAC pulse data invalid in short sequence".into());
        }
        let n_pulse = br.take(2)? as usize + 1;
        let start_sfb = br.take(6)? as usize;
        if start_sfb >= swb_long.len() - 1 {
            return Err("Invalid AAC pulse start_sfb".into());
        }
        let mut pos = swb_long[start_sfb];
        for _ in 0..n_pulse {
            pos += br.take(5)? as usize;
            let amp = br.take(4)? as i32;
            if pos < 1024 {
                pulses.push((pos, amp));
            }
        }
    }

    let tns = if br.take(1)? != 0 {
        read_tns_data(br, &info)?
    } else {
        TnsData::default()
    };

    if br.take(1)? != 0 {
        return Err("AAC SSR gain control is not supported".into());
    }

    let swb = if is_short { swb_short } else { swb_long };
    let win_size = if is_short { 128 } else { 1024 };
    let mut quants = [0i32; 1024];
    let mut spec = [0.0f64; 1024];
    let mut win_start = 0usize;

    for g in 0..info.num_window_groups {
        let glen = info.group_len[g];
        for sfb in 0..info.max_sfb {
            let cb = sfb_cb[g][sfb];
            let lo = swb[sfb];
            let hi = swb[sfb + 1];
            if cb == 0 || cb == 14 || cb == 15 {
                continue;
            }
            if cb == 13 {
                let energy = 2.0f64.powf(0.25 * f64::from(noise_nrg[g][sfb]));
                for w in 0..glen {
                    let base = (win_start + w) * win_size;
                    let mut sum_sq = 0.0f64;
                    for k in lo..hi {
                        *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                        let n = ((*rng as i32) as f64) / (i32::MAX as f64);
                        spec[base + k] = n;
                        sum_sq += n * n;
                    }
                    let scale = if sum_sq > 1e-12 {
                        energy / sum_sq.sqrt()
                    } else {
                        0.0
                    };
                    for k in lo..hi {
                        spec[base + k] *= scale;
                    }
                }
                continue;
            }
            let tree = &tab.cb[usize::from(cb) - 1];
            let dim = if cb <= 4 { 4usize } else { 2usize };
            let signed = matches!(cb, 1 | 2 | 5 | 6);
            let step = match cb {
                1..=4 => 3usize,
                5 | 6 => 9usize,
                7 | 8 => 8usize,
                9 | 10 => 13usize,
                _ => 17usize,
            };
            let off = match cb {
                1 | 2 => 1i32,
                5 | 6 => 4i32,
                _ => 0i32,
            };
            for w in 0..glen {
                let base = (win_start + w) * win_size;
                let mut k = lo;
                while k < hi {
                    let idx = br.symbol(tree)?;
                    if dim == 4 {
                        let mut vals = [
                            (idx / 27) as i32 - off,
                            ((idx / 9) % 3) as i32 - off,
                            ((idx / 3) % 3) as i32 - off,
                            (idx % 3) as i32 - off,
                        ];
                        if !signed {
                            for v in &mut vals {
                                if *v != 0 && br.take(1)? != 0 {
                                    *v = -*v;
                                }
                            }
                        }
                        quants[base + k..base + k + 4].copy_from_slice(&vals);
                        k += 4;
                    } else {
                        let mut v0 = (idx / step) as i32 - off;
                        let mut v1 = (idx % step) as i32 - off;
                        let s0 = if !signed && v0 != 0 {
                            br.take(1)? != 0
                        } else {
                            false
                        };
                        let s1 = if !signed && v1 != 0 {
                            br.take(1)? != 0
                        } else {
                            false
                        };
                        if cb == 11 {
                            for val in [&mut v0, &mut v1] {
                                if *val == 16 {
                                    let mut w_bits = 4usize;
                                    while br.take(1)? != 0 {
                                        w_bits += 1;
                                        if w_bits > 15 {
                                            return Err("Invalid AAC escape coefficient".into());
                                        }
                                    }
                                    *val = ((1u32 << w_bits) + br.take(w_bits)?) as i32;
                                }
                            }
                        }
                        if s0 {
                            v0 = -v0;
                        }
                        if s1 {
                            v1 = -v1;
                        }
                        quants[base + k] = v0;
                        quants[base + k + 1] = v1;
                        k += 2;
                    }
                }
            }
        }
        win_start += glen;
    }

    for (pos, amp) in pulses {
        if quants[pos] > 0 {
            quants[pos] += amp;
        } else {
            quants[pos] -= amp;
        }
    }

    let mut win_start = 0usize;
    for g in 0..info.num_window_groups {
        let glen = info.group_len[g];
        for sfb in 0..info.max_sfb {
            let cb = sfb_cb[g][sfb];
            if !(1..=11).contains(&cb) {
                continue;
            }
            let gain = 2.0f64.powf(0.25 * f64::from(sf_val[g][sfb] - 100));
            let lo = swb[sfb];
            let hi = swb[sfb + 1];
            for w in 0..glen {
                let base = (win_start + w) * win_size;
                for k in lo..hi {
                    let q = quants[base + k];
                    if q != 0 {
                        let mag = f64::from(q.unsigned_abs()).powf(4.0 / 3.0) * gain;
                        spec[base + k] = if q < 0 { -mag } else { mag };
                    }
                }
            }
        }
        win_start += glen;
    }

    Ok(IcsChannel {
        info,
        sfb_cb,
        is_pos,
        spec,
        tns,
    })
}

fn skip_cce(
    br: &mut AudioBits<'_>,
    swb_long: &[usize],
    swb_short: &[usize],
    rng: &mut u32,
) -> Result<(), String> {
    let tab = tables();
    let _tag = br.take(4)?;
    let ind_sw = br.take(1)? != 0;
    let num_coupled = br.take(3)? as usize;
    let mut gain_lists = 0usize;
    for _ in 0..=num_coupled {
        gain_lists += 1;
        let is_cpe = br.take(1)? != 0;
        let _target_tag = br.take(4)?;
        if is_cpe {
            let cc_l = br.take(1)? != 0;
            let cc_r = br.take(1)? != 0;
            if cc_l && cc_r {
                gain_lists += 1;
            }
        }
    }
    let _cc_domain = br.take(1)?;
    let _gain_sign = br.take(1)?;
    let _gain_scale = br.take(2)?;
    let cce_ics = read_ics(br, None, swb_long, swb_short, rng)?;
    for _ in 1..gain_lists {
        let cge = if ind_sw { true } else { br.take(1)? != 0 };
        if cge {
            let _ = br.symbol(&tab.sf)?;
        } else {
            for g in 0..cce_ics.info.num_window_groups {
                for sfb in 0..cce_ics.info.max_sfb {
                    if cce_ics.sfb_cb[g][sfb] != 0 {
                        let _ = br.symbol(&tab.sf)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// In-place radix-2 Cooley-Tukey complex FFT of length 256.
fn fft_256(re: &mut [f64; 256], im: &mut [f64; 256]) {
    let n = 256usize;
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

fn imdct_2048(spec: &[f64; 1024]) -> [f64; 2048] {
    let mut re = [0.0f64; 2048];
    let mut im = [0.0f64; 2048];
    for (k, &v) in spec.iter().enumerate() {
        let (s, c) = (-PI * 512.5 * (k as f64 + 0.5) / 1024.0).sin_cos();
        re[k] = v * c;
        im[k] = v * s;
    }
    fft_2048(&mut re, &mut im);
    let mut out = [0.0f64; 2048];
    for n in 0..2048 {
        let (s, c) = (PI * n as f64 / 2048.0).sin_cos();
        out[n] = (re[n] * c + im[n] * s) / (1024.0 * 32768.0);
    }
    out
}

fn imdct_256(spec: &[f64]) -> [f64; 256] {
    let mut re = [0.0f64; 256];
    let mut im = [0.0f64; 256];
    for (k, &v) in spec.iter().take(128).enumerate() {
        let (s, c) = (-PI * 64.5 * (k as f64 + 0.5) / 128.0).sin_cos();
        re[k] = v * c;
        im[k] = v * s;
    }
    fft_256(&mut re, &mut im);
    let mut out = [0.0f64; 256];
    for n in 0..256 {
        let (s, c) = (PI * n as f64 / 256.0).sin_cos();
        out[n] = (re[n] * c + im[n] * s) / (128.0 * 32768.0);
    }
    out
}

#[derive(Clone)]
struct ChannelState {
    overlap: [f64; 1024],
    prev_shape: u8,
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            overlap: [0.0; 1024],
            prev_shape: 0,
        }
    }
}

fn filterbank(ch: &IcsChannel, state: &mut ChannelState, out: &mut [f32], channels: usize) {
    let tab = tables();
    let prev_long = if state.prev_shape == 1 {
        &tab.kbd_long
    } else {
        &tab.sine_long
    };
    let cur_long = if ch.info.window_shape == 1 {
        &tab.kbd_long
    } else {
        &tab.sine_long
    };
    let prev_short = if state.prev_shape == 1 {
        &tab.kbd_short
    } else {
        &tab.sine_short
    };
    let cur_short = if ch.info.window_shape == 1 {
        &tab.kbd_short
    } else {
        &tab.sine_short
    };

    let mut time = [0.0f64; 2048];
    match ch.info.window_sequence {
        0 => {
            // ONLY_LONG_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            for n in 0..1024 {
                time[n] = raw[n] * prev_long[n];
                time[1024 + n] = raw[1024 + n] * cur_long[1023 - n];
            }
        }
        1 => {
            // LONG_START_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            for n in 0..1024 {
                time[n] = raw[n] * prev_long[n];
            }
            time[1024..1472].copy_from_slice(&raw[1024..1472]);
            for n in 0..128 {
                time[1472 + n] = raw[1472 + n] * cur_short[127 - n];
            }
        }
        2 => {
            // EIGHT_SHORT_SEQUENCE
            for w in 0..8 {
                let raw = imdct_256(&ch.spec[w * 128..(w + 1) * 128]);
                let left_w = if w == 0 { prev_short } else { cur_short };
                let base = 448 + w * 128;
                for n in 0..128 {
                    time[base + n] += raw[n] * left_w[n];
                    time[base + 128 + n] += raw[128 + n] * cur_short[127 - n];
                }
            }
        }
        _ => {
            // LONG_STOP_SEQUENCE
            let raw = imdct_2048(&ch.spec);
            for n in 0..128 {
                time[448 + n] = raw[448 + n] * prev_short[n];
            }
            time[576..1024].copy_from_slice(&raw[576..1024]);
            for n in 0..1024 {
                time[1024 + n] = raw[1024 + n] * cur_long[1023 - n];
            }
        }
    }

    for n in 0..1024 {
        out[n * channels] = (time[n] + state.overlap[n]).clamp(-1.0, 1.0) as f32;
        state.overlap[n] = time[1024 + n];
    }
    state.prev_shape = ch.info.window_shape;
}

/// Validate an ISO/IEC 14496-3 AudioSpecificConfig and return `(sample_rate, channels)`
/// only when it describes plain AAC-LC (AOT 2, 1024-sample frames) without SBR or PS.
pub fn validate_aac_lc_config(config: &[u8]) -> Result<(u32, u16), String> {
    const AAC_SAMPLE_RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    fn read_bits(bytes: &[u8], bit: &mut usize, count: usize) -> Option<u32> {
        if bit.checked_add(count)? > bytes.len().checked_mul(8)? {
            return None;
        }
        let mut value = 0u32;
        for _ in 0..count {
            let b = bytes[*bit >> 3];
            value = (value << 1) | u32::from((b >> (7 - (*bit & 7))) & 1);
            *bit += 1;
        }
        Some(value)
    }

    if config.len() < 2 {
        return Err("Truncated AAC configuration".into());
    }
    let mut bit = 0usize;
    let mut aot = read_bits(config, &mut bit, 5).ok_or("Truncated AAC configuration")?;
    if aot == 31 {
        aot = 32 + read_bits(config, &mut bit, 6).ok_or("Truncated AAC configuration")?;
    }
    if aot != 2 {
        return Err("Only AAC-LC audio is decodable".into());
    }
    let freq_idx = read_bits(config, &mut bit, 4).ok_or("Truncated AAC configuration")?;
    let rate = if freq_idx == 15 {
        let explicit = read_bits(config, &mut bit, 24).ok_or("Truncated AAC configuration")?;
        if explicit == 0 {
            return Err("Unsupported AAC sample rate".into());
        }
        explicit
    } else {
        AAC_SAMPLE_RATES
            .get(freq_idx as usize)
            .copied()
            .ok_or("Unsupported AAC sample rate")?
    };
    let ch_cfg = read_bits(config, &mut bit, 4).ok_or("Truncated AAC configuration")?;
    let channels = match ch_cfg {
        n @ 1..=6 => n as u16,
        7 => 8,
        _ => return Err("Unsupported AAC channel layout".into()),
    };
    let total_bits = config.len() * 8;
    if total_bits >= bit + 3 {
        let frame_length_flag =
            read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
        if frame_length_flag != 0 {
            return Err("Unsupported AAC frame length".into());
        }
        let depends_on_core_coder =
            read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
        if depends_on_core_coder != 0 {
            let _ = read_bits(config, &mut bit, 14).ok_or("Truncated AAC configuration")?;
        }
        let extension_flag =
            read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
        if extension_flag != 0 {
            let _extension_flag3 =
                read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
        }
    }
    if total_bits >= bit + 16 {
        let sync_ext = read_bits(config, &mut bit, 11).ok_or("Truncated AAC configuration")?;
        if sync_ext == 0x2b7 {
            let ext_aot = read_bits(config, &mut bit, 5).ok_or("Truncated AAC configuration")?;
            if ext_aot == 5 {
                let sbr_present =
                    read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
                if sbr_present != 0 {
                    return Err("Only AAC-LC audio is decodable".into());
                }
                if total_bits >= bit + 12 {
                    let sync_ext2 =
                        read_bits(config, &mut bit, 11).ok_or("Truncated AAC configuration")?;
                    if sync_ext2 == 0x548 {
                        let ps_present =
                            read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")?;
                        if ps_present != 0 {
                            return Err("Only AAC-LC audio is decodable".into());
                        }
                    }
                }
            } else {
                return Err("Only AAC-LC audio is decodable".into());
            }
        } else if sync_ext == 0x548
            && total_bits > bit
            && read_bits(config, &mut bit, 1).ok_or("Truncated AAC configuration")? != 0
        {
            return Err("Only AAC-LC audio is decodable".into());
        }
    }
    Ok((rate, channels))
}

pub fn decode_audio(samples: &[Vec<u8>], channels: usize) -> Result<Vec<f32>, String> {
    decode_audio_with_rate(samples, channels, 48_000)
}

/// Stateful streaming AAC-LC packet decoder that decodes one raw access unit at
/// a time directly into a caller-supplied PCM buffer without holding the entire
/// compressed track in memory simultaneously.
pub struct AacLcStreamDecoder {
    channels: usize,
    layout: &'static [usize],
    swb_long: &'static [usize],
    swb_short: &'static [usize],
    tns_max_long: usize,
    tns_max_short: usize,
    states: Vec<ChannelState>,
    rng: u32,
}

impl AacLcStreamDecoder {
    pub fn new(channels: usize, sample_rate: u32) -> Result<Self, String> {
        let layout: &'static [usize] = match channels {
            1 => &[0],
            2 => &[0, 1],
            3 => &[2, 0, 1],
            4 => &[2, 0, 1, 3],
            5 => &[2, 0, 1, 3, 4],
            6 => &[2, 0, 1, 4, 5, 3],
            7 => &[2, 0, 1, 4, 5, 6, 3],
            8 => &[2, 0, 1, 6, 7, 4, 5, 3],
            _ => return Err("Unsupported AAC channel layout".into()),
        };
        let (swb_long, swb_short, tns_max_long, tns_max_short) = swb_tables_for_rate(sample_rate);
        Ok(Self {
            channels,
            layout,
            swb_long,
            swb_short,
            tns_max_long,
            tns_max_short,
            states: vec![ChannelState::default(); channels],
            rng: 0x1234_5678u32,
        })
    }

    pub fn state_bytes(&self) -> u64 {
        (self.states.len() * std::mem::size_of::<ChannelState>()) as u64
    }

    pub fn decode_frame(&mut self, bytes: &[u8], output: &mut Vec<f32>) -> Result<(), String> {
        let stride = 1024 * self.channels;
        let offset = output.len();
        output
            .try_reserve(stride)
            .map_err(|_| "Unable to allocate AAC samples")?;
        output.resize(offset + stride, 0.0);
        let mut reader = AudioBits { bytes, bit: 0 };
        let mut ch_idx = 0usize;
        loop {
            let element = reader.take(3)?;
            match element {
                7 => break,
                6 => reader.skip_fill()?,
                5 => reader.skip_pce()?,
                4 => reader.skip_dse()?,
                2 => skip_cce(&mut reader, self.swb_long, self.swb_short, &mut self.rng)?,
                0 | 3 => {
                    let _tag = reader.take(4)?;
                    let mut ch = read_ics(
                        &mut reader,
                        None,
                        self.swb_long,
                        self.swb_short,
                        &mut self.rng,
                    )?;
                    apply_tns(
                        &mut ch,
                        self.swb_long,
                        self.swb_short,
                        self.tns_max_long,
                        self.tns_max_short,
                    );
                    let dst = *self.layout.get(ch_idx).ok_or("Excess AAC channels")?;
                    filterbank(
                        &ch,
                        &mut self.states[dst],
                        &mut output[offset + dst..],
                        self.channels,
                    );
                    ch_idx += 1;
                }
                1 => {
                    let _tag = reader.take(4)?;
                    let common = reader.take(1)? != 0;
                    let mut shared_info = None;
                    let mut ms_mode = 0u32;
                    let mut ms_used = [[false; 64]; 8];
                    if common {
                        let info = read_ics_info(&mut reader, self.swb_long, self.swb_short)?;
                        ms_mode = reader.take(2)?;
                        if ms_mode == 1 {
                            for (g, ms_row) in
                                ms_used.iter_mut().enumerate().take(info.num_window_groups)
                            {
                                for slot in ms_row.iter_mut().take(info.max_sfb) {
                                    *slot = reader.take(1)? != 0;
                                }
                                let _ = g;
                            }
                        } else if ms_mode == 2 {
                            for ms_row in ms_used.iter_mut().take(info.num_window_groups) {
                                ms_row[..info.max_sfb].fill(true);
                            }
                        }
                        shared_info = Some(info);
                    }
                    let mut left = read_ics(
                        &mut reader,
                        shared_info.as_ref(),
                        self.swb_long,
                        self.swb_short,
                        &mut self.rng,
                    )?;
                    let mut right = read_ics(
                        &mut reader,
                        shared_info.as_ref(),
                        self.swb_long,
                        self.swb_short,
                        &mut self.rng,
                    )?;

                    if common {
                        let is_short = left.info.window_sequence == 2;
                        let swb = if is_short {
                            self.swb_short
                        } else {
                            self.swb_long
                        };
                        let win_size = if is_short { 128 } else { 1024 };
                        let mut win_start = 0usize;
                        for g in 0..left.info.num_window_groups {
                            let glen = left.info.group_len[g];
                            for sfb in 0..left.info.max_sfb {
                                let rcb = right.sfb_cb[g][sfb];
                                let lo = swb[sfb];
                                let hi = swb[sfb + 1];
                                if rcb == 14 || rcb == 15 {
                                    let sign = if (rcb == 15) ^ (ms_mode == 1 && ms_used[g][sfb]) {
                                        -1.0
                                    } else {
                                        1.0
                                    };
                                    let scale = sign
                                        * 2.0f64.powf(-0.25 * f64::from(right.is_pos[g][sfb]));
                                    for w in 0..glen {
                                        let base = (win_start + w) * win_size;
                                        for k in lo..hi {
                                            right.spec[base + k] = left.spec[base + k] * scale;
                                        }
                                    }
                                } else if ms_used[g][sfb]
                                    && left.sfb_cb[g][sfb] != 13
                                    && rcb != 13
                                {
                                    for w in 0..glen {
                                        let base = (win_start + w) * win_size;
                                        for k in lo..hi {
                                            let m = left.spec[base + k];
                                            let s = right.spec[base + k];
                                            left.spec[base + k] = m + s;
                                            right.spec[base + k] = m - s;
                                        }
                                    }
                                }
                            }
                            win_start += glen;
                        }
                    }

                    apply_tns(
                        &mut left,
                        self.swb_long,
                        self.swb_short,
                        self.tns_max_long,
                        self.tns_max_short,
                    );
                    apply_tns(
                        &mut right,
                        self.swb_long,
                        self.swb_short,
                        self.tns_max_long,
                        self.tns_max_short,
                    );
                    let dst_l = *self.layout.get(ch_idx).ok_or("Excess AAC channels")?;
                    let dst_r = *self.layout.get(ch_idx + 1).ok_or("Excess AAC channels")?;
                    filterbank(
                        &left,
                        &mut self.states[dst_l],
                        &mut output[offset + dst_l..],
                        self.channels,
                    );
                    filterbank(
                        &right,
                        &mut self.states[dst_r],
                        &mut output[offset + dst_r..],
                        self.channels,
                    );
                    ch_idx += 2;
                }
                other => return Err(format!("Unsupported AAC element {other}")),
            }
        }
        if ch_idx != self.channels {
            if ch_idx == 1 && self.channels == 2 {
                for n in 0..1024 {
                    output[offset + n * 2 + 1] = output[offset + n * 2];
                }
            } else {
                return Err("Incomplete AAC channel layout".into());
            }
        }
        Ok(())
    }
}

pub fn decode_audio_with_rate(
    samples: &[Vec<u8>],
    channels: usize,
    sample_rate: u32,
) -> Result<Vec<f32>, String> {
    if samples.is_empty() {
        return Err("Empty AAC track".into());
    }
    let mut decoder = AacLcStreamDecoder::new(channels, sample_rate)?;
    let stride = 1024 * channels;
    let mut output = Vec::new();
    output
        .try_reserve_exact(
            samples
                .len()
                .checked_mul(stride)
                .ok_or("AAC length overflow")?,
        )
        .map_err(|_| "Unable to allocate AAC samples")?;

    for bytes in samples {
        decoder.decode_frame(bytes, &mut output)?;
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

    // Implicit SBR extension payloads (EXT_SBR_DATA = 0xD, EXT_SBR_DATA_CRC = 0xE) must be rejected.
    for sbr_byte in [0xd0u32, 0xe0u32] {
        let mut sbr = AacBitWriter::new();
        sbr.write_bits(6, 3);
        sbr.write_bits(2, 4);
        sbr.write_bits(sbr_byte, 8);
        sbr.write_bits(0x00, 8);
        sbr.write_bits(7, 3);
        let bytes = sbr.into_bytes();
        let mut reader = AudioBits { bytes: &bytes, bit: 0 };
        assert_eq!(reader.take(3).unwrap(), 6);
        assert_eq!(
            reader.skip_fill().unwrap_err(),
            "Only AAC-LC audio is decodable"
        );
    }
}

#[cfg(test)]
#[test]
fn validate_aac_lc_config_accepts_lc_and_rejects_sbr_ps_and_main() {
    // Plain 2-byte AAC-LC configs.
    assert_eq!(validate_aac_lc_config(&[0x11, 0x90]).unwrap(), (48_000, 2));
    assert_eq!(validate_aac_lc_config(&[0x11, 0x88]).unwrap(), (48_000, 1));
    assert_eq!(validate_aac_lc_config(&[0x12, 0x10]).unwrap(), (44_100, 2));
    assert_eq!(validate_aac_lc_config(&[0x12, 0x08]).unwrap(), (44_100, 1));
    // AAC-LC with explicit backward-compatible extension declaring SBR absent (sbrPresentFlag=0).
    assert_eq!(
        validate_aac_lc_config(&[0x12, 0x10, 0x56, 0xe5, 0x00]).unwrap(),
        (44_100, 2)
    );
    // Explicit hierarchical HE-AAC (AOT 5) and HE-AAC with PS (AOT 29) must be rejected.
    assert_eq!(
        validate_aac_lc_config(&[0x2b, 0x92, 0x08, 0x00]).unwrap_err(),
        "Only AAC-LC audio is decodable"
    );
    assert_eq!(
        validate_aac_lc_config(&[0xeb, 0x8a, 0x08, 0x00]).unwrap_err(),
        "Only AAC-LC audio is decodable"
    );
    // Explicit backward-compatible SBR (0x2b7 + extAOT=5 + sbrPresentFlag=1) must be rejected,
    // both with extensionFlag=0 and with extensionFlag=1 (which adds 1-bit extensionFlag3).
    assert_eq!(
        validate_aac_lc_config(&[0x13, 0x90, 0x56, 0xe5, 0xa0]).unwrap_err(),
        "Only AAC-LC audio is decodable"
    );
    assert_eq!(
        validate_aac_lc_config(&[0x13, 0x91, 0x2b, 0x72, 0xd0]).unwrap_err(),
        "Only AAC-LC audio is decodable"
    );
    // AAC Main (AOT 1) must be rejected.
    assert_eq!(
        validate_aac_lc_config(&[0x0a, 0x10, 0x56, 0xe5, 0x00]).unwrap_err(),
        "Only AAC-LC audio is decodable"
    );
}
