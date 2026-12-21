//! Full ISO/IEC 14496-3 AAC-LC decoder supporting all 11 spectral Huffman
//! codebooks, PNS, Intensity Stereo, Mid-Side stereo, TNS, Pulse data, all
//! four window sequences (`ONLY_LONG`, `LONG_START`, `EIGHT_SHORT`,
//! `LONG_STOP`), Sine and Kaiser-Bessel Derived (KBD) windows, and mono,
//! stereo, and 5.1 channel layouts.

use super::{fft_2048, CB11_BITS, CB11_CODE, SF_BITS, SF_CODE, SWB_OFFSET_1024_48};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// ISO/IEC 14496-3 Table 4.111: short-block (128-sample) SFB offsets for 48/44.1/32 kHz (14 bands).
const SWB_OFFSET_128_48: [usize; 15] = [0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];

/// ISO/IEC 14496-3 Tables 4.A.2–4.A.11 spectral Huffman codebooks 1–10.
const CB1_CODE: [u16; 81] = [2040, 497, 2045, 1013, 104, 1008, 2039, 492, 2037, 1009, 114, 1012, 116, 17, 118, 491, 108, 1014, 2044, 481, 2033, 496, 97, 502, 2034, 490, 2043, 498, 105, 493, 119, 23, 111, 486, 100, 485, 103, 21, 98, 18, 0, 20, 101, 22, 109, 489, 99, 484, 107, 19, 113, 483, 112, 499, 2046, 487, 2035, 495, 96, 494, 2032, 482, 2042, 1011, 106, 488, 117, 16, 115, 500, 110, 1015, 2038, 480, 2041, 1010, 102, 501, 2047, 503, 2036];
const CB1_BITS: [u8; 81] = [11, 9, 11, 10, 7, 10, 11, 9, 11, 10, 7, 10, 7, 5, 7, 9, 7, 10, 11, 9, 11, 9, 7, 9, 11, 9, 11, 9, 7, 9, 7, 5, 7, 9, 7, 9, 7, 5, 7, 5, 1, 5, 7, 5, 7, 9, 7, 9, 7, 5, 7, 9, 7, 9, 11, 9, 11, 9, 7, 9, 11, 9, 11, 10, 7, 9, 7, 5, 7, 9, 7, 10, 11, 9, 11, 10, 7, 9, 11, 9, 11];
const CB2_CODE: [u16; 81] = [499, 111, 509, 235, 35, 234, 503, 232, 506, 242, 45, 112, 32, 6, 43, 110, 40, 233, 505, 102, 248, 231, 27, 241, 500, 107, 501, 236, 42, 108, 44, 10, 39, 103, 26, 245, 36, 8, 31, 9, 0, 7, 29, 11, 48, 239, 28, 100, 30, 12, 41, 243, 47, 240, 508, 113, 498, 244, 33, 230, 247, 104, 504, 238, 34, 101, 49, 2, 38, 237, 37, 106, 507, 114, 510, 105, 46, 246, 511, 109, 502];
const CB2_BITS: [u8; 81] = [9, 7, 9, 8, 6, 8, 9, 8, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 9, 7, 8, 8, 6, 8, 9, 7, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 6, 5, 6, 5, 3, 5, 6, 5, 6, 8, 6, 7, 6, 5, 6, 8, 6, 8, 9, 7, 9, 8, 6, 8, 8, 7, 9, 8, 6, 7, 6, 4, 6, 8, 6, 7, 9, 7, 9, 7, 6, 8, 9, 7, 9];
const CB3_CODE: [u16; 81] = [0, 9, 239, 11, 25, 240, 491, 486, 1010, 10, 53, 495, 52, 55, 489, 493, 487, 1011, 494, 1005, 8186, 492, 498, 2041, 2040, 1016, 4088, 8, 56, 1014, 54, 117, 1009, 1003, 1004, 4084, 24, 118, 2036, 57, 116, 1007, 499, 500, 2038, 488, 1002, 8188, 242, 497, 4091, 1013, 2035, 4092, 238, 1015, 32766, 496, 2037, 32765, 8187, 16378, 65535, 241, 1008, 16380, 490, 1006, 16379, 4086, 4090, 32764, 2034, 4085, 65534, 1012, 2039, 32763, 4087, 4089, 32762];
const CB3_BITS: [u8; 81] = [1, 4, 8, 4, 5, 8, 9, 9, 10, 4, 6, 9, 6, 6, 9, 9, 9, 10, 9, 10, 13, 9, 9, 11, 11, 10, 12, 4, 6, 10, 6, 7, 10, 10, 10, 12, 5, 7, 11, 6, 7, 10, 9, 9, 11, 9, 10, 13, 8, 9, 12, 10, 11, 12, 8, 10, 15, 9, 11, 15, 13, 14, 16, 8, 10, 14, 9, 10, 14, 12, 12, 15, 11, 12, 16, 10, 11, 15, 12, 12, 15];
const CB4_CODE: [u16; 81] = [7, 22, 246, 24, 8, 239, 495, 243, 2040, 25, 23, 237, 21, 1, 226, 240, 112, 1008, 494, 241, 2042, 238, 228, 1010, 2038, 1007, 2045, 5, 20, 242, 9, 4, 229, 244, 232, 1012, 6, 2, 231, 3, 0, 107, 227, 105, 499, 235, 230, 1014, 110, 106, 500, 1004, 496, 1017, 245, 236, 2043, 234, 111, 1015, 2041, 1011, 4095, 233, 109, 1016, 108, 104, 501, 1006, 498, 2036, 2039, 1009, 4094, 1005, 497, 2037, 2046, 1013, 2044];
const CB4_BITS: [u8; 81] = [4, 5, 8, 5, 4, 8, 9, 8, 11, 5, 5, 8, 5, 4, 8, 8, 7, 10, 9, 8, 11, 8, 8, 10, 11, 10, 11, 4, 5, 8, 4, 4, 8, 8, 8, 10, 4, 4, 8, 4, 4, 7, 8, 7, 9, 8, 8, 10, 7, 7, 9, 10, 9, 10, 8, 8, 11, 8, 7, 10, 11, 10, 12, 8, 7, 10, 7, 7, 9, 10, 9, 11, 11, 10, 12, 10, 9, 11, 11, 10, 11];
const CB5_CODE: [u16; 81] = [8191, 4087, 2036, 2024, 1009, 2030, 2041, 4088, 8189, 4093, 2033, 1000, 488, 240, 492, 1006, 2034, 4090, 4084, 1007, 498, 232, 112, 236, 496, 1002, 2035, 2027, 491, 234, 26, 8, 25, 238, 495, 2029, 1008, 242, 115, 11, 0, 10, 113, 243, 2025, 2031, 494, 239, 24, 9, 27, 235, 489, 2028, 2038, 1003, 499, 237, 114, 233, 497, 1005, 2039, 4086, 2032, 1001, 493, 241, 490, 1004, 2040, 4089, 8188, 4092, 4085, 2026, 1011, 1010, 2037, 4091, 8190];
const CB5_BITS: [u8; 81] = [13, 12, 11, 11, 10, 11, 11, 12, 13, 12, 11, 10, 9, 8, 9, 10, 11, 12, 12, 10, 9, 8, 7, 8, 9, 10, 11, 11, 9, 8, 5, 4, 5, 8, 9, 11, 10, 8, 7, 4, 1, 4, 7, 8, 11, 11, 9, 8, 5, 4, 5, 8, 9, 11, 11, 10, 9, 8, 7, 8, 9, 10, 11, 12, 11, 10, 9, 8, 9, 10, 11, 12, 13, 12, 12, 11, 10, 10, 11, 12, 13];
const CB6_CODE: [u16; 81] = [2046, 1021, 497, 491, 500, 490, 496, 1020, 2045, 1014, 485, 234, 108, 113, 104, 240, 486, 1015, 499, 239, 50, 39, 40, 38, 49, 235, 503, 488, 111, 46, 8, 4, 6, 41, 107, 494, 495, 114, 45, 2, 0, 3, 47, 115, 506, 487, 110, 43, 7, 1, 5, 44, 109, 492, 505, 238, 48, 36, 42, 37, 51, 236, 498, 1016, 484, 237, 106, 112, 105, 116, 241, 1018, 2047, 1017, 502, 493, 504, 489, 501, 1019, 2044];
const CB6_BITS: [u8; 81] = [11, 10, 9, 9, 9, 9, 9, 10, 11, 10, 9, 8, 7, 7, 7, 8, 9, 10, 9, 8, 6, 6, 6, 6, 6, 8, 9, 9, 7, 6, 4, 4, 4, 6, 7, 9, 9, 7, 6, 4, 4, 4, 6, 7, 9, 9, 7, 6, 4, 4, 4, 6, 7, 9, 9, 8, 6, 6, 6, 6, 6, 8, 9, 10, 9, 8, 7, 7, 7, 7, 8, 10, 11, 10, 9, 9, 9, 9, 9, 10, 11];
const CB7_CODE: [u16; 64] = [0, 5, 55, 116, 242, 491, 1005, 2039, 4, 12, 53, 113, 236, 238, 494, 501, 54, 52, 114, 234, 241, 489, 499, 1013, 115, 112, 235, 240, 497, 496, 1004, 1018, 243, 237, 488, 495, 1007, 1009, 1017, 2043, 493, 239, 490, 498, 1011, 1016, 2041, 2044, 1006, 492, 500, 1012, 1015, 2040, 4093, 4094, 2038, 1008, 1010, 1014, 2042, 2045, 4092, 4095];
const CB7_BITS: [u8; 64] = [1, 3, 6, 7, 8, 9, 10, 11, 3, 4, 6, 7, 8, 8, 9, 9, 6, 6, 7, 8, 8, 9, 9, 10, 7, 7, 8, 8, 9, 9, 10, 10, 8, 8, 9, 9, 10, 10, 10, 11, 9, 8, 9, 9, 10, 10, 11, 11, 10, 9, 9, 10, 10, 11, 12, 12, 11, 10, 10, 10, 11, 11, 12, 12];
const CB8_CODE: [u16; 64] = [14, 5, 16, 48, 111, 241, 506, 1022, 3, 0, 4, 18, 44, 106, 117, 248, 15, 2, 6, 20, 46, 105, 114, 245, 47, 17, 19, 42, 50, 108, 236, 250, 113, 43, 45, 49, 109, 112, 242, 505, 239, 104, 51, 107, 110, 238, 249, 1020, 504, 116, 115, 237, 240, 246, 502, 509, 1021, 243, 244, 247, 503, 507, 508, 1023];
const CB8_BITS: [u8; 64] = [5, 4, 5, 6, 7, 8, 9, 10, 4, 3, 4, 5, 6, 7, 7, 8, 5, 4, 4, 5, 6, 7, 7, 8, 6, 5, 5, 6, 6, 7, 8, 8, 7, 6, 6, 6, 7, 7, 8, 9, 8, 7, 6, 7, 7, 8, 8, 10, 9, 7, 7, 8, 8, 8, 9, 9, 10, 8, 8, 8, 9, 9, 9, 10];
const CB9_CODE: [u16; 169] = [0, 5, 55, 231, 478, 974, 985, 1992, 1997, 4040, 4061, 8164, 8172, 4, 12, 53, 114, 234, 237, 482, 977, 979, 992, 2008, 4047, 4053, 54, 52, 113, 232, 236, 481, 975, 989, 987, 2000, 4039, 4052, 4068, 230, 112, 233, 477, 483, 978, 988, 1996, 1994, 2014, 4056, 4074, 8155, 479, 235, 476, 486, 981, 990, 1995, 2013, 2012, 4045, 4066, 4071, 8161, 976, 480, 484, 982, 1989, 2001, 2011, 4050, 2016, 4057, 4075, 8163, 8169, 1988, 485, 983, 1990, 1999, 2010, 4043, 4058, 4067, 4073, 8166, 8179, 8183, 2003, 984, 993, 2004, 2009, 4051, 4062, 8157, 8153, 8162, 8170, 8177, 8182, 2002, 980, 986, 1991, 2007, 2018, 4046, 4059, 8152, 8174, 16368, 8180, 16370, 2017, 991, 1993, 2006, 4042, 4048, 4069, 4070, 8171, 8175, 16371, 16372, 16373, 4064, 1998, 2005, 4038, 4049, 4065, 8160, 8168, 8176, 16369, 16376, 16374, 32764, 4072, 2015, 4041, 4055, 4060, 8156, 8159, 8173, 8181, 16377, 16379, 32765, 32766, 8167, 4044, 4054, 4063, 8158, 8154, 8165, 8178, 16378, 16375, 16380, 16381, 32767];
const CB9_BITS: [u8; 169] = [1, 3, 6, 8, 9, 10, 10, 11, 11, 12, 12, 13, 13, 3, 4, 6, 7, 8, 8, 9, 10, 10, 10, 11, 12, 12, 6, 6, 7, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 8, 7, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 13, 9, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 10, 9, 9, 10, 11, 11, 11, 12, 11, 12, 12, 13, 13, 11, 9, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 11, 10, 10, 11, 11, 12, 12, 13, 13, 13, 13, 13, 13, 11, 10, 10, 11, 11, 11, 12, 12, 13, 13, 14, 13, 14, 11, 10, 11, 11, 12, 12, 12, 12, 13, 13, 14, 14, 14, 12, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 12, 11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 15, 15, 13, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15];
const CB10_CODE: [u16; 169] = [34, 8, 29, 38, 95, 211, 463, 976, 983, 1005, 2032, 2038, 4093, 7, 0, 1, 9, 32, 84, 96, 213, 220, 468, 973, 990, 2023, 28, 2, 6, 12, 30, 40, 91, 205, 217, 462, 476, 985, 1009, 37, 11, 10, 13, 36, 87, 97, 204, 221, 460, 478, 979, 999, 93, 33, 31, 35, 39, 89, 100, 216, 223, 466, 482, 989, 1006, 209, 85, 41, 86, 88, 98, 206, 224, 226, 474, 980, 995, 2027, 457, 94, 90, 92, 99, 202, 218, 455, 458, 480, 987, 1000, 2028, 483, 210, 203, 208, 215, 219, 454, 469, 472, 970, 986, 2026, 2033, 481, 212, 207, 214, 222, 225, 464, 470, 977, 981, 1010, 2030, 2043, 1001, 461, 456, 459, 465, 471, 479, 975, 992, 1007, 2022, 2040, 4090, 1003, 477, 467, 473, 475, 978, 972, 988, 1002, 2029, 2035, 2041, 4089, 2034, 974, 484, 971, 984, 982, 994, 997, 2024, 2036, 2037, 2039, 4091, 2042, 1004, 991, 993, 996, 998, 1008, 2025, 2031, 4088, 4094, 4092, 4095];
const CB10_BITS: [u8; 169] = [6, 5, 6, 6, 7, 8, 9, 10, 10, 10, 11, 11, 12, 5, 4, 4, 5, 6, 7, 7, 8, 8, 9, 10, 10, 11, 6, 4, 5, 5, 6, 6, 7, 8, 8, 9, 9, 10, 10, 6, 5, 5, 5, 6, 7, 7, 8, 8, 9, 9, 10, 10, 7, 6, 6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 8, 7, 6, 7, 7, 7, 8, 8, 8, 9, 10, 10, 11, 9, 7, 7, 7, 7, 8, 8, 9, 9, 9, 10, 10, 11, 9, 8, 8, 8, 8, 8, 9, 9, 9, 10, 10, 11, 11, 9, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 10, 9, 9, 9, 9, 9, 9, 10, 10, 10, 11, 11, 12, 10, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 12, 11, 10, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 11, 10, 10, 10, 10, 10, 10, 11, 11, 12, 12, 12, 12];

struct HuffTree(Vec<[i32; 2]>);

impl HuffTree {
    fn build<T: Copy + Into<u32>>(codes: &[T], lengths: &[u8]) -> Self {
        let mut nodes = vec![[0i32; 2]];
        for (sym, (&code, &len)) in codes.iter().zip(lengths).enumerate() {
            let mut at = 0usize;
            for shift in (0..len).rev() {
                let side = ((code.into() >> shift) & 1) as usize;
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

struct AacTables {
    sf: HuffTree,
    cb: [HuffTree; 11],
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
    for n in 0..=half_n {
        let t = (2.0 * n as f64) / half_n as f64 - 1.0;
        let arg = PI * alpha * (1.0 - t * t).max(0.0).sqrt();
        sum += bessel_i0(arg) / denom;
        w[n] = sum;
    }
    let total = w[half_n];
    (0..half_n).map(|n| (w[n] / total).sqrt()).collect()
}

fn tables() -> &'static AacTables {
    static TABLES: OnceLock<AacTables> = OnceLock::new();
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
            sf: HuffTree::build(&SF_CODE, &SF_BITS),
            cb: [
                HuffTree::build(&CB1_CODE, &CB1_BITS),
                HuffTree::build(&CB2_CODE, &CB2_BITS),
                HuffTree::build(&CB3_CODE, &CB3_BITS),
                HuffTree::build(&CB4_CODE, &CB4_BITS),
                HuffTree::build(&CB5_CODE, &CB5_BITS),
                HuffTree::build(&CB6_CODE, &CB6_BITS),
                HuffTree::build(&CB7_CODE, &CB7_BITS),
                HuffTree::build(&CB8_CODE, &CB8_BITS),
                HuffTree::build(&CB9_CODE, &CB9_BITS),
                HuffTree::build(&CB10_CODE, &CB10_BITS),
                HuffTree::build(&CB11_CODE, &CB11_BITS),
            ],
            sine_long,
            kbd_long,
            sine_short,
            kbd_short,
        }
    })
}

struct BitStream<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitStream<'a> {
    fn take(&mut self, width: usize) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..width {
            let b = *self.bytes.get(self.bit >> 3).ok_or("Truncated AAC access unit")?;
            v = (v << 1) | u32::from((b >> (7 - (self.bit & 7))) & 1);
            self.bit += 1;
        }
        Ok(v)
    }

    fn huff(&mut self, tree: &HuffTree) -> Result<usize, String> {
        let mut at = 0usize;
        loop {
            let b = self.take(1)? as usize;
            match tree.0[at][b] {
                0 => return Err("Invalid AAC Huffman code".into()),
                leaf if leaf < 0 => return Ok((-leaf - 1) as usize),
                next => at = next as usize,
            }
        }
    }

    fn skip_fill(&mut self) -> Result<(), String> {
        let mut count = self.take(4)? as usize;
        if count == 15 {
            count = count + (self.take(8)? as usize) - 1;
        }
        for _ in 0..count {
            self.take(8)?;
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
            let rem = self.bit & 7;
            if rem != 0 {
                self.bit += 8 - rem;
            }
        }
        for _ in 0..count {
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
    filters: Vec<Vec<TnsFilter>>, // per window
}

struct IcsChannel {
    info: IcsInfo,
    sfb_cb: [[u8; 64]; 8],
    is_pos: [[i32; 64]; 8],
    spec: [f64; 1024],
    tns: TnsData,
}

fn read_ics_info(br: &mut BitStream<'_>) -> Result<IcsInfo, String> {
    let reserved = br.take(1)?;
    if reserved != 0 {
        return Err("Invalid AAC ICS reserved bit".into());
    }
    let window_sequence = br.take(2)? as u8;
    let window_shape = br.take(1)? as u8;
    let mut group_len = [0usize; 8];
    let (max_sfb, num_window_groups) = if window_sequence == 2 {
        let msfb = br.take(4)? as usize;
        if msfb > 14 {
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
        if msfb >= SWB_OFFSET_1024_48.len() {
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

fn read_tns_data(br: &mut BitStream<'_>, info: &IcsInfo) -> Result<TnsData, String> {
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
                    for m in 1..=order {
                        let raw = br.take(cbits)?;
                        let signed = if (raw & s_mask) != 0 {
                            raw as i32 - neg_bias
                        } else {
                            raw as i32
                        };
                        let q = if signed >= 0 { iqfac } else { iqfac_m };
                        k_coef[m] = (f64::from(signed) / q).sin();
                    }
                    // Levinson-Durbin reflection -> LPC coefficients
                    let mut a = [0.0f64; 21];
                    let mut b = [0.0f64; 21];
                    for m in 1..=order {
                        for i in 1..m {
                            b[i] = a[i] + k_coef[m] * a[m - i];
                        }
                        for i in 1..m {
                            a[i] = b[i];
                        }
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

fn apply_tns(ch: &mut IcsChannel) {
    if !ch.tns.present {
        return;
    }
    let is_short = ch.info.window_sequence == 2;
    let swb: &[usize] = if is_short { &SWB_OFFSET_128_48 } else { &SWB_OFFSET_1024_48 };
    let tns_max_bands = if is_short { 14 } else { 49 };
    let n_wins = if is_short { 8 } else { 1 };
    let win_size = if is_short { 128 } else { 1024 };

    for w in 0..n_wins {
        let mut bottom = ch.info.max_sfb.min(tns_max_bands);
        for f in &ch.tns.filters[w] {
            let top = bottom;
            bottom = bottom.saturating_sub(f.length);
            if f.order == 0 || top <= bottom {
                continue;
            }
            let start = swb[bottom];
            let end = swb[top];
            if end <= start {
                continue;
            }
            let slice = &mut ch.spec[w * win_size..(w + 1) * win_size];
            let mut state = [0.0f64; 20];
            if !f.direction {
                for idx in start..end {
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

fn read_ics(br: &mut BitStream<'_>, shared: Option<&IcsInfo>, rng: &mut u32) -> Result<IcsChannel, String> {
    let tab = tables();
    let global_gain = br.take(8)? as i32;
    let info = match shared {
        Some(i) => i.clone(),
        None => read_ics_info(br)?,
    };
    let is_short = info.window_sequence == 2;
    let sect_bits = if is_short { 3 } else { 5 };
    let sect_esc = (1usize << sect_bits) - 1;

    // 1. section_data
    let mut sfb_cb = [[0u8; 64]; 8];
    for g in 0..info.num_window_groups {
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
                return Err("Invalid AAC section length".into());
            }
            for b in sfb..sfb + len {
                sfb_cb[g][b] = cb;
            }
            sfb += len;
        }
    }

    // 2. scale_factor_data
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
                    let dpcm = br.huff(&tab.sf)? as i32 - 60;
                    cur_is += dpcm;
                    is_pos[g][sfb] = cur_is;
                }
                13 => {
                    if first_pns {
                        first_pns = false;
                        cur_pns += br.take(9)? as i32 - 256;
                    } else {
                        cur_pns += br.huff(&tab.sf)? as i32 - 60;
                    }
                    noise_nrg[g][sfb] = cur_pns;
                }
                1..=11 => {
                    cur_sf += br.huff(&tab.sf)? as i32 - 60;
                    sf_val[g][sfb] = cur_sf;
                }
                _ => return Err(format!("Invalid AAC codebook {cb}")),
            }
        }
    }

    // 3. pulse_data
    let mut pulses: Vec<(usize, i32)> = Vec::new();
    if br.take(1)? != 0 {
        if is_short {
            return Err("AAC pulse data invalid in short sequence".into());
        }
        let n_pulse = br.take(2)? as usize + 1;
        let start_sfb = br.take(6)? as usize;
        if start_sfb >= SWB_OFFSET_1024_48.len() - 1 {
            return Err("Invalid AAC pulse start_sfb".into());
        }
        let mut pos = SWB_OFFSET_1024_48[start_sfb];
        for _ in 0..n_pulse {
            pos += br.take(5)? as usize;
            let amp = br.take(4)? as i32;
            if pos < 1024 {
                pulses.push((pos, amp));
            }
        }
    }

    // 4. tns_data
    let tns = if br.take(1)? != 0 {
        read_tns_data(br, &info)?
    } else {
        TnsData::default()
    };

    // 5. gain_control_data
    if br.take(1)? != 0 {
        return Err("AAC SSR gain control is not supported".into());
    }

    // 6. spectral_data
    let swb: &[usize] = if is_short { &SWB_OFFSET_128_48 } else { &SWB_OFFSET_1024_48 };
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
                // Perceptual Noise Substitution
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
                    let scale = if sum_sq > 1e-12 { energy / sum_sq.sqrt() } else { 0.0 };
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
                1 | 2 | 3 | 4 => 3usize,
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
                    let idx = br.huff(tree)?;
                    if dim == 4 {
                        let v0 = (idx / 27) as i32 - off;
                        let v1 = ((idx / 9) % 3) as i32 - off;
                        let v2 = ((idx / 3) % 3) as i32 - off;
                        let v3 = (idx % 3) as i32 - off;
                        let mut vals = [v0, v1, v2, v3];
                        if !signed {
                            for v in &mut vals {
                                if *v != 0 && br.take(1)? != 0 {
                                    *v = -*v;
                                }
                            }
                        }
                        for (j, &v) in vals.iter().enumerate() {
                            quants[base + k + j] = v;
                        }
                        k += 4;
                    } else {
                        let mut v0 = (idx / step) as i32 - off;
                        let mut v1 = (idx % step) as i32 - off;
                        let s0 = if !signed && v0 != 0 { br.take(1)? != 0 } else { false };
                        let s1 = if !signed && v1 != 0 { br.take(1)? != 0 } else { false };
                        if cb == 11 {
                            if v0 == 16 {
                                let mut w_bits = 4usize;
                                while br.take(1)? != 0 {
                                    w_bits += 1;
                                    if w_bits > 13 {
                                        return Err("Invalid AAC escape".into());
                                    }
                                }
                                v0 = ((1u32 << w_bits) + br.take(w_bits)?) as i32;
                            }
                            if v1 == 16 {
                                let mut w_bits = 4usize;
                                while br.take(1)? != 0 {
                                    w_bits += 1;
                                    if w_bits > 13 {
                                        return Err("Invalid AAC escape".into());
                                    }
                                }
                                v1 = ((1u32 << w_bits) + br.take(w_bits)?) as i32;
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

    // Apply pulses before inverse quantization
    for (pos, amp) in pulses {
        if quants[pos] > 0 {
            quants[pos] += amp;
        } else {
            quants[pos] -= amp;
        }
    }

    // Inverse quantization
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
    let mut out = [0.0f64; 256];
    let scale = 2.0 / (256.0 * 32768.0);
    for n in 0..256 {
        let mut acc = 0.0f64;
        let phase_base = PI / 256.0 * (n as f64 + 0.5 + 64.0);
        for k in 0..128 {
            let v = spec[k];
            if v != 0.0 {
                acc += v * (phase_base * (k as f64 + 0.5)).cos();
            }
        }
        out[n] = acc * scale;
    }
    out
}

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

fn filterbank(
    ch: &IcsChannel,
    state: &mut ChannelState,
    out: &mut [f32],
    channels: usize,
) {
    let tab = tables();
    let prev_long = if state.prev_shape == 1 { &tab.kbd_long } else { &tab.sine_long };
    let cur_long = if ch.info.window_shape == 1 { &tab.kbd_long } else { &tab.sine_long };
    let prev_short = if state.prev_shape == 1 { &tab.kbd_short } else { &tab.sine_short };
    let cur_short = if ch.info.window_shape == 1 { &tab.kbd_short } else { &tab.sine_short };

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
            for n in 0..448 {
                time[1024 + n] = raw[1024 + n];
            }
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
            for n in 0..448 {
                time[576 + n] = raw[576 + n];
            }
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

/// Decode raw AAC-LC access units into interleaved `f32` PCM samples.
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
    let mut states: Vec<ChannelState> = (0..channels).map(|_| ChannelState::default()).collect();
    let mut rng = 0x1234_5678u32;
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
        let mut br = BitStream { bytes, bit: 0 };
        let offset = output.len();
        output.resize(offset + stride, 0.0);
        let mut ch_idx = 0usize;
        loop {
            let elem = br.take(3)?;
            match elem {
                7 => break, // ID_END
                6 => br.skip_fill()?,
                4 => br.skip_dse()?,
                0 | 3 => {
                    // ID_SCE / ID_LFE
                    let _tag = br.take(4)?;
                    let mut ch = read_ics(&mut br, None, &mut rng)?;
                    apply_tns(&mut ch);
                    let dst = *layout.get(ch_idx).ok_or("Excess AAC channels")?;
                    filterbank(&ch, &mut states[dst], &mut output[offset + dst..], channels);
                    ch_idx += 1;
                }
                1 => {
                    // ID_CPE
                    let _tag = br.take(4)?;
                    let common = br.take(1)? != 0;
                    let mut shared_info = None;
                    let mut ms_mode = 0u32;
                    let mut ms_used = [[false; 64]; 8];
                    if common {
                        let info = read_ics_info(&mut br)?;
                        ms_mode = br.take(2)?;
                        if ms_mode == 1 {
                            for g in 0..info.num_window_groups {
                                for sfb in 0..info.max_sfb {
                                    ms_used[g][sfb] = br.take(1)? != 0;
                                }
                            }
                        } else if ms_mode == 2 {
                            for g in 0..info.num_window_groups {
                                for sfb in 0..info.max_sfb {
                                    ms_used[g][sfb] = true;
                                }
                            }
                        }
                        shared_info = Some(info);
                    }
                    let mut left = read_ics(&mut br, shared_info.as_ref(), &mut rng)?;
                    let mut right = read_ics(&mut br, shared_info.as_ref(), &mut rng)?;

                    // Joint stereo: Mid-Side and Intensity Stereo (before TNS)
                    if common {
                        let is_short = left.info.window_sequence == 2;
                        let swb: &[usize] = if is_short { &SWB_OFFSET_128_48 } else { &SWB_OFFSET_1024_48 };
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
                                    let scale = sign * 2.0f64.powf(-0.25 * f64::from(right.is_pos[g][sfb]));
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

                    apply_tns(&mut left);
                    apply_tns(&mut right);
                    let dst_l = *layout.get(ch_idx).ok_or("Excess AAC channels")?;
                    let dst_r = *layout.get(ch_idx + 1).ok_or("Excess AAC channels")?;
                    filterbank(&left, &mut states[dst_l], &mut output[offset + dst_l..], channels);
                    filterbank(&right, &mut states[dst_r], &mut output[offset + dst_r..], channels);
                    ch_idx += 2;
                }
                other => return Err(format!("Unsupported AAC element {other}")),
            }
        }
        if ch_idx != channels {
            return Err("Incomplete AAC channel layout".into());
        }
    }
    Ok(output)
}
