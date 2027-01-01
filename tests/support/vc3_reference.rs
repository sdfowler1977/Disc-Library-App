//! Fixed VC-3 reference data for the bit-by-bit test reader and field writer.
//! Generate canonical words from code-length populations. The amplitude
//! alphabet is specified as runs of consecutive odd levels and suffix flags.

pub const DC_CODES_8BIT: [u8; 12] = [0, 12, 13, 1, 2, 3, 4, 5, 14, 30, 62, 63];
pub const DC_BITS_8BIT: [u8; 12] = [3, 4, 4, 3, 3, 3, 3, 3, 4, 5, 6, 6];
pub const DC_CODES_10BIT: [u8; 14] = [10, 62, 11, 12, 13, 0, 1, 2, 3, 4, 14, 30, 126, 127];
pub const DC_BITS_10BIT: [u8; 14] = [4, 6, 4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 7, 7];

const fn canonical<const N: usize>(population: &[usize]) -> ([u16; N], [u8; N]) {
    let mut words = [0; N];
    let mut bits = [0; N];
    let (mut i, mut b, mut code) = (0, 0, 0u32);
    while b < population.len() {
        code <<= 1;
        let end = i + population[b];
        while i < end {
            words[i] = code as u16;
            bits[i] = (b + 1) as u8;
            code += 1;
            i += 1;
        }
        b += 1;
    }
    assert!(i == N && code == 1 << b);
    (words, bits)
}

const fn amplitudes(ranges: &[(u8, u8, usize)]) -> [u8; 514] {
    let mut values = [0; 514];
    let (mut i, mut j) = (0, 0);
    while i < ranges.len() {
        let (base, flags, count) = ranges[i];
        let mut k = 0;
        while k < count {
            values[j] = base + 2 * k as u8;
            values[j + 1] = flags;
            j += 2;
            k += 1;
        }
        i += 1;
    }
    assert!(j == values.len());
    values
}

const LB: ([u16; 257], [u8; 257]) =
    canonical(&[0, 2, 2, 1, 2, 4, 2, 5, 5, 6, 8, 10, 11, 16, 17, 166]);
const HQ: ([u16; 257], [u8; 257]) =
    canonical(&[0, 2, 1, 2, 3, 4, 4, 6, 8, 9, 10, 14, 17, 25, 28, 124]);
const HQX: ([u16; 257], [u8; 257]) =
    canonical(&[0, 2, 1, 2, 3, 4, 4, 6, 7, 10, 11, 16, 18, 22, 33, 118]);
const SHORT_RUN: ([u16; 62], [u8; 62]) = canonical(&[1, 0, 1, 2, 3, 5, 2, 1, 13, 34]);
const LONG_RUN: ([u16; 62], [u8; 62]) = canonical(&[1, 0, 1, 2, 4, 4, 1, 1, 4, 44]);

pub const AC_CODES_LB: [u16; 257] = LB.0;
pub const AC_BITS_LB: [u8; 257] = LB.1;
pub const RUN_CODES_LB: [u16; 62] = SHORT_RUN.0;
pub const RUN_BITS_LB: [u8; 62] = SHORT_RUN.1;
pub const RUN_VALUES_LB: [u8; 62] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 53, 57, 58, 59, 60,
    61, 62, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56,
];

#[rustfmt::skip]
pub const AC_INFO_LB: [u8;514] = amplitudes(&[
    (3,0,1), (3,2,1), (5,0,1), (0,0,1), (7,0,2), (5,2,1), (11,0,3),
    (7,2,1), (17,0,5), (9,2,2), (27,0,4), (13,2,1), (35,0,5), (15,2,1),
    (45,0,6), (17,2,2), (57,0,7), (21,2,3), (71,0,7), (27,2,4), (85,0,11),
    (35,2,5), (107,0,9), (129,0,1), (3,1,1), (45,2,6), (125,0,2), (5,1,63),
    (57,2,37), (3,3,64),
]);

pub const AC_CODES_HQ: [u16; 257] = HQ.0;
pub const AC_BITS_HQ: [u8; 257] = HQ.1;
pub const RUN_CODES_HQ: [u16; 62] = LONG_RUN.0;
pub const RUN_BITS_HQ: [u8; 62] = LONG_RUN.1;
pub const RUN_VALUES_HQ: [u8; 62] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 17, 18, 19, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
];

#[rustfmt::skip]
pub const AC_INFO_HQ: [u8;514] = amplitudes(&[
    (3,0,1), (3,2,1), (5,0,2), (0,0,1), (9,0,2), (5,2,1), (13,0,3),
    (7,2,1), (19,0,3), (9,2,1), (25,0,5), (11,2,1), (35,0,6), (13,2,2),
    (47,0,7), (17,2,2), (61,0,8), (21,2,2), (77,0,11), (25,2,3), (99,0,13),
    (31,2,4), (125,0,3), (3,1,16), (39,2,6), (35,1,21), (81,1,1), (51,2,6),
    (77,1,2), (83,1,24), (63,2,34), (3,3,64),
]);

pub const AC_CODES_HQX: [u16; 257] = HQX.0;
pub const AC_BITS_HQX: [u8; 257] = HQX.1;
pub const RUN_CODES_HQX: [u16; 62] = LONG_RUN.0;
pub const RUN_BITS_HQX: [u8; 62] = LONG_RUN.1;
pub const RUN_VALUES_HQX: [u8; 62] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 17, 19, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
];

#[rustfmt::skip]
pub const AC_INFO_HQX: [u8;514] = amplitudes(&[
    (3,0,1), (3,2,1), (5,0,2), (0,0,1), (9,0,2), (5,2,1), (13,0,3),
    (7,2,1), (19,0,3), (9,2,1), (25,0,5), (11,2,1), (35,0,5), (13,2,2),
    (45,0,8), (17,2,2), (61,0,9), (21,2,2), (79,0,12), (25,2,4), (103,0,13),
    (3,1,1), (33,2,4), (129,0,1), (5,1,16), (41,2,5), (37,1,25), (51,2,8),
    (87,1,22), (67,2,32), (3,3,64),
]);

#[rustfmt::skip]
pub const LUMA_WEIGHT_LB: [u8; 64] = [
      0, 32, 33, 34, 34, 36, 37, 36,
     36, 37, 38, 38, 38, 39, 41, 44,
     43, 41, 40, 41, 46, 49, 47, 46,
     47, 49, 51, 54, 60, 62, 59, 55,
     54, 56, 58, 61, 65, 66, 64, 63,
     66, 73, 78, 79, 80, 79, 78, 78,
     82, 87, 89, 90, 93, 95, 96, 97,
     97,100,104,102, 98, 98, 99, 99,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_LB: [u8; 64] = [
      0, 32, 36, 39, 39, 38, 39, 41,
     45, 51, 57, 58, 53, 48, 47, 51,
     55, 58, 66, 75, 81, 83, 82, 78,
     73, 72, 74, 77, 83, 85, 83, 82,
     89, 99, 96, 90, 94, 97, 99,105,
    109,105, 95, 89, 92, 95, 94, 93,
     92, 88, 89, 90, 93, 95, 96, 97,
     97,100,104,102, 98, 98, 99, 99,
];
#[rustfmt::skip]
pub const LUMA_WEIGHT_HQ: [u8; 64] = [
      0, 32, 32, 33, 34, 33, 33, 33,
     33, 33, 33, 33, 33, 35, 37, 37,
     36, 36, 35, 36, 38, 38, 36, 35,
     36, 37, 38, 41, 42, 41, 39, 38,
     38, 38, 39, 41, 42, 41, 39, 39,
     40, 41, 43, 44, 44, 44, 44, 44,
     45, 47, 47, 47, 49, 50, 51, 51,
     51, 53, 55, 57, 58, 59, 57, 57,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_HQ: [u8; 64] = [
      0, 32, 35, 35, 35, 34, 34, 35,
     39, 43, 45, 45, 41, 39, 40, 41,
     42, 44, 48, 55, 59, 63, 65, 59,
     53, 52, 52, 55, 61, 62, 58, 58,
     63, 66, 66, 65, 70, 74, 70, 66,
     65, 68, 75, 77, 74, 74, 77, 76,
     73, 73, 73, 73, 76, 80, 89, 90,
     82, 77, 80, 86, 84, 82, 82, 82,
];
#[rustfmt::skip]
pub const LUMA_WEIGHT_HQX: [u8; 64] = [
      0, 32, 32, 32, 33, 32, 32, 32,
     32, 31, 32, 33, 33, 33, 33, 35,
     36, 36, 34, 34, 36, 37, 37, 36,
     36, 35, 36, 38, 39, 39, 37, 36,
     37, 37, 39, 41, 42, 41, 39, 39,
     40, 41, 42, 43, 42, 42, 41, 41,
     41, 44, 47, 46, 46, 48, 51, 51,
     50, 50, 53, 55, 55, 56, 60, 60,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_HQX: [u8; 64] = [
      0, 32, 33, 34, 34, 33, 34, 35,
     37, 40, 43, 42, 39, 38, 39, 41,
     43, 44, 47, 50, 55, 61, 63, 56,
     48, 46, 49, 54, 59, 58, 55, 58,
     63, 65, 67, 74, 84, 82, 75, 72,
     70, 74, 84, 87, 87, 94, 93, 81,
     75, 78, 83, 89, 91, 86, 82, 85,
     90, 90, 85, 79, 73, 73, 73, 73,
];
#[rustfmt::skip]
pub const LUMA_WEIGHT_1241: [u8; 64] = [
      0, 32, 33, 34, 34, 35, 36, 37,
     36, 37, 38, 38, 38, 39, 39, 40,
     40, 38, 38, 39, 38, 37, 39, 41,
     41, 42, 43, 45, 45, 46, 47, 46,
     45, 43, 39, 37, 37, 40, 44, 45,
     45, 46, 46, 46, 47, 47, 46, 44,
     42, 43, 45, 47, 48, 49, 50, 49,
     48, 46, 47, 48, 48, 49, 49, 49,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_1241: [u8; 64] = [
      0, 32, 36, 38, 37, 37, 40, 41,
     40, 40, 42, 42, 41, 41, 41, 41,
     42, 43, 44, 44, 45, 46, 46, 45,
     44, 45, 45, 45, 45, 46, 47, 46,
     45, 44, 42, 41, 43, 45, 45, 47,
     48, 48, 48, 46, 47, 47, 46, 47,
     46, 45, 45, 47, 48, 49, 50, 49,
     48, 46, 48, 49, 48, 49, 49, 49,
];
#[rustfmt::skip]
pub const LUMA_WEIGHT_1242: [u8; 64] = [
      0, 32, 33, 33, 34, 35, 36, 35,
     33, 33, 35, 36, 37, 37, 38, 37,
     37, 37, 36, 37, 37, 37, 38, 39,
     37, 36, 37, 40, 42, 45, 46, 44,
     41, 42, 44, 45, 47, 49, 50, 48,
     46, 48, 49, 50, 52, 52, 50, 49,
     47, 48, 50, 50, 51, 51, 50, 49,
     49, 51, 52, 51, 49, 47, 47, 47,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_1242: [u8; 64] = [
      0, 32, 37, 42, 45, 45, 45, 44,
     38, 37, 40, 42, 44, 49, 51, 47,
     41, 40, 43, 44, 46, 48, 51, 54,
     51, 47, 47, 45, 47, 50, 51, 49,
     46, 47, 49, 47, 50, 55, 55, 51,
     48, 49, 51, 51, 52, 52, 54, 54,
     49, 49, 52, 53, 54, 54, 53, 53,
     55, 59, 63, 62, 60, 60, 60, 60,
];
#[rustfmt::skip]
pub const LUMA_WEIGHT_1243: [u8; 64] = [
      0, 32, 32, 33, 33, 35, 35, 35,
     35, 35, 35, 35, 34, 35, 38, 40,
     39, 37, 37, 37, 36, 35, 36, 38,
     40, 41, 42, 44, 45, 44, 42, 41,
     40, 38, 36, 36, 37, 38, 40, 43,
     44, 45, 45, 45, 45, 45, 45, 41,
     39, 41, 45, 47, 47, 48, 48, 48,
     46, 44, 45, 47, 47, 48, 47, 47,
];
#[rustfmt::skip]
pub const CHROMA_WEIGHT_1243: [u8; 64] = [
      0, 32, 36, 37, 36, 37, 39, 39,
     41, 43, 43, 42, 41, 41, 41, 42,
     43, 43, 43, 44, 44, 44, 46, 47,
     46, 45, 45, 45, 45, 46, 44, 44,
     45, 44, 42, 41, 43, 46, 45, 44,
     45, 45, 45, 46, 46, 46, 45, 44,
     45, 44, 45, 47, 47, 48, 49, 48,
     46, 45, 46, 47, 47, 48, 47, 47,
];
// SMPTE ST 2019-1:2026-07 ("VC-3 Video Compression — Picture Compression and
// Data Stream Format", Approved July 8, 2026; revision of ST 2019-1:2016;
// https://pub.smpte.org/pub/st2019-1/st2019-1-2026-07.pdf), Clause 10.3.7,
// Figure 50 ("Zigzag ordering r -> (u,v)", page 62 of 124).
// Indexed as `ZIGZAG_ORDER_MATRIX[v][u]` where `v` is the vertical DCT index
// (0..8) and `u` is the horizontal DCT index (0..8).
#[rustfmt::skip]
pub const ZIGZAG_ORDER_MATRIX: [[u8; 8]; 8] = [
    [ 0,  1,  5,  6, 14, 15, 27, 28],
    [ 2,  4,  7, 13, 16, 26, 29, 42],
    [ 3,  8, 12, 17, 25, 30, 41, 43],
    [ 9, 11, 18, 24, 31, 40, 44, 53],
    [10, 19, 23, 32, 39, 45, 52, 54],
    [20, 22, 33, 38, 46, 51, 55, 60],
    [21, 34, 37, 47, 50, 56, 59, 61],
    [35, 36, 48, 49, 57, 58, 62, 63],
];

// Map an 8x8 spatial-frequency quantization weighting matrix `W(u, v)` from
// SMPTE ST 2019-1:2026-07 Annex D (pages 76–79) into 64-entry bitstream zigzag
// order `r = 0..64` using Clause 10.3.7, Figure 50 (page 62).
const fn zigzag_weight_table(matrix: [[u8; 8]; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut seen = [false; 64];
    let mut v = 0;
    while v < 8 {
        let mut u = 0;
        while u < 8 {
            let r = ZIGZAG_ORDER_MATRIX[v][u] as usize;
            assert!(r < 64 && !seen[r]);
            seen[r] = true;
            out[r] = matrix[v][u];
            u += 1;
        }
        v += 1;
    }
    let mut r = 0;
    while r < 64 {
        assert!(seen[r]);
        r += 1;
    }
    out
}

// SMPTE ST 2019-1:2026-07 (Approved July 8, 2026), Annex D (Normative),
// Table D.7 — Compression IDs 1244, (1260), page 78 of 124.
// Per Annex C, Table C.1 (page 74) and Annex H, Table H.1 (page 122), CID 1244
// is the 1440x1080 8-bit (QRID 1) 4:2:2 interlaced HD Profile Level TR (Thin
// Raster) format (540 active lines per field), and deprecated CID (1260) is
// the interlaced adaptive-macroblock frame-coded 1440x1080 format.
// Entry `(0, 0)` is printed as `-` in Table D.7 because Clause 10.3.8 (page 63)
// applies no inverse quantization to the DC coefficient (`X(0,0) = X_hat(0,0)`);
// it is stored as `0` here.
#[rustfmt::skip]
pub const LUMA_WEIGHT_MATRIX_1244: [[u8; 8]; 8] = [
    [ 0, 32, 37, 37, 40, 41, 52, 53],
    [33, 36, 36, 38, 40, 48, 49, 52],
    [34, 34, 37, 39, 44, 47, 49, 54],
    [33, 35, 38, 40, 45, 46, 54, 51],
    [34, 37, 37, 42, 44, 49, 52, 48],
    [34, 34, 38, 43, 44, 51, 50, 50],
    [33, 36, 41, 44, 51, 52, 50, 54],
    [36, 38, 44, 47, 53, 53, 54, 54],
];

// SMPTE ST 2019-1:2026-07 (Approved July 8, 2026), Annex D (Normative),
// Table D.7 — Compression IDs 1244, (1260), Chroma Quantization Weighting
// Table, page 78 of 124.
#[rustfmt::skip]
pub const CHROMA_WEIGHT_MATRIX_1244: [[u8; 8]; 8] = [
    [ 0, 32, 40, 38, 42, 40, 45, 45],
    [34, 42, 36, 43, 38, 46, 46, 49],
    [38, 35, 43, 39, 44, 47, 47, 49],
    [35, 42, 43, 42, 46, 47, 49, 52],
    [38, 43, 43, 44, 50, 49, 56, 50],
    [42, 43, 44, 50, 51, 57, 52, 53],
    [41, 45, 46, 53, 53, 56, 53, 54],
    [46, 46, 51, 49, 56, 53, 58, 58],
];

// Zigzag-ordered CID 1244 quantization weights derived at compile time from
// Table D.7 (page 78) via Figure 50 (page 62) of SMPTE ST 2019-1:2026-07.
pub const LUMA_WEIGHT_1244: [u8; 64] = zigzag_weight_table(LUMA_WEIGHT_MATRIX_1244);
pub const CHROMA_WEIGHT_1244: [u8; 64] = zigzag_weight_table(CHROMA_WEIGHT_MATRIX_1244);
