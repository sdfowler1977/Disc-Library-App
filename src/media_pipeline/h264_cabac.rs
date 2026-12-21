//! ITU-T H.264 §9.3 CABAC (Context-based Adaptive Binary Arithmetic Coding)
//! encoder, decoder, and syntax-element binarization for Main/High Profile.

/// The context index of the first motion vector difference context.
///
/// ITU-T H.264 Table 9-11 gives the motion vector difference of the first
/// reference list the contexts 40 to 46 for luma and 47 to 53 for chroma,
/// and gives the second reference list the same contexts.
fn mvd_context_base(comp: usize) -> usize {
    if comp == 0 {
        40
    } else {
        47
    }
}

/// The context index offset of the macroblock skip flag.
///
/// ITU-T H.264 Table 9-11 gives the skip flag the contexts 11 to 13 in an I,
/// P or SP slice and the contexts 24 to 26 in a B slice.
fn mb_skip_flag_offset(slice_type: CabacSliceType) -> usize {
    match slice_type {
        CabacSliceType::B => 24,
        CabacSliceType::I | CabacSliceType::P => 11,
    }
}

/// ITU-T H.264 Table 9-44: rangeTabLPS[pStateIdx][qCodIRangeIdx]
pub const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

/// ITU-T H.264 Table 9-45: transIdxLPS[pStateIdx]
pub const TRANS_IDX_LPS: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// ITU-T H.264 Table 9-45: transIdxMPS[pStateIdx]
pub const TRANS_IDX_MPS: [u8; 64] = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// ITU-T H.264 Tables 9-12..9-33 context initialization (m, n) for I slices (ctx 0..460).
pub const CABAC_INIT_I: [(i8, i8); 460] = [
    (20, -15), (2, 54), (3, 74), (20, -15), (2, 54), (3, 74), (-28, 127), (-23, 104),
    (-6, 53), (-1, 54), (7, 51), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 41), (0, 63), (0, 63), (0, 63),
    (-9, 83), (4, 86), (0, 97), (-7, 72), (13, 41), (3, 62), (0, 11), (1, 55),
    (0, 69), (-17, 127), (-13, 102), (0, 82), (-7, 74), (-21, 107), (-27, 127), (-31, 127),
    (-24, 127), (-18, 95), (-27, 127), (-21, 114), (-30, 127), (-17, 123), (-12, 115), (-16, 122),
    (-11, 115), (-12, 63), (-2, 68), (-15, 84), (-13, 104), (-3, 70), (-8, 93), (-10, 90),
    (-30, 127), (-1, 74), (-6, 97), (-7, 91), (-20, 127), (-4, 56), (-5, 82), (-7, 76),
    (-22, 125), (-7, 93), (-11, 87), (-3, 77), (-5, 71), (-4, 63), (-4, 68), (-12, 84),
    (-7, 62), (-7, 65), (8, 61), (5, 56), (-2, 66), (1, 64), (0, 61), (-2, 78),
    (1, 50), (7, 52), (10, 35), (0, 44), (11, 38), (1, 45), (0, 46), (5, 44),
    (31, 17), (1, 51), (7, 50), (28, 19), (16, 33), (14, 62), (-13, 108), (-15, 100),
    (-13, 101), (-13, 91), (-12, 94), (-10, 88), (-16, 84), (-10, 86), (-7, 83), (-13, 87),
    (-19, 94), (1, 70), (0, 72), (-5, 74), (18, 59), (-8, 102), (-15, 100), (0, 95),
    (-4, 75), (2, 72), (-11, 75), (-3, 71), (15, 46), (-13, 69), (0, 62), (0, 65),
    (21, 37), (-15, 72), (9, 57), (16, 54), (0, 62), (12, 72), (24, 0), (15, 9),
    (8, 25), (13, 18), (15, 9), (13, 19), (10, 37), (12, 18), (6, 29), (20, 33),
    (15, 30), (4, 45), (1, 58), (0, 62), (7, 61), (12, 38), (11, 45), (15, 39),
    (11, 42), (13, 44), (16, 45), (12, 41), (10, 49), (30, 34), (18, 42), (10, 55),
    (17, 51), (17, 46), (0, 89), (26, -19), (22, -17), (26, -17), (30, -25), (28, -20),
    (33, -23), (37, -27), (33, -23), (40, -28), (38, -17), (33, -11), (40, -15), (41, -6),
    (38, 1), (41, 17), (30, -6), (27, 3), (26, 22), (37, -16), (35, -4), (38, -8),
    (38, -3), (37, 3), (38, 5), (42, 0), (35, 16), (39, 22), (14, 48), (27, 37),
    (21, 60), (12, 68), (2, 97), (-3, 71), (-6, 42), (-5, 50), (-3, 54), (-2, 62),
    (0, 58), (1, 63), (-2, 72), (-1, 74), (-9, 91), (-5, 67), (-5, 27), (-3, 39),
    (-2, 44), (0, 46), (-16, 64), (-8, 68), (-10, 78), (-6, 77), (-10, 86), (-12, 92),
    (-15, 55), (-10, 60), (-6, 62), (-4, 65), (-12, 73), (-8, 76), (-7, 80), (-9, 88),
    (-17, 110), (-11, 97), (-20, 84), (-11, 79), (-6, 73), (-4, 74), (-13, 86), (-13, 96),
    (-11, 97), (-19, 117), (-8, 78), (-5, 33), (-4, 48), (-2, 53), (-3, 62), (-13, 71),
    (-10, 79), (-12, 86), (-13, 90), (-14, 97), (0, 0), (-6, 93), (-6, 84), (-8, 79),
    (0, 66), (-1, 71), (0, 62), (-2, 60), (-2, 59), (-5, 75), (-3, 62), (-4, 58),
    (-9, 66), (-1, 79), (0, 71), (3, 68), (10, 44), (-7, 62), (15, 36), (14, 40),
    (16, 27), (12, 29), (1, 44), (20, 36), (18, 32), (5, 42), (1, 48), (10, 62),
    (17, 46), (9, 64), (-12, 104), (-11, 97), (-16, 96), (-7, 88), (-8, 85), (-7, 85),
    (-9, 85), (-13, 88), (4, 66), (-3, 77), (-3, 76), (-6, 76), (10, 58), (-1, 76),
    (-1, 83), (-7, 99), (-14, 95), (2, 95), (0, 76), (-5, 74), (0, 70), (-11, 75),
    (1, 68), (0, 65), (-14, 73), (3, 62), (4, 62), (-1, 68), (-13, 75), (11, 55),
    (5, 64), (12, 70), (15, 6), (6, 19), (7, 16), (12, 14), (18, 13), (13, 11),
    (13, 15), (15, 16), (12, 23), (13, 23), (15, 20), (14, 26), (14, 44), (17, 40),
    (17, 47), (24, 17), (21, 21), (25, 22), (31, 27), (22, 29), (19, 35), (14, 50),
    (10, 57), (7, 63), (-2, 77), (-4, 82), (-3, 94), (9, 69), (-12, 109), (36, -35),
    (36, -34), (32, -26), (37, -30), (44, -32), (34, -18), (34, -15), (40, -15), (33, -7),
    (35, -5), (33, 0), (38, 2), (33, 13), (23, 35), (13, 58), (29, -3), (26, 0),
    (22, 30), (31, -7), (35, -15), (34, -3), (34, 3), (36, -1), (34, 5), (32, 11),
    (35, 5), (34, 12), (39, 11), (30, 29), (34, 26), (29, 39), (19, 66), (31, 21),
    (31, 31), (25, 50), (-17, 120), (-20, 112), (-18, 114), (-11, 85), (-15, 92), (-14, 89),
    (-26, 71), (-15, 81), (-14, 80), (0, 68), (-14, 70), (-24, 56), (-23, 68), (-24, 50),
    (-11, 74), (23, -13), (26, -13), (40, -15), (49, -14), (44, 3), (45, 6), (44, 34),
    (33, 54), (19, 82), (-3, 75), (-1, 23), (1, 34), (1, 43), (0, 54), (-2, 55),
    (0, 61), (1, 64), (0, 68), (-9, 92), (-14, 106), (-13, 97), (-15, 90), (-12, 90),
    (-18, 88), (-10, 73), (-9, 79), (-14, 86), (-10, 73), (-10, 70), (-10, 69), (-5, 66),
    (-9, 64), (-5, 58), (2, 59), (21, -10), (24, -11), (28, -8), (28, -1), (29, 3),
    (29, 9), (35, 20), (29, 36), (14, 67),
];

/// ITU-T H.264 Tables 9-12..9-33 context initialization (m, n) for P/B slices, cabac_init_idc = 0 (ctx 0..460).
pub const CABAC_INIT_PB0: [(i8, i8); 460] = [
    (20, -15), (2, 54), (3, 74), (20, -15), (2, 54), (3, 74), (-28, 127), (-23, 104),
    (-6, 53), (-1, 54), (7, 51), (23, 33), (23, 2), (21, 0), (1, 9), (0, 49),
    (-37, 118), (5, 57), (-13, 78), (-11, 65), (1, 62), (12, 49), (-4, 73), (17, 50),
    (18, 64), (9, 43), (29, 0), (26, 67), (16, 90), (9, 104), (-46, 127), (-20, 104),
    (1, 67), (-13, 78), (-11, 65), (1, 62), (-6, 86), (-17, 95), (-6, 61), (9, 45),
    (-3, 69), (-6, 81), (-11, 96), (6, 55), (7, 67), (-5, 86), (2, 88), (0, 58),
    (-3, 76), (-10, 94), (5, 54), (4, 69), (-3, 81), (0, 88), (-7, 67), (-5, 74),
    (-4, 74), (-5, 80), (-7, 72), (1, 58), (0, 41), (0, 63), (0, 63), (0, 63),
    (-9, 83), (4, 86), (0, 97), (-7, 72), (13, 41), (3, 62), (0, 45), (-4, 78),
    (-3, 96), (-27, 126), (-28, 98), (-25, 101), (-23, 67), (-28, 82), (-20, 94), (-16, 83),
    (-22, 110), (-21, 91), (-18, 102), (-13, 93), (-29, 127), (-7, 92), (-5, 89), (-7, 96),
    (-13, 108), (-3, 46), (-1, 65), (-1, 57), (-9, 93), (-3, 74), (-9, 92), (-8, 87),
    (-23, 126), (5, 54), (6, 60), (6, 59), (6, 69), (-1, 48), (0, 68), (-4, 69),
    (-8, 88), (-2, 85), (-6, 78), (-1, 75), (-7, 77), (2, 54), (5, 50), (-3, 68),
    (1, 50), (6, 42), (-4, 81), (1, 63), (-4, 70), (0, 67), (2, 57), (-2, 76),
    (11, 35), (4, 64), (1, 61), (11, 35), (18, 25), (12, 24), (13, 29), (13, 36),
    (-10, 93), (-7, 73), (-2, 73), (13, 46), (9, 49), (-7, 100), (9, 53), (2, 53),
    (5, 53), (-2, 61), (0, 56), (0, 56), (-13, 63), (-5, 60), (-1, 62), (4, 57),
    (-6, 69), (4, 57), (14, 39), (4, 51), (13, 68), (3, 64), (1, 61), (9, 63),
    (7, 50), (16, 39), (5, 44), (4, 52), (11, 48), (-5, 60), (-1, 59), (0, 59),
    (22, 33), (5, 44), (14, 43), (-1, 78), (0, 60), (9, 69), (11, 28), (2, 40),
    (3, 44), (0, 49), (0, 46), (2, 44), (2, 51), (0, 47), (4, 39), (2, 62),
    (6, 46), (0, 54), (3, 54), (2, 58), (4, 63), (6, 51), (6, 57), (7, 53),
    (6, 52), (6, 55), (11, 45), (14, 36), (8, 53), (-1, 82), (7, 55), (-3, 78),
    (15, 46), (22, 31), (-1, 84), (25, 7), (30, -7), (28, 3), (28, 4), (32, 0),
    (34, -1), (30, 6), (30, 6), (32, 9), (31, 19), (26, 27), (26, 30), (37, 20),
    (28, 34), (17, 70), (1, 67), (5, 59), (9, 67), (16, 30), (18, 32), (18, 35),
    (22, 29), (24, 31), (23, 38), (18, 43), (20, 41), (11, 63), (9, 59), (9, 64),
    (-1, 94), (-2, 89), (-9, 108), (-6, 76), (-2, 44), (0, 45), (0, 52), (-3, 64),
    (-2, 59), (-4, 70), (-4, 75), (-8, 82), (-17, 102), (-9, 77), (3, 24), (0, 42),
    (0, 48), (0, 55), (-6, 59), (-7, 71), (-12, 83), (-11, 87), (-30, 119), (1, 58),
    (-3, 29), (-1, 36), (1, 38), (2, 43), (-6, 55), (0, 58), (0, 64), (-3, 74),
    (-10, 90), (0, 70), (-4, 29), (5, 31), (7, 42), (1, 59), (-2, 58), (-3, 72),
    (-3, 81), (-11, 97), (0, 58), (8, 5), (10, 14), (14, 18), (13, 27), (2, 40),
    (0, 58), (-3, 70), (-6, 79), (-8, 85), (0, 0), (-13, 106), (-16, 106), (-10, 87),
    (-21, 114), (-18, 110), (-14, 98), (-22, 110), (-21, 106), (-18, 103), (-21, 107), (-23, 108),
    (-26, 112), (-10, 96), (-12, 95), (-5, 91), (-9, 93), (-22, 94), (-5, 86), (9, 67),
    (-4, 80), (-10, 85), (-1, 70), (7, 60), (9, 58), (5, 61), (12, 50), (15, 50),
    (18, 49), (17, 54), (10, 41), (7, 46), (-1, 51), (7, 49), (8, 52), (9, 41),
    (6, 47), (2, 55), (13, 41), (10, 44), (6, 50), (5, 53), (13, 49), (4, 63),
    (6, 64), (-2, 69), (-2, 59), (6, 70), (10, 44), (9, 31), (12, 43), (3, 53),
    (14, 34), (10, 38), (-3, 52), (13, 40), (17, 32), (7, 44), (7, 38), (13, 50),
    (10, 57), (26, 43), (14, 11), (11, 14), (9, 11), (18, 11), (21, 9), (23, -2),
    (32, -15), (32, -15), (34, -21), (39, -23), (42, -33), (41, -31), (46, -28), (38, -12),
    (21, 29), (45, -24), (53, -45), (48, -26), (65, -43), (43, -19), (39, -10), (30, 9),
    (18, 26), (20, 27), (0, 57), (-14, 82), (-5, 75), (-19, 97), (-35, 125), (27, 0),
    (28, 0), (31, -4), (27, 6), (34, 8), (30, 10), (24, 22), (33, 19), (22, 32),
    (26, 31), (21, 41), (26, 44), (23, 47), (16, 65), (14, 71), (8, 60), (6, 63),
    (17, 65), (21, 24), (23, 20), (26, 23), (27, 32), (28, 23), (28, 24), (23, 40),
    (24, 32), (28, 29), (23, 42), (19, 57), (22, 53), (22, 61), (11, 86), (12, 40),
    (11, 51), (14, 59), (-4, 79), (-7, 71), (-5, 69), (-9, 70), (-8, 66), (-10, 68),
    (-19, 73), (-12, 69), (-16, 70), (-15, 67), (-20, 62), (-19, 70), (-16, 66), (-22, 65),
    (-20, 63), (9, -2), (26, -9), (33, -9), (39, -7), (41, -2), (45, 3), (49, 9),
    (45, 27), (36, 59), (-6, 66), (-7, 35), (-7, 42), (-8, 45), (-5, 48), (-12, 56),
    (-6, 60), (-5, 62), (-8, 66), (-8, 76), (-5, 85), (-6, 81), (-10, 77), (-7, 81),
    (-17, 80), (-18, 73), (-4, 74), (-10, 83), (-9, 71), (-9, 67), (-1, 61), (-8, 66),
    (-14, 66), (0, 59), (2, 59), (21, -13), (33, -14), (39, -7), (46, -2), (51, 2),
    (60, 6), (61, 17), (55, 34), (42, 62),
];

/// Single CABAC probability context model (6-bit state + 1-bit MPS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CabacCtx {
    pub state: u8,
    pub mps: u8,
}

impl CabacCtx {
    #[inline]
    pub fn from_mn(m: i8, n: i8, slice_qp: i32) -> Self {
        let pre = (((i32::from(m) * slice_qp.clamp(0, 51)) >> 4) + i32::from(n)).clamp(1, 126);
        if pre <= 63 {
            Self { state: (63 - pre) as u8, mps: 0 }
        } else {
            Self { state: (pre - 64) as u8, mps: 1 }
        }
    }
}

/// Slice type for CABAC context initialization (§9.3.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CabacSliceType {
    I,
    P,
    B,
}

/// Initialize all 460 High-Profile CABAC contexts per ITU-T H.264 §9.3.1.1 (cabac_init_idc = 0).
pub fn init_cabac_contexts(slice_type: CabacSliceType, slice_qp: u8) -> [CabacCtx; 460] {
    let qp = i32::from(slice_qp.min(51));
    let table = match slice_type {
        CabacSliceType::I => &CABAC_INIT_I,
        CabacSliceType::P | CabacSliceType::B => &CABAC_INIT_PB0,
    };
    let mut ctx = [CabacCtx { state: 0, mps: 0 }; 460];
    for (slot, &(m, n)) in ctx.iter_mut().zip(table.iter()) {
        *slot = CabacCtx::from_mn(m, n, qp);
    }
    ctx
}

/// ITU-T H.264 §9.3.4 CABAC Arithmetic Encoder.
#[derive(Debug, Clone)]
pub struct CabacEncoder {
    low: u32,
    range: u32,
    first_bit_flag: bool,
    bits_outstanding: u32,
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

impl Default for CabacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CabacEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            range: 510,
            first_bit_flag: true,
            bits_outstanding: 0,
            out: Vec::with_capacity(1024),
            cur_byte: 0,
            cur_bits: 0,
        }
    }

    #[inline]
    fn write_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.write_raw_bit(bit);
        }
        let inv = 1 - bit;
        while self.bits_outstanding > 0 {
            self.write_raw_bit(inv);
            self.bits_outstanding -= 1;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    #[inline]
    pub fn encode_decision(&mut self, ctx: &mut CabacCtx, bin_val: u8) {
        let q_range_idx = ((self.range >> 6) & 3) as usize;
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(ctx.state)][q_range_idx]);
        self.range -= range_lps;
        if bin_val != ctx.mps {
            self.low += self.range;
            self.range = range_lps;
            if ctx.state == 0 {
                ctx.mps = 1 - ctx.mps;
            }
            ctx.state = TRANS_IDX_LPS[usize::from(ctx.state)];
        } else {
            ctx.state = TRANS_IDX_MPS[usize::from(ctx.state)];
        }
        self.renorm();
    }

    #[inline]
    pub fn encode_bypass(&mut self, bin_val: u8) {
        self.low <<= 1;
        if bin_val != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.bits_outstanding += 1;
        }
    }

    #[inline]
    pub fn encode_terminate(&mut self, bin_val: u8) {
        self.range -= 2;
        if bin_val != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1);
            while self.cur_bits != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.out
    }

    #[inline]
    pub fn bit_count(&self) -> usize {
        self.out.len() * 8 + usize::from(self.cur_bits) + self.bits_outstanding as usize
    }

    #[inline]
    pub fn encode_eg_bypass(&mut self, mut val: u32, mut k: u32) {
        loop {
            let threshold = 1u32 << k;
            if val >= threshold {
                self.encode_bypass(1);
                val -= threshold;
                k += 1;
            } else {
                self.encode_bypass(0);
                while k > 0 {
                    k -= 1;
                    self.encode_bypass(((val >> k) & 1) as u8);
                }
                break;
            }
        }
    }

    pub fn encode_mb_skip_flag(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        slice_type: CabacSliceType,
        left_not_skip: bool,
        top_not_skip: bool,
        skip: bool,
    ) {
        let inc = usize::from(left_not_skip) + usize::from(top_not_skip);
        let base = mb_skip_flag_offset(slice_type);
        self.encode_decision(&mut ctx[base + inc], u8::from(skip));
    }

    pub fn encode_mb_type_i_4x4(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_not_i4x4: bool,
        top_not_i4x4: bool,
    ) {
        let inc = usize::from(left_not_i4x4) + usize::from(top_not_i4x4);
        self.encode_decision(&mut ctx[3 + inc], 0);
    }

    pub fn encode_mb_type_i_16x16(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_not_i4x4: bool,
        top_not_i4x4: bool,
        pred_mode: u8,
        cbp_luma_nz: bool,
        cbp_chroma: u8,
    ) {
        let inc = usize::from(left_not_i4x4) + usize::from(top_not_i4x4);
        self.encode_decision(&mut ctx[3 + inc], 1);
        self.encode_terminate(0);
        self.encode_decision(&mut ctx[6], u8::from(cbp_luma_nz));
        match cbp_chroma {
            0 => self.encode_decision(&mut ctx[7], 0),
            1 => {
                self.encode_decision(&mut ctx[7], 1);
                self.encode_decision(&mut ctx[8], 0);
            }
            _ => {
                self.encode_decision(&mut ctx[7], 1);
                self.encode_decision(&mut ctx[8], 1);
            }
        }
        self.encode_decision(&mut ctx[9], (pred_mode >> 1) & 1);
        self.encode_decision(&mut ctx[10], pred_mode & 1);
    }

    pub fn encode_mb_type_p_16x16(&mut self, ctx: &mut [CabacCtx; 460]) {
        self.encode_decision(&mut ctx[14], 0);
        self.encode_decision(&mut ctx[15], 0);
        self.encode_decision(&mut ctx[16], 0);
    }

    /// P-slice sub-macroblock type (8x8, 8x4, 4x8, or 4x4).
    pub fn encode_sub_mb_type_p(&mut self, ctx: &mut [CabacCtx; 460], kind: u8) {
        self.encode_decision(&mut ctx[21], u8::from(kind == 0));
        if kind != 0 {
            self.encode_decision(&mut ctx[22], u8::from(kind >= 2));
            if kind >= 2 {
                self.encode_decision(&mut ctx[23], u8::from(kind == 2));
            }
        }
    }

    /// Code the type of a macroblock in a B picture.
    ///
    /// ITU-T H.264 Table 9-37 gives the two macroblock types that take a
    /// single reference list the bin strings "1 0 0" for the first list and
    /// "1 0 1" for the second one.
    pub fn encode_mb_type_b(&mut self, ctx: &mut [CabacCtx; 460], inc: usize, list: u8) {
        self.encode_decision(&mut ctx[27 + inc], 1);
        self.encode_decision(&mut ctx[30], 0);
        self.encode_decision(&mut ctx[32], u8::from(list == 1));
    }

    pub fn encode_mb_type_p_intra_4x4(&mut self, ctx: &mut [CabacCtx; 460]) {
        self.encode_decision(&mut ctx[14], 1);
        self.encode_decision(&mut ctx[17], 0);
    }

    pub fn encode_mb_type_p_intra_16x16(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        pred_mode: u8,
        cbp_luma_nz: bool,
        cbp_chroma: u8,
    ) {
        self.encode_decision(&mut ctx[14], 1);
        self.encode_decision(&mut ctx[17], 1);
        self.encode_terminate(0);
        self.encode_decision(&mut ctx[18], u8::from(cbp_luma_nz));
        match cbp_chroma {
            0 => self.encode_decision(&mut ctx[19], 0),
            1 => {
                self.encode_decision(&mut ctx[19], 1);
                self.encode_decision(&mut ctx[19], 0);
            }
            _ => {
                self.encode_decision(&mut ctx[19], 1);
                self.encode_decision(&mut ctx[19], 1);
            }
        }
        self.encode_decision(&mut ctx[20], (pred_mode >> 1) & 1);
        self.encode_decision(&mut ctx[20], pred_mode & 1);
    }

    pub fn encode_intra_chroma_pred_mode(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_nz: bool,
        top_nz: bool,
        mode: u8,
    ) {
        let inc = usize::from(left_nz) + usize::from(top_nz);
        if mode == 0 {
            self.encode_decision(&mut ctx[64 + inc], 0);
        } else {
            self.encode_decision(&mut ctx[64 + inc], 1);
            if mode == 1 {
                self.encode_decision(&mut ctx[67], 0);
            } else {
                self.encode_decision(&mut ctx[67], 1);
                self.encode_decision(&mut ctx[67], u8::from(mode >= 3));
            }
        }
    }

    /// Code an Intra_4x4 or Intra_8x8 luma prediction mode (§9.3.3.1.1.8).
    pub fn encode_intra4x4_pred_mode(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        predicted: u8,
        mode: u8,
    ) {
        self.encode_decision(&mut ctx[68], u8::from(mode == predicted));
        if mode != predicted {
            let rem = if mode < predicted { mode } else { mode - 1 };
            for shift in 0..3 {
                self.encode_decision(&mut ctx[69], (rem >> shift) & 1);
            }
        }
    }

    /// Code a motion vector difference.
    ///
    /// The two reference lists of a B picture share the contexts of the
    /// motion vector difference, so the list is not part of the coding.
    pub fn encode_mvd(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        comp: usize,
        amvd_neighbors: u32,
        mvd: i32,
    ) {
        let base = mvd_context_base(comp);
        let inc0 = if amvd_neighbors < 3 {
            0
        } else if amvd_neighbors <= 32 {
            1
        } else {
            2
        };
        let abs_v = mvd.unsigned_abs();
        if abs_v == 0 {
            self.encode_decision(&mut ctx[base + inc0], 0);
            return;
        }
        let prefix = abs_v.min(9);
        for b in 0..prefix {
            let cidx = match b {
                0 => base + inc0,
                1 => base + 3,
                2 => base + 4,
                3 => base + 5,
                _ => base + 6,
            };
            self.encode_decision(&mut ctx[cidx], 1);
        }
        if abs_v < 9 {
            let cidx = match prefix {
                1 => base + 3,
                2 => base + 4,
                3 => base + 5,
                _ => base + 6,
            };
            self.encode_decision(&mut ctx[cidx], 0);
        } else {
            self.encode_eg_bypass(abs_v - 9, 3);
        }
        self.encode_bypass(u8::from(mvd < 0));
    }

    pub fn encode_cbp(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        cbp_luma: u8,
        cbp_chroma: u8,
        cond_luma: [(u8, u8); 4],
        cond_chroma_a: u8,
        cond_chroma_b: u8,
    ) {
        for i in 0..4 {
            let (ca, cb) = cond_luma[i];
            let cidx = 73 + usize::from(ca) + 2 * usize::from(cb);
            self.encode_decision(&mut ctx[cidx], (cbp_luma >> i) & 1);
        }
        let ca0 = u8::from(cond_chroma_a > 0);
        let cb0 = u8::from(cond_chroma_b > 0);
        if cbp_chroma == 0 {
            self.encode_decision(&mut ctx[77 + usize::from(ca0) + 2 * usize::from(cb0)], 0);
        } else {
            self.encode_decision(&mut ctx[77 + usize::from(ca0) + 2 * usize::from(cb0)], 1);
            let ca1 = u8::from(cond_chroma_a == 2);
            let cb1 = u8::from(cond_chroma_b == 2);
            self.encode_decision(
                &mut ctx[81 + usize::from(ca1) + 2 * usize::from(cb1)],
                u8::from(cbp_chroma == 2),
            );
        }
    }

    pub fn encode_mb_qp_delta(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        prev_nz: bool,
        dq: i32,
    ) {
        let mapped = if dq > 0 {
            (2 * dq - 1) as u32
        } else {
            (-2 * dq) as u32
        };
        if mapped == 0 {
            self.encode_decision(&mut ctx[60 + usize::from(prev_nz)], 0);
            return;
        }
        for i in 0..mapped {
            let cidx = if i == 0 {
                60 + usize::from(prev_nz)
            } else if i == 1 {
                62
            } else {
                63
            };
            self.encode_decision(&mut ctx[cidx], 1);
        }
        let term_ctx = if mapped == 1 { 62 } else { 63 };
        self.encode_decision(&mut ctx[term_ctx], 0);
    }


    /// ITU-T H.264 §9.3.3.1.1.6: encode ref_idx_l0 (for num_ref_idx_l0_active_minus1 == 1, single bin 0 or 1).
    pub fn encode_ref_idx_l0(&mut self, ctx: &mut [CabacCtx; 460], left_nz: bool, top_nz: bool, ref_idx: u8) {
        let inc = usize::from(left_nz) + 2 * usize::from(top_nz);
        if ref_idx == 0 {
            self.encode_decision(&mut ctx[54 + inc], 0);
        } else {
            self.encode_decision(&mut ctx[54 + inc], 1);
            self.encode_decision(&mut ctx[58], 0);
        }
    }

    pub fn encode_transform_size_8x8_flag(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_8x8: bool,
        top_8x8: bool,
        flag: bool,
    ) {
        let inc = usize::from(left_8x8) + usize::from(top_8x8);
        self.encode_decision(&mut ctx[399 + inc], u8::from(flag));
    }

    pub fn encode_residual_block(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        cat: usize,
        coeffs: &[i32],
        cond_a: u8,
        cond_b: u8,
    ) -> bool {
        const CBF_OFF: [usize; 5] = [85, 89, 93, 97, 101];
        const SIG_OFF: [usize; 5] = [105, 120, 134, 149, 152];
        const LAST_OFF: [usize; 5] = [166, 181, 195, 210, 213];
        const ABS_OFF: [usize; 5] = [227, 237, 247, 257, 266];

        let mut last_idx: Option<usize> = None;
        for (i, &c) in coeffs.iter().enumerate() {
            if c != 0 {
                last_idx = Some(i);
            }
        }
        let cbf_ctx = CBF_OFF[cat] + usize::from(cond_a) + 2 * usize::from(cond_b);
        let Some(last) = last_idx else {
            self.encode_decision(&mut ctx[cbf_ctx], 0);
            return false;
        };
        self.encode_decision(&mut ctx[cbf_ctx], 1);

        let n = coeffs.len();
        let sig_base = SIG_OFF[cat];
        let last_base = LAST_OFF[cat];
        for i in 0..n - 1 {
            let nz = coeffs[i] != 0;
            self.encode_decision(&mut ctx[sig_base + i], u8::from(nz));
            if nz {
                let is_last = i == last;
                self.encode_decision(&mut ctx[last_base + i], u8::from(is_last));
                if is_last {
                    break;
                }
            }
        }

        let abs_base = ABS_OFF[cat];
        let max_gt1_inc = if cat == 3 { 3 } else { 4 };
        let mut num_gt1 = 0usize;
        let mut num_eq1 = 0usize;
        for i in (0..=last).rev() {
            let c = coeffs[i];
            if c == 0 {
                continue;
            }
            let abs_m1 = c.unsigned_abs() - 1;
            let inc1 = if num_gt1 != 0 { 0 } else { (1 + num_eq1).min(4) };
            if abs_m1 == 0 {
                self.encode_decision(&mut ctx[abs_base + inc1], 0);
                num_eq1 += 1;
            } else {
                self.encode_decision(&mut ctx[abs_base + inc1], 1);
                let inc2 = 5 + num_gt1.min(max_gt1_inc);
                let rem = abs_m1 - 1;
                let prefix = rem.min(13);
                for _ in 0..prefix {
                    self.encode_decision(&mut ctx[abs_base + inc2], 1);
                }
                if rem < 13 {
                    self.encode_decision(&mut ctx[abs_base + inc2], 0);
                } else {
                    self.encode_eg_bypass(rem - 13, 0);
                }
                num_gt1 += 1;
            }
            self.encode_bypass(u8::from(c < 0));
        }
        true
    }
}

/// ITU-T H.264 §9.3.3.2 CABAC Arithmetic Decoder.
#[derive(Debug, Clone)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    range: u32,
    offset: u32,
}

impl<'a> CabacDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            bit_pos: 0,
            range: 510,
            offset: 0,
        };
        for _ in 0..9 {
            d.offset = (d.offset << 1) | u32::from(d.read_bit());
        }
        d
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return 0;
        }
        let bit = (self.data[byte_idx] >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        bit
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | u32::from(self.read_bit());
        }
    }

    #[inline]
    pub fn decode_decision(&mut self, ctx: &mut CabacCtx) -> u8 {
        let q_range_idx = ((self.range >> 6) & 3) as usize;
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(ctx.state)][q_range_idx]);
        self.range -= range_lps;
        let bin_val = if self.offset >= self.range {
            let v = 1 - ctx.mps;
            self.offset -= self.range;
            self.range = range_lps;
            if ctx.state == 0 {
                ctx.mps = 1 - ctx.mps;
            }
            ctx.state = TRANS_IDX_LPS[usize::from(ctx.state)];
            v
        } else {
            let v = ctx.mps;
            ctx.state = TRANS_IDX_MPS[usize::from(ctx.state)];
            v
        };
        self.renorm();
        bin_val
    }

    #[inline]
    pub fn decode_bypass(&mut self) -> u8 {
        self.offset = (self.offset << 1) | u32::from(self.read_bit());
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    #[inline]
    pub fn decode_terminate(&mut self) -> u8 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            self.renorm();
            0
        }
    }

    #[inline]
    pub fn decode_eg_bypass(&mut self, mut k: u32) -> u32 {
        let mut val = 0u32;
        while self.decode_bypass() != 0 {
            val += 1u32 << k;
            k += 1;
        }
        let mut rem = 0u32;
        while k > 0 {
            k -= 1;
            rem = (rem << 1) | u32::from(self.decode_bypass());
        }
        val + rem
    }

    pub fn decode_mb_skip_flag(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        slice_type: CabacSliceType,
        left_not_skip: bool,
        top_not_skip: bool,
    ) -> bool {
        let inc = usize::from(left_not_skip) + usize::from(top_not_skip);
        let base = mb_skip_flag_offset(slice_type);
        self.decode_decision(&mut ctx[base + inc]) != 0
    }

    pub fn decode_mb_type_i(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_not_i4x4: bool,
        top_not_i4x4: bool,
    ) -> u32 {
        let inc = usize::from(left_not_i4x4) + usize::from(top_not_i4x4);
        if self.decode_decision(&mut ctx[3 + inc]) == 0 {
            return 0;
        }
        if self.decode_terminate() != 0 {
            return 25;
        }
        let cbp_luma = u32::from(self.decode_decision(&mut ctx[6]));
        let cbp_chroma = if self.decode_decision(&mut ctx[7]) == 0 {
            0
        } else if self.decode_decision(&mut ctx[8]) == 0 {
            1
        } else {
            2
        };
        let mode_hi = u32::from(self.decode_decision(&mut ctx[9]));
        let mode_lo = u32::from(self.decode_decision(&mut ctx[10]));
        let pred_mode = (mode_hi << 1) | mode_lo;
        1 + pred_mode + 4 * cbp_chroma + 12 * cbp_luma
    }

    pub fn decode_mb_type_p(&mut self, ctx: &mut [CabacCtx; 460]) -> Result<u32, String> {
        if self.decode_decision(&mut ctx[14]) == 0 {
            if self.decode_decision(&mut ctx[15]) == 0 {
                let b2 = self.decode_decision(&mut ctx[16]);
                return Ok(if b2 == 0 { 0 } else { 3 });
            } else {
                let b2 = self.decode_decision(&mut ctx[17]);
                return Ok(if b2 == 0 { 2 } else { 1 });
            }
        }
        if self.decode_decision(&mut ctx[17]) == 0 {
            return Ok(5);
        }
        if self.decode_terminate() != 0 {
            return Ok(30);
        }
        let cbp_luma = u32::from(self.decode_decision(&mut ctx[18]));
        let cbp_chroma = if self.decode_decision(&mut ctx[19]) == 0 {
            0
        } else if self.decode_decision(&mut ctx[19]) == 0 {
            1
        } else {
            2
        };
        let mode_hi = u32::from(self.decode_decision(&mut ctx[20]));
        let mode_lo = u32::from(self.decode_decision(&mut ctx[20]));
        let pred_mode = (mode_hi << 1) | mode_lo;
        Ok(5 + 1 + pred_mode + 4 * cbp_chroma + 12 * cbp_luma)
    }


    /// P-slice sub-macroblock type (8x8, 8x4, 4x8, or 4x4).
    pub fn decode_sub_mb_type_p(&mut self, ctx: &mut [CabacCtx; 460]) -> u8 {
        if self.decode_decision(&mut ctx[21]) != 0 {
            0
        } else if self.decode_decision(&mut ctx[22]) == 0 {
            1
        } else if self.decode_decision(&mut ctx[23]) != 0 {
            2
        } else {
            3
        }
    }

    pub fn decode_intra_chroma_pred_mode(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_nz: bool,
        top_nz: bool,
    ) -> u8 {
        let inc = usize::from(left_nz) + usize::from(top_nz);
        if self.decode_decision(&mut ctx[64 + inc]) == 0 {
            return 0;
        }
        if self.decode_decision(&mut ctx[67]) == 0 {
            return 1;
        }
        if self.decode_decision(&mut ctx[67]) == 0 {
            2
        } else {
            3
        }
    }


    /// Decode an Intra_4x4 or Intra_8x8 luma prediction mode (§9.3.3.1.1.8).
    /// The predicted mode is the lesser of the available left and upper modes.
    pub fn decode_intra4x4_pred_mode(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        predicted: u8,
    ) -> u8 {
        if self.decode_decision(&mut ctx[68]) != 0 {
            return predicted;
        }
        let mut rem = 0u8;
        for shift in 0..3 {
            rem |= self.decode_decision(&mut ctx[69]) << shift;
        }
        if rem < predicted { rem } else { rem + 1 }
    }

    /// Read a motion vector difference.
    ///
    /// The two reference lists of a B picture share the contexts of the
    /// motion vector difference, so the list is not part of the coding.
    pub fn decode_mvd(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        comp: usize,
        amvd_neighbors: u32,
    ) -> i32 {
        let base = mvd_context_base(comp);
        let inc0 = if amvd_neighbors < 3 {
            0
        } else if amvd_neighbors <= 32 {
            1
        } else {
            2
        };
        if self.decode_decision(&mut ctx[base + inc0]) == 0 {
            return 0;
        }
        let mut abs_v = 1u32;
        while abs_v < 9 {
            let cidx = match abs_v {
                1 => base + 3,
                2 => base + 4,
                3 => base + 5,
                _ => base + 6,
            };
            if self.decode_decision(&mut ctx[cidx]) == 0 {
                break;
            }
            abs_v += 1;
        }
        if abs_v == 9 {
            abs_v += self.decode_eg_bypass(3);
        }
        let sign = self.decode_bypass();
        if sign != 0 { -(abs_v as i32) } else { abs_v as i32 }
    }

    pub fn decode_cbp(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        cond_luma_fn: impl Fn(usize, u8) -> (u8, u8),
        cond_chroma_a: u8,
        cond_chroma_b: u8,
    ) -> (u8, u8) {
        let mut cbp_luma = 0u8;
        for i in 0..4 {
            let (ca, cb) = cond_luma_fn(i, cbp_luma);
            let cidx = 73 + usize::from(ca) + 2 * usize::from(cb);
            if self.decode_decision(&mut ctx[cidx]) != 0 {
                cbp_luma |= 1 << i;
            }
        }
        let ca0 = u8::from(cond_chroma_a > 0);
        let cb0 = u8::from(cond_chroma_b > 0);
        let cbp_chroma = if self.decode_decision(&mut ctx[77 + usize::from(ca0) + 2 * usize::from(cb0)]) == 0 {
            0
        } else {
            let ca1 = u8::from(cond_chroma_a == 2);
            let cb1 = u8::from(cond_chroma_b == 2);
            if self.decode_decision(&mut ctx[81 + usize::from(ca1) + 2 * usize::from(cb1)]) == 0 {
                1
            } else {
                2
            }
        };
        (cbp_luma, cbp_chroma)
    }

    pub fn decode_mb_qp_delta(&mut self, ctx: &mut [CabacCtx; 460], prev_nz: bool) -> i32 {
        if self.decode_decision(&mut ctx[60 + usize::from(prev_nz)]) == 0 {
            return 0;
        }
        let mut mapped = 1u32;
        if self.decode_decision(&mut ctx[62]) != 0 {
            mapped += 1;
            while self.decode_decision(&mut ctx[63]) != 0 {
                mapped += 1;
                if mapped > 128 {
                    break;
                }
            }
        }
        if (mapped & 1) == 1 {
            ((mapped + 1) / 2) as i32
        } else {
            -((mapped / 2) as i32)
        }
    }

    pub fn decode_residual_block(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        cat: usize,
        out: &mut [i32],
        cond_a: u8,
        cond_b: u8,
    ) -> bool {
        self.decode_residual_block_scan(ctx, cat, out, cond_a, cond_b, false)
    }

    /// Decode a 4x4/DC residual block with either frame or field CABAC contexts (ITU-T H.264 Table 9-34).
    pub fn decode_residual_block_scan(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        cat: usize,
        out: &mut [i32],
        cond_a: u8,
        cond_b: u8,
        is_field: bool,
    ) -> bool {
        const CBF_OFF: [usize; 5] = [85, 89, 93, 97, 101];
        const SIG_OFF_FRAME: [usize; 5] = [105, 120, 134, 149, 152];
        const LAST_OFF_FRAME: [usize; 5] = [166, 181, 195, 210, 213];
        const SIG_OFF_FIELD: [usize; 5] = [277, 292, 306, 321, 324];
        const LAST_OFF_FIELD: [usize; 5] = [338, 353, 367, 382, 385];
        const ABS_OFF: [usize; 5] = [227, 237, 247, 257, 266];

        for v in out.iter_mut() {
            *v = 0;
        }
        let cbf_ctx = CBF_OFF[cat] + usize::from(cond_a) + 2 * usize::from(cond_b);
        if self.decode_decision(&mut ctx[cbf_ctx]) == 0 {
            return false;
        }

        let n = out.len();
        let sig_base = if is_field { SIG_OFF_FIELD[cat] } else { SIG_OFF_FRAME[cat] };
        let last_base = if is_field { LAST_OFF_FIELD[cat] } else { LAST_OFF_FRAME[cat] };
        let mut sig_positions = [0usize; 16];
        let mut sig_count = 0usize;
        let mut found_last = false;
        for i in 0..n - 1 {
            if self.decode_decision(&mut ctx[sig_base + i]) != 0 {
                sig_positions[sig_count] = i;
                sig_count += 1;
                if self.decode_decision(&mut ctx[last_base + i]) != 0 {
                    found_last = true;
                    break;
                }
            }
        }
        if !found_last {
            sig_positions[sig_count] = n - 1;
            sig_count += 1;
        }

        let abs_base = ABS_OFF[cat];
        let max_gt1_inc = if cat == 3 { 3 } else { 4 };
        let mut num_gt1 = 0usize;
        let mut num_eq1 = 0usize;
        for k in (0..sig_count).rev() {
            let pos = sig_positions[k];
            let inc1 = if num_gt1 != 0 { 0 } else { (1 + num_eq1).min(4) };
            let abs_val = if self.decode_decision(&mut ctx[abs_base + inc1]) == 0 {
                num_eq1 += 1;
                1i32
            } else {
                let inc2 = 5 + num_gt1.min(max_gt1_inc);
                let mut rem = 0u32;
                while rem < 13 && self.decode_decision(&mut ctx[abs_base + inc2]) != 0 {
                    rem += 1;
                }
                if rem == 13 {
                    rem += self.decode_eg_bypass(0);
                }
                num_gt1 += 1;
                (rem + 2) as i32
            };
            let sign = self.decode_bypass();
            out[pos] = if sign != 0 { -abs_val } else { abs_val };
        }
        true
    }

    /// ITU-T H.264 §9.3.3.1.1.2: decode `mb_field_decoding_flag` (contexts 70..72).
    pub fn decode_mb_field_decoding_flag(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_field: bool,
        top_field: bool,
    ) -> bool {
        let inc = usize::from(left_field) + usize::from(top_field);
        self.decode_decision(&mut ctx[70 + inc]) != 0
    }

    /// ITU-T H.264 Table 9-37: decode full B-slice `mb_type` (0..=48, including Intra 23..=48).
    pub fn decode_mb_type_b_full(&mut self, ctx: &mut [CabacCtx; 460], inc: usize) -> u32 {
        if self.decode_decision(&mut ctx[27 + inc]) == 0 {
            return 0; // B_Direct_16x16
        }
        if self.decode_decision(&mut ctx[30]) == 0 {
            return 1 + u32::from(self.decode_decision(&mut ctx[32])); // B_L0_16x16 / B_L1_16x16
        }
        if self.decode_decision(&mut ctx[31]) == 0 {
            let b3 = u32::from(self.decode_decision(&mut ctx[32]));
            let b4 = u32::from(self.decode_decision(&mut ctx[32]));
            let b5 = u32::from(self.decode_decision(&mut ctx[32]));
            return 3 + ((b3 << 2) | (b4 << 1) | b5);
        }
        if self.decode_decision(&mut ctx[32]) == 0 {
            let b4 = u32::from(self.decode_decision(&mut ctx[32]));
            let b5 = u32::from(self.decode_decision(&mut ctx[32]));
            let b6 = u32::from(self.decode_decision(&mut ctx[32]));
            return 12 + ((b4 << 2) | (b5 << 1) | b6);
        }
        if self.decode_decision(&mut ctx[32]) == 0 {
            if self.decode_decision(&mut ctx[32]) == 0 {
                return 20 + u32::from(self.decode_decision(&mut ctx[32]));
            }
            // Intra in B-slice (prefix 111101, suffix uses contexts 32..35)
            if self.decode_decision(&mut ctx[32]) == 0 {
                return 23; // I_NxN
            }
            if self.decode_terminate() != 0 {
                return 48; // I_PCM
            }
            let cbp_luma = u32::from(self.decode_decision(&mut ctx[33]));
            let cbp_chroma = if self.decode_decision(&mut ctx[34]) == 0 {
                0
            } else if self.decode_decision(&mut ctx[34]) == 0 {
                1
            } else {
                2
            };
            let mode_hi = u32::from(self.decode_decision(&mut ctx[35]));
            let mode_lo = u32::from(self.decode_decision(&mut ctx[35]));
            let pred_mode = (mode_hi << 1) | mode_lo;
            return 23 + 1 + pred_mode + 4 * cbp_chroma + 12 * cbp_luma;
        }
        if self.decode_decision(&mut ctx[32]) == 0 {
            11 // B_L1_L0_8x16
        } else {
            22 // B_8x8
        }
    }

    /// ITU-T H.264 Table 9-38: decode B-slice `sub_mb_type` (0..=12).
    pub fn decode_sub_mb_type_b(&mut self, ctx: &mut [CabacCtx; 460]) -> u8 {
        if self.decode_decision(&mut ctx[36]) == 0 {
            return 0; // B_Direct_8x8
        }
        if self.decode_decision(&mut ctx[37]) == 0 {
            return 1 + self.decode_decision(&mut ctx[39]); // B_L0_8x8 / B_L1_8x8
        }
        if self.decode_decision(&mut ctx[38]) == 0 {
            let b3 = self.decode_decision(&mut ctx[39]);
            let b4 = self.decode_decision(&mut ctx[39]);
            return 3 + ((b3 << 1) | b4);
        }
        if self.decode_decision(&mut ctx[39]) == 0 {
            let b4 = self.decode_decision(&mut ctx[39]);
            let b5 = self.decode_decision(&mut ctx[39]);
            return 7 + ((b4 << 1) | b5);
        }
        11 + self.decode_decision(&mut ctx[39])
    }

    /// ITU-T H.264 §9.3.3.1.1.6: decode full unary `ref_idx_l0` / `ref_idx_l1`.
    /// Note: CABAC uses pure unary (`U`), NOT truncated unary (`TU`), so the
    /// terminating `0` bin is always present even when `val == max_idx`.
    pub fn decode_ref_idx_unary(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_nz: bool,
        top_nz: bool,
        max_idx: u32,
    ) -> u8 {
        let inc = usize::from(left_nz) + 2 * usize::from(top_nz);
        if self.decode_decision(&mut ctx[54 + inc]) == 0 {
            return 0;
        }
        if self.decode_decision(&mut ctx[58]) == 0 {
            return 1;
        }
        let mut val = 2u32;
        while val < 63 && self.decode_decision(&mut ctx[59]) != 0 {
            val += 1;
        }
        val.min(max_idx) as u8
    }

    /// Read raw `I_PCM` sample bytes after `decode_terminate() == 1`, then re-init CABAC.
    pub fn read_pcm_bytes(&mut self, out: &mut [u8]) -> Result<(), String> {
        let byte_start = (self.bit_pos + 7) / 8;
        let byte_end = byte_start + out.len();
        if byte_end > self.data.len() {
            return Err("I_PCM macroblock truncated".to_string());
        }
        out.copy_from_slice(&self.data[byte_start..byte_end]);
        self.bit_pos = byte_end * 8;
        self.range = 510;
        self.offset = 0;
        for _ in 0..9 {
            self.offset = (self.offset << 1) | u32::from(self.read_bit());
        }
        Ok(())
    }
}

/// ITU-T H.264 Table 9-43: ctxIdxInc for significant_coeff_flag (8x8 field scan, indices 0..63).
pub const SIG_8X8_FIELD_CTX_INC: [usize; 63] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5,
    6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11,
    9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9,
    9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 14, 14, 14, 14, 14,
];


/// ITU-T H.264 Table 9-43: ctxIdxInc for significant_coeff_flag (8x8 frame scan, indices 0..63).
pub const SIG_8X8_CTX_INC: [usize; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5,
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7,
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11,
    12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12,
];

/// ITU-T H.264 Table 9-43: ctxIdxInc for last_significant_coeff_flag (8x8 frame scan, indices 0..63).
pub const LAST_8X8_CTX_INC: [usize; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

impl CabacEncoder {
    /// Encode a non-zero 8x8 residual block (ITU-T H.264 §9.3.3.1.3, cat=5, High profile).
    pub fn encode_residual_block_8x8(&mut self, ctx: &mut [CabacCtx; 460], coeffs: &[i32; 64]) {
        let mut last = 0usize;
        for (i, &c) in coeffs.iter().enumerate() {
            if c != 0 {
                last = i;
            }
        }
        for i in 0..63 {
            let nz = coeffs[i] != 0;
            self.encode_decision(&mut ctx[402 + SIG_8X8_CTX_INC[i]], u8::from(nz));
            if nz {
                let is_last = i == last;
                self.encode_decision(&mut ctx[417 + LAST_8X8_CTX_INC[i]], u8::from(is_last));
                if is_last {
                    break;
                }
            }
        }
        let abs_base = 426usize;
        let mut num_gt1 = 0usize;
        let mut num_eq1 = 0usize;
        for i in (0..=last).rev() {
            let c = coeffs[i];
            if c == 0 {
                continue;
            }
            let abs_m1 = c.unsigned_abs() - 1;
            let inc1 = if num_gt1 != 0 { 0 } else { (1 + num_eq1).min(4) };
            if abs_m1 == 0 {
                self.encode_decision(&mut ctx[abs_base + inc1], 0);
                num_eq1 += 1;
            } else {
                self.encode_decision(&mut ctx[abs_base + inc1], 1);
                let inc2 = 5 + num_gt1.min(4);
                let rem = abs_m1 - 1;
                let prefix = rem.min(13);
                for _ in 0..prefix {
                    self.encode_decision(&mut ctx[abs_base + inc2], 1);
                }
                if rem < 13 {
                    self.encode_decision(&mut ctx[abs_base + inc2], 0);
                } else {
                    self.encode_eg_bypass(rem - 13, 0);
                }
                num_gt1 += 1;
            }
            self.encode_bypass(u8::from(c < 0));
        }
    }
}

impl<'a> CabacDecoder<'a> {
    pub fn decode_transform_size_8x8_flag(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        left_8x8: bool,
        top_8x8: bool,
    ) -> bool {
        let inc = usize::from(left_8x8) + usize::from(top_8x8);
        self.decode_decision(&mut ctx[399 + inc]) != 0
    }

    pub fn decode_residual_block_8x8_scan(
        &mut self,
        ctx: &mut [CabacCtx; 460],
        out: &mut [i32; 64],
        is_field: bool,
    ) {
        *out = [0i32; 64];
        let mut sig_positions = [0usize; 64];
        let mut sig_count = 0usize;
        let mut found_last = false;
        let (sig_off, last_off, sig_inc) = if is_field {
            (436usize, 451usize, &SIG_8X8_FIELD_CTX_INC)
        } else {
            (402usize, 417usize, &SIG_8X8_CTX_INC)
        };
        for i in 0..63 {
            if self.decode_decision(&mut ctx[sig_off + sig_inc[i]]) != 0 {
                sig_positions[sig_count] = i;
                sig_count += 1;
                if self.decode_decision(&mut ctx[last_off + LAST_8X8_CTX_INC[i]]) != 0 {
                    found_last = true;
                    break;
                }
            }
        }
        if !found_last {
            sig_positions[sig_count] = 63;
            sig_count += 1;
        }
        let abs_base = 426usize;
        let mut num_gt1 = 0usize;
        let mut num_eq1 = 0usize;
        for k in (0..sig_count).rev() {
            let pos = sig_positions[k];
            let inc1 = if num_gt1 != 0 { 0 } else { (1 + num_eq1).min(4) };
            let abs_val = if self.decode_decision(&mut ctx[abs_base + inc1]) == 0 {
                num_eq1 += 1;
                1i32
            } else {
                let inc2 = 5 + num_gt1.min(4);
                let mut rem = 0u32;
                while rem < 13 && self.decode_decision(&mut ctx[abs_base + inc2]) != 0 {
                    rem += 1;
                }
                if rem == 13 {
                    rem += self.decode_eg_bypass(0);
                }
                num_gt1 += 1;
                (rem + 2) as i32
            };
            let sign = self.decode_bypass();
            out[pos] = if sign != 0 { -abs_val } else { abs_val };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intra_prediction_modes_roundtrip() {
        let mut enc = CabacEncoder::new();
        let mut ectx = init_cabac_contexts(CabacSliceType::I, 27);
        let pairs = [(2, 2), (2, 0), (2, 8), (8, 7), (0, 0), (0, 1)];
        for (predicted, mode) in pairs {
            enc.encode_intra4x4_pred_mode(&mut ectx, predicted, mode);
        }
        enc.encode_terminate(1);
        let bytes = enc.into_bytes();
        let mut dec = CabacDecoder::new(&bytes);
        let mut dctx = init_cabac_contexts(CabacSliceType::I, 27);
        for (predicted, mode) in pairs {
            assert_eq!(dec.decode_intra4x4_pred_mode(&mut dctx, predicted), mode);
        }
        assert_eq!(dec.decode_terminate(), 1);
    }

    #[test]
    fn p_sub_macroblock_types_roundtrip() {
        let mut enc = CabacEncoder::new();
        let mut ectx = init_cabac_contexts(CabacSliceType::P, 27);
        for kind in [0, 1, 2, 3, 0, 2] {
            enc.encode_sub_mb_type_p(&mut ectx, kind);
        }
        enc.encode_terminate(1);
        let bytes = enc.into_bytes();
        let mut dec = CabacDecoder::new(&bytes);
        let mut dctx = init_cabac_contexts(CabacSliceType::P, 27);
        for kind in [0, 1, 2, 3, 0, 2] {
            assert_eq!(dec.decode_sub_mb_type_p(&mut dctx), kind);
        }
        assert_eq!(dec.decode_terminate(), 1);
    }

    #[test]
    fn cabac_syntax_elements_roundtrip_all_types() {
        let mut enc = CabacEncoder::new();
        let mut ectx = init_cabac_contexts(CabacSliceType::P, 22);

        enc.encode_mb_skip_flag(&mut ectx, CabacSliceType::P, false, false, false);
        enc.encode_mb_type_p_16x16(&mut ectx);
        enc.encode_mvd(&mut ectx, 0, 5, -17);
        enc.encode_mvd(&mut ectx, 1, 0, 3);
        enc.encode_cbp(&mut ectx, 0b1011, 2, [(1, 1); 4], 0, 1);
        enc.encode_mb_qp_delta(&mut ectx, false, -3);
        let blk = [18, -5, 0, 2, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -20];
        assert!(enc.encode_residual_block(&mut ectx, 2, &blk, 0, 1));
        let cdc = [4, -1, 0, 1];
        assert!(enc.encode_residual_block(&mut ectx, 3, &cdc, 0, 0));
        enc.encode_terminate(0);
        enc.encode_mb_skip_flag(&mut ectx, CabacSliceType::P, true, false, true);
        enc.encode_terminate(1);

        let bytes = enc.into_bytes();
        let mut dec = CabacDecoder::new(&bytes);
        let mut dctx = init_cabac_contexts(CabacSliceType::P, 22);

        assert!(!dec.decode_mb_skip_flag(&mut dctx, CabacSliceType::P, false, false));
        assert_eq!(dec.decode_mb_type_p(&mut dctx).unwrap(), 0);
        assert_eq!(dec.decode_mvd(&mut dctx, 0, 5), -17);
        assert_eq!(dec.decode_mvd(&mut dctx, 1, 0), 3);
        assert_eq!(dec.decode_cbp(&mut dctx, |_, _| (1, 1), 0, 1), (0b1011, 2));
        assert_eq!(dec.decode_mb_qp_delta(&mut dctx, false), -3);
        let mut out_blk = [0i32; 16];
        assert!(dec.decode_residual_block(&mut dctx, 2, &mut out_blk, 0, 1));
        assert_eq!(out_blk, blk);
        let mut out_cdc = [0i32; 4];
        assert!(dec.decode_residual_block(&mut dctx, 3, &mut out_cdc, 0, 0));
        assert_eq!(out_cdc, cdc);
        assert_eq!(dec.decode_terminate(), 0);
        assert!(dec.decode_mb_skip_flag(&mut dctx, CabacSliceType::P, true, false));
        assert_eq!(dec.decode_terminate(), 1);
    }

    /// ITU-T H.264 Table 9-11 gives the skip flag of a B slice the contexts 24
    /// to 26, not the contexts 11 to 13 of the other slice types. A stream
    /// that codes the B slice with the wrong contexts still decodes inside the
    /// engine, because the encoder and the decoder share the mistake, but it
    /// is not the bitstream the standard describes.
    #[test]
    fn cabac_skip_flag_uses_the_b_slice_contexts() {
        assert_eq!(mb_skip_flag_offset(CabacSliceType::I), 11);
        assert_eq!(mb_skip_flag_offset(CabacSliceType::P), 11);
        assert_eq!(mb_skip_flag_offset(CabacSliceType::B), 24);

        let mut enc = CabacEncoder::new();
        let mut ectx = init_cabac_contexts(CabacSliceType::B, 22);
        enc.encode_mb_skip_flag(&mut ectx, CabacSliceType::B, false, false, false);
        enc.encode_terminate(1);
        let b_bytes = enc.into_bytes();

        let mut enc = CabacEncoder::new();
        let mut ectx = init_cabac_contexts(CabacSliceType::B, 22);
        enc.encode_mb_skip_flag(&mut ectx, CabacSliceType::P, false, false, false);
        enc.encode_terminate(1);
        let p_bytes = enc.into_bytes();

        // The two context ranges give different bits, so the choice reaches
        // the stream.
        assert_ne!(b_bytes, p_bytes);

        let mut dec = CabacDecoder::new(&b_bytes);
        let mut dctx = init_cabac_contexts(CabacSliceType::B, 22);
        assert!(!dec.decode_mb_skip_flag(&mut dctx, CabacSliceType::B, false, false));
    }
}
