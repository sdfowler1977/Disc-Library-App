//! In-house Rust encoders and decoders for BC4, BC5, BC6H, and BC7 DDS block
//! compression formats, plus IEEE 754 binary16 half-float conversion helpers.
//!
//! Every bit layout, partition table, anchor table, weight table, and
//! unquantization formula follows the Direct3D 11 / Khronos Data Format
//! Specification with zero external runtime dependencies.

/// 2-bit interpolation weights (BC7 modes 2, 3, 4, 5, 7).
const WEIGHTS_2: [i32; 4] = [0, 21, 43, 64];

/// 3-bit interpolation weights (BC6H 2-subset modes; BC7 modes 0, 1, 4).
const WEIGHTS_3: [i32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];

/// 4-bit interpolation weights (BC6H 1-subset modes; BC7 mode 6).
const WEIGHTS_4: [i32; 16] = [
    0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64,
];

/// Standard 64 two-subset partition patterns (BC7 uses all 64; BC6H uses 0..32).
#[rustfmt::skip]
const PARTITION_TABLE_2: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1], [0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1],
    [0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1], [0,0,0,1,0,0,1,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,1,0,1,1,1,1,1,1,1],
    [0,0,0,1,0,0,1,1,0,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,1,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1],
    [0,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],
    [0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    [0,0,0,0,1,0,0,0,1,1,1,0,1,1,1,1], [0,1,1,1,0,0,0,1,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,1,0,0,0,1,1,1,0], [0,1,1,1,0,0,1,1,0,0,0,1,0,0,0,0],
    [0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0], [0,0,0,0,1,0,0,0,1,1,0,0,1,1,1,0],
    [0,0,0,0,0,0,0,0,1,0,0,0,1,1,0,0], [0,1,1,1,0,0,1,1,0,0,1,1,0,0,0,1],
    [0,0,1,1,0,0,0,1,0,0,0,1,0,0,0,0], [0,0,0,0,1,0,0,0,1,0,0,0,1,1,0,0],
    [0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0], [0,0,1,1,0,1,1,0,0,1,1,0,1,1,0,0],
    [0,0,0,1,0,1,1,1,1,1,1,0,1,0,0,0], [0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0],
    [0,1,1,1,0,0,0,1,1,0,0,0,1,1,1,0], [0,0,1,1,1,0,0,1,1,0,0,1,1,1,0,0],
    [0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1], [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],
    [0,1,0,1,1,0,1,0,0,1,0,1,1,0,1,0], [0,0,1,1,0,0,1,1,1,1,0,0,1,1,0,0],
    [0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0], [0,1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],
    [0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1], [0,1,0,1,1,0,1,0,1,0,1,0,0,1,0,1],
    [0,1,1,1,0,0,1,1,1,1,0,0,1,1,1,0], [0,0,0,1,0,0,1,1,1,1,0,0,1,0,0,0],
    [0,0,1,1,0,0,1,0,0,1,0,0,1,1,0,0], [0,0,1,1,1,0,1,1,1,1,0,1,1,1,0,0],
    [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0], [0,0,1,1,1,1,0,0,1,1,0,0,0,0,1,1],
    [0,1,1,0,0,1,1,0,1,0,0,1,1,0,0,1], [0,0,0,0,0,1,1,0,0,1,1,0,0,0,0,0],
    [0,1,0,0,1,1,1,0,0,1,0,0,0,0,0,0], [0,0,1,0,0,1,1,1,0,0,1,0,0,0,0,0],
    [0,0,0,0,0,0,1,0,0,1,1,1,0,0,1,0], [0,0,0,0,0,1,0,0,1,1,1,0,0,1,0,0],
    [0,1,1,0,1,1,0,0,1,0,0,1,0,0,1,1], [0,0,1,1,0,1,1,0,1,1,0,0,1,0,0,1],
    [0,1,1,0,0,0,1,1,1,0,0,1,1,1,0,0], [0,0,1,1,1,0,0,1,1,1,0,0,0,1,1,0],
    [0,1,1,0,1,1,0,0,1,1,0,0,1,0,0,1], [0,1,1,0,0,0,1,1,0,0,1,1,1,0,0,1],
    [0,1,1,1,1,1,1,0,1,0,0,0,0,0,0,1], [0,0,0,1,1,0,0,0,1,1,1,0,0,1,1,1],
    [0,0,0,0,1,1,1,1,0,0,1,1,0,0,1,1], [0,0,1,1,0,0,1,1,1,1,1,1,0,0,0,0],
    [0,0,1,0,0,0,1,0,1,1,1,0,1,1,1,0], [0,1,0,0,0,1,0,0,0,1,1,1,0,1,1,1],
];

/// Standard 64 three-subset partition patterns (BC7 modes 0 and 2).
#[rustfmt::skip]
const PARTITION_TABLE_3: [[u8; 16]; 64] = [
    [0,0,1,1,0,0,1,1,0,2,2,1,2,2,2,2], [0,0,0,1,0,0,1,1,2,2,1,1,2,2,2,1],
    [0,0,0,0,2,0,0,1,2,2,1,1,2,2,1,1], [0,2,2,2,0,0,2,2,0,0,1,1,0,1,1,1],
    [0,0,0,0,0,0,0,0,1,1,2,2,1,1,2,2], [0,0,1,1,0,0,1,1,0,0,2,2,0,0,2,2],
    [0,0,2,2,0,0,2,2,1,1,1,1,1,1,1,1], [0,0,1,1,0,0,1,1,2,2,1,1,2,2,1,1],
    [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2], [0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2],
    [0,0,0,0,1,1,1,1,2,2,2,2,2,2,2,2], [0,0,1,2,0,0,1,2,0,0,1,2,0,0,1,2],
    [0,1,1,2,0,1,1,2,0,1,1,2,0,1,1,2], [0,1,2,2,0,1,2,2,0,1,2,2,0,1,2,2],
    [0,0,1,1,0,1,1,2,1,1,2,2,1,2,2,2], [0,0,1,1,2,0,0,1,2,2,0,0,2,2,2,0],
    [0,0,0,1,0,0,1,1,0,1,1,2,1,1,2,2], [0,1,1,1,0,0,1,1,2,0,0,1,2,2,0,0],
    [0,0,0,0,1,1,2,2,1,1,2,2,1,1,2,2], [0,0,2,2,0,0,2,2,0,0,2,2,1,1,1,1],
    [0,1,1,1,0,1,1,1,0,2,2,2,0,2,2,2], [0,0,0,1,0,0,0,1,2,2,2,1,2,2,2,1],
    [0,0,0,0,0,0,1,1,0,1,2,2,0,1,2,2], [0,0,0,0,1,1,0,0,2,2,1,0,2,2,1,0],
    [0,1,2,2,0,1,2,2,0,0,1,1,0,0,0,0], [0,0,1,2,0,0,1,2,1,1,2,2,2,2,2,2],
    [0,1,1,0,1,2,2,1,1,2,2,1,0,1,1,0], [0,0,0,0,0,1,1,0,1,2,2,1,1,2,2,1],
    [0,0,2,2,1,1,0,2,1,1,0,2,0,0,2,2], [0,1,1,0,0,1,1,0,2,0,0,2,2,2,2,2],
    [0,0,1,1,0,1,2,2,0,1,2,2,0,0,1,1], [0,0,0,0,2,0,0,0,2,2,1,1,2,2,2,1],
    [0,0,0,0,0,0,0,2,1,1,2,2,1,2,2,2], [0,2,2,2,0,0,2,2,0,0,1,2,0,0,1,1],
    [0,0,1,1,0,0,1,2,0,0,2,2,0,2,2,2], [0,1,2,0,0,1,2,0,0,1,2,0,0,1,2,0],
    [0,0,0,0,1,1,1,1,2,2,2,2,0,0,0,0], [0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0],
    [0,1,2,0,2,0,1,2,1,2,0,1,0,1,2,0], [0,0,1,1,2,2,0,0,1,1,2,2,0,0,1,1],
    [0,0,1,1,1,1,2,2,2,2,0,0,0,0,1,1], [0,1,0,1,0,1,0,1,2,2,2,2,2,2,2,2],
    [0,0,0,0,0,0,0,0,2,1,2,1,2,1,2,1], [0,0,2,2,1,1,2,2,0,0,2,2,1,1,2,2],
    [0,0,2,2,0,0,1,1,0,0,2,2,0,0,1,1], [0,2,2,0,1,2,2,1,0,2,2,0,1,2,2,1],
    [0,1,0,1,2,2,2,2,2,2,2,2,0,1,0,1], [0,0,0,0,2,1,2,1,2,1,2,1,2,1,2,1],
    [0,1,0,1,0,1,0,1,0,1,0,1,2,2,2,2], [0,2,2,2,0,1,1,1,0,2,2,2,0,1,1,1],
    [0,0,0,2,1,1,1,2,0,0,0,2,1,1,1,2], [0,0,0,0,2,1,1,2,2,1,1,2,2,1,1,2],
    [0,2,2,2,0,1,1,1,0,1,1,1,0,2,2,2], [0,0,0,2,1,1,1,2,1,1,1,2,0,0,0,2],
    [0,1,1,0,0,1,1,0,0,1,1,0,2,2,2,2], [0,0,0,0,0,0,0,0,2,1,1,2,2,1,1,2],
    [0,1,1,0,0,1,1,0,2,2,2,2,2,2,2,2], [0,0,2,2,0,0,1,1,0,0,1,1,0,0,2,2],
    [0,0,2,2,1,1,2,2,1,1,2,2,0,0,2,2], [0,0,0,0,0,0,0,0,0,0,0,0,2,1,1,2],
    [0,0,0,2,0,0,0,1,0,0,0,2,0,0,0,1], [0,2,2,2,1,2,2,2,0,2,2,2,1,2,2,2],
    [0,1,0,1,2,2,2,2,2,2,2,2,2,2,2,2], [0,1,1,1,2,0,1,1,2,2,0,1,2,2,2,0],
];

/// Anchor index for subset 1 in two-subset partitions (BC6H uses 0..32; BC7 uses 0..64).
#[rustfmt::skip]
const ANCHOR_2: [usize; 64] = [
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15, 2, 8, 2, 2, 8, 8,15, 2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15, 2, 8, 2, 2, 2,15,15, 6,
     6, 2, 6, 8,15,15, 2, 2,15,15,15,15,15, 2, 2,15,
];

/// Anchor index for subset 1 in three-subset partitions (BC7 modes 0 and 2).
#[rustfmt::skip]
const ANCHOR_3_1: [usize; 64] = [
     3, 3,15,15, 8, 3,15,15, 8, 8, 6, 6, 6, 5, 3, 3,
     3, 3, 8,15, 3, 3, 6,10, 5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15,15, 3,15, 5,15,15,15,15,
     3,15, 5, 5, 5, 8, 5,10, 5,10, 8,13,15,12, 3, 3,
];

/// Anchor index for subset 2 in three-subset partitions (BC7 modes 0 and 2).
#[rustfmt::skip]
const ANCHOR_3_2: [usize; 64] = [
    15, 8, 8, 3,15,15, 3, 8,15,15,15,15,15,15,15, 8,
    15, 8,15, 3,15, 8,15, 8, 3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10, 6,15, 8,15, 3, 6, 6, 8,
    15, 3,15,15,15,15,15,15,15,15,15,15, 3,15,15, 8,
];

// ---------------------------------------------------------------------------
// IEEE 754 binary16 (half-float) conversions.
// ---------------------------------------------------------------------------

/// Convert IEEE 754 binary32 (`f32`) to binary16 (`u16` bits).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Infinity or NaN.
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> infinity.
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow to signed zero.
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half-float.
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let mut sub = (full_mant >> shift) as u16;
        let half_bit = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub = sub.saturating_add(1);
        }
        return sign | sub;
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let mut half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        half_mant += 1;
        if half_mant == 0x0400 {
            let bumped = half_exp + 0x0400;
            return sign | bumped.min(0x7C00);
        }
    }
    sign | half_exp | half_mant
}

/// Convert IEEE 754 binary16 (`u16` bits) to binary32 (`f32`).
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = (u32::from(half & 0x8000)) << 16;
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal.
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Convert a 16-bit unsigned normalized sample (`0..=65535`) to binary16 (`0.0..=1.0`).
#[inline]
pub fn u16_unorm_to_f16(sample: u16) -> u16 {
    f32_to_f16(f32::from(sample) / 65_535.0)
}

/// Convert binary16 (`u16` bits) to a 16-bit unsigned normalized sample (`0..=65535`).
#[inline]
pub fn f16_to_u16_unorm(half: u16) -> u16 {
    let f = f16_to_f32(half);
    if !f.is_finite() || f <= 0.0 {
        0
    } else if f >= 1.0 {
        65_535
    } else {
        (f * 65_535.0 + 0.5) as u16
    }
}

/// Convert a 32-bit float to a 16-bit unsigned normalized sample (`0..=65535`).
#[inline]
pub fn f32_to_u16_unorm(value: f32) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= 1.0 {
        65_535
    } else {
        (value * 65_535.0 + 0.5) as u16
    }
}

// ---------------------------------------------------------------------------
// Bit-level helpers over 128-bit blocks.
// ---------------------------------------------------------------------------

#[inline]
fn get_bits(block: &[u8], start: usize, count: usize) -> u32 {
    if count == 0 {
        return 0;
    }
    let mut value = 0u32;
    for i in 0..count {
        let pos = start + i;
        let bit = (block[pos >> 3] >> (pos & 7)) & 1;
        value |= u32::from(bit) << i;
    }
    value
}

#[inline]
fn set_bits(block: &mut [u8; 16], start: usize, count: usize, value: u32) {
    for i in 0..count {
        let pos = start + i;
        if ((value >> i) & 1) != 0 {
            block[pos >> 3] |= 1u8 << (pos & 7);
        }
    }
}

#[inline]
fn sign_extend(value: i32, bits: usize) -> i32 {
    let shift = 32 - bits;
    (value << shift) >> shift
}

#[inline]
fn interpolate(e0: i32, e1: i32, weight: i32) -> i32 {
    ((64 - weight) * e0 + weight * e1 + 32) >> 6
}

// ---------------------------------------------------------------------------
// BC4 & BC5 (UNORM encode/decode, SNORM decode).
// ---------------------------------------------------------------------------

/// The 8-entry BC4/BC3 unsigned palette for endpoints `(e0, e1)`.
pub fn bc4_unorm_palette(e0: u8, e1: u8) -> [u8; 8] {
    let a0 = u32::from(e0);
    let a1 = u32::from(e1);
    let mut p = [0u8; 8];
    p[0] = e0;
    p[1] = e1;
    if e0 > e1 {
        p[2] = ((6 * a0 + a1) / 7) as u8;
        p[3] = ((5 * a0 + 2 * a1) / 7) as u8;
        p[4] = ((4 * a0 + 3 * a1) / 7) as u8;
        p[5] = ((3 * a0 + 4 * a1) / 7) as u8;
        p[6] = ((2 * a0 + 5 * a1) / 7) as u8;
        p[7] = ((a0 + 6 * a1) / 7) as u8;
    } else {
        p[2] = ((4 * a0 + a1) / 5) as u8;
        p[3] = ((3 * a0 + 2 * a1) / 5) as u8;
        p[4] = ((2 * a0 + 3 * a1) / 5) as u8;
        p[5] = ((a0 + 4 * a1) / 5) as u8;
        p[6] = 0;
        p[7] = 255;
    }
    p
}

/// The 8-entry BC4 signed palette for endpoints `(e0, e1)`.
fn bc4_snorm_palette(raw0: i8, raw1: i8) -> [i8; 8] {
    let e0 = if raw0 == -128 { -127 } else { raw0 };
    let e1 = if raw1 == -128 { -127 } else { raw1 };
    let a0 = i32::from(e0);
    let a1 = i32::from(e1);
    let mut p = [0i8; 8];
    p[0] = e0;
    p[1] = e1;
    if e0 > e1 {
        p[2] = ((6 * a0 + a1) / 7) as i8;
        p[3] = ((5 * a0 + 2 * a1) / 7) as i8;
        p[4] = ((4 * a0 + 3 * a1) / 7) as i8;
        p[5] = ((3 * a0 + 4 * a1) / 7) as i8;
        p[6] = ((2 * a0 + 5 * a1) / 7) as i8;
        p[7] = ((a0 + 6 * a1) / 7) as i8;
    } else {
        p[2] = ((4 * a0 + a1) / 5) as i8;
        p[3] = ((3 * a0 + 2 * a1) / 5) as i8;
        p[4] = ((2 * a0 + 3 * a1) / 5) as i8;
        p[5] = ((a0 + 4 * a1) / 5) as i8;
        p[6] = -127;
        p[7] = 127;
    }
    p
}

fn eval_bc4_candidate(values: &[u8; 16], e0: u8, e1: u8) -> ([u8; 8], u64) {
    let palette = bc4_unorm_palette(e0, e1);
    let mut selectors = 0u64;
    let mut total_err = 0u64;
    for (index, &v) in values.iter().enumerate() {
        let mut best_idx = 0u64;
        let mut best_err = u32::MAX;
        for (slot, &cand) in palette.iter().enumerate() {
            let diff = i32::from(v) - i32::from(cand);
            let err = (diff * diff) as u32;
            if err < best_err {
                best_err = err;
                best_idx = slot as u64;
            }
        }
        selectors |= best_idx << (3 * index);
        total_err += u64::from(best_err);
    }
    let mut out = [0u8; 8];
    out[0] = e0;
    out[1] = e1;
    out[2..8].copy_from_slice(&selectors.to_le_bytes()[0..6]);
    (out, total_err)
}

/// Encode 16 single-channel 8-bit values into an 8-byte BC4 UNORM block.
pub fn encode_bc4_unorm_block(values: &[u8; 16]) -> [u8; 8] {
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    let mut min_inner = 255u8;
    let mut max_inner = 0u8;
    let mut has_extreme = false;
    for &v in values {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        if v == 0 || v == 255 {
            has_extreme = true;
        } else {
            min_inner = min_inner.min(v);
            max_inner = max_inner.max(v);
        }
    }
    let (mut best_block, mut best_err) = eval_bc4_candidate(values, max_v, min_v);
    if best_err == 0 {
        return best_block;
    }
    if has_extreme && min_inner <= max_inner {
        let (cand, err) = eval_bc4_candidate(values, min_inner, max_inner);
        if err < best_err {
            best_block = cand;
            best_err = err;
        }
    }
    let _ = best_err;
    best_block
}

/// Decode an 8-byte BC4 UNORM block into 16 8-bit samples.
pub fn decode_bc4_unorm_block(bytes: &[u8]) -> [u8; 16] {
    let palette = bc4_unorm_palette(bytes[0], bytes[1]);
    let mut selectors = 0u64;
    for i in 0..6 {
        selectors |= u64::from(bytes[2 + i]) << (8 * i);
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = palette[((selectors >> (3 * i)) & 7) as usize];
    }
    out
}

/// Decode an 8-byte BC4 SNORM block into 16 unsigned 16-bit samples mapped from `[-127, 127]` to `[0, 65535]`.
pub fn decode_bc4_snorm_block_u16(bytes: &[u8]) -> [u16; 16] {
    let palette = bc4_snorm_palette(bytes[0] as i8, bytes[1] as i8);
    let mut selectors = 0u64;
    for i in 0..6 {
        selectors |= u64::from(bytes[2 + i]) << (8 * i);
    }
    let mut out = [0u16; 16];
    for i in 0..16 {
        let s = i32::from(palette[((selectors >> (3 * i)) & 7) as usize]);
        let norm = ((s + 127) as u32 * 65_535 + 127) / 254;
        out[i] = norm.min(65_535) as u16;
    }
    out
}

/// Encode 16 RG pairs into a 16-byte BC5 UNORM block.
pub fn encode_bc5_unorm_block(red: &[u8; 16], green: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&encode_bc4_unorm_block(red));
    out[8..16].copy_from_slice(&encode_bc4_unorm_block(green));
    out
}

/// Decode a 16-byte BC5 UNORM block into `(red, green)` 8-bit arrays.
pub fn decode_bc5_unorm_block(bytes: &[u8]) -> ([u8; 16], [u8; 16]) {
    (
        decode_bc4_unorm_block(&bytes[0..8]),
        decode_bc4_unorm_block(&bytes[8..16]),
    )
}

/// Decode a 16-byte BC5 SNORM block into `(red, green)` 16-bit arrays.
pub fn decode_bc5_snorm_block_u16(bytes: &[u8]) -> ([u16; 16], [u16; 16]) {
    (
        decode_bc4_snorm_block_u16(&bytes[0..8]),
        decode_bc4_snorm_block_u16(&bytes[8..16]),
    )
}

// ---------------------------------------------------------------------------
// BC6H (UF16 & SF16 full 14-mode decoder; multi-mode UF16 encoder).
// ---------------------------------------------------------------------------

fn bc6h_unquantize(comp: i32, bits: usize, signed: bool) -> i32 {
    if !signed {
        if bits >= 15 {
            comp
        } else if comp == 0 {
            0
        } else if comp == (1 << bits) - 1 {
            0xFFFF
        } else {
            ((comp << 15) + 0x4000) >> (bits - 1)
        }
    } else if bits >= 16 {
        comp
    } else {
        let neg = comp < 0;
        let abs_c = if neg { -comp } else { comp };
        let unq = if abs_c == 0 {
            0
        } else if abs_c >= (1 << (bits - 1)) - 1 {
            0x7FFF
        } else {
            ((abs_c << 15) + 0x4000) >> (bits - 1)
        };
        if neg { -unq } else { unq }
    }
}

fn bc6h_finish_unquantize(comp: i32, signed: bool) -> u16 {
    if !signed {
        (((comp.max(0)) * 31) >> 6).min(0x7BFF) as u16
    } else if comp < 0 {
        let v = (((-comp) * 31) >> 5).min(0x7BFF) as u16;
        if v == 0 { 0 } else { v | 0x8000 }
    } else {
        ((comp * 31) >> 5).min(0x7BFF) as u16
    }
}

fn bc6h_quantize_uf16(half: u16, bits: usize) -> i32 {
    // Invert FinishUnquantize: map f16 bits [0..=0x7BFF] to [0..=0xFFFF].
    let clamped = i32::from(half.min(0x7BFF));
    let pre = ((clamped << 6) + 15) / 31;
    let pre = pre.clamp(0, 0xFFFF);
    if bits >= 15 {
        return pre.min((1 << bits) - 1);
    }
    let max_q = (1 << bits) - 1;
    let approx = ((pre * max_q) + 0x7FFF) / 0xFFFF;
    // Refine within ±1 to pick the exact quantized value whose unquantized
    // output is closest to `pre`.
    let mut best_q = approx.clamp(0, max_q);
    let mut best_err = (bc6h_unquantize(best_q, bits, false) - pre).abs();
    for delta in [-1, 1] {
        let cand = (approx + delta).clamp(0, max_q);
        let err = (bc6h_unquantize(cand, bits, false) - pre).abs();
        if err < best_err {
            best_err = err;
            best_q = cand;
        }
    }
    best_q
}

/// Decode one 16-byte BC6H block (UF16 or SF16) into 16 RGB half-float triples (`u16` bits).
pub fn decode_bc6h_block(bytes: &[u8], signed: bool) -> [[u16; 3]; 16] {
    let mode2 = bytes[0] & 0x03;
    let mode5 = bytes[0] & 0x1F;

    let mut ep = [[0i32; 3]; 4]; // [w, x, y, z][r, g, b]
    let ep_bits: usize;
    let delta_bits: [usize; 3];
    let transformed: bool;
    let two_subsets: bool;
    let mut partition = 0usize;

    let b = |start: usize, count: usize| get_bits(bytes, start, count) as i32;
    let rev = |start: usize, count: usize| -> i32 {
        let mut v = 0i32;
        for i in 0..count {
            v |= b(start + i, 1) << (count - 1 - i);
        }
        v
    };

    if mode2 == 0b00 {
        // Mode 0: 10-bit endpoints, (5,5,5) delta, 2 subsets.
        ep_bits = 10;
        delta_bits = [5, 5, 5];
        transformed = true;
        two_subsets = true;
        ep[0][0] = b(5, 10);
        ep[0][1] = b(15, 10);
        ep[0][2] = b(25, 10);
        ep[1][0] = b(35, 5);
        ep[1][1] = b(45, 5);
        ep[1][2] = b(55, 5);
        ep[2][0] = b(65, 5);
        ep[2][1] = b(41, 4) | (b(2, 1) << 4);
        ep[2][2] = b(61, 4) | (b(3, 1) << 4);
        ep[3][0] = b(71, 5);
        ep[3][1] = b(51, 4) | (b(40, 1) << 4);
        ep[3][2] = b(50, 1) | (b(60, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3) | (b(4, 1) << 4);
        partition = b(77, 5) as usize;
    } else if mode2 == 0b01 {
        // Mode 1: 7-bit endpoints, (6,6,6) delta, 2 subsets.
        ep_bits = 7;
        delta_bits = [6, 6, 6];
        transformed = true;
        two_subsets = true;
        ep[0][0] = b(5, 7);
        ep[0][1] = b(15, 7);
        ep[0][2] = b(25, 7);
        ep[1][0] = b(35, 6);
        ep[1][1] = b(45, 6);
        ep[1][2] = b(55, 6);
        ep[2][0] = b(65, 6);
        ep[2][1] = b(41, 4) | (b(24, 1) << 4) | (b(2, 1) << 5);
        ep[2][2] = b(61, 4) | (b(14, 1) << 4) | (b(22, 1) << 5);
        ep[3][0] = b(71, 6);
        ep[3][1] = b(51, 4) | (b(3, 1) << 4) | (b(4, 1) << 5);
        ep[3][2] = b(12, 1)
            | (b(13, 1) << 1)
            | (b(23, 1) << 2)
            | (b(32, 1) << 3)
            | (b(34, 1) << 4)
            | (b(33, 1) << 5);
        partition = b(77, 5) as usize;
    } else {
        match mode5 {
            0b00010 => {
                // Mode 2: 11-bit, (5,4,4), 2 subsets.
                ep_bits = 11;
                delta_bits = [5, 4, 4];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 10) | (b(40, 1) << 10);
                ep[0][1] = b(15, 10) | (b(49, 1) << 10);
                ep[0][2] = b(25, 10) | (b(59, 1) << 10);
                ep[1][0] = b(35, 5);
                ep[1][1] = b(45, 4);
                ep[1][2] = b(55, 4);
                ep[2][0] = b(65, 5);
                ep[2][1] = b(41, 4);
                ep[2][2] = b(61, 4);
                ep[3][0] = b(71, 5);
                ep[3][1] = b(51, 4);
                ep[3][2] = b(50, 1) | (b(60, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3);
                partition = b(77, 5) as usize;
            }
            0b00110 => {
                // Mode 3: 11-bit, (4,5,4), 2 subsets.
                ep_bits = 11;
                delta_bits = [4, 5, 4];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 10) | (b(39, 1) << 10);
                ep[0][1] = b(15, 10) | (b(50, 1) << 10);
                ep[0][2] = b(25, 10) | (b(59, 1) << 10);
                ep[1][0] = b(35, 4);
                ep[1][1] = b(45, 5);
                ep[1][2] = b(55, 4);
                ep[2][0] = b(65, 4);
                ep[2][1] = b(41, 4) | (b(75, 1) << 4);
                ep[2][2] = b(61, 4);
                ep[3][0] = b(71, 4);
                ep[3][1] = b(51, 4) | (b(40, 1) << 4);
                ep[3][2] = b(69, 1) | (b(60, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3);
                partition = b(77, 5) as usize;
            }
            0b01010 => {
                // Mode 4: 11-bit, (4,4,5), 2 subsets.
                ep_bits = 11;
                delta_bits = [4, 4, 5];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 10) | (b(39, 1) << 10);
                ep[0][1] = b(15, 10) | (b(49, 1) << 10);
                ep[0][2] = b(25, 10) | (b(60, 1) << 10);
                ep[1][0] = b(35, 4);
                ep[1][1] = b(45, 4);
                ep[1][2] = b(55, 5);
                ep[2][0] = b(65, 4);
                ep[2][1] = b(41, 4);
                ep[2][2] = b(61, 4) | (b(40, 1) << 4);
                ep[3][0] = b(71, 4);
                ep[3][1] = b(51, 4);
                ep[3][2] =
                    b(50, 1) | (b(69, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3) | (b(75, 1) << 4);
                partition = b(77, 5) as usize;
            }
            0b01110 => {
                // Mode 5: 9-bit, (5,5,5), 2 subsets.
                ep_bits = 9;
                delta_bits = [5, 5, 5];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 9);
                ep[0][1] = b(15, 9);
                ep[0][2] = b(25, 9);
                ep[1][0] = b(35, 5);
                ep[1][1] = b(45, 5);
                ep[1][2] = b(55, 5);
                ep[2][0] = b(65, 5);
                ep[2][1] = b(41, 4) | (b(24, 1) << 4);
                ep[2][2] = b(61, 4) | (b(14, 1) << 4);
                ep[3][0] = b(71, 5);
                ep[3][1] = b(51, 4) | (b(40, 1) << 4);
                ep[3][2] =
                    b(50, 1) | (b(60, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3) | (b(34, 1) << 4);
                partition = b(77, 5) as usize;
            }
            0b10010 => {
                // Mode 6: 8-bit, (6,5,5), 2 subsets.
                ep_bits = 8;
                delta_bits = [6, 5, 5];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 8);
                ep[0][1] = b(15, 8);
                ep[0][2] = b(25, 8);
                ep[1][0] = b(35, 6);
                ep[1][1] = b(45, 5);
                ep[1][2] = b(55, 5);
                ep[2][0] = b(65, 6);
                ep[2][1] = b(41, 4) | (b(24, 1) << 4);
                ep[2][2] = b(61, 4) | (b(14, 1) << 4);
                ep[3][0] = b(71, 6);
                ep[3][1] = b(51, 4) | (b(13, 1) << 4);
                ep[3][2] =
                    b(50, 1) | (b(60, 1) << 1) | (b(23, 1) << 2) | (b(33, 1) << 3) | (b(34, 1) << 4);
                partition = b(77, 5) as usize;
            }
            0b10110 => {
                // Mode 7: 8-bit, (5,6,5), 2 subsets.
                ep_bits = 8;
                delta_bits = [5, 6, 5];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 8);
                ep[0][1] = b(15, 8);
                ep[0][2] = b(25, 8);
                ep[1][0] = b(35, 5);
                ep[1][1] = b(45, 6);
                ep[1][2] = b(55, 5);
                ep[2][0] = b(65, 5);
                ep[2][1] = b(41, 4) | (b(24, 1) << 4) | (b(23, 1) << 5);
                ep[2][2] = b(61, 4) | (b(14, 1) << 4);
                ep[3][0] = b(71, 5);
                ep[3][1] = b(51, 4) | (b(40, 1) << 4) | (b(33, 1) << 5);
                ep[3][2] =
                    b(13, 1) | (b(60, 1) << 1) | (b(70, 1) << 2) | (b(76, 1) << 3) | (b(34, 1) << 4);
                partition = b(77, 5) as usize;
            }
            0b11010 => {
                // Mode 8: 8-bit, (5,5,6), 2 subsets.
                ep_bits = 8;
                delta_bits = [5, 5, 6];
                transformed = true;
                two_subsets = true;
                ep[0][0] = b(5, 8);
                ep[0][1] = b(15, 8);
                ep[0][2] = b(25, 8);
                ep[1][0] = b(35, 5);
                ep[1][1] = b(45, 5);
                ep[1][2] = b(55, 6);
                ep[2][0] = b(65, 5);
                ep[2][1] = b(41, 4) | (b(24, 1) << 4);
                ep[2][2] = b(61, 4) | (b(14, 1) << 4) | (b(23, 1) << 5);
                ep[3][0] = b(71, 5);
                ep[3][1] = b(51, 4) | (b(40, 1) << 4);
                ep[3][2] = b(50, 1)
                    | (b(13, 1) << 1)
                    | (b(70, 1) << 2)
                    | (b(76, 1) << 3)
                    | (b(34, 1) << 4)
                    | (b(33, 1) << 5);
                partition = b(77, 5) as usize;
            }
            0b11110 => {
                // Mode 9: 6-bit, untransformed, 2 subsets.
                ep_bits = 6;
                delta_bits = [6, 6, 6];
                transformed = false;
                two_subsets = true;
                ep[0][0] = b(5, 6);
                ep[0][1] = b(15, 6);
                ep[0][2] = b(25, 6);
                ep[1][0] = b(35, 6);
                ep[1][1] = b(45, 6);
                ep[1][2] = b(55, 6);
                ep[2][0] = b(65, 6);
                ep[2][1] = b(41, 4) | (b(24, 1) << 4) | (b(21, 1) << 5);
                ep[2][2] = b(61, 4) | (b(14, 1) << 4) | (b(22, 1) << 5);
                ep[3][0] = b(71, 6);
                ep[3][1] = b(51, 4) | (b(11, 1) << 4) | (b(31, 1) << 5);
                ep[3][2] = b(12, 1)
                    | (b(13, 1) << 1)
                    | (b(23, 1) << 2)
                    | (b(32, 1) << 3)
                    | (b(34, 1) << 4)
                    | (b(33, 1) << 5);
                partition = b(77, 5) as usize;
            }
            0b00011 => {
                // Mode 10: 10-bit, untransformed, 1 subset.
                ep_bits = 10;
                delta_bits = [10, 10, 10];
                transformed = false;
                two_subsets = false;
                ep[0][0] = b(5, 10);
                ep[0][1] = b(15, 10);
                ep[0][2] = b(25, 10);
                ep[1][0] = b(35, 10);
                ep[1][1] = b(45, 10);
                ep[1][2] = b(55, 10);
            }
            0b00111 => {
                // Mode 11: 11-bit, (9,9,9) delta, 1 subset.
                ep_bits = 11;
                delta_bits = [9, 9, 9];
                transformed = true;
                two_subsets = false;
                ep[0][0] = b(5, 10) | (b(44, 1) << 10);
                ep[0][1] = b(15, 10) | (b(54, 1) << 10);
                ep[0][2] = b(25, 10) | (b(64, 1) << 10);
                ep[1][0] = b(35, 9);
                ep[1][1] = b(45, 9);
                ep[1][2] = b(55, 9);
            }
            0b01011 => {
                // Mode 12: 12-bit, (8,8,8) delta, 1 subset.
                ep_bits = 12;
                delta_bits = [8, 8, 8];
                transformed = true;
                two_subsets = false;
                ep[0][0] = b(5, 10) | (rev(43, 2) << 10);
                ep[0][1] = b(15, 10) | (rev(53, 2) << 10);
                ep[0][2] = b(25, 10) | (rev(63, 2) << 10);
                ep[1][0] = b(35, 8);
                ep[1][1] = b(45, 8);
                ep[1][2] = b(55, 8);
            }
            0b01111 => {
                // Mode 13: 16-bit, (4,4,4) delta, 1 subset.
                ep_bits = 16;
                delta_bits = [4, 4, 4];
                transformed = true;
                two_subsets = false;
                ep[0][0] = b(5, 10) | (rev(39, 6) << 10);
                ep[0][1] = b(15, 10) | (rev(49, 6) << 10);
                ep[0][2] = b(25, 10) | (rev(59, 6) << 10);
                ep[1][0] = b(35, 4);
                ep[1][1] = b(45, 4);
                ep[1][2] = b(55, 4);
            }
            _ => {
                // Reserved mode -> all zeros per D3D11 spec.
                return [[0u16; 3]; 16];
            }
        }
    }

    let endpoint_count = if two_subsets { 4 } else { 2 };
    let mask = (1i32 << ep_bits) - 1;
    if signed {
        for ch in 0..3 {
            ep[0][ch] = sign_extend(ep[0][ch], ep_bits);
        }
    }
    if transformed {
        for slot in 1..endpoint_count {
            for ch in 0..3 {
                let d = sign_extend(ep[slot][ch], delta_bits[ch]);
                let raw = (ep[0][ch].wrapping_add(d)) & mask;
                ep[slot][ch] = if signed {
                    sign_extend(raw, ep_bits)
                } else {
                    raw
                };
            }
        }
    } else if signed {
        for slot in 1..endpoint_count {
            for ch in 0..3 {
                ep[slot][ch] = sign_extend(ep[slot][ch], ep_bits);
            }
        }
    }

    // Unquantize endpoints.
    for slot in 0..endpoint_count {
        for ch in 0..3 {
            ep[slot][ch] = bc6h_unquantize(ep[slot][ch], ep_bits, signed);
        }
    }

    // Read indices and interpolate.
    let mut out = [[0u16; 3]; 16];
    let mut bit_pos = if two_subsets { 82 } else { 65 };
    let idx_bits = if two_subsets { 3 } else { 4 };
    let anchor1 = ANCHOR_2[partition & 31];
    for i in 0..16 {
        let subset = if two_subsets {
            usize::from(PARTITION_TABLE_2[partition & 31][i])
        } else {
            0
        };
        let is_anchor = i == 0 || (two_subsets && i == anchor1);
        let bits_here = if is_anchor { idx_bits - 1 } else { idx_bits };
        let idx = get_bits(bytes, bit_pos, bits_here) as usize;
        bit_pos += bits_here;
        let w = if two_subsets {
            WEIGHTS_3[idx]
        } else {
            WEIGHTS_4[idx]
        };
        let e0 = ep[subset * 2];
        let e1 = ep[subset * 2 + 1];
        for ch in 0..3 {
            let v = interpolate(e0[ch], e1[ch], w);
            out[i][ch] = bc6h_finish_unquantize(v, signed);
        }
    }
    out
}

fn encode_bc6h_1subset_mode(
    pixels_f16: &[[u16; 3]; 16],
    pixels_f32: &[[f32; 3]; 16],
    mode_bits: u32,
    ep_bits: usize,
    delta_bits: Option<usize>,
) -> Option<([u8; 16], f64)> {
    // Pick min/max per channel in half-float bit order (monotone for non-negative f16).
    let mut min_h = [0x7BFFu16; 3];
    let mut max_h = [0u16; 3];
    for px in pixels_f16 {
        for ch in 0..3 {
            let v = px[ch].min(0x7BFF);
            min_h[ch] = min_h[ch].min(v);
            max_h[ch] = max_h[ch].max(v);
        }
    }
    let mut q0 = [0i32; 3];
    let mut q1 = [0i32; 3];
    for ch in 0..3 {
        q0[ch] = bc6h_quantize_uf16(min_h[ch], ep_bits);
        q1[ch] = bc6h_quantize_uf16(max_h[ch], ep_bits);
    }

    // Check delta fit if transformed.
    let fits_delta = |a: [i32; 3], b: [i32; 3]| -> bool {
        let Some(db) = delta_bits else {
            return true;
        };
        let lo = -(1i32 << (db - 1));
        let hi = (1i32 << (db - 1)) - 1;
        let mask = (1i32 << ep_bits) - 1;
        for ch in 0..3 {
            let diff = (b[ch] - a[ch]) & mask;
            let signed_diff = sign_extend(diff, ep_bits);
            if signed_diff < lo || signed_diff > hi {
                return false;
            }
        }
        true
    };

    if !fits_delta(q0, q1) {
        return None;
    }

    let build_palette = |a: [i32; 3], b: [i32; 3]| -> [[f32; 3]; 16] {
        let mut pal = [[0.0f32; 3]; 16];
        let u0 = [
            bc6h_unquantize(a[0], ep_bits, false),
            bc6h_unquantize(a[1], ep_bits, false),
            bc6h_unquantize(a[2], ep_bits, false),
        ];
        let u1 = [
            bc6h_unquantize(b[0], ep_bits, false),
            bc6h_unquantize(b[1], ep_bits, false),
            bc6h_unquantize(b[2], ep_bits, false),
        ];
        for (slot, &w) in WEIGHTS_4.iter().enumerate() {
            for ch in 0..3 {
                let h = bc6h_finish_unquantize(interpolate(u0[ch], u1[ch], w), false);
                pal[slot][ch] = f16_to_f32(h);
            }
        }
        pal
    };

    let pal = build_palette(q0, q1);
    let mut indices = [0u32; 16];
    let mut total_err = 0.0f64;
    for i in 0..16 {
        let mut best_idx = 0u32;
        let mut best_err = f64::INFINITY;
        for (slot, cand) in pal.iter().enumerate() {
            let mut err = 0.0f64;
            for ch in 0..3 {
                let d = f64::from(pixels_f32[i][ch]) - f64::from(cand[ch]);
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_idx = slot as u32;
            }
        }
        indices[i] = best_idx;
        total_err += best_err;
    }

    // Ensure anchor 0 has MSB == 0 (`indices[0] < 8`).
    if indices[0] >= 8 {
        if !fits_delta(q1, q0) {
            return None;
        }
        std::mem::swap(&mut q0, &mut q1);
        for idx in &mut indices {
            *idx = 15 - *idx;
        }
    }

    let mut block = [0u8; 16];
    set_bits(&mut block, 0, 5, mode_bits);
    let mask = (1i32 << ep_bits) - 1;
    let d_mask = delta_bits.map(|db| (1i32 << db) - 1).unwrap_or(mask);
    let dx = [
        if delta_bits.is_some() { (q1[0] - q0[0]) & d_mask } else { q1[0] & mask },
        if delta_bits.is_some() { (q1[1] - q0[1]) & d_mask } else { q1[1] & mask },
        if delta_bits.is_some() { (q1[2] - q0[2]) & d_mask } else { q1[2] & mask },
    ];

    set_bits(&mut block, 5, 10, (q0[0] & 0x3FF) as u32);
    set_bits(&mut block, 15, 10, (q0[1] & 0x3FF) as u32);
    set_bits(&mut block, 25, 10, (q0[2] & 0x3FF) as u32);

    match mode_bits {
        0b00011 => {
            // Mode 10: 10-bit untransformed.
            set_bits(&mut block, 35, 10, dx[0] as u32);
            set_bits(&mut block, 45, 10, dx[1] as u32);
            set_bits(&mut block, 55, 10, dx[2] as u32);
        }
        0b00111 => {
            // Mode 11: 11-bit + 9-bit delta.
            set_bits(&mut block, 35, 9, dx[0] as u32);
            set_bits(&mut block, 44, 1, ((q0[0] >> 10) & 1) as u32);
            set_bits(&mut block, 45, 9, dx[1] as u32);
            set_bits(&mut block, 54, 1, ((q0[1] >> 10) & 1) as u32);
            set_bits(&mut block, 55, 9, dx[2] as u32);
            set_bits(&mut block, 64, 1, ((q0[2] >> 10) & 1) as u32);
        }
        0b01011 => {
            // Mode 12: 12-bit + 8-bit delta (upper bits reversed).
            set_bits(&mut block, 35, 8, dx[0] as u32);
            set_bits(&mut block, 43, 1, ((q0[0] >> 11) & 1) as u32);
            set_bits(&mut block, 44, 1, ((q0[0] >> 10) & 1) as u32);
            set_bits(&mut block, 45, 8, dx[1] as u32);
            set_bits(&mut block, 53, 1, ((q0[1] >> 11) & 1) as u32);
            set_bits(&mut block, 54, 1, ((q0[1] >> 10) & 1) as u32);
            set_bits(&mut block, 55, 8, dx[2] as u32);
            set_bits(&mut block, 63, 1, ((q0[2] >> 11) & 1) as u32);
            set_bits(&mut block, 64, 1, ((q0[2] >> 10) & 1) as u32);
        }
        0b01111 => {
            // Mode 13: 16-bit + 4-bit delta (upper 6 bits reversed).
            set_bits(&mut block, 35, 4, dx[0] as u32);
            for bit in 0..6 {
                set_bits(&mut block, 39 + bit, 1, ((q0[0] >> (15 - bit)) & 1) as u32);
            }
            set_bits(&mut block, 45, 4, dx[1] as u32);
            for bit in 0..6 {
                set_bits(&mut block, 49 + bit, 1, ((q0[1] >> (15 - bit)) & 1) as u32);
            }
            set_bits(&mut block, 55, 4, dx[2] as u32);
            for bit in 0..6 {
                set_bits(&mut block, 59 + bit, 1, ((q0[2] >> (15 - bit)) & 1) as u32);
            }
        }
        _ => return None,
    }

    let mut pos = 65usize;
    for (i, &idx) in indices.iter().enumerate() {
        let bits = if i == 0 { 3 } else { 4 };
        set_bits(&mut block, pos, bits, idx);
        pos += bits;
    }

    Some((block, total_err))
}

fn encode_bc6h_mode9_partition(
    pixels_f16: &[[u16; 3]; 16],
    pixels_f32: &[[f32; 3]; 16],
    partition: usize,
) -> ([u8; 16], f64) {
    let mut ep = [[0i32; 3]; 4];
    for subset in 0..2 {
        let mut min_h = [0x7BFFu16; 3];
        let mut max_h = [0u16; 3];
        for i in 0..16 {
            if usize::from(PARTITION_TABLE_2[partition][i]) != subset {
                continue;
            }
            for ch in 0..3 {
                let v = pixels_f16[i][ch].min(0x7BFF);
                min_h[ch] = min_h[ch].min(v);
                max_h[ch] = max_h[ch].max(v);
            }
        }
        for ch in 0..3 {
            ep[subset * 2][ch] = bc6h_quantize_uf16(min_h[ch], 6);
            ep[subset * 2 + 1][ch] = bc6h_quantize_uf16(max_h[ch], 6);
        }
    }

    let mut indices = [0u32; 16];
    let mut total_err = 0.0f64;
    for subset in 0..2 {
        let mut pal = [[0.0f32; 3]; 8];
        let u0 = [
            bc6h_unquantize(ep[subset * 2][0], 6, false),
            bc6h_unquantize(ep[subset * 2][1], 6, false),
            bc6h_unquantize(ep[subset * 2][2], 6, false),
        ];
        let u1 = [
            bc6h_unquantize(ep[subset * 2 + 1][0], 6, false),
            bc6h_unquantize(ep[subset * 2 + 1][1], 6, false),
            bc6h_unquantize(ep[subset * 2 + 1][2], 6, false),
        ];
        for (slot, &w) in WEIGHTS_3.iter().enumerate() {
            for ch in 0..3 {
                pal[slot][ch] =
                    f16_to_f32(bc6h_finish_unquantize(interpolate(u0[ch], u1[ch], w), false));
            }
        }
        for i in 0..16 {
            if usize::from(PARTITION_TABLE_2[partition][i]) != subset {
                continue;
            }
            let mut best_idx = 0u32;
            let mut best_err = f64::INFINITY;
            for (slot, cand) in pal.iter().enumerate() {
                let mut err = 0.0f64;
                for ch in 0..3 {
                    let d = f64::from(pixels_f32[i][ch]) - f64::from(cand[ch]);
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best_idx = slot as u32;
                }
            }
            indices[i] = best_idx;
            total_err += best_err;
        }
    }

    // Enforce anchor MSBs == 0.
    let anchor1 = ANCHOR_2[partition];
    for (subset, anchor) in [(0usize, 0usize), (1usize, anchor1)] {
        if indices[anchor] >= 4 {
            ep.swap(subset * 2, subset * 2 + 1);
            for i in 0..16 {
                if usize::from(PARTITION_TABLE_2[partition][i]) == subset {
                    indices[i] = 7 - indices[i];
                }
            }
        }
    }

    let mut block = [0u8; 16];
    let rw = ep[0][0] as u32;
    let gw = ep[0][1] as u32;
    let bw = ep[0][2] as u32;
    let rx = ep[1][0] as u32;
    let gx = ep[1][1] as u32;
    let bx = ep[1][2] as u32;
    let ry = ep[2][0] as u32;
    let gy = ep[2][1] as u32;
    let by = ep[2][2] as u32;
    let rz = ep[3][0] as u32;
    let gz = ep[3][1] as u32;
    let bz = ep[3][2] as u32;

    set_bits(&mut block, 0, 5, 0b11110);
    set_bits(&mut block, 5, 6, rw);
    set_bits(&mut block, 11, 1, (gz >> 4) & 1);
    set_bits(&mut block, 12, 1, bz & 1);
    set_bits(&mut block, 13, 1, (bz >> 1) & 1);
    set_bits(&mut block, 14, 1, (by >> 4) & 1);
    set_bits(&mut block, 15, 6, gw);
    set_bits(&mut block, 21, 1, (gy >> 5) & 1);
    set_bits(&mut block, 22, 1, (by >> 5) & 1);
    set_bits(&mut block, 23, 1, (bz >> 2) & 1);
    set_bits(&mut block, 24, 1, (gy >> 4) & 1);
    set_bits(&mut block, 25, 6, bw);
    set_bits(&mut block, 31, 1, (gz >> 5) & 1);
    set_bits(&mut block, 32, 1, (bz >> 3) & 1);
    set_bits(&mut block, 33, 1, (bz >> 5) & 1);
    set_bits(&mut block, 34, 1, (bz >> 4) & 1);
    set_bits(&mut block, 35, 6, rx);
    set_bits(&mut block, 41, 4, gy & 0xF);
    set_bits(&mut block, 45, 6, gx);
    set_bits(&mut block, 51, 4, gz & 0xF);
    set_bits(&mut block, 55, 6, bx);
    set_bits(&mut block, 61, 4, by & 0xF);
    set_bits(&mut block, 65, 6, ry);
    set_bits(&mut block, 71, 6, rz);
    set_bits(&mut block, 77, 5, partition as u32);

    let mut pos = 82usize;
    for (i, &idx) in indices.iter().enumerate() {
        let bits = if i == 0 || i == anchor1 { 2 } else { 3 };
        set_bits(&mut block, pos, bits, idx);
        pos += bits;
    }

    (block, total_err)
}

/// Encode 16 RGB half-float pixels (`u16` IEEE binary16 bits, clamped to non-negative)
/// into one 16-byte BC6H UF16 block, selecting the lowest-error mode across 1-subset
/// high-precision modes (Modes 10–13) and 2-subset partitioned Mode 9.
pub fn encode_bc6h_uf16_block(pixels_f16: &[[u16; 3]; 16]) -> [u8; 16] {
    let mut clamped_f16 = [[0u16; 3]; 16];
    let mut pixels_f32 = [[0.0f32; 3]; 16];
    for i in 0..16 {
        for ch in 0..3 {
            let h = if (pixels_f16[i][ch] & 0x8000) != 0 {
                0u16
            } else {
                pixels_f16[i][ch].min(0x7BFF)
            };
            clamped_f16[i][ch] = h;
            pixels_f32[i][ch] = f16_to_f32(h);
        }
    }

    // Mode 10 always succeeds and serves as baseline.
    let (mut best_block, mut best_err) =
        encode_bc6h_1subset_mode(&clamped_f16, &pixels_f32, 0b00011, 10, None)
            .expect("BC6H mode 10 is untransformed and always fits");

    // Try higher-precision 1-subset transformed modes (11, 12, 13).
    for (mode_bits, ep_bits, db) in [
        (0b00111u32, 11usize, 9usize),
        (0b01011, 12, 8),
        (0b01111, 16, 4),
    ] {
        if let Some((cand, err)) =
            encode_bc6h_1subset_mode(&clamped_f16, &pixels_f32, mode_bits, ep_bits, Some(db))
        {
            if err < best_err {
                best_block = cand;
                best_err = err;
            }
        }
    }

    // If residual error remains, try 2-subset Mode 9 across all 32 BC6H partitions.
    if best_err > 1e-10 {
        for partition in 0..32 {
            let (cand, err) = encode_bc6h_mode9_partition(&clamped_f16, &pixels_f32, partition);
            if err < best_err {
                best_block = cand;
                best_err = err;
            }
        }
    }

    best_block
}

// ---------------------------------------------------------------------------
// BC7 (UNORM full 8-mode decoder; multi-mode Mode 6 / Mode 5 / Mode 4 /
// Mode 1 / Mode 3 / Mode 7 encoder).
// ---------------------------------------------------------------------------

struct Bc7ModeInfo {
    subsets: usize,
    partition_bits: usize,
    rotation_bits: usize,
    idx_sel_bits: usize,
    color_bits: usize,
    alpha_bits: usize,
    endpoint_pbits: usize,
    shared_pbits: usize,
    idx_bits: usize,
    idx_bits2: usize,
}

const BC7_MODES: [Bc7ModeInfo; 8] = [
    Bc7ModeInfo { subsets: 3, partition_bits: 4, rotation_bits: 0, idx_sel_bits: 0, color_bits: 4, alpha_bits: 0, endpoint_pbits: 1, shared_pbits: 0, idx_bits: 3, idx_bits2: 0 },
    Bc7ModeInfo { subsets: 2, partition_bits: 6, rotation_bits: 0, idx_sel_bits: 0, color_bits: 6, alpha_bits: 0, endpoint_pbits: 0, shared_pbits: 1, idx_bits: 3, idx_bits2: 0 },
    Bc7ModeInfo { subsets: 3, partition_bits: 6, rotation_bits: 0, idx_sel_bits: 0, color_bits: 5, alpha_bits: 0, endpoint_pbits: 0, shared_pbits: 0, idx_bits: 2, idx_bits2: 0 },
    Bc7ModeInfo { subsets: 2, partition_bits: 6, rotation_bits: 0, idx_sel_bits: 0, color_bits: 7, alpha_bits: 0, endpoint_pbits: 1, shared_pbits: 0, idx_bits: 2, idx_bits2: 0 },
    Bc7ModeInfo { subsets: 1, partition_bits: 0, rotation_bits: 2, idx_sel_bits: 1, color_bits: 5, alpha_bits: 6, endpoint_pbits: 0, shared_pbits: 0, idx_bits: 2, idx_bits2: 3 },
    Bc7ModeInfo { subsets: 1, partition_bits: 0, rotation_bits: 2, idx_sel_bits: 0, color_bits: 7, alpha_bits: 8, endpoint_pbits: 0, shared_pbits: 0, idx_bits: 2, idx_bits2: 2 },
    Bc7ModeInfo { subsets: 1, partition_bits: 0, rotation_bits: 0, idx_sel_bits: 0, color_bits: 7, alpha_bits: 7, endpoint_pbits: 1, shared_pbits: 0, idx_bits: 4, idx_bits2: 0 },
    Bc7ModeInfo { subsets: 2, partition_bits: 6, rotation_bits: 0, idx_sel_bits: 0, color_bits: 5, alpha_bits: 5, endpoint_pbits: 1, shared_pbits: 0, idx_bits: 2, idx_bits2: 0 },
];

#[inline]
fn bc7_unquantize(value: u32, bits: usize) -> u8 {
    let shifted = value << (8 - bits);
    (shifted | (shifted >> bits)) as u8
}

#[inline]
fn bc7_weight(bits: usize, index: usize) -> i32 {
    match bits {
        2 => WEIGHTS_2[index & 3],
        3 => WEIGHTS_3[index & 7],
        4 => WEIGHTS_4[index & 15],
        _ => 0,
    }
}

/// Decode one 16-byte BC7 block (all 8 modes) into 16 RGBA8 texels.
pub fn decode_bc7_block(bytes: &[u8]) -> [[u8; 4]; 16] {
    if bytes[0] == 0 {
        return [[0u8; 4]; 16];
    }
    let mode = bytes[0].trailing_zeros() as usize;
    if mode >= 8 {
        return [[0u8; 4]; 16];
    }
    let info = &BC7_MODES[mode];
    let mut pos = mode + 1;

    let partition = get_bits(bytes, pos, info.partition_bits) as usize;
    pos += info.partition_bits;
    let rotation = get_bits(bytes, pos, info.rotation_bits) as usize;
    pos += info.rotation_bits;
    let idx_sel = get_bits(bytes, pos, info.idx_sel_bits) as usize;
    pos += info.idx_sel_bits;

    let num_endpoints = info.subsets * 2;
    let mut ep = [[0u32; 4]; 6];
    // Endpoints are stored channel-major: all R, then all G, then all B, then all A.
    for ch in 0..3 {
        for e in 0..num_endpoints {
            ep[e][ch] = get_bits(bytes, pos, info.color_bits);
            pos += info.color_bits;
        }
    }
    if info.alpha_bits > 0 {
        for e in 0..num_endpoints {
            ep[e][3] = get_bits(bytes, pos, info.alpha_bits);
            pos += info.alpha_bits;
        }
    }

    let eff_color_bits = info.color_bits + info.endpoint_pbits + info.shared_pbits;
    let eff_alpha_bits = if info.alpha_bits > 0 {
        info.alpha_bits + info.endpoint_pbits + info.shared_pbits
    } else {
        0
    };

    if info.endpoint_pbits > 0 {
        for e in 0..num_endpoints {
            let p = get_bits(bytes, pos, 1);
            pos += 1;
            for ch in 0..3 {
                ep[e][ch] = (ep[e][ch] << 1) | p;
            }
            if info.alpha_bits > 0 {
                ep[e][3] = (ep[e][3] << 1) | p;
            }
        }
    } else if info.shared_pbits > 0 {
        for s in 0..info.subsets {
            let p = get_bits(bytes, pos, 1);
            pos += 1;
            for e in [s * 2, s * 2 + 1] {
                for ch in 0..3 {
                    ep[e][ch] = (ep[e][ch] << 1) | p;
                }
            }
        }
    }

    let mut ep8 = [[255u8; 4]; 6];
    for e in 0..num_endpoints {
        for ch in 0..3 {
            ep8[e][ch] = bc7_unquantize(ep[e][ch], eff_color_bits);
        }
        if info.alpha_bits > 0 {
            ep8[e][3] = bc7_unquantize(ep[e][3], eff_alpha_bits);
        } else {
            ep8[e][3] = 255;
        }
    }

    let anchor1 = match info.subsets {
        2 => ANCHOR_2[partition & 63],
        3 => ANCHOR_3_1[partition & 63],
        _ => usize::MAX,
    };
    let anchor2 = if info.subsets == 3 {
        ANCHOR_3_2[partition & 63]
    } else {
        usize::MAX
    };

    let mut idx1 = [0usize; 16];
    for i in 0..16 {
        let is_anchor = i == 0 || i == anchor1 || i == anchor2;
        let bits = if is_anchor { info.idx_bits - 1 } else { info.idx_bits };
        idx1[i] = get_bits(bytes, pos, bits) as usize;
        pos += bits;
    }

    let mut idx2 = [0usize; 16];
    if info.idx_bits2 > 0 {
        for i in 0..16 {
            let bits = if i == 0 { info.idx_bits2 - 1 } else { info.idx_bits2 };
            idx2[i] = get_bits(bytes, pos, bits) as usize;
            pos += bits;
        }
    }

    let mut out = [[0u8; 4]; 16];
    for i in 0..16 {
        let subset = match info.subsets {
            2 => usize::from(PARTITION_TABLE_2[partition & 63][i]),
            3 => usize::from(PARTITION_TABLE_3[partition & 63][i]),
            _ => 0,
        };
        let e0 = ep8[subset * 2];
        let e1 = ep8[subset * 2 + 1];

        let (cw, aw) = if info.idx_bits2 == 0 {
            let w = bc7_weight(info.idx_bits, idx1[i]);
            (w, w)
        } else if idx_sel == 0 {
            (
                bc7_weight(info.idx_bits, idx1[i]),
                bc7_weight(info.idx_bits2, idx2[i]),
            )
        } else {
            (
                bc7_weight(info.idx_bits2, idx2[i]),
                bc7_weight(info.idx_bits, idx1[i]),
            )
        };

        let mut px = [
            interpolate(i32::from(e0[0]), i32::from(e1[0]), cw) as u8,
            interpolate(i32::from(e0[1]), i32::from(e1[1]), cw) as u8,
            interpolate(i32::from(e0[2]), i32::from(e1[2]), cw) as u8,
            if info.alpha_bits > 0 {
                interpolate(i32::from(e0[3]), i32::from(e1[3]), aw) as u8
            } else {
                255
            },
        ];

        match rotation {
            1 => px.swap(0, 3),
            2 => px.swap(1, 3),
            3 => px.swap(2, 3),
            _ => {}
        }
        out[i] = px;
    }

    out
}

/// Find the two extreme texels of a subset (furthest from mean, then furthest from that).
fn subset_extremes(block: &[[u8; 4]; 16], mask: u16, include_alpha: bool) -> ([u8; 4], [u8; 4]) {
    let mut sum = [0u32; 4];
    let mut count = 0u32;
    let mut any = 0usize;
    for i in 0..16 {
        if (mask & (1 << i)) != 0 {
            any = i;
            count += 1;
            for ch in 0..4 {
                sum[ch] += u32::from(block[i][ch]);
            }
        }
    }
    if count <= 1 {
        return (block[any], block[any]);
    }
    let mean = [
        (sum[0] / count) as i32,
        (sum[1] / count) as i32,
        (sum[2] / count) as i32,
        (sum[3] / count) as i32,
    ];
    let channels = if include_alpha { 4 } else { 3 };
    let dist = |a: [u8; 4], b: [i32; 4]| -> i32 {
        let mut s = 0i32;
        for ch in 0..channels {
            let d = i32::from(a[ch]) - b[ch];
            s += d * d;
        }
        s
    };

    let mut first = any;
    let mut best = -1i32;
    for i in 0..16 {
        if (mask & (1 << i)) != 0 {
            let d = dist(block[i], mean);
            if d > best {
                best = d;
                first = i;
            }
        }
    }
    let f = [
        i32::from(block[first][0]),
        i32::from(block[first][1]),
        i32::from(block[first][2]),
        i32::from(block[first][3]),
    ];
    let mut second = first;
    let mut best = -1i32;
    for i in 0..16 {
        if (mask & (1 << i)) != 0 {
            let d = dist(block[i], f);
            if d > best {
                best = d;
                second = i;
            }
        }
    }
    (block[first], block[second])
}

/// Encode BC7 Mode 6 (1 subset, 7-bit RGBA + per-endpoint P-bit = full 8-bit endpoints, 4-bit indices).
fn encode_bc7_mode6(block: &[[u8; 4]; 16]) -> ([u8; 16], u64) {
    let (c0, c1) = subset_extremes(block, 0xFFFF, true);
    let mut best_out = [0u8; 16];
    let mut best_err = u64::MAX;

    // Try all 4 P-bit combinations (p0, p1) to hit exact parity on 8-bit endpoints.
    for p0 in 0u32..2 {
        for p1 in 0u32..2 {
            let mut q0 = [0u32; 4];
            let mut q1 = [0u32; 4];
            let mut e0 = [0u8; 4];
            let mut e1 = [0u8; 4];
            for ch in 0..4 {
                q0[ch] = u32::from(c0[ch] >> 1);
                q1[ch] = u32::from(c1[ch] >> 1);
                e0[ch] = ((q0[ch] << 1) | p0) as u8;
                e1[ch] = ((q1[ch] << 1) | p1) as u8;
            }
            let mut pal = [[0u8; 4]; 16];
            for (slot, &w) in WEIGHTS_4.iter().enumerate() {
                for ch in 0..4 {
                    pal[slot][ch] = interpolate(i32::from(e0[ch]), i32::from(e1[ch]), w) as u8;
                }
            }
            let mut indices = [0u32; 16];
            let mut err = 0u64;
            for i in 0..16 {
                let mut chosen = 0u32;
                let mut best_px = u32::MAX;
                for (slot, cand) in pal.iter().enumerate() {
                    let mut d_sum = 0u32;
                    for ch in 0..4 {
                        let d = i32::from(block[i][ch]) - i32::from(cand[ch]);
                        d_sum += (d * d) as u32;
                    }
                    if d_sum < best_px {
                        best_px = d_sum;
                        chosen = slot as u32;
                    }
                }
                indices[i] = chosen;
                err += u64::from(best_px);
            }
            if err < best_err {
                best_err = err;
                let (mut fq0, mut fq1, mut fp0, mut fp1) = (q0, q1, p0, p1);
                if indices[0] >= 8 {
                    std::mem::swap(&mut fq0, &mut fq1);
                    std::mem::swap(&mut fp0, &mut fp1);
                    for idx in &mut indices {
                        *idx = 15 - *idx;
                    }
                }
                let mut out = [0u8; 16];
                set_bits(&mut out, 0, 7, 0b100_0000);
                let mut pos = 7;
                for ch in 0..4 {
                    set_bits(&mut out, pos, 7, fq0[ch]);
                    pos += 7;
                    set_bits(&mut out, pos, 7, fq1[ch]);
                    pos += 7;
                }
                set_bits(&mut out, pos, 1, fp0);
                pos += 1;
                set_bits(&mut out, pos, 1, fp1);
                pos += 1;
                for (i, &idx) in indices.iter().enumerate() {
                    let bits = if i == 0 { 3 } else { 4 };
                    set_bits(&mut out, pos, bits, idx);
                    pos += bits;
                }
                best_out = out;
                if best_err == 0 {
                    return (best_out, 0);
                }
            }
        }
    }

    (best_out, best_err)
}

/// Encode BC7 Mode 5 (1 subset, 7-bit RGB + 8-bit A, separate 2-bit color & 2-bit alpha indices).
fn encode_bc7_mode5(block: &[[u8; 4]; 16]) -> ([u8; 16], u64) {
    let (c0, c1) = subset_extremes(block, 0xFFFF, false);
    let mut min_a = 255u8;
    let mut max_a = 0u8;
    for px in block {
        min_a = min_a.min(px[3]);
        max_a = max_a.max(px[3]);
    }
    let mut q0 = [
        u32::from(c0[0] >> 1),
        u32::from(c0[1] >> 1),
        u32::from(c0[2] >> 1),
    ];
    let mut q1 = [
        u32::from(c1[0] >> 1),
        u32::from(c1[1] >> 1),
        u32::from(c1[2] >> 1),
    ];
    let e0 = [
        bc7_unquantize(q0[0], 7),
        bc7_unquantize(q0[1], 7),
        bc7_unquantize(q0[2], 7),
    ];
    let e1 = [
        bc7_unquantize(q1[0], 7),
        bc7_unquantize(q1[1], 7),
        bc7_unquantize(q1[2], 7),
    ];
    let mut c_pal = [[0u8; 3]; 4];
    let mut a_pal = [0u8; 4];
    for (slot, &w) in WEIGHTS_2.iter().enumerate() {
        for ch in 0..3 {
            c_pal[slot][ch] = interpolate(i32::from(e0[ch]), i32::from(e1[ch]), w) as u8;
        }
        a_pal[slot] = interpolate(i32::from(min_a), i32::from(max_a), w) as u8;
    }
    let mut c_idx = [0u32; 16];
    let mut a_idx = [0u32; 16];
    let mut err = 0u64;
    for i in 0..16 {
        let mut best_c = 0u32;
        let mut best_ce = u32::MAX;
        for (slot, cand) in c_pal.iter().enumerate() {
            let mut e = 0u32;
            for ch in 0..3 {
                let d = i32::from(block[i][ch]) - i32::from(cand[ch]);
                e += (d * d) as u32;
            }
            if e < best_ce {
                best_ce = e;
                best_c = slot as u32;
            }
        }
        let mut best_a = 0u32;
        let mut best_ae = u32::MAX;
        for (slot, &cand) in a_pal.iter().enumerate() {
            let d = i32::from(block[i][3]) - i32::from(cand);
            let e = (d * d) as u32;
            if e < best_ae {
                best_ae = e;
                best_a = slot as u32;
            }
        }
        c_idx[i] = best_c;
        a_idx[i] = best_a;
        err += u64::from(best_ce) + u64::from(best_ae);
    }

    let (mut a0, mut a1) = (u32::from(min_a), u32::from(max_a));
    if c_idx[0] >= 2 {
        std::mem::swap(&mut q0, &mut q1);
        for idx in &mut c_idx {
            *idx = 3 - *idx;
        }
    }
    if a_idx[0] >= 2 {
        std::mem::swap(&mut a0, &mut a1);
        for idx in &mut a_idx {
            *idx = 3 - *idx;
        }
    }

    let mut out = [0u8; 16];
    set_bits(&mut out, 0, 6, 0b10_0000);
    set_bits(&mut out, 6, 2, 0); // rotation = 0
    let mut pos = 8;
    for ch in 0..3 {
        set_bits(&mut out, pos, 7, q0[ch]);
        pos += 7;
        set_bits(&mut out, pos, 7, q1[ch]);
        pos += 7;
    }
    set_bits(&mut out, pos, 8, a0);
    pos += 8;
    set_bits(&mut out, pos, 8, a1);
    pos += 8;
    for (i, &idx) in c_idx.iter().enumerate() {
        let bits = if i == 0 { 1 } else { 2 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    for (i, &idx) in a_idx.iter().enumerate() {
        let bits = if i == 0 { 1 } else { 2 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    (out, err)
}

/// Encode BC7 Mode 4 (1 subset, 5-bit RGB + 6-bit A, separate 2-bit color & 3-bit alpha indices).
fn encode_bc7_mode4(block: &[[u8; 4]; 16]) -> ([u8; 16], u64) {
    let (c0, c1) = subset_extremes(block, 0xFFFF, false);
    let mut min_a = 255u8;
    let mut max_a = 0u8;
    for px in block {
        min_a = min_a.min(px[3]);
        max_a = max_a.max(px[3]);
    }
    let mut q0 = [
        u32::from(c0[0] >> 3),
        u32::from(c0[1] >> 3),
        u32::from(c0[2] >> 3),
    ];
    let mut q1 = [
        u32::from(c1[0] >> 3),
        u32::from(c1[1] >> 3),
        u32::from(c1[2] >> 3),
    ];
    let mut a0 = u32::from(min_a >> 2);
    let mut a1 = u32::from(max_a >> 2);

    let e0 = [
        bc7_unquantize(q0[0], 5),
        bc7_unquantize(q0[1], 5),
        bc7_unquantize(q0[2], 5),
    ];
    let e1 = [
        bc7_unquantize(q1[0], 5),
        bc7_unquantize(q1[1], 5),
        bc7_unquantize(q1[2], 5),
    ];
    let ea0 = bc7_unquantize(a0, 6);
    let ea1 = bc7_unquantize(a1, 6);

    let mut c_pal = [[0u8; 3]; 4];
    for (slot, &w) in WEIGHTS_2.iter().enumerate() {
        for ch in 0..3 {
            c_pal[slot][ch] = interpolate(i32::from(e0[ch]), i32::from(e1[ch]), w) as u8;
        }
    }
    let mut a_pal = [0u8; 8];
    for (slot, &w) in WEIGHTS_3.iter().enumerate() {
        a_pal[slot] = interpolate(i32::from(ea0), i32::from(ea1), w) as u8;
    }

    let mut c_idx = [0u32; 16];
    let mut a_idx = [0u32; 16];
    let mut err = 0u64;
    for i in 0..16 {
        let mut best_c = 0u32;
        let mut best_ce = u32::MAX;
        for (slot, cand) in c_pal.iter().enumerate() {
            let mut e = 0u32;
            for ch in 0..3 {
                let d = i32::from(block[i][ch]) - i32::from(cand[ch]);
                e += (d * d) as u32;
            }
            if e < best_ce {
                best_ce = e;
                best_c = slot as u32;
            }
        }
        let mut best_a = 0u32;
        let mut best_ae = u32::MAX;
        for (slot, &cand) in a_pal.iter().enumerate() {
            let d = i32::from(block[i][3]) - i32::from(cand);
            let e = (d * d) as u32;
            if e < best_ae {
                best_ae = e;
                best_a = slot as u32;
            }
        }
        c_idx[i] = best_c;
        a_idx[i] = best_a;
        err += u64::from(best_ce) + u64::from(best_ae);
    }

    if c_idx[0] >= 2 {
        std::mem::swap(&mut q0, &mut q1);
        for idx in &mut c_idx {
            *idx = 3 - *idx;
        }
    }
    if a_idx[0] >= 4 {
        std::mem::swap(&mut a0, &mut a1);
        for idx in &mut a_idx {
            *idx = 7 - *idx;
        }
    }

    let mut out = [0u8; 16];
    set_bits(&mut out, 0, 5, 0b1_0000);
    set_bits(&mut out, 5, 2, 0); // rotation = 0
    set_bits(&mut out, 7, 1, 0); // idx_sel = 0 (2-bit color, 3-bit alpha)
    let mut pos = 8;
    for ch in 0..3 {
        set_bits(&mut out, pos, 5, q0[ch]);
        pos += 5;
        set_bits(&mut out, pos, 5, q1[ch]);
        pos += 5;
    }
    set_bits(&mut out, pos, 6, a0);
    pos += 6;
    set_bits(&mut out, pos, 6, a1);
    pos += 6;
    for (i, &idx) in c_idx.iter().enumerate() {
        let bits = if i == 0 { 1 } else { 2 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    for (i, &idx) in a_idx.iter().enumerate() {
        let bits = if i == 0 { 2 } else { 3 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    (out, err)
}

/// Encode BC7 Mode 3 (2 subsets, opaque, 7-bit RGB + per-endpoint P-bit, 2-bit indices).
fn encode_bc7_mode3_partition(block: &[[u8; 4]; 16], partition: usize) -> ([u8; 16], u64) {
    let mut masks = [0u16; 2];
    for i in 0..16 {
        masks[usize::from(PARTITION_TABLE_2[partition][i])] |= 1 << i;
    }
    let mut q = [[0u32; 3]; 4];
    let mut p = [0u32; 4];
    let mut indices = [0u32; 16];
    let mut total_err = 0u64;

    for s in 0..2 {
        let (c0, c1) = subset_extremes(block, masks[s], false);
        for ch in 0..3 {
            q[s * 2][ch] = u32::from(c0[ch] >> 1);
            q[s * 2 + 1][ch] = u32::from(c1[ch] >> 1);
        }
        p[s * 2] = u32::from((c0[0] & 1) | (c0[1] & 1) | (c0[2] & 1));
        p[s * 2 + 1] = u32::from((c1[0] & 1) | (c1[1] & 1) | (c1[2] & 1));
        let e0 = [
            ((q[s * 2][0] << 1) | p[s * 2]) as u8,
            ((q[s * 2][1] << 1) | p[s * 2]) as u8,
            ((q[s * 2][2] << 1) | p[s * 2]) as u8,
        ];
        let e1 = [
            ((q[s * 2 + 1][0] << 1) | p[s * 2 + 1]) as u8,
            ((q[s * 2 + 1][1] << 1) | p[s * 2 + 1]) as u8,
            ((q[s * 2 + 1][2] << 1) | p[s * 2 + 1]) as u8,
        ];
        let mut pal = [[0u8; 3]; 4];
        for (slot, &w) in WEIGHTS_2.iter().enumerate() {
            for ch in 0..3 {
                pal[slot][ch] = interpolate(i32::from(e0[ch]), i32::from(e1[ch]), w) as u8;
            }
        }
        for i in 0..16 {
            if (masks[s] & (1 << i)) == 0 {
                continue;
            }
            let mut chosen = 0u32;
            let mut best_px = u32::MAX;
            for (slot, cand) in pal.iter().enumerate() {
                let mut e = 0u32;
                for ch in 0..3 {
                    let d = i32::from(block[i][ch]) - i32::from(cand[ch]);
                    e += (d * d) as u32;
                }
                if e < best_px {
                    best_px = e;
                    chosen = slot as u32;
                }
            }
            let da = i32::from(block[i][3]) - 255;
            indices[i] = chosen;
            total_err += u64::from(best_px) + u64::from((da * da) as u32);
        }
    }

    let anchor1 = ANCHOR_2[partition];
    for (s, anchor) in [(0usize, 0usize), (1usize, anchor1)] {
        if indices[anchor] >= 2 {
            q.swap(s * 2, s * 2 + 1);
            p.swap(s * 2, s * 2 + 1);
            for i in 0..16 {
                if (masks[s] & (1 << i)) != 0 {
                    indices[i] = 3 - indices[i];
                }
            }
        }
    }

    let mut out = [0u8; 16];
    set_bits(&mut out, 0, 4, 0b1000);
    set_bits(&mut out, 4, 6, partition as u32);
    let mut pos = 10;
    for ch in 0..3 {
        for e in 0..4 {
            set_bits(&mut out, pos, 7, q[e][ch]);
            pos += 7;
        }
    }
    for &pb in &p {
        set_bits(&mut out, pos, 1, pb);
        pos += 1;
    }
    for (i, &idx) in indices.iter().enumerate() {
        let bits = if i == 0 || i == anchor1 { 1 } else { 2 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    (out, total_err)
}

/// Encode BC7 Mode 7 (2 subsets, 5-bit RGBA + per-endpoint P-bit, 2-bit indices).
fn encode_bc7_mode7_partition(block: &[[u8; 4]; 16], partition: usize) -> ([u8; 16], u64) {
    let mut masks = [0u16; 2];
    for i in 0..16 {
        masks[usize::from(PARTITION_TABLE_2[partition][i])] |= 1 << i;
    }
    let mut q = [[0u32; 4]; 4];
    let mut p = [0u32; 4];
    let mut indices = [0u32; 16];
    let mut total_err = 0u64;

    for s in 0..2 {
        let (c0, c1) = subset_extremes(block, masks[s], true);
        for ch in 0..4 {
            q[s * 2][ch] = u32::from(c0[ch] >> 3);
            q[s * 2 + 1][ch] = u32::from(c1[ch] >> 3);
        }
        p[s * 2] = u32::from((c0[0] >> 2) & 1);
        p[s * 2 + 1] = u32::from((c1[0] >> 2) & 1);
        let mut e0 = [0u8; 4];
        let mut e1 = [0u8; 4];
        for ch in 0..4 {
            e0[ch] = bc7_unquantize((q[s * 2][ch] << 1) | p[s * 2], 6);
            e1[ch] = bc7_unquantize((q[s * 2 + 1][ch] << 1) | p[s * 2 + 1], 6);
        }
        let mut pal = [[0u8; 4]; 4];
        for (slot, &w) in WEIGHTS_2.iter().enumerate() {
            for ch in 0..4 {
                pal[slot][ch] = interpolate(i32::from(e0[ch]), i32::from(e1[ch]), w) as u8;
            }
        }
        for i in 0..16 {
            if (masks[s] & (1 << i)) == 0 {
                continue;
            }
            let mut chosen = 0u32;
            let mut best_px = u32::MAX;
            for (slot, cand) in pal.iter().enumerate() {
                let mut e = 0u32;
                for ch in 0..4 {
                    let d = i32::from(block[i][ch]) - i32::from(cand[ch]);
                    e += (d * d) as u32;
                }
                if e < best_px {
                    best_px = e;
                    chosen = slot as u32;
                }
            }
            indices[i] = chosen;
            total_err += u64::from(best_px);
        }
    }

    let anchor1 = ANCHOR_2[partition];
    for (s, anchor) in [(0usize, 0usize), (1usize, anchor1)] {
        if indices[anchor] >= 2 {
            q.swap(s * 2, s * 2 + 1);
            p.swap(s * 2, s * 2 + 1);
            for i in 0..16 {
                if (masks[s] & (1 << i)) != 0 {
                    indices[i] = 3 - indices[i];
                }
            }
        }
    }

    let mut out = [0u8; 16];
    set_bits(&mut out, 0, 8, 0b1000_0000);
    set_bits(&mut out, 8, 6, partition as u32);
    let mut pos = 14;
    for ch in 0..4 {
        for e in 0..4 {
            set_bits(&mut out, pos, 5, q[e][ch]);
            pos += 5;
        }
    }
    for &pb in &p {
        set_bits(&mut out, pos, 1, pb);
        pos += 1;
    }
    for (i, &idx) in indices.iter().enumerate() {
        let bits = if i == 0 || i == anchor1 { 1 } else { 2 };
        set_bits(&mut out, pos, bits, idx);
        pos += bits;
    }
    (out, total_err)
}

/// Encode 16 RGBA8 texels into one 16-byte BC7 UNORM block, picking the lowest
/// squared-error encoding across Mode 6 (8-bit RGBA), Mode 5 (separate color &
/// 8-bit alpha), Mode 4 (separate 2-bit color & 3-bit alpha), Mode 3 (2-subset
/// opaque), and Mode 7 (2-subset RGBA).
pub fn encode_bc7_unorm_block(block: &[[u8; 4]; 16]) -> [u8; 16] {
    let (mut best_out, mut best_err) = encode_bc7_mode6(block);
    if best_err == 0 {
        return best_out;
    }

    let (m5_out, m5_err) = encode_bc7_mode5(block);
    if m5_err < best_err {
        best_out = m5_out;
        best_err = m5_err;
        if best_err == 0 {
            return best_out;
        }
    }

    let (m4_out, m4_err) = encode_bc7_mode4(block);
    if m4_err < best_err {
        best_out = m4_out;
        best_err = m4_err;
        if best_err == 0 {
            return best_out;
        }
    }

    let all_opaque = block.iter().all(|px| px[3] == 255);
    for partition in 0..64 {
        if all_opaque {
            let (cand, err) = encode_bc7_mode3_partition(block, partition);
            if err < best_err {
                best_out = cand;
                best_err = err;
                if best_err == 0 {
                    return best_out;
                }
            }
        } else {
            let (cand, err) = encode_bc7_mode7_partition(block, partition);
            if err < best_err {
                best_out = cand;
                best_err = err;
                if best_err == 0 {
                    return best_out;
                }
            }
        }
    }

    best_out
}
