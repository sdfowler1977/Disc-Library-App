//! IEEE 754 binary16 conversion for device tensor transfers.

pub(crate) fn to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x7f_ffff;
    if exponent == 255 {
        return sign | 0x7c00 | if fraction == 0 { 0 } else { 0x0200 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let mantissa = fraction | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let truncated = mantissa >> shift;
        let remainder_mask = (1u32 << shift) - 1;
        let remainder = mantissa & remainder_mask;
        let halfway = 1u32 << (shift - 1);
        return sign
            | (truncated
                + u32::from(remainder > halfway || (remainder == halfway && truncated & 1 != 0)))
                as u16;
    }
    let rounded = fraction + 0x0fff + ((fraction >> 13) & 1);
    let carry = rounded >> 23;
    let encoded_exponent = (half_exponent as u32 + carry) << 10;
    sign | (encoded_exponent | ((rounded >> 13) & 0x3ff)) as u16
}

pub(crate) fn from_f16(value: u16) -> f32 {
    from_f16_lut()[usize::from(value)]
}

pub(crate) fn from_f16_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = from_f16_scalar(i as u16);
        }
        table
            .try_into()
            .unwrap_or_else(|_| unreachable!("65536-element f16 LUT"))
    })
}

fn from_f16_scalar(value: u16) -> f32 {
    let sign = (u32::from(value & 0x8000)) << 16;
    let exponent = (value >> 10) & 0x1f;
    let fraction = u32::from(value & 0x03ff);
    let bits = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let leading = fraction.leading_zeros() - 21;
            let normalized = fraction << leading;
            let full_exponent = 127 - 14 - leading;
            sign | (full_exponent << 23) | ((normalized & 0x03ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(bits)
}
