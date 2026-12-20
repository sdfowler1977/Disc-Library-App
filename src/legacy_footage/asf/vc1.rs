//! Simple and Main profile progressive intra pictures in ASF.
use super::Bits;

pub(super) struct Picture {
    pub(super) q: i32,
    pub(super) half: i32,
    pub(super) uniform: bool,
    pub(super) high_rate: bool,
    pub(super) loop_filter: bool,
}

pub(super) fn picture(bits: &mut Bits<'_>, private: &[u8]) -> Result<Picture, String> {
    let mut sequence = Bits::new(private);
    if !matches!(sequence.read(4)?, 0 | 4) {
        return Err("Unsupported VC-1 sequence profile".into());
    }
    sequence.read(8)?;
    let loop_filter = sequence.read(1)? != 0;
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence flags".into());
    }
    let multires = sequence.read(1)? != 0;
    if sequence.read(1)? != 1 {
        return Err("Unsupported VC-1 transform".into());
    }
    sequence.read(1)?;
    let extended = sequence.read(1)? != 0;
    sequence.read(3)?;
    if sequence.read(1)? != 0 {
        return Err("Invalid VC-1 sequence marker".into());
    }
    let overlap = sequence.read(1)? != 0;
    if sequence.read(1)? != 0 {
        return Err("VC-1 resynchronization markers are unsupported".into());
    }
    let range = sequence.read(1)? != 0;
    let b_frames = sequence.read(3)?;
    let quantizer = sequence.read(2)?;
    if sequence.read(1)? != 0 {
        bits.read(1)?;
    }
    if sequence.read(1)? != 1 {
        return Err("Invalid VC-1 sequence terminator".into());
    }
    bits.read(2)?;
    if range && bits.read(1)? != 0 {
        return Err("Unsupported VC-1 range reduction".into());
    }
    if bits.read(1)? != 0 || (b_frames > 0 && bits.read(1)? == 0) {
        return Err("Unsupported VC-1 predicted picture".into());
    }
    bits.read(7)?;
    let index = bits.read(5)? as i32;
    if index == 0 {
        return Err("Invalid VC-1 picture quantizer".into());
    }
    let high_rate = index <= 8;
    let half = if high_rate { bits.read(1)? as i32 } else { 0 };
    let uniform = match quantizer {
        0 => high_rate,
        1 => bits.read(1)? != 0,
        2 => false,
        _ => true,
    };
    let q = match (quantizer, index) {
        (0, 9..=28) => index - 3,
        (0, 29..=31) => index * 2 - 31,
        _ => index,
    };
    if extended {
        for _ in 0..3 {
            if bits.read(1)? == 0 {
                break;
            }
        }
    }
    if multires && bits.read(2)? != 0 {
        return Err("Unsupported VC-1 reduced resolution picture".into());
    }
    if overlap && q >= 9 {
        return Err("Unsupported VC-1 overlap smoothing".into());
    }
    Ok(Picture {
        q,
        half,
        uniform,
        high_rate,
        loop_filter,
    })
}
pub(super) fn inverse(coeff: &[i32; 64]) -> [i32; 64] {
    const T: [[i32; 8]; 8] = [
        [12, 12, 12, 12, 12, 12, 12, 12],
        [16, 15, 9, 4, -4, -9, -15, -16],
        [16, 6, -6, -16, -16, -6, 6, 16],
        [15, -4, -16, -9, 9, 16, 4, -15],
        [12, -12, -12, 12, 12, -12, -12, 12],
        [9, -16, 4, 15, -15, -4, 16, -9],
        [6, -16, 16, -6, -6, 16, -16, 6],
        [4, -9, 15, -16, 16, -15, 9, -4],
    ];
    let mut tmp = [0; 64];
    let mut out = [0; 64];
    for y in 0..8 {
        for x in 0..8 {
            tmp[y * 8 + x] = ((0..8).map(|i| T[i][x] * coeff[y * 8 + i]).sum::<i32>() + 4) >> 3;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            out[y * 8 + x] =
                ((0..8).map(|i| T[i][y] * tmp[i * 8 + x]).sum::<i32>() + 64 + i32::from(y >= 4))
                    >> 7;
        }
    }
    out
}
// Filter horizontal edges before vertical edges. Each four-sample segment
// takes its boundary decision from the third pair.
pub(super) fn deblock(samples: &mut [u8], width: usize, q: i32) {
    fn pair(samples: &mut [u8], at: usize, stride: usize, q: i32) -> bool {
        let p = |i: usize| i32::from(samples[at + i * stride]);
        let strength = |i: usize| (2 * (p(i) - p(i + 3)) - 5 * (p(i + 1) - p(i + 2)) + 4) >> 3;
        let base = strength(2);
        if base.abs() >= q {
            return false;
        }
        let neighbor = strength(0).abs().min(strength(4).abs());
        let limit = (p(3) - p(4)) / 2;
        if neighbor >= base.abs() || limit == 0 {
            return false;
        }
        let delta = (5 * (base.signum() * neighbor - base) / 8).clamp(limit.min(0), limit.max(0));
        let a = (p(3) - delta) as u8;
        let b = (p(4) + delta) as u8;
        samples[at + 3 * stride] = a;
        samples[at + 4 * stride] = b;
        true
    }
    let height = samples.len() / width;
    for (extent, along, across, step) in [(height, width, width, 1), (width, height, 1, width)] {
        for edge in (8..extent).step_by(8) {
            for start in (0..along).step_by(4) {
                let at = (edge - 4) * across + start * step;
                if pair(samples, at + 2 * step, across, q) {
                    for i in [0, 1, 3] {
                        pair(samples, at + i * step, across, q);
                    }
                }
            }
        }
    }
}
