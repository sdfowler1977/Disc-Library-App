//! Arithmetic bins for the HEVC Main picture syntax.

use super::{BitReader, R, TRANSITION_LPS, TRANSITION_MPS};

// ITU-T H.265 rangeTabLps, indexed by probability state and quantized range.
const RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

#[derive(Clone, Copy)]
pub(super) struct Context {
    state: u8,
    mps: u8,
}

impl Context {
    pub(super) fn new(init_value: u8, qp: i32) -> Self {
        let slope = i32::from(init_value >> 4) * 5 - 45;
        let offset = i32::from(init_value & 15) * 8 - 16;
        let pre = ((slope * qp.clamp(0, 51)) >> 4)
            .saturating_add(offset)
            .clamp(1, 126);
        if pre <= 63 {
            Self {
                state: (63 - pre) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre - 64) as u8,
                mps: 1,
            }
        }
    }
}

pub(super) struct Decoder<'a, 'b> {
    bits: &'a mut BitReader<'b>,
    range: u32,
    offset: u32,
}

impl<'a, 'b> Decoder<'a, 'b> {
    pub(super) fn bit_position(&self) -> usize {
        self.bits.position
    }

    pub(super) fn new(bits: &'a mut BitReader<'b>) -> R<Self> {
        Ok(Self {
            offset: bits.bits(9)?,
            bits,
            range: 510,
        })
    }

    pub(super) fn bin(&mut self, context: &mut Context) -> R<bool> {
        let q = ((self.range >> 6) & 3) as usize;
        let lps = u32::from(RANGE_LPS[usize::from(context.state)][q]);
        self.range -= lps;
        let value = if self.offset >= self.range {
            self.offset -= self.range;
            self.range = lps;
            let value = 1 - context.mps;
            if context.state == 0 {
                context.mps ^= 1;
            }
            context.state = TRANSITION_LPS[usize::from(context.state)];
            value
        } else {
            context.state = TRANSITION_MPS[usize::from(context.state)];
            context.mps
        };
        self.renormalize()?;
        Ok(value != 0)
    }

    pub(super) fn bypass(&mut self) -> R<bool> {
        self.offset = (self.offset << 1) | u32::from(self.bits.bit()?);
        if self.offset >= self.range {
            self.offset -= self.range;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub(super) fn terminate(&mut self) -> R<bool> {
        self.range -= 2;
        if self.offset >= self.range {
            return Ok(true);
        }
        self.renormalize()?;
        Ok(false)
    }

    fn renormalize(&mut self) -> R<()> {
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | u32::from(self.bits.bit()?);
        }
        Ok(())
    }
}
