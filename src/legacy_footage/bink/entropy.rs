//! Bink 2g slice entropy syntax. Values here describe the published wire format;
//! reconstruction and spatial prediction belong to the picture decoder.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockType {
    Motion,
    Inter,
    Skip,
    Intra,
}

pub(super) struct EntropyReader<'a> {
    data: &'a [u8],
    bit: usize,
    recent_types: [BlockType; 4],
}

impl<'a> EntropyReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit: 0,
            recent_types: [
                BlockType::Motion,
                BlockType::Inter,
                BlockType::Skip,
                BlockType::Intra,
            ],
        }
    }

    pub(super) fn reset_row(&mut self) {
        self.recent_types = [
            BlockType::Motion,
            BlockType::Inter,
            BlockType::Skip,
            BlockType::Intra,
        ];
    }

    pub(super) fn bits(&mut self, count: usize) -> Result<u32, String> {
        if count > 32
            || self
                .bit
                .checked_add(count)
                .is_none_or(|end| end > self.data.len().saturating_mul(8))
        {
            return Err("Bink 2 slice is truncated".into());
        }
        let mut value = 0u32;
        for shift in 0..count {
            let offset = self.bit + shift;
            value |= u32::from((self.data[offset / 8] >> (offset % 8)) & 1) << shift;
        }
        self.bit += count;
        Ok(value)
    }

    pub(super) fn bit(&mut self) -> Result<bool, String> {
        Ok(self.bits(1)? != 0)
    }

    pub(super) fn unary(&mut self, terminator: bool, limit: usize) -> Result<usize, String> {
        let mut value = 0;
        while value < limit && self.bit()? != terminator {
            value += 1;
        }
        Ok(value)
    }

    pub(super) fn block_type(&mut self, keyframe: bool) -> Result<BlockType, String> {
        if keyframe {
            return Ok(BlockType::Intra);
        }
        let index = self.unary(true, 3)?;
        let selected = match index {
            2 => self.recent_types[3],
            3 => self.recent_types[2],
            _ => self.recent_types[index],
        };
        match index {
            1 => self.recent_types.swap(0, 1),
            2 => self.recent_types.swap(2, 3),
            3 => self.recent_types.swap(1, 2),
            _ => {}
        }
        Ok(selected)
    }

    pub(super) fn quant_delta(&mut self) -> Result<i32, String> {
        let mut delta = self.unary(true, 4)? as i32;
        if delta == 3 {
            delta += i32::from(self.bit()?);
        } else if delta == 4 {
            delta += self.bits(5)? as i32 + 1;
        }
        if delta != 0 && self.bit()? {
            delta = -delta;
        }
        Ok(delta)
    }

    pub(super) fn luma_cbp(&mut self, previous: u32, frame_flags: u32) -> Result<u32, String> {
        let count = (previous as u16).count_ones();
        let inverted = count >= 8;
        let minority = if inverted { 16 - count } else { count };
        let mut pattern = 0u32;
        if !self.bit()? {
            if minority > 3 {
                pattern = self.bits(16)?;
            } else {
                for shift in (0..16).step_by(4) {
                    if !self.bit()? {
                        pattern |= self.bits(4)? << shift;
                    }
                }
            }
        }
        if inverted {
            pattern ^= 0xffff;
        }
        if (frame_flags & 0x40000 == 0 || pattern != 0) && self.bit()? {
            pattern |= pattern << 16;
        }
        Ok(pattern)
    }

    pub(super) fn chroma_cbp(&mut self, previous: u32) -> Result<u32, String> {
        if self.bit()? {
            let low = previous & 15;
            let full = matches!(low, 3 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 | 14 | 15);
            Ok((previous & 0xf0000) | if full { 15 } else { 0 })
        } else {
            let low = self.bits(4)?;
            Ok(low | if self.bit()? { low << 16 } else { 0 })
        }
    }

    pub(super) fn dc_delta(&mut self) -> Result<i32, String> {
        let code = self.unary(false, 12)?;
        let mut value = if code >= 4 {
            (1i32 << (code - 3)) + self.bits(code - 3)? as i32 + 2
        } else {
            code as i32
        };
        if value != 0 && self.bit()? {
            value = -value;
        }
        Ok(value)
    }

    pub(super) fn dc_deltas(&mut self, count: usize) -> Result<[i32; 16], String> {
        if count != 4 && count != 16 {
            return Err("Bink 2 DC group size is invalid".into());
        }
        let mut deltas = [0; 16];
        if self.bit()? {
            for delta in deltas.iter_mut().take(count) {
                *delta = self.dc_delta()?;
            }
        }
        Ok(deltas)
    }

    fn code(&mut self, table: &[(u16, u8)]) -> Result<usize, String> {
        let mut value = 0u32;
        for width in 1..=9 {
            value |= self.bits(1)? << (width - 1);
            if let Some(index) = table
                .iter()
                .position(|&(code, bits)| bits as usize == width && u32::from(code) == value)
            {
                return Ok(index);
            }
        }
        Err("Invalid Bink 2 entropy codeword".into())
    }

    pub(super) fn ac_levels(
        &mut self,
        alternate: bool,
        scan: &[usize; 64],
    ) -> Result<[i32; 64], String> {
        let mut values = [0i32; 64];
        let mut index = 1usize;
        let mut literal_run = 0usize;
        while index < 64 {
            if literal_run == 0 {
                let skip = self.code(if alternate {
                    &SKIP_PRIMARY
                } else {
                    &SKIP_ALTERNATE
                })?;
                match skip {
                    11 => index += self.bits(6)? as usize,
                    12 => break,
                    13 => literal_run = 6,
                    other => index += other,
                }
                if index >= 64 {
                    break;
                }
            } else {
                literal_run -= 1;
            }
            let prefix = self.unary(false, 12)? + 1;
            let mut level = if prefix >= 4 {
                (1i32 << (prefix - 3)) + self.bits(prefix - 3)? as i32 + 2
            } else {
                prefix as i32
            };
            if self.bit()? {
                level = -level;
            }
            let slot = values
                .get_mut(scan[index])
                .ok_or("Invalid Bink 2 coefficient scan")?;
            *slot = level;
            index += 1;
        }
        Ok(values)
    }

    pub(super) fn motion_vectors_with_count(&mut self) -> Result<([(i32, i32); 4], bool), String> {
        let single = self.bit()?;
        let mut vectors = [(0, 0); 4];
        let count = if single { 1 } else { 4 };
        for axis in 0..2 {
            for vector in vectors.iter_mut().take(count) {
                if axis == 0 {
                    vector.0 = self.motion_component()?;
                } else {
                    vector.1 = self.motion_component()?;
                }
            }
        }
        if single {
            let first = vectors[0];
            vectors.fill(first);
        }
        Ok((vectors, single))
    }

    fn motion_component(&mut self) -> Result<i32, String> {
        const VALUES: [i32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -7, -6, -5, -4, -3, -2, -1, i32::MIN];
        let symbol = VALUES[self.code(&MOTION)?];
        if symbol != i32::MIN {
            return Ok(symbol);
        }
        let bits = self.unary(true, 12)? + 4;
        let coded = self.bits(bits)? as i64 + (1i64 << bits) - 1;
        let value = if coded & 1 != 0 {
            -(coded >> 1) - 1
        } else {
            coded >> 1
        };
        i32::try_from(value).map_err(|_| "Bink 2 motion difference overflows".into())
    }
}

// Wire codewords are format facts, stored in LSB-first form.
const SKIP_PRIMARY: [(u16, u8); 14] = [
    (0x01, 1),
    (0x04, 3),
    (0x00, 4),
    (0x08, 4),
    (0x02, 5),
    (0x32, 7),
    (0x0a, 5),
    (0x12, 6),
    (0x3a, 7),
    (0x7a, 8),
    (0xfa, 8),
    (0x72, 7),
    (0x06, 3),
    (0x1a, 6),
];
const SKIP_ALTERNATE: [(u16, u8); 14] = [
    (0x01, 1),
    (0x00, 3),
    (0x04, 4),
    (0x2c, 9),
    (0x6c, 9),
    (0x0c, 7),
    (0x4c, 7),
    (0xac, 9),
    (0xec, 8),
    (0x12c, 9),
    (0x16c, 9),
    (0x1ac, 9),
    (0x02, 2),
    (0x1c, 5),
];
const MOTION: [(u16, u8); 16] = [
    (0x01, 1),
    (0x06, 3),
    (0x0c, 5),
    (0x1c, 5),
    (0x18, 7),
    (0x38, 7),
    (0x58, 7),
    (0x78, 7),
    (0x68, 7),
    (0x48, 7),
    (0x28, 7),
    (0x08, 7),
    (0x14, 5),
    (0x04, 5),
    (0x02, 3),
    (0x00, 4),
];
