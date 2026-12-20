/// Coefficient reconstruction for MPEG-4 Part 2 rectangular 8 by 8 blocks.

pub(super) trait CoeffReader {
    fn bits(&mut self, count: u8) -> Result<u32, String>;
    fn bit(&mut self) -> Result<u32, String> {
        self.bits(1)
    }
}

pub(super) struct DecodedBlock {
    pub dc: i16,
    pub quantized: [i16; 64],
    pub samples: [i16; 64],
}

#[derive(Clone, Copy)]
pub(super) enum Scan {
    Zigzag,
    Horizontal,
    Vertical,
}

const HORIZONTAL_RANK: [u8; 64] = [
    0, 1, 2, 3, 10, 11, 12, 13, 4, 5, 8, 9, 17, 16, 15, 14, 6, 7, 19, 18, 26, 27, 28, 29, 20, 21,
    24, 25, 30, 31, 32, 33, 22, 23, 34, 35, 42, 43, 44, 45, 36, 37, 40, 41, 46, 47, 48, 49, 38, 39,
    50, 51, 56, 57, 58, 59, 52, 53, 54, 55, 60, 61, 62, 63,
];
const VERTICAL_RANK: [u8; 64] = [
    0, 4, 6, 20, 22, 36, 38, 52, 1, 5, 7, 21, 23, 37, 39, 53, 2, 8, 19, 24, 34, 40, 50, 54, 3, 9,
    18, 25, 35, 41, 51, 55, 10, 17, 26, 30, 42, 46, 56, 60, 11, 16, 27, 31, 43, 47, 57, 61, 12, 15,
    28, 32, 44, 48, 58, 62, 13, 14, 29, 33, 45, 49, 59, 63,
];

fn scan_position(scan: Scan, number: usize) -> usize {
    match scan {
        Scan::Zigzag => ZIGZAG[number],
        Scan::Horizontal => HORIZONTAL_RANK
            .iter()
            .position(|&rank| rank as usize == number)
            .expect("horizontal scan is a permutation"),
        Scan::Vertical => VERTICAL_RANK
            .iter()
            .position(|&rank| rank as usize == number)
            .expect("vertical scan is a permutation"),
    }
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn dc_scale(q: i32, chroma: bool) -> i32 {
    if chroma {
        if q < 5 {
            8
        } else if q < 25 {
            (q + 13) / 2
        } else {
            q - 6
        }
    } else if q < 5 {
        8
    } else if q < 9 {
        2 * q
    } else if q < 25 {
        q + 8
    } else {
        2 * q - 16
    }
}

fn read_dc<R: CoeffReader>(r: &mut R, chroma: bool) -> Result<i32, String> {
    const LUMA: [(u32, u8); 13] = [
        (3, 3),
        (3, 2),
        (2, 2),
        (2, 3),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 6),
        (1, 7),
        (1, 8),
        (1, 9),
        (1, 10),
        (1, 11),
    ];
    const CHROMA: [(u32, u8); 13] = [
        (3, 2),
        (2, 2),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 6),
        (1, 7),
        (1, 8),
        (1, 9),
        (1, 10),
        (1, 11),
        (1, 12),
    ];
    let table = if chroma { &CHROMA } else { &LUMA };
    let mut word = 0;
    for length in 1..=12 {
        word = (word << 1) | r.bit()?;
        if let Some((size, _)) = table
            .iter()
            .enumerate()
            .find(|(_, &(code, n))| n == length && code == word)
        {
            if size == 0 {
                return Ok(0);
            }
            let value = r.bits(size as u8)? as i32;
            if size > 8 && r.bit()? != 1 {
                return Err("MPEG-4 DC marker absent".into());
            }
            let threshold = 1 << (size - 1);
            return Ok(if value < threshold {
                value + 1 - (1 << size)
            } else {
                value
            });
        }
    }
    Err("Invalid MPEG-4 DC code".into())
}

fn vlc<R: CoeffReader>(r: &mut R, intra: bool) -> Result<(bool, usize, i32), String> {
    let (codes, runs, levels, first_last) = if intra {
        (&INTRA_CODES[..], &INTRA_RUNS[..], &INTRA_LEVELS[..], 67)
    } else {
        (&INTER_CODES[..], &INTER_RUNS[..], &INTER_LEVELS[..], 58)
    };
    let mut word = 0;
    for length in 1..=12 {
        word = (word << 1) | r.bit()?;
        if let Some(i) = codes
            .iter()
            .position(|&(code, n)| code == word && n == length)
        {
            if i == 102 {
                return escape(r, intra, codes, runs, levels, first_last);
            }
            let sign = r.bit()? != 0;
            let level = levels[i] as i32;
            return Ok((
                i >= first_last,
                runs[i] as usize,
                if sign { -level } else { level },
            ));
        }
    }
    Err("Invalid MPEG-4 coefficient code".into())
}

fn escape<R: CoeffReader>(
    r: &mut R,
    intra: bool,
    codes: &[(u32, u8)],
    runs: &[u8],
    levels: &[u8],
    first_last: usize,
) -> Result<(bool, usize, i32), String> {
    let mode = if r.bit()? == 0 {
        0
    } else if r.bit()? == 0 {
        1
    } else {
        2
    };
    if mode == 2 {
        let last = r.bit()? != 0;
        let run = r.bits(6)? as usize;
        if r.bit()? != 1 {
            return Err("MPEG-4 escape marker absent".into());
        }
        let raw = r.bits(12)? as i32;
        if r.bit()? != 1 {
            return Err("MPEG-4 escape marker absent".into());
        }
        let level = if raw & 0x800 != 0 { raw - 4096 } else { raw };
        if level == 0 {
            return Err("Zero MPEG-4 escape level".into());
        }
        return Ok((last, run, level));
    }
    let (last, mut run, mut level) = vlc_without_escape(r, codes, runs, levels, first_last)?;
    if mode == 0 {
        let maximum = (0..102)
            .filter(|&i| (i >= first_last) == last && runs[i] as usize == run)
            .map(|i| levels[i] as i32)
            .max()
            .unwrap_or(0);
        level = level.signum() * (level.abs() + maximum);
    } else {
        let maximum = (0..102)
            .filter(|&i| (i >= first_last) == last && levels[i] as i32 == level.abs())
            .map(|i| runs[i] as usize)
            .max()
            .unwrap_or(0);
        run += maximum + 1;
    }
    let _ = intra;
    Ok((last, run, level))
}

fn vlc_without_escape<R: CoeffReader>(
    r: &mut R,
    codes: &[(u32, u8)],
    runs: &[u8],
    levels: &[u8],
    first_last: usize,
) -> Result<(bool, usize, i32), String> {
    let mut word = 0;
    for length in 1..=12 {
        word = (word << 1) | r.bit()?;
        if let Some(i) = codes[..102]
            .iter()
            .position(|&(code, n)| code == word && n == length)
        {
            let sign = r.bit()? != 0;
            let level = levels[i] as i32;
            return Ok((
                i >= first_last,
                runs[i] as usize,
                if sign { -level } else { level },
            ));
        }
    }
    Err("Invalid MPEG-4 escape coefficient".into())
}

pub(super) fn decode_block<R: CoeffReader>(
    r: &mut R,
    intra: bool,
    chroma: bool,
    quant: u8,
    quant_type: bool,
    dc_separate: bool,
    ac_present: bool,
    dc_predictor: i16,
    matrix: Option<&[u8; 64]>,
) -> Result<DecodedBlock, String> {
    decode_block_with_prediction(
        r,
        intra,
        chroma,
        quant,
        quant_type,
        dc_separate,
        ac_present,
        dc_predictor,
        matrix,
        None,
        Scan::Zigzag,
    )
}

pub(super) fn decode_block_with_prediction<R: CoeffReader>(
    r: &mut R,
    intra: bool,
    chroma: bool,
    quant: u8,
    quant_type: bool,
    dc_separate: bool,
    ac_present: bool,
    dc_predictor: i16,
    matrix: Option<&[u8; 64]>,
    ac_adjustment: Option<&[i16; 64]>,
    scan: Scan,
) -> Result<DecodedBlock, String> {
    if !(1..=31).contains(&quant) {
        return Err("Invalid MPEG-4 quantizer".into());
    }
    if quant_type && matrix.is_none() {
        return Err("MPEG-4 matrix quantizer requires a matrix".into());
    }
    if intra && !dc_separate {
        return Err("MPEG-4 embedded intra DC is unsupported".into());
    }
    let mut quantized = [0_i16; 64];
    let mut next: usize = if intra && dc_separate { 1 } else { 0 };
    let mut dc = dc_predictor as i32;
    if intra && dc_separate {
        dc += read_dc(r, chroma)?;
        quantized[0] = i16::try_from(dc).map_err(|_| "MPEG-4 DC exceeds coefficient range")?;
    }
    while ac_present {
        let (last, run, level) = vlc(r, intra)?;
        next = next
            .checked_add(run)
            .ok_or("MPEG-4 coefficient index overflow")?;
        if next >= 64 {
            return Err("MPEG-4 coefficient run exceeds block".into());
        }
        quantized[scan_position(scan, next)] =
            i16::try_from(level).map_err(|_| "MPEG-4 level exceeds coefficient range")?;
        next += 1;
        if last {
            break;
        }
    }
    if let Some(prediction) = ac_adjustment {
        for i in 1..64 {
            quantized[i] = quantized[i]
                .checked_add(prediction[i])
                .ok_or("MPEG-4 AC prediction overflow")?;
        }
    }
    let mut coeff = [0_i32; 64];
    for i in 0..64 {
        let level = quantized[i] as i32;
        if intra && i == 0 {
            coeff[0] = (level * dc_scale(quant as i32, chroma)).clamp(-2048, 2047);
            continue;
        }
        if level == 0 {
            continue;
        }
        let q = quant as i32;
        let mag = if quant_type {
            let weight = matrix.ok_or("MPEG-4 matrix quantizer requires a matrix")?[i] as i32;
            if weight == 0 {
                return Err("Zero MPEG-4 quantization matrix entry".into());
            }
            ((2 * level.abs() + 1) * q * weight) / 32
        } else {
            (2 * level.abs() + 1) * q - (1 - q % 2)
        };
        coeff[i] = (level.signum() * mag).clamp(-2048, 2047);
    }
    if quant_type && coeff.iter().sum::<i32>() % 2 == 0 {
        coeff[63] ^= 1;
    }
    Ok(DecodedBlock {
        dc: dc.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        quantized,
        samples: idct(&coeff),
    })
}

/// Separable inverse cosine transform for 8 by 8 picture blocks. Keep
/// precision through both passes and round only when storing the samples.
pub(super) fn idct(input: &[i32; 64]) -> [i16; 64] {
    static BASIS: std::sync::OnceLock<[[f64; 8]; 8]> = std::sync::OnceLock::new();
    let matrix = BASIS.get_or_init(|| {
        std::array::from_fn(|x| {
            std::array::from_fn(|u| {
                if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos()
                }
            })
        })
    });
    let mut horizontal = [[0.0; 8]; 8];
    for (row, coefficients) in horizontal.iter_mut().zip(input.chunks_exact(8)) {
        for (sample, basis) in row.iter_mut().zip(matrix) {
            *sample = coefficients
                .iter()
                .zip(basis)
                .map(|(&c, &w)| f64::from(c) * w)
                .sum();
        }
    }
    std::array::from_fn(|index| {
        let sum: f64 = horizontal
            .iter()
            .zip(&matrix[index / 8])
            .map(|(row, &w)| row[index % 8] * w)
            .sum();
        (sum * 0.25).round() as i16
    })
}
const INTRA_CODES: [(u32, u8); 103] = [
    (0x2, 2),
    (0x6, 3),
    (0xf, 4),
    (0xd, 5),
    (0xc, 5),
    (0x15, 6),
    (0x13, 6),
    (0x12, 6),
    (0x17, 7),
    (0x1f, 8),
    (0x1e, 8),
    (0x1d, 8),
    (0x25, 9),
    (0x24, 9),
    (0x23, 9),
    (0x21, 9),
    (0x21, 10),
    (0x20, 10),
    (0xf, 10),
    (0xe, 10),
    (0x7, 11),
    (0x6, 11),
    (0x20, 11),
    (0x21, 11),
    (0x50, 12),
    (0x51, 12),
    (0x52, 12),
    (0xe, 4),
    (0x14, 6),
    (0x16, 7),
    (0x1c, 8),
    (0x20, 9),
    (0x1f, 9),
    (0xd, 10),
    (0x22, 11),
    (0x53, 12),
    (0x55, 12),
    (0xb, 5),
    (0x15, 7),
    (0x1e, 9),
    (0xc, 10),
    (0x56, 12),
    (0x11, 6),
    (0x1b, 8),
    (0x1d, 9),
    (0xb, 10),
    (0x10, 6),
    (0x22, 9),
    (0xa, 10),
    (0xd, 6),
    (0x1c, 9),
    (0x8, 10),
    (0x12, 7),
    (0x1b, 9),
    (0x54, 12),
    (0x14, 7),
    (0x1a, 9),
    (0x57, 12),
    (0x19, 8),
    (0x9, 10),
    (0x18, 8),
    (0x23, 11),
    (0x17, 8),
    (0x19, 9),
    (0x18, 9),
    (0x7, 10),
    (0x58, 12),
    (0x7, 4),
    (0xc, 6),
    (0x16, 8),
    (0x17, 9),
    (0x6, 10),
    (0x5, 11),
    (0x4, 11),
    (0x59, 12),
    (0xf, 6),
    (0x16, 9),
    (0x5, 10),
    (0xe, 6),
    (0x4, 10),
    (0x11, 7),
    (0x24, 11),
    (0x10, 7),
    (0x25, 11),
    (0x13, 7),
    (0x5a, 12),
    (0x15, 8),
    (0x5b, 12),
    (0x14, 8),
    (0x13, 8),
    (0x1a, 8),
    (0x15, 9),
    (0x14, 9),
    (0x13, 9),
    (0x12, 9),
    (0x11, 9),
    (0x26, 11),
    (0x27, 11),
    (0x5c, 12),
    (0x5d, 12),
    (0x5e, 12),
    (0x5f, 12),
    (0x3, 7),
];
const INTRA_LEVELS: [u8; 102] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2,
    3, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const INTRA_RUNS: [u8; 102] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 9, 9, 10,
    11, 12, 13, 14, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20,
];
const INTER_CODES: [(u32, u8); 103] = [
    (0x2, 2),
    (0xf, 4),
    (0x15, 6),
    (0x17, 7),
    (0x1f, 8),
    (0x25, 9),
    (0x24, 9),
    (0x21, 10),
    (0x20, 10),
    (0x7, 11),
    (0x6, 11),
    (0x20, 11),
    (0x6, 3),
    (0x14, 6),
    (0x1e, 8),
    (0xf, 10),
    (0x21, 11),
    (0x50, 12),
    (0xe, 4),
    (0x1d, 8),
    (0xe, 10),
    (0x51, 12),
    (0xd, 5),
    (0x23, 9),
    (0xd, 10),
    (0xc, 5),
    (0x22, 9),
    (0x52, 12),
    (0xb, 5),
    (0xc, 10),
    (0x53, 12),
    (0x13, 6),
    (0xb, 10),
    (0x54, 12),
    (0x12, 6),
    (0xa, 10),
    (0x11, 6),
    (0x9, 10),
    (0x10, 6),
    (0x8, 10),
    (0x16, 7),
    (0x55, 12),
    (0x15, 7),
    (0x14, 7),
    (0x1c, 8),
    (0x1b, 8),
    (0x21, 9),
    (0x20, 9),
    (0x1f, 9),
    (0x1e, 9),
    (0x1d, 9),
    (0x1c, 9),
    (0x1b, 9),
    (0x1a, 9),
    (0x22, 11),
    (0x23, 11),
    (0x56, 12),
    (0x57, 12),
    (0x7, 4),
    (0x19, 9),
    (0x5, 11),
    (0xf, 6),
    (0x4, 11),
    (0xe, 6),
    (0xd, 6),
    (0xc, 6),
    (0x13, 7),
    (0x12, 7),
    (0x11, 7),
    (0x10, 7),
    (0x1a, 8),
    (0x19, 8),
    (0x18, 8),
    (0x17, 8),
    (0x16, 8),
    (0x15, 8),
    (0x14, 8),
    (0x13, 8),
    (0x18, 9),
    (0x17, 9),
    (0x16, 9),
    (0x15, 9),
    (0x14, 9),
    (0x13, 9),
    (0x12, 9),
    (0x11, 9),
    (0x7, 10),
    (0x6, 10),
    (0x5, 10),
    (0x4, 10),
    (0x24, 11),
    (0x25, 11),
    (0x26, 11),
    (0x27, 11),
    (0x58, 12),
    (0x59, 12),
    (0x5a, 12),
    (0x5b, 12),
    (0x5c, 12),
    (0x5d, 12),
    (0x5e, 12),
    (0x5f, 12),
    (0x3, 7),
];
const INTER_LEVELS: [u8; 102] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3,
    1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
];
const INTER_RUNS: [u8; 102] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
];

#[cfg(test)]
mod tests {
    use super::*;

    struct Bits<'a>(&'a str);
    impl CoeffReader for Bits<'_> {
        fn bits(&mut self, count: u8) -> Result<u32, String> {
            if self.0.len() < count as usize {
                return Err("Truncated bitstream".into());
            }
            let (head, tail) = self.0.split_at(count as usize);
            self.0 = tail;
            u32::from_str_radix(head, 2).map_err(|_| "Invalid test bits".into())
        }
    }

    #[test]
    fn dc_only_intra_produces_constant_pixels() {
        // Luma DC size zero code; predictor 128 and scale eight give 1024.
        let mut bits = Bits("011");
        let block = decode_block(&mut bits, true, false, 1, false, true, false, 128, None).unwrap();
        assert_eq!(block.dc, 128);
        assert!(block.samples.iter().all(|&p| p == 128));
        assert!(bits.0.is_empty());
    }

    #[test]
    fn inter_last_coefficient_and_truncation() {
        // Last, run zero, positive level one, followed by the sign bit.
        let mut bits = Bits("01110");
        let block = decode_block(&mut bits, false, false, 8, false, false, true, 0, None).unwrap();
        assert!(block.samples.iter().all(|&p| p == 3));
        assert!(bits.0.is_empty());
        let mut bits = Bits("0111");
        assert!(decode_block(&mut bits, false, false, 8, false, false, true, 0, None).is_err());
    }

    #[test]
    fn rejects_invalid_quantizer_and_matrix_state() {
        let mut bits = Bits("");
        assert!(decode_block(&mut bits, false, false, 0, false, false, false, 0, None).is_err());
        assert!(decode_block(&mut bits, false, false, 8, true, false, false, 0, None).is_err());
    }

    #[test]
    fn alternate_scans_are_complete_and_predict_before_quantization() {
        for scan in [Scan::Zigzag, Scan::Horizontal, Scan::Vertical] {
            let mut seen = [false; 64];
            for number in 0..64 {
                let place = scan_position(scan, number);
                assert!(!seen[place]);
                seen[place] = true;
            }
        }
        let mut prediction = [0_i16; 64];
        prediction[1] = 2;
        let mut bits = Bits("011");
        let block = decode_block_with_prediction(
            &mut bits,
            true,
            false,
            8,
            false,
            true,
            false,
            128,
            None,
            Some(&prediction),
            Scan::Horizontal,
        )
        .unwrap();
        assert_eq!(block.quantized[1], 2);
        assert!(block.samples.iter().any(|&value| value != 128));
    }
}
