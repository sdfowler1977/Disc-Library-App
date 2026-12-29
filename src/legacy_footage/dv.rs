//! IEC 61834 standard-definition DV frame decoding.
//!
//! DIF is the transport boundary: a picture is rebuilt from its shuffled
//! macroblocks and its PCM is unshuffled from the audio DIF blocks.

use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;

const BLOCK: usize = 80;
const SEQUENCE: usize = 150;
const FRAME_525: usize = 120_000;
const FRAME_625: usize = 144_000;

#[derive(Clone, Copy)]
struct Geometry {
    pal: bool,
    width: usize,
    height: usize,
    sequences: usize,
    fps: (u32, u32),
}

#[derive(Clone, Copy)]
struct AudioInfo {
    rate: u32,
    channels: usize,
    bits: u8,
    samples: usize,
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.at)
    }
    fn read(&mut self, count: usize) -> Result<u32, String> {
        if count > 24 || self.remaining() < count {
            return Err("Truncated DV coefficient data".into());
        }
        let mut value = 0u32;
        for _ in 0..count {
            let byte = self.data[self.at >> 3];
            value = (value << 1) | u32::from((byte >> (7 - (self.at & 7))) & 1);
            self.at += 1;
        }
        Ok(value)
    }
}

fn signed(value: u32, bits: u32) -> i32 {
    let sign = 1u32 << (bits - 1);
    if value & sign != 0 {
        (value as i32) - (1i32 << bits)
    } else {
        value as i32
    }
}

fn geometry(frame: &[u8]) -> Result<Geometry, String> {
    if frame.len() < BLOCK || frame[0] >> 5 != 0 || frame[1] & 0x0f != 0x07 || frame[1] >> 4 != 0 {
        return Err("DV frame has no valid DIF sequence header".into());
    }
    let pal = frame[3] & 0x80 != 0;
    let (sequences, fps) = if pal {
        (12, (25, 1))
    } else {
        (10, (30_000, 1_001))
    };
    let expected = sequences * SEQUENCE * BLOCK;
    if frame.len() != expected {
        return Err(format!(
            "DV frame is {} bytes, expected {expected}",
            frame.len()
        ));
    }
    for seq in 0..sequences {
        let header = &frame[seq * SEQUENCE * BLOCK..][..BLOCK];
        if header[0] >> 5 != 0
            || header[1] & 0x0f != 0x07
            || usize::from(header[1] >> 4) != seq
            || (header[3] & 0x80 != 0) != pal
        {
            return Err("DV frame mixes incompatible DIF sequence headers".into());
        }
    }
    Ok(Geometry {
        pal,
        width: 720,
        height: if pal { 576 } else { 480 },
        sequences,
        fps,
    })
}

fn audio_info(frame: &[u8], g: Geometry) -> Result<Option<AudioInfo>, String> {
    let mut pack = None;
    for seq in 0..g.sequences {
        let start = seq * SEQUENCE * BLOCK;
        for block in [6usize, 22, 38, 54, 70, 86, 102, 118, 134] {
            let at = start + block * BLOCK;
            let dif = &frame[at..at + BLOCK];
            if dif[0] >> 5 == 3 {
                for p in [3usize] {
                    if dif[p] == 0x50 {
                        pack = Some(&dif[p..p + 5]);
                        break;
                    }
                }
            }
            if pack.is_some() {
                break;
            }
        }
        if pack.is_some() {
            break;
        }
    }
    let Some(p) = pack else {
        return Ok(None);
    };
    let rate = match (p[4] >> 3) & 7 {
        0 => 48_000,
        1 => 44_100,
        2 => 32_000,
        _ => return Err("Unsupported DV PCM sample rate".into()),
    };
    let quant = p[4] & 7;
    let (bits, channels) = match quant {
        0 => (16, 2),
        1 if rate == 32_000 => (12, 4),
        _ => return Err("Unsupported DV PCM quantization".into()),
    };
    let minimum = match (g.pal, rate) {
        (false, 48_000) => 1_580,
        (false, 44_100) => 1_452,
        (false, 32_000) => 1_053,
        (true, 48_000) => 1_896,
        (true, 44_100) => 1_742,
        (true, 32_000) => 1_264,
        _ => return Err("Unsupported DV PCM mode".into()),
    };
    Ok(Some(AudioInfo {
        rate,
        channels,
        bits,
        samples: minimum + usize::from(p[1] & 0x3f),
    }))
}

fn audio_block(frame: &[u8], g: Geometry, track: usize, sync: usize) -> Result<&[u8], String> {
    if track >= g.sequences || sync >= 9 {
        return Err("Invalid DV audio shuffle position".into());
    }
    let at = track * SEQUENCE * BLOCK + (6 + sync * 16) * BLOCK;
    frame
        .get(at..at + BLOCK)
        .ok_or_else(|| "Truncated DV audio DIF block".into())
}

fn nonlinear_12(value: u16) -> i16 {
    let signed = if value & 0x800 != 0 {
        (value | 0xf000) as i16
    } else {
        value as i16
    };
    let exponent = usize::from((value >> 8) & 15);
    if !(2..=13).contains(&exponent) {
        return signed;
    }
    if exponent < 8 {
        let shift = exponent - 1;
        ((i32::from(signed) - (256 * shift as i32)) << shift) as i16
    } else {
        let shift = 14 - exponent;
        (((i32::from(signed) + (256 * shift as i32) + 1) << shift) - 1) as i16
    }
}

fn sample_at(
    frame: &[u8],
    g: Geometry,
    n: usize,
    channel_group: usize,
    info: AudioInfo,
) -> Result<[f32; 2], String> {
    let track_span = if g.pal { 6 } else { 5 };
    let track = ((n / 3 + 2 * (n % 3)) % track_span) + channel_group * track_span;
    let sync = 3 * (n % 3) + (n % if g.pal { 54 } else { 45 }) / if g.pal { 18 } else { 15 };
    let divisor = if g.pal { 54 } else { 45 };
    let stride = if info.bits == 16 { 2 } else { 3 };
    let byte = 8 + (n / divisor) * stride;
    let block = audio_block(frame, g, track, sync)?;
    if info.bits == 16 {
        let raw = i16::from_be_bytes([block[byte], block[byte + 1]]);
        let value = f32::from(raw) / 32768.0;
        Ok([value, 0.0])
    } else {
        let left = (u16::from(block[byte]) << 4) | u16::from(block[byte + 2] >> 4);
        let right = (u16::from(block[byte + 1]) << 4) | u16::from(block[byte + 2] & 15);
        let a = if left == 0x800 { 0 } else { nonlinear_12(left) };
        let b = if right == 0x800 {
            0
        } else {
            nonlinear_12(right)
        };
        Ok([f32::from(a) / 32768.0, f32::from(b) / 32768.0])
    }
}

fn decode_audio(frame: &[u8], g: Geometry, info: AudioInfo) -> Result<Vec<f32>, String> {
    let samples_per_audio_block = if info.bits == 16 { 36 } else { 24 };
    let max = (g.sequences / 2) * 9 * samples_per_audio_block;
    if info.samples > max {
        return Err("DV PCM frame sample count exceeds its DIF capacity".into());
    }
    let mut result = Vec::with_capacity(info.samples * info.channels);
    for n in 0..info.samples {
        if info.bits == 16 {
            for channel in 0..2 {
                let sample = sample_at(frame, g, n, channel, info)?[0];
                result.push(sample);
            }
        } else {
            for group in 0..2 {
                let pair = sample_at(frame, g, n, group, info)?;
                result.extend_from_slice(&pair);
            }
        }
    }
    Ok(result)
}

// The short coefficient words are the low-amplitude portion of the IEC VLC
// table. Long zero runs and high amplitudes use the two specified escape forms.
const SHORT_VLC: &[(u16, u8, u8, u8)] = &[
    (0b00, 2, 0, 1),
    (0b010, 3, 0, 2),
    (0b0111, 4, 1, 1),
    (0b1000, 4, 0, 3),
    (0b1001, 4, 0, 4),
    (0b10100, 5, 2, 1),
    (0b10101, 5, 1, 2),
    (0b10110, 5, 0, 5),
    (0b10111, 5, 0, 6),
    (0b110000, 6, 3, 1),
    (0b110001, 6, 4, 1),
    (0b110010, 6, 0, 7),
    (0b110011, 6, 0, 8),
    (0b1101000, 7, 5, 1),
    (0b1101001, 7, 6, 1),
    (0b1101010, 7, 2, 2),
    (0b1101011, 7, 1, 3),
    (0b1101100, 7, 1, 4),
    (0b1101101, 7, 0, 9),
    (0b1101110, 7, 0, 10),
    (0b1101111, 7, 0, 11),
    (0b11100000, 8, 7, 1),
    (0b11100001, 8, 8, 1),
    (0b11100010, 8, 9, 1),
    (0b11100011, 8, 10, 1),
    (0b11100100, 8, 3, 2),
    (0b11100101, 8, 4, 2),
    (0b11100110, 8, 2, 3),
    (0b11100111, 8, 1, 5),
    (0b11101000, 8, 1, 6),
    (0b11101001, 8, 1, 7),
    (0b11101010, 8, 0, 12),
    (0b11101011, 8, 0, 13),
    (0b11101100, 8, 0, 14),
    (0b11101101, 8, 0, 15),
    (0b11101110, 8, 0, 16),
    (0b11101111, 8, 0, 17),
];

fn decode_pair(bits: &mut Bits<'_>) -> Result<Option<(usize, i32)>, String> {
    let start = bits.at;
    let mut code = 0u16;
    for length in 1..=15u8 {
        code = (code << 1) | bits.read(1)? as u16;
        if length == 4 && code == 0b0110 {
            return Ok(None);
        }
        if length == 7 && code >> 0 == 0b1111110 {
            let run = bits.read(6)? as usize;
            if run < 6 {
                return Err("Invalid DV zero-run escape".into());
            }
            return Ok(Some((run, 0)));
        }
        if length == 7 && code == 0b1111111 {
            let amp = bits.read(8)? as i32;
            let sign = bits.read(1)?;
            if amp < 23 {
                return Err("Invalid DV amplitude escape".into());
            }
            return Ok(Some((0, if sign != 0 { -amp } else { amp })));
        }
        if let Some((_, _, run, amp)) = SHORT_VLC
            .iter()
            .find(|(word, size, _, _)| *size == length && *word == code)
        {
            let sign = bits.read(1)?;
            return Ok(Some((
                usize::from(*run),
                if sign != 0 {
                    -i32::from(*amp)
                } else {
                    i32::from(*amp)
                },
            )));
        }
        if length >= 4 && code & ((1 << length) - 1) == 0b0110 {
            break;
        }
    }
    bits.at = start;
    Err("Unsupported or invalid DV coefficient code".into())
}

fn scan(mode: bool, position: usize) -> (usize, usize) {
    if mode {
        const ORDER: [u8; 64] = [
            0, 8, 1, 9, 16, 24, 2, 10, 17, 25, 32, 40, 48, 56, 33, 41, 18, 26, 3, 11, 4, 12, 19,
            27, 34, 42, 49, 57, 50, 58, 35, 43, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 51, 59, 52,
            60, 37, 45, 22, 30, 7, 15, 23, 31, 38, 46, 53, 61, 54, 62, 39, 47, 55, 63,
        ];
        let at = usize::from(ORDER[position]);
        (at & 7, at >> 3)
    } else {
        let (mut x, mut y) = (0usize, 0usize);
        let mut index = 0usize;
        for sum in 0usize..=14 {
            let low = sum.saturating_sub(7);
            let high = sum.min(7);
            if sum & 1 == 0 {
                for row in low..=high {
                    x = sum - row;
                    y = row;
                    if index == position {
                        return (x, y);
                    }
                    index += 1;
                }
            } else {
                for row in (low..=high).rev() {
                    x = sum - row;
                    y = row;
                    if index == position {
                        return (x, y);
                    }
                    index += 1;
                }
            }
        }
        (x, y)
    }
}

fn idct(coeff: &[i32; 64], mode: bool) -> [u8; 64] {
    if coeff[1..].iter().all(|&value| value == 0) {
        let value = (f64::from(coeff[0]) / 8.0 + 128.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        return [value; 64];
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f64;
            for v in 0..8 {
                let cv = if v == 0 { 0.7071067811865476 } else { 1.0 };
                for h in 0..8 {
                    let ch = if h == 0 { 0.7071067811865476 } else { 1.0 };
                    let index = v * 8 + h;
                    let c = f64::from(coeff[index]);
                    let a = (std::f64::consts::PI * ((2 * x + 1) * h) as f64 / 16.0).cos();
                    let b = (std::f64::consts::PI * ((2 * y + 1) * v) as f64 / 16.0).cos();
                    sum += ch * cv * c * a * b;
                }
            }
            let value = (sum / 4.0 + 128.0).round();
            out[y * 8 + x] = value.clamp(0.0, 255.0) as u8;
        }
    }
    let _ = mode;
    out
}

fn inverse_weight(h: usize, v: usize, mode: bool) -> f64 {
    let c = |m: usize| (std::f64::consts::PI * m as f64 / 16.0).cos();
    let w = [
        1.0,
        c(4) / (4.0 * c(7) * c(2)),
        c(4) / (2.0 * c(6)),
        1.0 / (2.0 * c(5)),
        7.0 / 8.0,
        c(4) / c(3),
        c(4) / c(2),
        c(4) / c(1),
    ];
    let vertical = if mode {
        if v < 4 {
            2 * v
        } else {
            2 * (v - 4)
        }
    } else {
        v
    };
    let weight = if h == 0 && v == 0 {
        0.25
    } else {
        w[h] * w[vertical] / 2.0
    };
    16384.0 / weight
}

fn quant_shift(qno: usize, area: usize) -> u32 {
    const SHIFT: [[u8; 4]; 22] = [
        [3, 3, 4, 4],
        [3, 3, 4, 4],
        [2, 3, 3, 4],
        [2, 3, 3, 4],
        [2, 2, 3, 3],
        [2, 2, 3, 3],
        [1, 2, 2, 3],
        [1, 2, 2, 3],
        [1, 1, 2, 2],
        [1, 1, 2, 2],
        [0, 1, 1, 2],
        [0, 1, 1, 2],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ];
    u32::from(SHIFT[qno.min(21)][area.min(3)])
}

#[derive(Clone, Copy)]
struct DctBlock {
    dc: i32,
    mode: bool,
    class: usize,
    qno: usize,
    chroma: bool,
}

fn read_macroblock(block: &[u8]) -> Result<([DctBlock; 6], [Vec<u8>; 6]), String> {
    if block.len() != BLOCK || block[0] >> 5 != 4 {
        return Err("Invalid DV video DIF block".into());
    }
    let qno = usize::from(block[3] & 15);
    let mut regions = [(0usize, 14usize); 4];
    regions[0] = (4, 14);
    regions[1] = (18, 14);
    regions[2] = (32, 14);
    regions[3] = (46, 14);
    let (mut dc, mut modes, mut classes) = ([0i32; 6], [false; 6], [0usize; 6]);
    let mut ac: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::new());
    for i in 0..6 {
        let (start, len) = if i < 4 {
            regions[i]
        } else if i == 4 {
            (60, 10)
        } else {
            (70, 10)
        };
        let region = &block[start..start + len];
        let mut bits = Bits::new(region);
        dc[i] = signed(bits.read(9)?, 9);
        modes[i] = bits.read(1)? != 0;
        classes[i] = bits.read(2)? as usize;
        // Preserve the coded bits within each DCT's own region. Packing one
        // bit into a byte would change every VLC, and concatenating regions
        // would let a truncated coefficient consume the next block's header.
        ac[i] = region.to_vec();
    }
    let blocks = std::array::from_fn(|i| DctBlock {
        dc: dc[i],
        mode: modes[i],
        class: classes[i],
        qno,
        chroma: i >= 4,
    });
    Ok((blocks, ac))
}

fn decode_segment(
    macros: [&[u8]; 5],
    blocks_out: &mut Vec<([u8; 64], usize, usize, usize)>,
    g: Geometry,
    seq: usize,
    slot: usize,
) -> Result<(), String> {
    let mut desc = Vec::with_capacity(30);
    let mut ac = Vec::with_capacity(30);
    for mac in macros {
        let (blocks, bits) = read_macroblock(mac)?;
        desc.extend_from_slice(&blocks);
        ac.extend(bits);
    }
    let mut coefficients = vec![[0i32; 64]; 30];
    for (i, dct) in desc.iter().enumerate() {
        coefficients[i][0] = dct.dc * 4;
    }
    for (i, dct) in desc.iter().enumerate() {
        let mut bitstream = Bits {
            data: &ac[i],
            at: 12,
        };
        let mut position = 1usize;
        loop {
            let Some((run, level)) = decode_pair(&mut bitstream)? else {
                break;
            };
            position = position
                .checked_add(run)
                .ok_or("DV coefficient position overflow")?;
            if level == 0 {
                if position >= 64 {
                    break;
                }
                continue;
            }
            if position >= 64 {
                return Err("DV AC coefficient exceeds its DCT block".into());
            }
            let (h, v) = scan(dct.mode, position);
            let area = match position {
                0..=5 => 0,
                6..=20 => 1,
                21..=42 => 2,
                _ => 3,
            };
            let inverse = inverse_weight(h, v, dct.mode);
            let shift = quant_shift(dct.qno + [6, 3, 0, 1][dct.class], area);
            let factor =
                inverse * f64::from(1u32 << (shift + 1)) * if dct.chroma { 2.0 } else { 1.0 };
            coefficients[i][v * 8 + h] = (f64::from(level) * factor / 16384.0).round() as i32;
            position += 1;
        }
        let pixels = idct(&coefficients[i], dct.mode);
        let m = i / 6;
        let plane = i % 6;
        let (x, y) = macroblock_xy(g, seq, slot, m)?;
        blocks_out.push((pixels, x, y, plane));
    }
    Ok(())
}

fn macroblock_xy(g: Geometry, seq: usize, slot: usize, m: usize) -> Result<(usize, usize), String> {
    const OFF: [usize; 5] = [2, 6, 8, 0, 4];
    if g.pal {
        const SHUF: [usize; 5] = [0, 9, 18, 27, 36];
        const SERPENT: [usize; 27] = [
            0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2,
        ];
        let i = (seq + OFF[m]) % 12;
        let x = (SHUF[m] + slot / 3) * 2;
        let y = (SERPENT[slot] + i * 3) * 2;
        Ok((x, y))
    } else {
        const START: [usize; 5] = [9, 4, 13, 0, 18];
        const SERPENT: [usize; 36] = [
            0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4,
            5, 5, 4, 3, 2, 1, 0,
        ];
        let i = (seq + OFF[m]) % 10;
        let k = slot + usize::from(m == 1 || m == 2) * 3;
        let x = (START[m] + k / 6) * 4;
        let y = if x == 22 * 4 {
            // The rightmost NTSC macroblocks are 16-by-16, so their row
            // origins advance in pairs of 8-line DCT rows.
            SERPENT[k] * 2 + i * 6
        } else {
            SERPENT[k] + i * 6
        };
        Ok((x, y))
    }
}

fn picture(frame: &[u8], g: Geometry) -> Result<Vec<u8>, String> {
    let y_len = g
        .width
        .checked_mul(g.height)
        .ok_or("DV picture size overflow")?;
    let cw = if g.pal { g.width / 2 } else { g.width / 4 };
    let ch = if g.pal { g.height / 2 } else { g.height };
    let mut yplane = vec![128u8; y_len];
    let mut cb = vec![128u8; cw * ch];
    let mut cr = vec![128u8; cw * ch];
    let mut y_written = vec![false; y_len];
    let mut cb_written = vec![false; cw * ch];
    let mut cr_written = vec![false; cw * ch];
    for seq in 0..g.sequences {
        let mut video = Vec::with_capacity(135);
        let base = seq * SEQUENCE * BLOCK;
        for group in 0..27 {
            let group_at = 7 + group * 5 + group / 3;
            for m in 0..5 {
                video
                    .push(&frame[base + (group_at + m) * BLOCK..base + (group_at + m + 1) * BLOCK]);
            }
        }
        if video.len() != 135 {
            return Err("Invalid DV video block count".into());
        }
        let mut current = 0usize;
        for slot in 0..27 {
            let mut macros: [&[u8]; 5] = [&[]; 5];
            for m in 0..5 {
                macros[m] = video[current];
                current += 1;
            }
            let mut decoded = Vec::new();
            decode_segment(macros, &mut decoded, g, seq, slot)?;
            for (pixels, bx, by, plane) in decoded {
                let rightmost_ntsc = !g.pal && bx == 22 * 4;
                let (dst, written, width, height, px, py, step_x, step_y) = if plane < 4 {
                    let (block_x, block_y) = if g.pal || rightmost_ntsc {
                        (plane & 1, plane >> 1)
                    } else {
                        (plane, 0)
                    };
                    (
                        &mut yplane[..],
                        &mut y_written[..],
                        g.width,
                        g.height,
                        (bx + block_x) * 8,
                        (by + block_y) * 8,
                        1,
                        1,
                    )
                } else {
                    let x = if g.pal { bx * 4 } else { bx * 2 };
                    let y = if g.pal { by * 4 } else { by * 8 };
                    if plane == 4 {
                        (&mut cr[..], &mut cr_written[..], cw, ch, x, y, 1, 1)
                    } else {
                        (&mut cb[..], &mut cb_written[..], cw, ch, x, y, 1, 1)
                    }
                };
                for row in 0..8 {
                    for col in 0..8 {
                        let (xx, yy) = if rightmost_ntsc && plane >= 4 {
                            (px + col % 4, py + (col / 4) * 8 + row)
                        } else {
                            (px + col * step_x, py + row * step_y)
                        };
                        if xx >= width || yy >= height {
                            return Err("DV DCT block extends beyond its component plane".into());
                        }
                        let index = yy * width + xx;
                        if written[index] {
                            return Err("Overlapping DV DCT block placement".into());
                        }
                        dst[index] = pixels[row * 8 + col];
                        written[index] = true;
                    }
                }
            }
        }
    }
    if y_written.iter().any(|written| !written)
        || cb_written.iter().any(|written| !written)
        || cr_written.iter().any(|written| !written)
    {
        return Err("DV macroblock placement leaves uninitialized picture samples".into());
    }
    let mut rgb = Vec::with_capacity(y_len * 3);
    for row in 0..g.height {
        for col in 0..g.width {
            let ci = if g.pal {
                (row / 2) * cw + col / 2
            } else {
                row * cw + col / 4
            };
            let yy = f64::from(yplane[row * g.width + col]);
            let u = f64::from(cb[ci]) - 128.0;
            let v = f64::from(cr[ci]) - 128.0;
            let c = (yy - 16.0).max(0.0);
            rgb.extend_from_slice(&[
                (1.164383 * c + 1.596027 * v).round().clamp(0.0, 255.0) as u8,
                (1.164383 * c - 0.391762 * u - 0.812968 * v)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (1.164383 * c + 2.017232 * u).round().clamp(0.0, 255.0) as u8,
            ]);
        }
    }
    Ok(rgb)
}

pub(super) fn decode(bytes: &[u8]) -> Result<Clip, String> {
    if bytes.is_empty() {
        return Err("DV input is empty".into());
    }
    if bytes.len() < BLOCK || bytes[0] >> 5 != 0 {
        return Err("DV input does not begin with a DIF frame".into());
    }
    let pal = bytes[3] & 0x80 != 0;
    let frame_size = if pal { FRAME_625 } else { FRAME_525 };
    if bytes.len() % frame_size != 0 {
        return Err("DV input ends with a partial frame".into());
    }
    let count = bytes.len() / frame_size;
    let mut g = geometry(&bytes[..frame_size])?;
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(count)
        .map_err(|_| "Not enough memory for DV pictures")?;
    let mut audio: Option<(AudioInfo, Vec<f32>)> = None;
    for frame in bytes.chunks_exact(frame_size) {
        let current = geometry(frame)?;
        if current.pal != g.pal {
            return Err("DV television system changes within the input".into());
        }
        if let Some(info) = audio_info(frame, current)? {
            let samples = decode_audio(frame, current, info)?;
            if let Some((previous, accumulated)) = audio.as_mut() {
                if previous.rate != info.rate
                    || previous.channels != info.channels
                    || previous.bits != info.bits
                {
                    return Err("DV PCM format changes within the input".into());
                }
                accumulated.extend(samples);
            } else {
                audio = Some((info, samples));
            }
        }
        frames.push(picture(frame, current)?);
    }
    let soundtrack = audio
        .map(|(info, samples)| {
            let mut track = Soundtrack::new(info.rate, info.channels, samples);
            track.name = "DV audio".into();
            track
        })
        .into_iter()
        .collect();
    g.fps = if g.pal { (25, 1) } else { (30_000, 1_001) };
    Ok(Clip {
        width: g.width,
        height: g.height,
        fps: g.fps,
        frames,
        audio: soundtrack,
    })
}

/// Inspect a raw DV file's fixed-size DIF frame geometry without reading the
/// full file. Returns `(width, height, frame_size_bytes, frame_count)`.
pub(crate) fn probe_dv_stream(
    path: &std::path::Path,
) -> Result<(usize, usize, usize, usize), String> {
    use std::io::Read;

    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
    let mut header = [0u8; BLOCK];
    file.read_exact(&mut header)
        .map_err(|_| "DV file is shorter than one DIF block".to_owned())?;
    if header[0] >> 5 != 0 || header[1] & 0x0f != 0x07 || header[1] >> 4 != 0 {
        return Err("DV file has no valid DIF sequence header".into());
    }
    let pal = header[3] & 0x80 != 0;
    let frame_size = if pal { FRAME_625 } else { FRAME_525 };
    if file_len < frame_size || file_len % frame_size != 0 {
        return Err("DV file length is not a whole number of DIF frames".into());
    }
    let width = 720;
    let height = if pal { 576 } else { 480 };
    Ok((width, height, frame_size, file_len / frame_size))
}

/// Seek directly to `frame_index` in a raw DV file and decode ONLY that single
/// intra-only DIF frame into RGB24 without reading any other frames.
pub(crate) fn decode_dv_frame_at(
    file: &mut std::fs::File,
    frame_size: usize,
    frame_index: usize,
) -> Result<(usize, usize, Vec<u8>), String> {
    use std::io::{Read, Seek, SeekFrom};

    let offset = (frame_index as u64)
        .checked_mul(frame_size as u64)
        .ok_or("DV frame offset overflow")?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; frame_size];
    file.read_exact(&mut buf)
        .map_err(|_| "DV frame is truncated".to_owned())?;
    let g = geometry(&buf)?;
    let rgb = picture(&buf, g)?;
    Ok((g.width, g.height, rgb))
}

pub(crate) fn decode_picture(frame: &[u8]) -> Result<(usize, usize, (u32, u32), Vec<u8>), String> {
    let g = geometry(frame)?;
    Ok((g.width, g.height, g.fps, picture(frame, g)?))
}

pub(crate) fn frame_size(prefix: &[u8]) -> Result<usize, String> {
    if prefix.len() < BLOCK || prefix[0] >> 5 != 0 {
        return Err("DV input does not begin with a DIF frame".into());
    }
    Ok(if prefix[3] & 0x80 != 0 {
        FRAME_625
    } else {
        FRAME_525
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_bits(bytes: &mut [u8], at: usize, value: u32, count: usize) {
        for bit in 0..count {
            let source = (value >> (count - bit - 1)) & 1;
            let target = at + bit;
            bytes[target >> 3] |= (source as u8) << (7 - (target & 7));
        }
    }

    fn video_block(luma_dc: i32) -> [u8; BLOCK] {
        let mut block = [0u8; BLOCK];
        block[0] = 4 << 5;
        let starts = [4usize, 18, 32, 46, 60, 70];
        let levels = [luma_dc, luma_dc, luma_dc, luma_dc, 0, 0];
        for (start, dc) in starts.into_iter().zip(levels) {
            let region_start = start * 8;
            let raw_dc = (dc as u32) & 0x1ff;
            write_bits(&mut block, region_start, raw_dc, 9);
            write_bits(&mut block, region_start + 12, 0b0110, 4);
        }
        block
    }

    fn frame(pal: bool) -> Vec<u8> {
        let sequences = if pal { 12 } else { 10 };
        let mut bytes = vec![0u8; sequences * SEQUENCE * BLOCK];
        for seq in 0..sequences {
            let base = seq * SEQUENCE * BLOCK;
            let header = &mut bytes[base..base + BLOCK];
            header[0] = 0x1f;
            header[1] = ((seq as u8) << 4) | 0x07;
            header[2] = 0;
            header[3] = if pal { 0x80 } else { 0 };
            for group in 0..27 {
                let group_at = 7 + group * 5 + group / 3;
                for macroblock in 0..5 {
                    let at = base + (group_at + macroblock) * BLOCK;
                    bytes[at..at + BLOCK].copy_from_slice(&video_block(16));
                }
            }
        }
        bytes
    }

    #[test]
    fn single_picture_api_preserves_dif_geometry_and_rate() {
        for pal in [false, true] {
            let bytes = frame(pal);
            assert_eq!(frame_size(&bytes[..BLOCK]).unwrap(), bytes.len());
            let (width, height, fps, rgb) = decode_picture(&bytes).unwrap();
            assert_eq!((width, height), (720, if pal { 576 } else { 480 }));
            assert_eq!(fps, if pal { (25, 1) } else { (30_000, 1_001) });
            assert_eq!(rgb.len(), width * height * 3);
            assert!(decode_picture(&bytes[..bytes.len() - BLOCK]).is_err());
        }
    }

    #[test]
    fn dc_frames_cover_every_component_sample_in_both_dif_geometries() {
        for pal in [false, true] {
            let bytes = frame(pal);
            let g = geometry(&bytes).unwrap();
            let rgb = picture(&bytes, g).unwrap();
            assert_eq!(rgb.len(), g.width * g.height * 3);
            assert!(rgb.chunks_exact(3).all(|pixel| pixel == [140, 140, 140]));
        }
    }

    #[test]
    fn packed_pcm_uses_the_first_audio_sample_byte_at_eof_capacity() {
        for (pal, samples) in [(false, 1_600), (true, 1_920)] {
            let bytes = frame(pal);
            let g = geometry(&bytes).unwrap();
            let info = AudioInfo {
                rate: 48_000,
                channels: 2,
                bits: 16,
                samples,
            };
            let decoded = decode_audio(&bytes, g, info).unwrap();
            assert_eq!(decoded.len(), samples * 2);
        }
    }

    #[test]
    fn nonlinear_pcm_capacity_is_bounded_by_the_packed_audio_blocks() {
        for (pal, samples) in [(false, 1_080), (true, 1_296)] {
            let bytes = frame(pal);
            let g = geometry(&bytes).unwrap();
            let info = AudioInfo {
                rate: 32_000,
                channels: 4,
                bits: 12,
                samples,
            };
            let decoded = decode_audio(&bytes, g, info).unwrap();
            assert_eq!(decoded.len(), samples * 4);
            let over_capacity = AudioInfo {
                samples: samples + 1,
                ..info
            };
            assert!(decode_audio(&bytes, g, over_capacity).is_err());
        }
    }
}
