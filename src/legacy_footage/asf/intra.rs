//! WMV2 and VC-1 intra reconstruction using published block syntax and code tables.
use super::{vc1, vlc};
use super::{Bits, VideoFormat};
fn symbol(bits: &mut Bits<'_>, table: &[(u32, u8)]) -> Result<usize, String> {
    let mut code = 0;
    for len in 1..=table.iter().map(|v| v.1).max().unwrap_or(0) {
        code = (code << 1) | bits.read(1)?;
        if let Some(i) = table.iter().position(|v| v.0 == code && v.1 == len) {
            return Ok(i);
        }
    }
    Err("Invalid intra VLC".into())
}
fn ac_symbol(
    bits: &mut Bits<'_>,
    table: &[(u32, u8, bool, u8, u8)],
) -> Result<(bool, usize, i32), String> {
    let mut code = 0;
    for len in 1..=table.iter().map(|v| v.1).max().unwrap_or(0) {
        code = (code << 1) | bits.read(1)?;
        if let Some(v) = table.iter().find(|v| v.0 == code && v.1 == len) {
            return Ok((v.2, v.3 as usize, v.4 as i32));
        }
    }
    Err("Invalid AC VLC".into())
}
#[derive(Clone)]
struct Block {
    dc: i32,
    ac: [i32; 64],
    coded: bool,
}
impl Default for Block {
    fn default() -> Self {
        Self {
            dc: 0,
            ac: [0; 64],
            coded: false,
        }
    }
}
fn storage<T: Clone>(count: usize, value: T) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "ASF video picture allocation failed")?;
    out.resize(count, value);
    Ok(out)
}
pub(super) fn decode(format: &VideoFormat, sample: &[u8]) -> Result<Vec<u8>, String> {
    let mut bits = Bits::new(sample);
    let mut main = None;
    let (q, slices, per_mb, mut ct, mut lt, dc_table) = if format.fourcc == *b"WMV3" {
        let picture = vc1::picture(&mut bits, &format.private)?;
        let q = picture.q;
        main = Some(picture);
        (
            q,
            1,
            false,
            bits.read012()? as usize,
            bits.read012()? as usize,
            bits.read(1)? as usize,
        )
    } else {
        let header = super::wmv2_header(&format.private, sample)?;
        if !header.intra {
            return Err("Unsupported WMV2 predicted picture".into());
        }
        if header.joint_transform {
            return Err("Unsupported WMV2 joint transform".into());
        }
        let (ct, lt) = header.coefficient_table.unwrap_or_default();
        bits.position = header.payload_bit;
        (
            i32::from(header.quantizer),
            header.slices,
            header.coefficient_table.is_none(),
            usize::from(ct),
            usize::from(lt),
            usize::from(header.dc_table.ok_or("Missing WMV2 DC coding set")?),
        )
    };
    let (step, bias) = match &main {
        Some(picture) => (2 * q + picture.half, if picture.uniform { 0 } else { q }),
        None => (2 * q, (q - 1) | 1),
    };
    let mw = format.width.div_ceil(16);
    let mh = format.height.div_ceil(16);
    let sh = mh / slices;
    if sh == 0 {
        return Err("Invalid WMV2 slice geometry".into());
    }
    let count = mw.checked_mul(mh).ok_or("ASF video geometry overflow")?;
    if count > sample.len() {
        return Err("ASF video payload cannot contain the declared macroblocks".into());
    }
    let luma = count
        .checked_mul(256)
        .ok_or("ASF video geometry overflow")?;
    let output = format
        .width
        .checked_mul(format.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("ASF video output geometry overflow")?;
    if format.width == 0 || format.height == 0 {
        return Err("Empty WMV2 picture".into());
    }
    let mut blocks = [
        storage(count * 4, Block::default())?,
        storage(count, Block::default())?,
        storage(count, Block::default())?,
    ];
    let mut planes = [
        storage(luma, 0u8)?,
        storage(luma / 4, 0u8)?,
        storage(luma / 4, 0u8)?,
    ];
    let mut escape = None;
    for my in 0..mh {
        for mx in 0..mw {
            let cbp = symbol(&mut bits, vlc::CBP)?;
            let ap = bits.read(1)? != 0;
            if per_mb && cbp != 0 {
                lt = bits.read012()? as usize;
                ct = lt;
            }
            for n in 0..6 {
                let p = if n < 4 { 0 } else { n - 3 };
                let bw = if p == 0 { mw * 2 } else { mw };
                let bx = mx * if p == 0 { 2 } else { 1 } + if p == 0 { n % 2 } else { 0 };
                let by = my * if p == 0 { 2 } else { 1 } + if p == 0 { n / 2 } else { 0 };
                let idx = by * bw + bx;
                let scale = if main.is_some() {
                    match q {
                        1 | 2 => 2 * q,
                        3 | 4 => 8,
                        _ => q / 2 + 6,
                    }
                } else if p == 0 {
                    if q < 5 {
                        8
                    } else {
                        (q + 12) / 2
                    }
                } else {
                    if q < 5 {
                        8
                    } else {
                        (q + 13) / 2
                    }
                };
                let gray = (1024 + scale / 2) / scale;
                let empty = Block {
                    dc: gray,
                    ..Block::default()
                };
                let left = if bx > 0 {
                    blocks[p][idx - 1].clone()
                } else {
                    empty.clone()
                };
                let top = if by > 0 && !(my % sh == 0 && (p != 0 || n < 2)) {
                    blocks[p][idx - bw].clone()
                } else {
                    empty.clone()
                };
                let corner = if bx > 0 && by > 0 && !(my % sh == 0 && (p != 0 || n < 2)) {
                    blocks[p][idx - bw - 1].clone()
                } else {
                    empty
                };
                let direction_top = (i64::from(corner.dc) - i64::from(left.dc)).abs()
                    < (i64::from(corner.dc) - i64::from(top.dc)).abs();
                let mut coded = (cbp >> (5 - n)) & 1 != 0;
                if p == 0 {
                    coded ^= if corner.coded == top.coded {
                        left.coded
                    } else {
                        top.coded
                    };
                }
                let mut dc = symbol(&mut bits, vlc::DC[dc_table][usize::from(p != 0)])? as i32;
                if dc != 0 {
                    if dc == 119 {
                        let extra = if main.is_some() {
                            (3 - q).max(0) as usize
                        } else {
                            0
                        };
                        dc = bits.read(8 + extra)? as i32
                    } else if main.is_some() && q <= 2 {
                        let extra = (3 - q) as usize;
                        dc = ((dc - 1) << extra) + 1 + bits.read(extra)? as i32;
                    }
                    if bits.read(1)? != 0 {
                        dc = -dc
                    }
                }
                dc = dc
                    .checked_add(if direction_top { top.dc } else { left.dc })
                    .ok_or("ASF video DC prediction overflow")?;
                let mut coeff = [0i32; 64];
                coeff[0] = dc.checked_mul(scale).ok_or("ASF video DC scale overflow")?;
                let selector = if p == 0 { lt } else { ct };
                let set = match selector {
                    0 if main.as_ref().is_some_and(|picture| picture.high_rate) => 3,
                    0 => 1,
                    1 => 0,
                    _ => 2,
                };
                let table = vlc::AC[set][usize::from(p != 0)];
                let scan = if !ap {
                    0
                } else if direction_top {
                    1
                } else {
                    2
                };
                let mut pos = 1;
                if coded {
                    loop {
                        let (mut last, mut run, mut level) = ac_symbol(&mut bits, table)?;
                        let negative;
                        if level == 0 {
                            if bits.read(1)? != 0 {
                                (last, run, level) = ac_symbol(&mut bits, table)?;
                                if level == 0 {
                                    return Err("Nested AC escape".into());
                                }
                                level += table
                                    .iter()
                                    .filter(|v| v.2 == last && v.3 as usize == run)
                                    .map(|v| v.4 as i32)
                                    .max()
                                    .unwrap_or(0);
                                negative = bits.read(1)? != 0;
                            } else if bits.read(1)? != 0 {
                                (last, run, level) = ac_symbol(&mut bits, table)?;
                                if level == 0 {
                                    return Err("Nested AC escape".into());
                                }
                                // Escape extends past the largest representable zero run.
                                run += 1 + table
                                    .iter()
                                    .filter(|v| v.2 == last && v.4 as i32 == level)
                                    .map(|v| v.3 as usize)
                                    .max()
                                    .unwrap_or(0);
                                negative = bits.read(1)? != 0;
                            } else {
                                last = bits.read(1)? != 0;
                                let (ll, rl) = match escape {
                                    Some(v) => v,
                                    None => {
                                        let ll = if q < 8 {
                                            let v = bits.read(3)? as usize;
                                            if v == 0 {
                                                bits.read(if main.is_some() { 2 } else { 1 })?
                                                    as usize
                                                    + 8
                                            } else {
                                                v
                                            }
                                        } else {
                                            let mut v = 2;
                                            while v < 8 && bits.read(1)? == 0 {
                                                v += 1;
                                            }
                                            v
                                        };
                                        let rl = bits.read(2)? as usize + 3;
                                        escape = Some((ll, rl));
                                        (ll, rl)
                                    }
                                };
                                run = bits.read(rl)? as usize;
                                negative = bits.read(1)? != 0;
                                level = bits.read(ll)? as i32;
                            }
                        } else {
                            negative = bits.read(1)? != 0;
                        }
                        pos += run;
                        if pos >= 64 {
                            return Err(format!(
                                "ASF video AC run exceeds block at {mx},{my} block {n}, bit {}",
                                bits.position
                            ));
                        }
                        coeff[vlc::SCAN[scan][pos]] = if negative { -level } else { level };
                        pos += 1;
                        if last {
                            break;
                        }
                    }
                }
                if ap {
                    for k in 1..8 {
                        let i = if direction_top { k } else { k * 8 };
                        coeff[i] = coeff[i]
                            .checked_add(if direction_top { top.ac[i] } else { left.ac[i] })
                            .ok_or("ASF video AC prediction overflow")?;
                    }
                }
                blocks[p][idx] = Block {
                    dc,
                    ac: coeff,
                    coded,
                };
                for c in &mut coeff[1..] {
                    if *c != 0 {
                        *c = c
                            .checked_mul(step)
                            .and_then(|v| v.checked_add(c.signum() * bias))
                            .ok_or("ASF video coefficient overflow")?;
                    }
                }

                let pixels = if main.is_some() {
                    if coeff.iter().any(|c| !(-2048..=2047).contains(c)) {
                        return Err("VC-1 coefficient exceeds transform range".into());
                    }
                    vc1::inverse(&coeff)
                } else {
                    crate::legacy_footage::mpeg4_coeff::idct(&coeff).map(i32::from)
                };
                for y in 0..8 {
                    for x in 0..8 {
                        planes[p][(by * 8 + y) * bw * 8 + bx * 8 + x] =
                            pixels[y * 8 + x].clamp(0, 255) as u8;
                    }
                }
            }
        }
    }

    if main.is_some_and(|picture| picture.loop_filter) {
        for (index, plane) in planes.iter_mut().enumerate() {
            vc1::deblock(plane, if index == 0 { mw * 16 } else { mw * 8 }, q);
        }
    }
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(output)
        .map_err(|_| "ASF video output allocation failed")?;
    for y in 0..format.height {
        for x in 0..format.width {
            let l = planes[0][y * mw * 16 + x] as i32 - 16;
            let u = planes[1][(y / 2) * mw * 8 + x / 2] as i32 - 128;
            let v = planes[2][(y / 2) * mw * 8 + x / 2] as i32 - 128;
            for c in [
                298 * l + 409 * v,
                298 * l - 100 * u - 208 * v,
                298 * l + 516 * u,
            ] {
                rgb.push(((c + 128) >> 8).clamp(0, 255) as u8);
            }
        }
    }
    Ok(rgb)
}
