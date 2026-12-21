//! WMV2 and VC-1 intra reconstruction using published block syntax and code tables.
use super::{vc1, vlc, wmv_tables};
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
pub(super) fn ac_symbol(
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
fn inter_coefficients(
    bits: &mut Bits<'_>,
    table: &[(u32, u8, bool, u8, u8)],
    q: i32,
    escape: &mut Option<(usize, usize)>,
) -> Result<[i32; 64], String> {
    const INTER_SCAN: [usize; 64] = [
        0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 48, 56, 41, 33, 26, 19, 12, 5, 6,
        13, 20, 27, 34, 49, 57, 58, 50, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 51, 59, 60, 52,
        44, 37, 30, 23, 31, 38, 45, 53, 61, 62, 54, 46, 39, 47, 55, 63,
    ];
    let mut coeff = [0i32; 64];
    let mut pos = 0usize;
    loop {
        let (mut last, mut run, mut level) = ac_symbol(bits, table)?;
        let sign;
        if level == 0 {
            if bits.read(1)? != 0 {
                (last, run, level) = ac_symbol(bits, table)?;
                if level == 0 {
                    return Err("Nested inter AC escape".into());
                }
                level += table
                    .iter()
                    .filter(|v| v.2 == last && v.3 as usize == run)
                    .map(|v| v.4 as i32)
                    .max()
                    .unwrap_or(0);
                sign = bits.read(1)? != 0;
            } else if bits.read(1)? != 0 {
                (last, run, level) = ac_symbol(bits, table)?;
                if level == 0 {
                    return Err("Nested inter AC escape".into());
                }
                run += 1 + table
                    .iter()
                    .filter(|v| v.2 == last && v.4 as i32 == level)
                    .map(|v| v.3 as usize)
                    .max()
                    .unwrap_or(0);
                sign = bits.read(1)? != 0;
            } else {
                last = bits.read(1)? != 0;
                let (ll, rl) = match *escape {
                    Some(v) => v,
                    None => {
                        let ll = if q < 8 {
                            let length = bits.read(3)? as usize;
                            if length == 0 {
                                bits.read(1)? as usize + 8
                            } else {
                                length
                            }
                        } else {
                            let mut length = 2;
                            while length < 8 && bits.read(1)? == 0 {
                                length += 1;
                            }
                            length
                        };
                        let rl = bits.read(2)? as usize + 3;
                        *escape = Some((ll, rl));
                        (ll, rl)
                    }
                };
                run = bits.read(rl)? as usize;
                sign = bits.read(1)? != 0;
                level = bits.read(ll)? as i32;
            }
        } else {
            sign = bits.read(1)? != 0;
        }
        pos = pos.checked_add(run).ok_or("Inter AC run overflow")?;
        if pos >= 64 {
            return Err(format!(
                "Inter AC run exceeds block at bit {}",
                bits.position
            ));
        }
        let magnitude = level
            .checked_mul(q * 2)
            .and_then(|v| v.checked_add((q - 1) | 1))
            .ok_or("Inter coefficient overflow")?;
        coeff[INTER_SCAN[pos]] = if sign { -magnitude } else { magnitude };
        pos += 1;
        if last {
            break;
        }
    }
    Ok(coeff)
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
#[derive(Clone)]
pub(super) struct Planes {
    pub(super) stride: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) data: [Vec<u8>; 3],
}
impl Planes {
    pub(super) fn rgb(&self) -> Result<Vec<u8>, String> {
        let output = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(3))
            .ok_or("ASF video output geometry overflow")?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(output)
            .map_err(|_| "ASF video output allocation failed")?;
        for y in 0..self.height {
            for x in 0..self.width {
                let l = self.data[0][y * self.stride + x] as i32 - 16;
                let u = self.data[1][(y / 2) * (self.stride / 2) + x / 2] as i32 - 128;
                let v = self.data[2][(y / 2) * (self.stride / 2) + x / 2] as i32 - 128;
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
}
fn reconstruct_intra_macroblock(
    bits: &mut Bits<'_>,
    blocks: &mut [Vec<Block>; 3],
    planes: &mut [Vec<u8>; 3],
    mx: usize,
    my: usize,
    mw: usize,
    sh: usize,
    q: i32,
    step: i32,
    bias: i32,
    main: Option<&vc1::Picture>,
    ct: usize,
    lt: usize,
    dc_table: usize,
    cbp: usize,
    ap: bool,
    predict_coded: bool,
    escape: &mut Option<(usize, usize)>,
) -> Result<(), String> {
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
        if p == 0 && predict_coded {
            coded ^= if corner.coded == top.coded {
                left.coded
            } else {
                top.coded
            };
        }
        let mut dc = symbol(bits, vlc::DC[dc_table][usize::from(p != 0)])? as i32;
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
                let (mut last, mut run, mut level) = ac_symbol(bits, table)?;
                let negative;
                if level == 0 {
                    if bits.read(1)? != 0 {
                        (last, run, level) = ac_symbol(bits, table)?;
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
                        (last, run, level) = ac_symbol(bits, table)?;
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
                        let (ll, rl) = match *escape {
                            Some(v) => v,
                            None => {
                                let ll = if q < 8 {
                                    let v = bits.read(3)? as usize;
                                    if v == 0 {
                                        bits.read(if main.is_some() { 2 } else { 1 })? as usize + 8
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
                                *escape = Some((ll, rl));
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
    Ok(())
}

pub(super) struct IntraState {
    mw: usize,
    mh: usize,
    blocks: [Vec<Block>; 3],
    planes: [Vec<u8>; 3],
}

impl IntraState {
    pub(super) fn new(mw: usize, mh: usize) -> Result<Self, String> {
        let count = mw
            .checked_mul(mh)
            .ok_or("VC-1 macroblock geometry overflow")?;
        let luma_blocks = count.checked_mul(4).ok_or("VC-1 block geometry overflow")?;
        let luma = count
            .checked_mul(256)
            .ok_or("VC-1 picture geometry overflow")?;
        Ok(Self {
            mw,
            mh,
            blocks: [
                storage(luma_blocks, Block::default())?,
                storage(count, Block::default())?,
                storage(count, Block::default())?,
            ],
            planes: [
                storage(luma, 0u8)?,
                storage(luma / 4, 0u8)?,
                storage(luma / 4, 0u8)?,
            ],
        })
    }

    pub(super) fn mark_inter(&mut self, mx: usize, my: usize, q: i32) -> Result<(), String> {
        if mx >= self.mw || my >= self.mh || q <= 0 {
            return Err("VC-1 inter macroblock context invalid".into());
        }
        let scale = match q {
            1 | 2 => 2 * q,
            3 | 4 => 8,
            _ => q / 2 + 6,
        };
        let gray = (1024 + scale / 2) / scale;
        for local_y in 0..2 {
            for local_x in 0..2 {
                let index = (my * 2 + local_y) * (self.mw * 2) + mx * 2 + local_x;
                self.blocks[0][index] = Block {
                    dc: gray,
                    ..Block::default()
                };
            }
        }
        let chroma = my * self.mw + mx;
        for plane in 1..3 {
            self.blocks[plane][chroma] = Block {
                dc: gray,
                ..Block::default()
            };
        }
        Ok(())
    }

    pub(super) fn decode_vc1_mb(
        &mut self,
        bits: &mut Bits<'_>,
        mx: usize,
        my: usize,
        picture: &vc1::Picture,
        ct: usize,
        lt: usize,
        dc_table: usize,
        cbp: usize,
        ap: bool,
        escape: &mut Option<(usize, usize)>,
    ) -> Result<(), String> {
        if mx >= self.mw || my >= self.mh {
            return Err("VC-1 intra macroblock outside picture".into());
        }
        let q = picture.q;
        reconstruct_intra_macroblock(
            bits,
            &mut self.blocks,
            &mut self.planes,
            mx,
            my,
            self.mw,
            self.mh,
            q,
            2 * q + picture.half,
            if picture.uniform { 0 } else { q },
            Some(picture),
            ct,
            lt,
            dc_table,
            cbp,
            ap,
            false,
            escape,
        )
    }

    pub(super) fn copy_mb_into(
        &self,
        output: &mut Planes,
        mx: usize,
        my: usize,
    ) -> Result<(), String> {
        if mx >= self.mw || my >= self.mh || output.stride != self.mw * 16 {
            return Err("VC-1 intra macroblock output geometry mismatch".into());
        }
        for plane in 0..3 {
            let span = if plane == 0 { 16 } else { 8 };
            let stride = if plane == 0 {
                output.stride
            } else {
                output.stride / 2
            };
            for y in 0..span {
                let start = (my * span + y) * stride + mx * span;
                output.data[plane][start..start + span]
                    .copy_from_slice(&self.planes[plane][start..start + span]);
            }
        }
        Ok(())
    }
}
pub(super) fn decode_predicted(
    format: &VideoFormat,
    sample: &[u8],
    reference: &Planes,
    header: &super::Wmv2PredictedHeader,
    no_rounding: bool,
) -> Result<Planes, String> {
    let mw = format.width.div_ceil(16);
    let mh = format.height.div_ceil(16);
    if reference.width != format.width
        || reference.height != format.height
        || header.skipped.len() != mw * mh
    {
        return Err("WMV2 reference geometry mismatch".into());
    }
    let mut bits = Bits::new(sample);
    bits.position = header.payload_bit;
    let mut picture = reference.clone();
    let count = header.skipped.len();
    let luma_blocks = count.checked_mul(4).ok_or("WMV2 block geometry overflow")?;
    let mut vectors = storage(count, (0i16, 0i16))?;
    let mut escape = None;
    let syntax = super::wmv2_header(&format.private, sample)?;
    let q = syntax.quantizer as i32;
    let sh = mh / syntax.slices;
    if sh == 0 {
        return Err("WMV2 predicted slice geometry is invalid".into());
    }
    let gray = |chroma: bool| {
        let scale = if q < 5 {
            8
        } else if chroma {
            (q + 13) / 2
        } else {
            (q + 12) / 2
        };
        (1024 + scale / 2) / scale
    };
    let mut intra_blocks = [
        storage(
            luma_blocks,
            Block {
                dc: gray(false),
                ..Block::default()
            },
        )?,
        storage(
            count,
            Block {
                dc: gray(true),
                ..Block::default()
            },
        )?,
        storage(
            count,
            Block {
                dc: gray(true),
                ..Block::default()
            },
        )?,
    ];
    for my in 0..mh {
        for mx in 0..mw {
            let mb = my * mw + mx;
            if header.skipped[mb] {
                continue;
            }
            let (cbp, intra) = wmv_tables::read_cbp(&mut bits, header.pattern_table)?;
            if intra {
                let ap = bits.read(1)? != 0;
                let table = if cbp != 0 && header.coefficient_table.is_none() {
                    bits.read012()? as usize
                } else {
                    usize::from(header.coefficient_table.unwrap_or(0))
                };
                reconstruct_intra_macroblock(
                    &mut bits,
                    &mut intra_blocks,
                    &mut picture.data,
                    mx,
                    my,
                    mw,
                    sh,
                    q,
                    2 * q,
                    (q - 1) | 1,
                    None,
                    table,
                    table,
                    usize::from(header.dc_table),
                    usize::from(cbp),
                    ap,
                    false,
                    &mut escape,
                )?;
                continue;
            }
            let left = if mx > 0 { vectors[mb - 1] } else { (0, 0) };
            let top = if my > 0 { vectors[mb - mw] } else { (0, 0) };
            let top_right = if my > 0 {
                if mx + 1 < mw {
                    vectors[mb - mw + 1]
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let pred = if my % sh == 0 {
                left
            } else if mx > 0
                && !header.mspel
                && header.alternative_motion
                && (i32::from(left.0) - i32::from(top.0))
                    .abs()
                    .max((i32::from(left.1) - i32::from(top.1)).abs())
                    >= 8
            {
                if bits.read(1)? == 0 {
                    left
                } else {
                    top
                }
            } else {
                (
                    median(left.0, top.0, top_right.0),
                    median(left.1, top.1, top_right.1),
                )
            };
            let table = if cbp != 0 && header.coefficient_table.is_none() {
                bits.read012()?
            } else {
                header.coefficient_table.unwrap_or(0)
            };
            if cbp != 0 && header.transform != Some(0) {
                return Err("WMV2 split inter transform is unsupported".into());
            }
            let (dx, dy) = wmv_tables::read_mv(&mut bits, header.motion_table)?;
            let wrap = |v: i32| {
                if v <= -64 {
                    v + 64
                } else if v >= 64 {
                    v - 64
                } else {
                    v
                }
            };
            let vx = wrap(i32::from(pred.0) + i32::from(dx)) as i16;
            let vy = wrap(i32::from(pred.1) + i32::from(dy)) as i16;
            vectors[mb] = (vx, vy);
            if header.mspel && ((vx | vy) & 1) != 0 {
                bits.read(1)?;
                return Err("WMV2 quarter-sample motion is unsupported".into());
            }
            for plane in 0..3 {
                let span = if plane == 0 { 16 } else { 8 };
                let stride = reference.stride / if plane == 0 { 1 } else { 2 };
                let plane_width = if plane == 0 {
                    format.width
                } else {
                    format.width.div_ceil(2)
                };
                let plane_height = if plane == 0 {
                    format.height
                } else {
                    format.height.div_ceil(2)
                };
                let chroma_mv = |value: i16| {
                    let value = i32::from(value);
                    2 * value.div_euclid(4) + i32::from(value.rem_euclid(4) != 0)
                };
                let mvx = if plane == 0 {
                    i32::from(vx)
                } else {
                    chroma_mv(vx)
                };
                let mvy = if plane == 0 {
                    i32::from(vy)
                } else {
                    chroma_mv(vy)
                };
                for y in 0..span {
                    for x in 0..span {
                        let sx = (mx * span + x) as i32 * 2 + mvx;
                        let sy = (my * span + y) as i32 * 2 + mvy;
                        let ix = sx.div_euclid(2);
                        let iy = sy.div_euclid(2);
                        let get = |px: i32, py: i32| -> i32 {
                            let xx = px.clamp(0, plane_width as i32 - 1) as usize;
                            let yy = py.clamp(0, plane_height as i32 - 1) as usize;
                            i32::from(reference.data[plane][yy * stride + xx])
                        };
                        let a = get(ix, iy);
                        let fx = sx.rem_euclid(2);
                        let fy = sy.rem_euclid(2);
                        let rounded = if no_rounding { 0 } else { 1 };
                        let value = match (fx, fy) {
                            (0, 0) => a,
                            (1, 0) => (a + get(ix + 1, iy) + rounded) >> 1,
                            (0, 1) => (a + get(ix, iy + 1) + rounded) >> 1,
                            _ => {
                                (a + get(ix + 1, iy)
                                    + get(ix, iy + 1)
                                    + get(ix + 1, iy + 1)
                                    + 1
                                    + rounded)
                                    >> 2
                            }
                        };
                        picture.data[plane][(my * span + y) * stride + mx * span + x] = value as u8;
                    }
                }
            }
            for n in 0..6 {
                if cbp & (1 << (5 - n)) == 0 {
                    continue;
                }
                let plane = if n < 4 { 0 } else { n - 3 };
                let span = if plane == 0 { 16 } else { 8 };
                let stride = picture.stride / if plane == 0 { 1 } else { 2 };
                let bx = mx * span + if plane == 0 { (n % 2) * 8 } else { 0 };
                let by = my * span + if plane == 0 { (n / 2) * 8 } else { 0 };
                let set = match table {
                    0 => 1,
                    1 => 0,
                    _ => 2,
                };
                let coeff = inter_coefficients(&mut bits, vlc::AC[set][1], q, &mut escape)?;
                let residual = crate::legacy_footage::mpeg4_coeff::idct(&coeff);
                for y in 0..8 {
                    for x in 0..8 {
                        let at = (by + y) * stride + bx + x;
                        picture.data[plane][at] = (i32::from(picture.data[plane][at])
                            + i32::from(residual[y * 8 + x]))
                        .clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    Ok(picture)
}
fn median(a: i16, b: i16, c: i16) -> i16 {
    let mut values = [a, b, c];
    values.sort_unstable();
    values[1]
}
pub(super) fn decode(format: &VideoFormat, sample: &[u8]) -> Result<Planes, String> {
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
            reconstruct_intra_macroblock(
                &mut bits,
                &mut blocks,
                &mut planes,
                mx,
                my,
                mw,
                sh,
                q,
                step,
                bias,
                main.as_ref(),
                ct,
                lt,
                dc_table,
                cbp,
                ap,
                true,
                &mut escape,
            )?;
        }
    }

    if main.is_some_and(|picture| picture.loop_filter) {
        for (index, plane) in planes.iter_mut().enumerate() {
            vc1::deblock(plane, if index == 0 { mw * 16 } else { mw * 8 }, q);
        }
    }
    Ok(Planes {
        stride: mw * 16,
        width: format.width,
        height: format.height,
        data: planes,
    })
}
