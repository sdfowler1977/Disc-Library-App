//! MPEG-4 Part 2 picture reconstruction for AVI packet sequences.
use super::mpeg4_coeff;
use super::mpeg4_motion;
impl mpeg4_coeff::CoeffReader for BitReader<'_> {
    fn bits(&mut self, count: u8) -> Result<u32, String> {
        BitReader::bits(self, count)
    }
}
impl mpeg4_motion::MotionReader for BitReader<'_> {
    fn bits(&mut self, count: u8) -> Result<u32, String> {
        BitReader::bits(self, count)
    }
}

pub(super) struct Summary {
    pub total: usize,
    pub intra: usize,
    pub predicted: usize,
    pub bidirectional: usize,
}

pub(super) struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}
impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }
    pub(super) fn bits(&mut self, count: u8) -> Result<u32, String> {
        if count > 32
            || self
                .position
                .checked_add(usize::from(count))
                .is_none_or(|end| end > self.data.len().saturating_mul(8))
        {
            return Err("Truncated MPEG-4 bitstream".into());
        }
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1)
                | u32::from((self.data[self.position / 8] >> (7 - self.position % 8)) & 1);
            self.position += 1;
        }
        Ok(value)
    }
    fn marker(&mut self) -> Result<(), String> {
        if self.bits(1)? != 1 {
            return Err("Invalid MPEG-4 marker bit".into());
        }
        Ok(())
    }
    fn peek(&self, count: u8) -> Result<u32, String> {
        let mut copy = Self {
            data: self.data,
            position: self.position,
        };
        copy.bits(count)
    }
}

#[derive(Clone, Copy)]
struct Vol {
    width: usize,
    height: usize,
    time_resolution: u32,
    quant_type: bool,
}

#[derive(Clone, Copy)]
struct Vop {
    coding: u32,
    quant: u8,
    intra_dc_threshold: u8,
    fcode_forward: u8,
    fcode_backward: u8,
    header_bits: usize,
    rounding: bool,
    time_increment: u64,
}

fn parse_vop(data: &[u8], vol: Vol) -> Result<Option<Vop>, String> {
    let mut b = BitReader::new(data);
    let coding = b.bits(2)?;
    let mut seconds = 0u64;
    while b.bits(1)? != 0 {
        seconds = seconds.checked_add(1).ok_or("MPEG-4 time base overflow")?;
    }
    b.marker()?;
    let time_bits = (32 - (vol.time_resolution - 1).leading_zeros()).max(1) as u8;
    let time_increment = b.bits(time_bits)?;
    if time_increment >= vol.time_resolution {
        return Err("Invalid MPEG-4 picture time increment".into());
    }
    let time_increment = seconds
        .checked_mul(u64::from(vol.time_resolution))
        .and_then(|v| v.checked_add(u64::from(time_increment)))
        .ok_or("MPEG-4 picture time overflow")?;
    b.marker()?;
    if b.bits(1)? == 0 {
        return Ok(None);
    }
    let rounding = if coding == 1 { b.bits(1)? != 0 } else { false };
    let intra_dc_threshold = b.bits(3)? as u8;
    let quant = b.bits(5)? as u8;
    if quant == 0 {
        return Err("Invalid MPEG-4 VOP quantizer".into());
    }
    let fcode_forward = if coding == 1 || coding == 2 {
        b.bits(3)? as u8
    } else {
        0
    };
    let fcode_backward = if coding == 2 { b.bits(3)? as u8 } else { 0 };
    if (coding == 1 || coding == 2) && fcode_forward == 0 || coding == 2 && fcode_backward == 0 {
        return Err("Invalid MPEG-4 motion code range".into());
    }
    Ok(Some(Vop {
        coding,
        quant,
        intra_dc_threshold,
        fcode_forward,
        fcode_backward,
        header_bits: b.position,
        rounding,
        time_increment,
    }))
}

#[derive(Clone)]
struct Picture {
    width: usize,
    height: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}
#[derive(Clone)]
struct Anchor {
    picture: Picture,
    motion: Vec<(i16, i16)>,
    skipped: Vec<bool>,
    time_increment: u64,
}
impl Picture {
    fn rgb(&self) -> Result<Vec<u8>, String> {
        crate::media_pipeline::color::yuv420p_to_rgb24(
            &self.y,
            &self.u,
            &self.v,
            self.width,
            self.height,
        )
    }
}

const CBPY: [(u32, u8); 16] = [
    (3, 4),
    (5, 5),
    (4, 5),
    (9, 4),
    (3, 5),
    (7, 4),
    (2, 6),
    (11, 4),
    (2, 5),
    (3, 6),
    (5, 4),
    (10, 4),
    (4, 4),
    (8, 4),
    (6, 4),
    (3, 2),
];
const MCBPC_I: [(u32, u8); 8] = [
    (1, 1),
    (1, 3),
    (2, 3),
    (3, 3),
    (1, 4),
    (1, 6),
    (2, 6),
    (3, 6),
];
const MCBPC_P: [(u32, u8); 20] = [
    (1, 1),
    (3, 4),
    (2, 4),
    (5, 6),
    (3, 3),
    (7, 7),
    (6, 7),
    (5, 9),
    (2, 3),
    (5, 7),
    (4, 7),
    (5, 8),
    (3, 5),
    (4, 8),
    (3, 8),
    (3, 7),
    (4, 6),
    (4, 9),
    (3, 9),
    (2, 9),
];

fn codeword(b: &mut BitReader<'_>, table: &[(u32, u8)]) -> Result<usize, String> {
    let mut word = 0;
    for length in 1..=12 {
        word = (word << 1) | b.bits(1)?;
        if let Some(index) = table
            .iter()
            .position(|&(code, bits)| code == word && bits == length)
        {
            return Ok(index);
        }
    }
    Err("Invalid MPEG-4 macroblock codeword".into())
}

fn next_packet(
    b: &mut BitReader<'_>,
    mb_number: usize,
    total: usize,
    quant: &mut u8,
    vop: Vop,
) -> Result<bool, String> {
    let marker_bits = 16
        + match vop.coding {
            1 => vop.fcode_forward,
            2 => vop.fcode_forward.max(vop.fcode_backward).max(2),
            _ => 1,
        };
    let padding = (8 - b.position % 8) % 8;
    let mut probe = BitReader {
        data: b.data,
        position: b.position,
    };
    if b.data.len().saturating_mul(8).saturating_sub(b.position)
        < padding + usize::from(marker_bits)
    {
        return Ok(false);
    }
    if padding != 0 {
        if probe.bits(1)? != 0 {
            return Ok(false);
        }
        for _ in 1..padding {
            if probe.bits(1)? != 1 {
                return Ok(false);
            }
        }
    } else if probe.peek(8)? == 0x7f {
        probe.bits(8)?;
    }
    if probe
        .data
        .len()
        .saturating_mul(8)
        .saturating_sub(probe.position)
        < usize::from(marker_bits)
        || probe.peek(marker_bits)? != 1
    {
        return Ok(false);
    }
    probe.bits(marker_bits)?;
    let number_bits = (usize::BITS - (total - 1).leading_zeros()).max(1) as u8;
    let number = probe.bits(number_bits)? as usize;
    // A skipped co-located B macroblock has no bits of its own. Its
    // following packet marker belongs to the indicated later macroblock.
    if vop.coding == 2 && number > mb_number {
        return Ok(false);
    }
    if number != mb_number {
        return Err(format!(
            "MPEG-4 video packet starts at macroblock {number}, expected {mb_number}"
        ));
    }
    let next_quant = probe.bits(5)? as u8;
    if next_quant == 0 {
        return Err("Invalid MPEG-4 packet quantizer".into());
    }
    if probe.bits(1)? != 0 {
        return Err("Unsupported MPEG-4 video packet header extension".into());
    }
    *quant = next_quant;
    b.position = probe.position;
    Ok(true)
}

#[derive(Clone, Copy)]
struct BlockState {
    dc: i16,
    quantized: [i16; 64],
    quant: u8,
}

fn predictors(
    grid: &[Option<BlockState>],
    stride: usize,
    x: usize,
    y: usize,
    quant: u8,
    ac: bool,
) -> (i16, Option<[i16; 64]>, bool) {
    let left = if x > 0 {
        grid[y * stride + x - 1]
    } else {
        None
    };
    let upper_left = if x > 0 && y > 0 {
        grid[(y - 1) * stride + x - 1]
    } else {
        None
    };
    let above = if y > 0 {
        grid[(y - 1) * stride + x]
    } else {
        None
    };
    let a = left.map_or(128_i16, |p| p.dc);
    let b = upper_left.map_or(128_i16, |p| p.dc);
    let c = above.map_or(128_i16, |p| p.dc);
    let vertical = (i32::from(a) - i32::from(b)).abs() < (i32::from(b) - i32::from(c)).abs();
    let source = if vertical { above } else { left };
    let adjustment = if ac {
        let mut values = [0_i16; 64];
        if let Some(previous) = source {
            for i in 1..8 {
                let coefficient = if vertical { i } else { i * 8 };
                values[coefficient] = (i32::from(previous.quantized[coefficient])
                    * i32::from(previous.quant)
                    / i32::from(quant)) as i16;
            }
        }
        Some(values)
    } else {
        None
    };
    (if vertical { c } else { a }, adjustment, vertical)
}

fn intra_picture(data: &[u8], vol: Vol, vop: Vop) -> Result<Picture, String> {
    let mut b = BitReader::new(data);
    b.position = vop.header_bits;
    let mb_width = vol.width.div_ceil(16);
    let mb_height = vol.height.div_ceil(16);
    let padded_width = mb_width * 16;
    let padded_height = mb_height * 16;
    let mut luma = vec![0_u8; padded_width * padded_height];
    let mut cb = vec![0_u8; padded_width * padded_height / 4];
    let mut cr = vec![0_u8; padded_width * padded_height / 4];
    let mut y_grid = vec![None; mb_width * mb_height * 4];
    let mut u_grid = vec![None; mb_width * mb_height];
    let mut v_grid = vec![None; mb_width * mb_height];
    let mut quant = vop.quant;
    let thresholds = [32, 13, 15, 17, 19, 21, 23, 0];
    for my in 0..mb_height {
        for mx in 0..mb_width {
            if next_packet(
                &mut b,
                my * mb_width + mx,
                mb_width * mb_height,
                &mut quant,
                vop,
            )? {
                y_grid.fill(None);
                u_grid.fill(None);
                v_grid.fill(None);
            }
            let mb_type = codeword(&mut b, &MCBPC_I)
                .map_err(|e| format!("{e} at macroblock {mx},{my}, bit {}", b.position))?;
            let cbpc = mb_type & 3;
            let ac_prediction = b.bits(1)? != 0;
            let cbpy = codeword(&mut b, &CBPY)
                .map_err(|e| format!("{e} in CBPY at macroblock {mx},{my}, bit {}", b.position))?;
            if mb_type >= 4 {
                let delta = [-1, -2, 1, 2][b.bits(2)? as usize];
                quant = (i32::from(quant) + delta).clamp(1, 31) as u8;
            }
            let dc_separate = quant < thresholds[vop.intra_dc_threshold as usize];
            for block in 0..6 {
                let coded = if block < 4 {
                    cbpy & (8 >> block) != 0
                } else {
                    cbpc & (2 >> (block - 4)) != 0
                };
                let (grid, stride, bx, by) = if block < 4 {
                    (
                        &mut y_grid,
                        mb_width * 2,
                        mx * 2 + block % 2,
                        my * 2 + block / 2,
                    )
                } else if block == 4 {
                    (&mut u_grid, mb_width, mx, my)
                } else {
                    (&mut v_grid, mb_width, mx, my)
                };
                let (dc_predictor, adjustment, vertical) =
                    predictors(grid, stride, bx, by, quant, ac_prediction);
                let decoded = mpeg4_coeff::decode_block_with_prediction(
                    &mut b,
                    true,
                    block >= 4,
                    quant,
                    vol.quant_type,
                    dc_separate,
                    coded,
                    dc_predictor,
                    None,
                    adjustment.as_ref(),
                    if !ac_prediction {
                        mpeg4_coeff::Scan::Zigzag
                    } else if vertical {
                        mpeg4_coeff::Scan::Horizontal
                    } else {
                        mpeg4_coeff::Scan::Vertical
                    },
                )
                .map_err(|e| {
                    format!(
                        "{e} at macroblock {mx},{my}, block {block}, bit {}",
                        b.position
                    )
                })?;
                grid[by * stride + bx] = Some(BlockState {
                    dc: decoded.dc,
                    quantized: decoded.quantized,
                    quant,
                });
                let (plane, stride, x, y) = if block < 4 {
                    (
                        &mut luma,
                        padded_width,
                        mx * 16 + (block % 2) * 8,
                        my * 16 + (block / 2) * 8,
                    )
                } else if block == 4 {
                    (&mut cb, padded_width / 2, mx * 8, my * 8)
                } else {
                    (&mut cr, padded_width / 2, mx * 8, my * 8)
                };
                for row in 0..8 {
                    for col in 0..8 {
                        plane[(y + row) * stride + x + col] =
                            decoded.samples[row * 8 + col].clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    let mut y = vec![0; vol.width * vol.height];
    let cw = vol.width.div_ceil(2);
    let ch = vol.height.div_ceil(2);
    let mut u = vec![0; cw * ch];
    let mut v = vec![0; cw * ch];
    for row in 0..vol.height {
        y[row * vol.width..(row + 1) * vol.width]
            .copy_from_slice(&luma[row * padded_width..row * padded_width + vol.width]);
    }
    for row in 0..ch {
        u[row * cw..(row + 1) * cw]
            .copy_from_slice(&cb[row * (padded_width / 2)..row * (padded_width / 2) + cw]);
        v[row * cw..(row + 1) * cw]
            .copy_from_slice(&cr[row * (padded_width / 2)..row * (padded_width / 2) + cw]);
    }
    Ok(Picture {
        width: vol.width,
        height: vol.height,
        y,
        u,
        v,
    })
}

// A luma half-sample displaced by a quarter of a chroma sample rounds
// to the odd half-sample on the chroma grid, including negative motion.
fn chroma_motion((x, y): (i16, i16)) -> (i16, i16) {
    ((x >> 1) | (x & 1), (y >> 1) | (y & 1))
}

fn predicted_picture(
    data: &[u8],
    vol: Vol,
    vop: Vop,
    reference: &Picture,
) -> Result<(Picture, Vec<(i16, i16)>, Vec<bool>), String> {
    let mut b = BitReader::new(data);
    b.position = vop.header_bits;
    let mb_width = vol.width.div_ceil(16);
    let mb_height = vol.height.div_ceil(16);
    let mut output = reference.clone();
    let mut motion = vec![(0_i16, 0_i16); mb_width * mb_height];
    let mut skipped_macroblocks = vec![false; mb_width * mb_height];
    let mut packet_start = 0;
    let mut quant = vop.quant;
    for my in 0..mb_height {
        for mx in 0..mb_width {
            let at = my * mb_width + mx;
            if next_packet(&mut b, at, mb_width * mb_height, &mut quant, vop)? {
                packet_start = at;
            }
            let skipped = b.bits(1)? != 0;
            if skipped {
                skipped_macroblocks[at] = true;
                continue;
            }
            let type_code = codeword(&mut b, &MCBPC_P)
                .map_err(|e| format!("{e} at predicted macroblock {mx},{my}"))?;
            let mb_type = type_code / 4;
            let cbpc = type_code & 3;
            if mb_type == 1 || mb_type == 3 {
                return Err(format!(
                    "MPEG-4 intra macroblock inside predicted picture is unavailable at {mx},{my}"
                ));
            }
            if mb_type == 4 {
                return Err(format!(
                    "MPEG-4 four-vector macroblock is unavailable at {mx},{my}"
                ));
            }
            let cbpy = codeword(&mut b, &CBPY)? ^ 15;
            if mb_type == 2 {
                let delta = [-1, -2, 1, 2][b.bits(2)? as usize];
                quant = (i32::from(quant) + delta).clamp(1, 31) as u8;
            }
            let left = if mx > 0 && at > packet_start {
                motion[at - 1]
            } else {
                (0, 0)
            };
            let top = if at >= packet_start + mb_width {
                motion[at - mb_width]
            } else {
                (0, 0)
            };
            let top_right = if at + 1 >= packet_start + mb_width && mx + 1 < mb_width {
                motion[at - mb_width + 1]
            } else {
                (0, 0)
            };
            let predictor = if at + 1 < packet_start + mb_width || my == 0 {
                left
            } else {
                mpeg4_motion::median_predictor(left, top, top_right)
            };
            let mv = mpeg4_motion::decode_vector(&mut b, vop.fcode_forward, predictor)
                .map_err(|e| format!("{e} at predicted macroblock {mx},{my}"))?;
            motion[at] = mv;
            let source_y = mpeg4_motion::compensate_plane(
                &reference.y,
                vol.width,
                vol.height,
                mx * 16,
                my * 16,
                16,
                16,
                mv,
                vop.rounding,
            )?;
            let chroma_mv = chroma_motion(mv);
            let source_u = mpeg4_motion::compensate_plane(
                &reference.u,
                vol.width.div_ceil(2),
                vol.height.div_ceil(2),
                mx * 8,
                my * 8,
                8,
                8,
                chroma_mv,
                vop.rounding,
            )?;
            let source_v = mpeg4_motion::compensate_plane(
                &reference.v,
                vol.width.div_ceil(2),
                vol.height.div_ceil(2),
                mx * 8,
                my * 8,
                8,
                8,
                chroma_mv,
                vop.rounding,
            )?;
            for block in 0..6 {
                let coded = if block < 4 {
                    cbpy & (8 >> block) != 0
                } else {
                    cbpc & (2 >> (block - 4)) != 0
                };
                let residual = if coded {
                    Some(mpeg4_coeff::decode_block(
                        &mut b,
                        false,
                        block >= 4,
                        quant,
                        vol.quant_type,
                        false,
                        true,
                        0,
                        None,
                    )?)
                    .map(|d| d.samples)
                } else {
                    None
                };
                let (plane, stride, x, y, source, source_stride) = if block < 4 {
                    (
                        &mut output.y,
                        vol.width,
                        mx * 16 + (block % 2) * 8,
                        my * 16 + (block / 2) * 8,
                        &source_y[..],
                        16,
                    )
                } else if block == 4 {
                    (
                        &mut output.u,
                        vol.width.div_ceil(2),
                        mx * 8,
                        my * 8,
                        &source_u[..],
                        8,
                    )
                } else {
                    (
                        &mut output.v,
                        vol.width.div_ceil(2),
                        mx * 8,
                        my * 8,
                        &source_v[..],
                        8,
                    )
                };
                for row in 0..8.min((plane.len() / stride).saturating_sub(y)) {
                    for col in 0..8.min(stride.saturating_sub(x)) {
                        let base = i32::from(
                            source[(if block < 4 { (block / 2) * 8 } else { 0 } + row)
                                * source_stride
                                + (if block < 4 { (block % 2) * 8 } else { 0 } + col)],
                        );
                        let value = base
                            + residual
                                .as_ref()
                                .map_or(0, |pixels| i32::from(pixels[row * 8 + col]));
                        plane[(y + row) * stride + x + col] = value.clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    Ok((output, motion, skipped_macroblocks))
}

fn bidirectional_picture(
    data: &[u8],
    vol: Vol,
    vop: Vop,
    past: &Anchor,
    future: &Anchor,
) -> Result<Picture, String> {
    let distance = |stamp: u64| {
        stamp
            .checked_sub(past.time_increment)
            .ok_or("MPEG-4 picture precedes its past reference")
    };
    let trb = distance(vop.time_increment)?;
    let trd = distance(future.time_increment)?;
    if trb <= 0 || trd <= trb {
        return Err("MPEG-4 bidirectional temporal order is invalid".into());
    }
    let mut b = BitReader::new(data);
    b.position = vop.header_bits;
    let mb_width = vol.width.div_ceil(16);
    let mb_height = vol.height.div_ceil(16);
    let mut output = past.picture.clone();
    let mut quant = vop.quant;
    for my in 0..mb_height {
        let mut forward_motion = (0_i16, 0_i16);
        let mut backward_motion = (0_i16, 0_i16);
        for mx in 0..mb_width {
            let at = my * mb_width + mx;
            if next_packet(&mut b, at, mb_width * mb_height, &mut quant, vop)? {
                forward_motion = (0, 0);
                backward_motion = (0, 0);
            }
            if future.skipped[at] {
                for (source, target) in [
                    (&future.picture.y, &mut output.y),
                    (&future.picture.u, &mut output.u),
                    (&future.picture.v, &mut output.v),
                ] {
                    let (stride, side) = if source.len() == vol.width * vol.height {
                        (vol.width, 16)
                    } else {
                        (vol.width.div_ceil(2), 8)
                    };
                    let visible = side.min(stride - mx * side);
                    for row in 0..side.min(source.len() / stride - my * side) {
                        let start = (my * side + row) * stride + mx * side;
                        target[start..start + visible]
                            .copy_from_slice(&source[start..start + visible]);
                    }
                }
                continue;
            }
            let header = mpeg4_motion::decode_bidirectional_header(&mut b).map_err(|e| {
                format!(
                    "{e} at bidirectional macroblock {mx},{my}, bit {}",
                    b.position
                )
            })?;
            use mpeg4_motion::BidirectionalMode;
            if header.mode != BidirectionalMode::Direct && header.coded_blocks != 0 {
                let change = if b.bits(1)? == 0 {
                    0
                } else if b.bits(1)? == 0 {
                    -2
                } else {
                    2
                };
                quant = (i32::from(quant) + change).clamp(1, 31) as u8;
            }
            let (forward, backward) = match header.mode {
                BidirectionalMode::Direct => {
                    let delta = if header.skipped {
                        (0, 0)
                    } else {
                        mpeg4_motion::decode_vector(&mut b, 1, (0, 0))?
                    };
                    mpeg4_motion::direct_vectors(future.motion[at], delta, trb, trd)?
                }
                BidirectionalMode::Interpolated => {
                    forward_motion =
                        mpeg4_motion::decode_vector(&mut b, vop.fcode_forward, forward_motion)?;
                    backward_motion =
                        mpeg4_motion::decode_vector(&mut b, vop.fcode_backward, backward_motion)?;
                    (forward_motion, backward_motion)
                }
                BidirectionalMode::Forward => {
                    forward_motion =
                        mpeg4_motion::decode_vector(&mut b, vop.fcode_forward, forward_motion)?;
                    (forward_motion, (0, 0))
                }
                BidirectionalMode::Backward => {
                    backward_motion =
                        mpeg4_motion::decode_vector(&mut b, vop.fcode_backward, backward_motion)?;
                    ((0, 0), backward_motion)
                }
            };
            for block in 0..6 {
                let coded = header.coded_blocks & (32 >> block) != 0;
                let residual = if coded {
                    Some(
                        mpeg4_coeff::decode_block(
                            &mut b,
                            false,
                            block >= 4,
                            quant,
                            vol.quant_type,
                            false,
                            true,
                            0,
                            None,
                        )?
                        .samples,
                    )
                } else {
                    None
                };
                let chroma = block >= 4;
                let (width, height, x, y, bw, bh, past_plane, future_plane, plane) = if block < 4 {
                    (
                        vol.width,
                        vol.height,
                        mx * 16 + (block % 2) * 8,
                        my * 16 + (block / 2) * 8,
                        8,
                        8,
                        &past.picture.y[..],
                        &future.picture.y[..],
                        &mut output.y,
                    )
                } else if block == 4 {
                    (
                        vol.width.div_ceil(2),
                        vol.height.div_ceil(2),
                        mx * 8,
                        my * 8,
                        8,
                        8,
                        &past.picture.u[..],
                        &future.picture.u[..],
                        &mut output.u,
                    )
                } else {
                    (
                        vol.width.div_ceil(2),
                        vol.height.div_ceil(2),
                        mx * 8,
                        my * 8,
                        8,
                        8,
                        &past.picture.v[..],
                        &future.picture.v[..],
                        &mut output.v,
                    )
                };
                let mv_forward = if chroma {
                    chroma_motion(forward)
                } else {
                    forward
                };
                let mv_backward = if chroma {
                    chroma_motion(backward)
                } else {
                    backward
                };
                let from_past = if header.mode != BidirectionalMode::Backward {
                    Some(mpeg4_motion::compensate_plane(
                        past_plane, width, height, x, y, bw, bh, mv_forward, false,
                    )?)
                } else {
                    None
                };
                let from_future = if header.mode != BidirectionalMode::Forward {
                    Some(mpeg4_motion::compensate_plane(
                        future_plane,
                        width,
                        height,
                        x,
                        y,
                        bw,
                        bh,
                        mv_backward,
                        false,
                    )?)
                } else {
                    None
                };
                let predicted = match (from_past, from_future) {
                    (Some(a), Some(z)) => mpeg4_motion::blend_predictions(&a, &z)?,
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => {
                        return Err("MPEG-4 bidirectional prediction lacks references".into())
                    }
                };
                for row in 0..8.min(height.saturating_sub(y)) {
                    for col in 0..8.min(width.saturating_sub(x)) {
                        let base = i32::from(predicted[row * 8 + col]);
                        let value = base
                            + residual
                                .as_ref()
                                .map_or(0, |pixels| i32::from(pixels[row * 8 + col]));
                        plane[(y + row) * width + x + col] = value.clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    Ok(output)
}

fn parse_vol(data: &[u8]) -> Result<Vol, String> {
    let mut b = BitReader::new(data);
    b.bits(1)?; // random_accessible_vol
    b.bits(8)?; // video_object_type_indication
    let identifier = b.bits(1)? != 0;
    let version = if identifier {
        let version = b.bits(4)?;
        b.bits(3)?;
        version
    } else {
        1
    };
    if b.bits(4)? == 15 {
        b.bits(8)?;
        b.bits(8)?;
    }
    if b.bits(1)? != 0 {
        b.bits(2)?;
        b.bits(1)?;
        if b.bits(1)? != 0 {
            for _ in 0..4 {
                b.bits(15)?;
                b.marker()?;
            }
        }
    }
    if b.bits(2)? != 0 {
        return Err("Unsupported MPEG-4 VOL shape".into());
    }
    b.marker()?;
    let time_resolution = b.bits(16)?;
    if time_resolution == 0 {
        return Err("Invalid MPEG-4 time resolution".into());
    }
    b.marker()?;
    if b.bits(1)? != 0 {
        let count = (32 - (time_resolution - 1).leading_zeros()) as u8;
        b.bits(count)?;
    }
    b.marker()?;
    let width = b.bits(13)? as usize;
    b.marker()?;
    let height = b.bits(13)? as usize;
    b.marker()?;
    if width == 0 || height == 0 {
        return Err("Invalid MPEG-4 VOL dimensions".into());
    }
    if b.bits(1)? != 0 {
        return Err("Unsupported MPEG-4 interlaced VOL".into());
    }
    b.bits(1)?; // obmc_disable
    let sprite_bits = if version == 1 { 1 } else { 2 };
    if b.bits(sprite_bits)? != 0 {
        return Err("Unsupported MPEG-4 sprite VOL".into());
    }
    if version != 1 && b.bits(1)? != 0 {
        b.bits(4)?;
        b.bits(4)?;
    }
    if b.bits(1)? != 0 {
        return Err("Unsupported MPEG-4 nonstandard quant precision".into());
    }
    let quant_type = b.bits(1)? != 0;
    if quant_type {
        return Err("Unsupported MPEG-4 custom quantization matrices".into());
    }
    Ok(Vol {
        width,
        height,
        time_resolution,
        quant_type,
    })
}

pub(super) fn inspect(
    config: &[u8],
    packets: &[Vec<u8>],
    width: usize,
    height: usize,
) -> Result<Summary, String> {
    let mut counts = Summary {
        total: 0,
        intra: 0,
        predicted: 0,
        bidirectional: 0,
    };
    let mut vol = None;
    for data in std::iter::once(config).chain(packets.iter().map(Vec::as_slice)) {
        for (at, prefix) in data.windows(4).enumerate() {
            if prefix[..3] != [0, 0, 1] {
                continue;
            }
            if (0x20..=0x2f).contains(&prefix[3]) {
                let parsed = parse_vol(data.get(at + 4..).ok_or("Truncated MPEG-4 VOL")?)?;
                if (parsed.width, parsed.height) != (width, height) {
                    return Err("AVI MPEG-4 VOL dimensions disagree with stream header".into());
                }
                vol = Some(parsed);
                continue;
            }
            if prefix[3] != 0xb6 {
                continue;
            }
            let header = vol.ok_or("AVI MPEG-4 VOP precedes VOL")?;
            let vop = match parse_vop(
                data.get(at + 4..).ok_or("Truncated MPEG-4 VOP header")?,
                header,
            )? {
                Some(vop) => vop,
                None => continue,
            };
            counts.total += 1;
            match vop.coding {
                0 => counts.intra += 1,
                1 => counts.predicted += 1,
                2 => counts.bidirectional += 1,
                _ => return Err("Unsupported MPEG-4 sprite VOP".into()),
            }
        }
    }
    if counts.total == 0 {
        return Err("AVI MPEG-4 stream contains no VOP start code".into());
    }
    Ok(counts)
}

pub(super) fn decode_vops(
    config: &[u8],
    packets: &[Vec<u8>],
    width: usize,
    height: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let mut vol = None;
    let mut pictures = Vec::new();
    let mut past: Option<Anchor> = None;
    let mut future: Option<Anchor> = None;
    let mut base = 0u64;
    let mut previous_base = 0u64;
    for packet in std::iter::once(config).chain(packets.iter().map(Vec::as_slice)) {
        let starts: Vec<(usize, u8)> = packet
            .windows(4)
            .enumerate()
            .filter(|(_, w)| w[..3] == [0, 0, 1])
            .map(|(at, w)| (at, w[3]))
            .collect();
        for (index, &(at, code)) in starts.iter().enumerate() {
            let end = starts.get(index + 1).map_or(packet.len(), |next| next.0);
            if (0x20..=0x2f).contains(&code) {
                let header = parse_vol(&packet[at + 4..end])?;
                if (header.width, header.height) != (width, height) {
                    return Err("AVI MPEG-4 VOL dimensions disagree with stream header".into());
                }
                if vol.is_some_and(|old: Vol| old.time_resolution != header.time_resolution) {
                    return Err("MPEG-4 picture clock changed within AVI".into());
                }
                vol = Some(header);
            } else if code == 0xb3 {
                let mut clock = BitReader::new(&packet[at + 4..end]);
                let hours = clock.bits(5)?;
                let minutes = clock.bits(6)?;
                clock.marker()?;
                let seconds = clock.bits(6)?;
                if hours >= 24 || minutes >= 60 || seconds >= 60 {
                    return Err("Invalid MPEG-4 group time code".into());
                }
                let day_time = u64::from((hours * 60 + minutes) * 60 + seconds);
                let day = base / 86_400;
                base = (day + u64::from(day_time < base % 86_400)) * 86_400 + day_time;
            } else if code == 0xb6 {
                let header = vol.ok_or("AVI MPEG-4 VOP precedes VOL")?;
                if let Some(mut vop) = parse_vop(&packet[at + 4..end], header)? {
                    // B pictures count from the synchronization point before
                    // the future reference, even when its modulo time wrapped.
                    let origin = if vop.coding == 2 { previous_base } else { base };
                    let frequency = u64::from(header.time_resolution);
                    vop.time_increment = origin
                        .checked_mul(frequency)
                        .and_then(|t| t.checked_add(vop.time_increment))
                        .ok_or("MPEG-4 presentation time overflow")?;
                    if vop.coding != 2 {
                        previous_base = base;
                        base = vop.time_increment / frequency;
                    }
                    match vop.coding {
                        0 => {
                            if let Some(anchor) = future.take() {
                                pictures.push(anchor.picture.rgb()?);
                                past = Some(anchor);
                            }
                            let image = intra_picture(&packet[at + 4..end], header, vop)?;
                            let anchor = Anchor {
                                picture: image,
                                motion: vec![
                                    (0, 0);
                                    header.width.div_ceil(16) * header.height.div_ceil(16)
                                ],
                                skipped: vec![
                                    false;
                                    header.width.div_ceil(16) * header.height.div_ceil(16)
                                ],
                                time_increment: vop.time_increment,
                            };
                            // An intra picture may be the future reference of
                            // leading B pictures in an open group.
                            if past.is_some() {
                                future = Some(anchor);
                            } else {
                                pictures.push(anchor.picture.rgb()?);
                                past = Some(anchor);
                            }
                        }
                        1 => {
                            if let Some(anchor) = future.take() {
                                pictures.push(anchor.picture.rgb()?);
                                past = Some(anchor);
                            }
                            let reference = past
                                .as_ref()
                                .ok_or("MPEG-4 predicted picture has no reference")?;
                            let (image, motion, skipped) = predicted_picture(
                                &packet[at + 4..end],
                                header,
                                vop,
                                &reference.picture,
                            )
                            .map_err(|e| format!("{e} in predicted picture {}", pictures.len()))?;
                            future = Some(Anchor {
                                picture: image,
                                motion,
                                skipped,
                                time_increment: vop.time_increment,
                            });
                        }
                        2 => {
                            let old = past
                                .as_ref()
                                .ok_or("MPEG-4 bidirectional picture has no past reference")?;
                            let next = future
                                .as_ref()
                                .ok_or("MPEG-4 bidirectional picture has no future reference")?;
                            let image =
                                bidirectional_picture(&packet[at + 4..end], header, vop, old, next)
                                    .map_err(|e| {
                                        format!(
                                            "{e} in bidirectional picture at time {}",
                                            vop.time_increment
                                        )
                                    })?;
                            pictures.push(image.rgb()?);
                        }
                        _ => return Err("Unsupported MPEG-4 VOP coding".into()),
                    }
                }
            }
        }
    }
    if let Some(anchor) = future {
        pictures.push(anchor.picture.rgb()?);
    }
    if pictures.is_empty() {
        return Err("AVI MPEG-4 stream contains no coded pictures".into());
    }
    Ok(pictures)
}
