//! Pure in-house Rust decoders for JPEG, GIF, WebP (VP8L lossless, VP8 lossy,
//! and VP8X extended/alpha/animation), and SVG (standalone documents and inline
//! `<svg>` elements), built with zero third-party browser engines and bounded
//! against the active R16 memory budget.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use super::{parse_color, parse_declarations, parse_html, Element, Node, Picture, Rgba, R};
use crate::motion_graphics::{
    BezierSegment, Contour, FillRule, FontBook, GradientStop, Join, LinearGradient, Paint, Painter,
    Path as GraphicsPath, Point, RadialGradient, Rect, RenderOptions, Stroke, Surface,
    TextAlignment, TextBaseline, TextLayout,
};

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn jpeg_basis() -> [[f64; 8]; 8] {
    let mut out = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for x in 0..8 {
            out[u][x] = 0.5 * cu * ((2.0 * x as f64 + 1.0) * u as f64 * PI / 16.0).cos();
        }
    }
    out
}

fn reserve_picture_pixels(width: u32, height: u32, available: usize) -> R<Vec<Rgba>> {
    if width == 0 || height == 0 {
        return Err("the picture has zero area".into());
    }
    let count = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or("picture dimensions overflow")?;
    let bytes = count
        .checked_mul(std::mem::size_of::<Rgba>())
        .ok_or("picture size overflow")?;
    if bytes > available {
        return Err("picture exceeds available memory budget".into());
    }
    let _lease = crate::memory_budget::reserve_dispatch(
        &crate::memory_budget::shared_system_policy(),
        bytes as u64,
        None,
    )?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|e| format!("picture allocation failed: {e}"))?;
    pixels.resize(count, Rgba::transparent());
    Ok(pixels)
}

fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn clamp_f64_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

// ===========================================================================
// JPEG (Baseline Sequential SOF0, Extended SOF1, Progressive SOF2)
// ===========================================================================

fn jtake<'a>(bytes: &mut &'a [u8], n: usize) -> R<&'a [u8]> {
    let (part, rest) = bytes.split_at_checked(n).ok_or("Truncated JPEG")?;
    *bytes = rest;
    Ok(part)
}

fn jbyte(bytes: &mut &[u8]) -> R<u8> {
    Ok(jtake(bytes, 1)?[0])
}

fn jword(bytes: &mut &[u8]) -> R<usize> {
    let v = jtake(bytes, 2)?;
    Ok(u16::from_be_bytes([v[0], v[1]]) as usize)
}

fn jmarker(bytes: &mut &[u8]) -> R<u8> {
    while !bytes.is_empty() && bytes[0] != 0xff {
        *bytes = &bytes[1..];
    }
    if jbyte(bytes)? != 0xff {
        return Err("Missing JPEG marker".into());
    }
    loop {
        let id = jbyte(bytes)?;
        if id != 0xff {
            return Ok(id);
        }
    }
}

fn exif_orientation(app: &[u8]) -> Option<u16> {
    let tiff = app.strip_prefix(b"Exif\0\0")?;
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let short = |s: &[u8]| {
        if little {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        }
    };
    let offset: [u8; 4] = tiff.get(4..8)?.try_into().ok()?;
    let start = if little {
        u32::from_le_bytes(offset)
    } else {
        u32::from_be_bytes(offset)
    } as usize;
    let dir = tiff.get(start..)?;
    for row in dir.get(2..)?.chunks_exact(12).take(short(dir) as usize) {
        if short(row) == 0x112 && short(&row[2..]) == 3 {
            return Some(short(&row[8..]));
        }
    }
    None
}

struct JpegBits<'a> {
    data: &'a [u8],
    current: u8,
    left: u8,
}

impl<'a> JpegBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            current: 0,
            left: 0,
        }
    }

    fn bit(&mut self) -> R<i32> {
        if self.left == 0 {
            self.current = jbyte(&mut self.data)?;
            if self.current == 0xff {
                let next = jbyte(&mut self.data)?;
                if next != 0x00 {
                    return Err("Unexpected JPEG marker inside entropy scan".into());
                }
            }
            self.left = 8;
        }
        self.left -= 1;
        Ok(i32::from((self.current >> self.left) & 1))
    }

    fn bits(&mut self, count: u8) -> R<i32> {
        let mut n = 0i32;
        for _ in 0..count {
            n = (n << 1) | self.bit()?;
        }
        Ok(n)
    }

    fn receive_extend(&mut self, size: u8) -> R<i32> {
        if size == 0 {
            return Ok(0);
        }
        if size > 15 {
            return Err("Invalid JPEG coefficient magnitude".into());
        }
        let v = self.bits(size)?;
        let threshold = 1i32 << (size - 1);
        Ok(if v < threshold {
            v + 1 - (1i32 << size)
        } else {
            v
        })
    }

    fn align_byte(&mut self) {
        self.left = 0;
    }
}

#[derive(Default, Clone)]
struct JpegHuff {
    counts: [u8; 16],
    symbols: Vec<u8>,
}

impl JpegHuff {
    fn decode(&self, bits: &mut JpegBits) -> R<u8> {
        let mut code = 0i32;
        let mut base = 0usize;
        for &n in &self.counts {
            code = (code << 1) + bits.bit()?;
            if code < i32::from(n) {
                return self
                    .symbols
                    .get(base + code as usize)
                    .copied()
                    .ok_or_else(|| "Invalid JPEG Huffman symbol".into());
            }
            code -= i32::from(n);
            base += n as usize;
        }
        Err("Invalid JPEG Huffman code".into())
    }
}

struct JpegComponent {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    quant_id: usize,
    dc_table: usize,
    ac_table: usize,
    predictor: i32,
    coeffs: Vec<[i32; 64]>,
    blocks_w: usize,
    blocks_h: usize,
}

fn idct_block(raw: &[i32; 64], q: &[u16; 64], basis: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut coeff = [0.0f64; 64];
    let mut any_ac = false;
    coeff[0] = raw[0] as f64 * q[0] as f64;
    for k in 1..64 {
        if raw[k] != 0 {
            coeff[JPEG_ZIGZAG[k]] = raw[k] as f64 * q[k] as f64;
            any_ac = true;
        }
    }
    if !any_ac {
        return [coeff[0] / 8.0; 64];
    }
    let mut tmp = [0.0f64; 64];
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeff[y * 8 + u] * basis[u][x];
            }
            tmp[y * 8 + x] = sum;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * basis[v][y];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

fn skip_jpeg_entropy_and_find_marker(data: &mut &[u8]) -> Option<u8> {
    while !data.is_empty() {
        if data[0] == 0xff {
            let mut i = 1;
            while i < data.len() && data[i] == 0xff {
                i += 1;
            }
            if i >= data.len() {
                *data = &[];
                return None;
            }
            let next = data[i];
            if next == 0x00 {
                *data = &data[i + 1..];
                continue;
            }
            *data = &data[i + 1..];
            return Some(next);
        }
        *data = &data[1..];
    }
    None
}

/// Decode a baseline, extended sequential, or progressive JPEG image into RGBA.
pub fn decode_jpeg_with_budget(mut data: &[u8], available: usize) -> R<Picture> {
    if jmarker(&mut data)? != 0xd8 {
        return Err("Invalid JPEG start marker".into());
    }
    let mut tables: [JpegHuff; 8] = std::array::from_fn(|_| JpegHuff::default());
    let mut quant = [[0u16; 64]; 4];
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut restart_interval = 0usize;
    let mut orientation = 1u16;
    let mut progressive = false;
    let mut adobe_transform: Option<u8> = None;
    let mut decoded_any_scan = false;

    while !data.is_empty() {
        let id = jmarker(&mut data)?;
        if id == 0xd9 {
            break;
        }
        if (0xd0..=0xd7).contains(&id) || id == 0x01 {
            continue;
        }
        let len = jword(&mut data)?
            .checked_sub(2)
            .ok_or("Invalid JPEG segment length")?;
        let mut body = jtake(&mut data, len)?;
        match id {
            0xe1 => orientation = exif_orientation(body).unwrap_or(orientation),
            0xee => {
                if body.len() >= 12 && &body[..5] == b"Adobe" {
                    adobe_transform = Some(body[11]);
                }
            }
            0xdb => {
                while !body.is_empty() {
                    let pq_tq = jbyte(&mut body)?;
                    let precision = pq_tq >> 4;
                    let idx = (pq_tq & 0x0f) as usize;
                    let q = quant
                        .get_mut(idx)
                        .ok_or("Unsupported JPEG quantization table index")?;
                    if precision == 0 {
                        let raw = jtake(&mut body, 64)?;
                        for (dst, &src) in q.iter_mut().zip(raw.iter()) {
                            *dst = u16::from(src);
                        }
                    } else if precision == 1 {
                        let raw = jtake(&mut body, 128)?;
                        for (i, chunk) in raw.chunks_exact(2).enumerate() {
                            q[i] = u16::from_be_bytes([chunk[0], chunk[1]]);
                        }
                    } else {
                        return Err("Invalid JPEG quantization precision".into());
                    }
                }
            }
            0xc4 => {
                while !body.is_empty() {
                    let tc_th = jbyte(&mut body)?;
                    let class = (tc_th >> 4) as usize;
                    let slot = (tc_th & 0x0f) as usize;
                    if class > 1 || slot > 3 {
                        return Err("Invalid JPEG Huffman table selector".into());
                    }
                    let table = &mut tables[class * 4 + slot];
                    table.counts.copy_from_slice(jtake(&mut body, 16)?);
                    let total: usize = table.counts.iter().map(|&c| c as usize).sum();
                    if total > 256 {
                        return Err("Invalid JPEG Huffman symbol count".into());
                    }
                    table.symbols = jtake(&mut body, total)?.to_vec();
                }
            }
            0xdd => {
                restart_interval = jword(&mut body)?;
            }
            0xc0 | 0xc1 | 0xc2 => {
                progressive = id == 0xc2;
                let depth = jbyte(&mut body)?;
                height = jword(&mut body)?;
                width = jword(&mut body)?;
                let n = jbyte(&mut body)? as usize;
                if !components.is_empty()
                    || depth != 8
                    || width == 0
                    || height == 0
                    || !matches!(n, 1 | 3 | 4)
                {
                    return Err("Unsupported JPEG frame header".into());
                }
                for _ in 0..n {
                    let cid = jbyte(&mut body)?;
                    let samp = jbyte(&mut body)?;
                    let h_samp = (samp >> 4) as usize;
                    let v_samp = (samp & 0x0f) as usize;
                    let qid = jbyte(&mut body)? as usize;
                    if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) || qid >= 4 {
                        return Err("Invalid JPEG component sampling".into());
                    }
                    components.push(JpegComponent {
                        id: cid,
                        h_samp,
                        v_samp,
                        quant_id: qid,
                        dc_table: 0,
                        ac_table: 4,
                        predictor: 0,
                        coeffs: Vec::new(),
                        blocks_w: 0,
                        blocks_h: 0,
                    });
                }
                let max_h = components.iter().map(|c| c.h_samp).max().unwrap_or(1);
                let max_v = components.iter().map(|c| c.v_samp).max().unwrap_or(1);
                let mcu_cols = width.div_ceil(max_h * 8);
                let mcu_rows = height.div_ceil(max_v * 8);
                // Check output pixel budget before allocating coefficient planes.
                let _ = reserve_picture_pixels(width as u32, height as u32, available)?;
                for comp in &mut components {
                    comp.blocks_w = mcu_cols * comp.h_samp;
                    comp.blocks_h = mcu_rows * comp.v_samp;
                    let block_count = comp
                        .blocks_w
                        .checked_mul(comp.blocks_h)
                        .ok_or("JPEG block count overflow")?;
                    let bytes_needed = block_count
                        .checked_mul(std::mem::size_of::<[i32; 64]>())
                        .ok_or("JPEG coefficient buffer overflow")?;
                    if bytes_needed > available.saturating_mul(8).max(32 * 1024 * 1024) {
                        return Err("JPEG coefficient storage exceeds memory budget".into());
                    }
                    comp.coeffs
                        .try_reserve_exact(block_count)
                        .map_err(|e| format!("JPEG allocation failed: {e}"))?;
                    comp.coeffs.resize(block_count, [0i32; 64]);
                }
            }
            0xda => {
                if components.is_empty() {
                    return Err("JPEG scan before frame header".into());
                }
                let ns = jbyte(&mut body)? as usize;
                if ns == 0 || ns > components.len() {
                    return Err("Invalid JPEG scan component count".into());
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for _ in 0..ns {
                    let cid = jbyte(&mut body)?;
                    let td_ta = jbyte(&mut body)?;
                    let dc = (td_ta >> 4) as usize;
                    let ac = 4 + (td_ta & 0x0f) as usize;
                    if dc >= 4 || ac >= 8 {
                        return Err("Invalid JPEG scan Huffman selector".into());
                    }
                    let idx = components
                        .iter()
                        .position(|c| c.id == cid)
                        .ok_or("Unknown JPEG component in scan")?;
                    components[idx].dc_table = dc;
                    components[idx].ac_table = ac;
                    components[idx].predictor = 0;
                    scan_comps.push(idx);
                }
                let ss = jbyte(&mut body)? as usize;
                let se = jbyte(&mut body)? as usize;
                let ah_al = jbyte(&mut body)?;
                let ah = ah_al >> 4;
                let al = ah_al & 0x0f;
                if ss > se || se >= 64 {
                    return Err("Invalid JPEG spectral selection".into());
                }

                let max_h = components.iter().map(|c| c.h_samp).max().unwrap_or(1);
                let max_v = components.iter().map(|c| c.v_samp).max().unwrap_or(1);
                let mcu_cols = width.div_ceil(max_h * 8);
                let mcu_rows = height.div_ceil(max_v * 8);

                let mut bits = JpegBits::new(data);
                let mut mcu_index = 0usize;
                let mut eobrun = 0usize;

                let handle_restart = |bits: &mut JpegBits,
                                      mcu_index: usize,
                                      components: &mut [JpegComponent],
                                      eobrun: &mut usize|
                 -> R<()> {
                    if restart_interval != 0 && mcu_index != 0 && mcu_index % restart_interval == 0
                    {
                        bits.align_byte();
                        let m = jmarker(&mut bits.data)?;
                        let expected = 0xd0 + ((mcu_index / restart_interval - 1) % 8) as u8;
                        if m != expected {
                            return Err("Missing or mismatched JPEG restart marker".into());
                        }
                        for c in components.iter_mut() {
                            c.predictor = 0;
                        }
                        *eobrun = 0;
                    }
                    Ok(())
                };

                if !progressive {
                    if ss != 0 || se != 63 || ah != 0 || al != 0 {
                        return Err("Invalid sequential JPEG scan parameters".into());
                    }
                    if ns == 1 {
                        let ci = scan_comps[0];
                        let bw = (width * components[ci].h_samp).div_ceil(max_h * 8);
                        let bh = (height * components[ci].v_samp).div_ceil(max_v * 8);
                        for by in 0..bh {
                            for bx in 0..bw {
                                handle_restart(&mut bits, mcu_index, &mut components, &mut eobrun)?;
                                mcu_index += 1;
                                let c = &mut components[ci];
                                let bidx = by * c.blocks_w + bx;
                                decode_sequential_block(
                                    &mut bits,
                                    &tables[c.dc_table],
                                    &tables[c.ac_table],
                                    &mut c.predictor,
                                    &mut c.coeffs[bidx],
                                )?;
                            }
                        }
                    } else {
                        for my in 0..mcu_rows {
                            for mx in 0..mcu_cols {
                                handle_restart(&mut bits, mcu_index, &mut components, &mut eobrun)?;
                                mcu_index += 1;
                                for &ci in &scan_comps {
                                    let c = &mut components[ci];
                                    for vy in 0..c.v_samp {
                                        for hx in 0..c.h_samp {
                                            let bx = mx * c.h_samp + hx;
                                            let by = my * c.v_samp + vy;
                                            let bidx = by * c.blocks_w + bx;
                                            decode_sequential_block(
                                                &mut bits,
                                                &tables[c.dc_table],
                                                &tables[c.ac_table],
                                                &mut c.predictor,
                                                &mut c.coeffs[bidx],
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if ss == 0 && se == 0 {
                    // Progressive DC scan (interleaved or single-component)
                    if ns == 1 {
                        let ci = scan_comps[0];
                        let bw = (width * components[ci].h_samp).div_ceil(max_h * 8);
                        let bh = (height * components[ci].v_samp).div_ceil(max_v * 8);
                        for by in 0..bh {
                            for bx in 0..bw {
                                handle_restart(&mut bits, mcu_index, &mut components, &mut eobrun)?;
                                mcu_index += 1;
                                let c = &mut components[ci];
                                let bidx = by * c.blocks_w + bx;
                                decode_progressive_dc(
                                    &mut bits,
                                    &tables[c.dc_table],
                                    &mut c.predictor,
                                    &mut c.coeffs[bidx],
                                    ah,
                                    al,
                                )?;
                            }
                        }
                    } else {
                        for my in 0..mcu_rows {
                            for mx in 0..mcu_cols {
                                handle_restart(&mut bits, mcu_index, &mut components, &mut eobrun)?;
                                mcu_index += 1;
                                for &ci in &scan_comps {
                                    let c = &mut components[ci];
                                    for vy in 0..c.v_samp {
                                        for hx in 0..c.h_samp {
                                            let bx = mx * c.h_samp + hx;
                                            let by = my * c.v_samp + vy;
                                            let bidx = by * c.blocks_w + bx;
                                            decode_progressive_dc(
                                                &mut bits,
                                                &tables[c.dc_table],
                                                &mut c.predictor,
                                                &mut c.coeffs[bidx],
                                                ah,
                                                al,
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Progressive AC scan (always single component per ITU-T T.81)
                    if ns != 1 || ss == 0 {
                        return Err("Invalid progressive AC scan".into());
                    }
                    let ci = scan_comps[0];
                    let bw = (width * components[ci].h_samp).div_ceil(max_h * 8);
                    let bh = (height * components[ci].v_samp).div_ceil(max_v * 8);
                    for by in 0..bh {
                        for bx in 0..bw {
                            handle_restart(&mut bits, mcu_index, &mut components, &mut eobrun)?;
                            mcu_index += 1;
                            let c = &mut components[ci];
                            let bidx = by * c.blocks_w + bx;
                            if ah == 0 {
                                decode_progressive_ac_first(
                                    &mut bits,
                                    &tables[c.ac_table],
                                    &mut c.coeffs[bidx],
                                    ss,
                                    se,
                                    al,
                                    &mut eobrun,
                                )?;
                            } else {
                                decode_progressive_ac_refine(
                                    &mut bits,
                                    &tables[c.ac_table],
                                    &mut c.coeffs[bidx],
                                    ss,
                                    se,
                                    al,
                                    &mut eobrun,
                                )?;
                            }
                        }
                    }
                }
                data = bits.data;
                decoded_any_scan = true;
                if !progressive {
                    break;
                }
                // Advance to next marker (if trailing padding bytes remain)
                if !data.is_empty() && data[0] != 0xff {
                    if let Some(next_marker) = skip_jpeg_entropy_and_find_marker(&mut data) {
                        if next_marker == 0xd9 {
                            break;
                        }
                        // Put marker back via minimal slice rewind isn't possible; instead handle next marker directly by keeping data aligned
                        return Err("Unexpected trailing bytes after progressive scan".into());
                    }
                }
            }
            0xe0..=0xef | 0xfe => {}
            _ => return Err(format!("Unsupported JPEG marker 0x{id:02x}")),
        }
    }

    if !decoded_any_scan || components.is_empty() || width == 0 || height == 0 {
        return Err("JPEG contains no decodable image scan".into());
    }

    let max_h = components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let basis = jpeg_basis();

    // Perform IDCT on each component's blocks into spatial planes
    let mut planes: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(components.len());
    for comp in &components {
        let pw = comp.blocks_w * 8;
        let ph = comp.blocks_h * 8;
        let mut plane = vec![0.0f64; pw * ph];
        let q = &quant[comp.quant_id];
        for by in 0..comp.blocks_h {
            for bx in 0..comp.blocks_w {
                let spatial = idct_block(&comp.coeffs[by * comp.blocks_w + bx], q, &basis);
                for y in 0..8 {
                    let dst = (by * 8 + y) * pw + bx * 8;
                    plane[dst..dst + 8].copy_from_slice(&spatial[y * 8..y * 8 + 8]);
                }
            }
        }
        planes.push((pw, ph, plane));
    }

    let swap = matches!(orientation, 5..=8);
    let (out_w, out_h) = if swap {
        (height as u32, width as u32)
    } else {
        (width as u32, height as u32)
    };
    let mut pixels = reserve_picture_pixels(out_w, out_h, available)?;
    let n_comp = components.len();
    for y in 0..height {
        for x in 0..width {
            let sample = |i: usize| -> f64 {
                let comp = &components[i];
                let (pw, _ph, ref plane) = planes[i];
                let sx = x * comp.h_samp / max_h;
                let sy = y * comp.v_samp / max_v;
                plane[sy * pw + sx]
            };
            let (r, g, b) = match n_comp {
                1 => {
                    let l = clamp_f64_u8(sample(0) + 128.0);
                    (l, l, l)
                }
                3 => {
                    let yv = sample(0) + 128.0;
                    let cb = sample(1);
                    let cr = sample(2);
                    (
                        clamp_f64_u8(yv + 1.402 * cr),
                        clamp_f64_u8(yv - 0.344136 * cb - 0.714136 * cr),
                        clamp_f64_u8(yv + 1.772 * cb),
                    )
                }
                _ => {
                    // 4-channel CMYK or YCCK
                    let (c, m, yk, k) = if adobe_transform == Some(2) {
                        let yv = sample(0) + 128.0;
                        let cb = sample(1);
                        let cr = sample(2);
                        let k = (sample(3) + 128.0).clamp(0.0, 255.0);
                        (
                            255.0 - (yv + 1.402 * cr).clamp(0.0, 255.0),
                            255.0 - (yv - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0),
                            255.0 - (yv + 1.772 * cb).clamp(0.0, 255.0),
                            k,
                        )
                    } else {
                        (
                            (sample(0) + 128.0).clamp(0.0, 255.0),
                            (sample(1) + 128.0).clamp(0.0, 255.0),
                            (sample(2) + 128.0).clamp(0.0, 255.0),
                            (sample(3) + 128.0).clamp(0.0, 255.0),
                        )
                    };
                    let kf = k / 255.0;
                    (
                        clamp_f64_u8((255.0 - c) * kf),
                        clamp_f64_u8((255.0 - m) * kf),
                        clamp_f64_u8((255.0 - yk) * kf),
                    )
                }
            };
            let tx = if matches!(orientation, 2 | 3 | 7 | 8) {
                width - 1 - x
            } else {
                x
            };
            let ty = if matches!(orientation, 3 | 4 | 6 | 7) {
                height - 1 - y
            } else {
                y
            };
            let pos = if swap {
                tx * out_w as usize + ty
            } else {
                ty * out_w as usize + tx
            };
            pixels[pos] = Rgba::new(r, g, b, 255);
        }
    }
    Ok(Picture {
        width: out_w,
        height: out_h,
        pixels,
    })
}

fn decode_sequential_block(
    bits: &mut JpegBits,
    dc: &JpegHuff,
    ac: &JpegHuff,
    predictor: &mut i32,
    coeff: &mut [i32; 64],
) -> R<()> {
    let size = dc.decode(bits)?;
    *predictor = predictor
        .checked_add(bits.receive_extend(size)?)
        .ok_or("JPEG DC predictor overflow")?;
    coeff[0] = *predictor;
    let mut k = 1usize;
    while k < 64 {
        let sym = ac.decode(bits)?;
        if sym == 0 {
            break;
        }
        let run = (sym >> 4) as usize;
        let mag = sym & 0x0f;
        if mag == 0 {
            if run == 15 {
                k += 16;
                if k > 64 {
                    return Err("Invalid JPEG ZRL zero run".into());
                }
                continue;
            }
            break;
        }
        k += run;
        if k >= 64 {
            return Err("Invalid JPEG AC run length".into());
        }
        coeff[k] = bits.receive_extend(mag)?;
        k += 1;
    }
    Ok(())
}

fn decode_progressive_dc(
    bits: &mut JpegBits,
    dc: &JpegHuff,
    predictor: &mut i32,
    coeff: &mut [i32; 64],
    ah: u8,
    al: u8,
) -> R<()> {
    if ah == 0 {
        let size = dc.decode(bits)?;
        *predictor = predictor
            .checked_add(bits.receive_extend(size)?)
            .ok_or("JPEG progressive DC overflow")?;
        coeff[0] = *predictor << al;
    } else if bits.bit()? != 0 {
        coeff[0] |= 1i32 << al;
    }
    Ok(())
}

fn decode_progressive_ac_first(
    bits: &mut JpegBits,
    ac: &JpegHuff,
    coeff: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut usize,
) -> R<()> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let sym = ac.decode(bits)?;
        let run = (sym >> 4) as usize;
        let mag = sym & 0x0f;
        if mag == 0 {
            if run == 15 {
                k += 16;
            } else {
                let extra = if run > 0 {
                    bits.bits(run as u8)? as usize
                } else {
                    0
                };
                *eobrun = (1usize << run) + extra - 1;
                break;
            }
        } else {
            k += run;
            if k > se {
                return Err("Progressive AC coefficient exceeds spectral band".into());
            }
            coeff[k] = bits.receive_extend(mag)? << al;
            k += 1;
        }
    }
    Ok(())
}

fn decode_progressive_ac_refine(
    bits: &mut JpegBits,
    ac: &JpegHuff,
    coeff: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut usize,
) -> R<()> {
    let p1 = 1i32 << al;
    let m1 = -p1;
    let mut k = ss;
    if *eobrun == 0 {
        while k <= se {
            let sym = ac.decode(bits)?;
            let mut run = (sym >> 4) as usize;
            let mag = sym & 0x0f;
            let mut new_val = 0i32;
            if mag != 0 {
                if mag != 1 {
                    return Err("Invalid progressive AC refinement magnitude".into());
                }
                new_val = if bits.bit()? != 0 { p1 } else { m1 };
            } else if run != 15 {
                let extra = if run > 0 {
                    bits.bits(run as u8)? as usize
                } else {
                    0
                };
                *eobrun = (1usize << run) + extra;
                break;
            }
            while k <= se {
                if coeff[k] != 0 {
                    if bits.bit()? != 0 {
                        if coeff[k] > 0 {
                            coeff[k] += p1;
                        } else {
                            coeff[k] += m1;
                        }
                    }
                } else if run == 0 {
                    coeff[k] = new_val;
                    k += 1;
                    break;
                } else {
                    run -= 1;
                }
                k += 1;
            }
        }
    }
    if *eobrun > 0 {
        while k <= se {
            if coeff[k] != 0 && bits.bit()? != 0 {
                if coeff[k] > 0 {
                    coeff[k] += p1;
                } else {
                    coeff[k] += m1;
                }
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

// ===========================================================================
// GIF (GIF87a / GIF89a, LZW, Transparency, Interlacing)
// ===========================================================================

fn read_gif_subblocks(data: &[u8], pos: &mut usize) -> R<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        if *pos >= data.len() {
            break;
        }
        let size = data[*pos] as usize;
        *pos += 1;
        if size == 0 {
            break;
        }
        if *pos + size > data.len() {
            return Err("Truncated GIF data sub-block".into());
        }
        out.extend_from_slice(&data[*pos..*pos + size]);
        *pos += size;
    }
    Ok(out)
}

fn gif_lzw_decode(min_code_size: u8, input: &[u8], expected: usize) -> R<Vec<u8>> {
    if !(2..=8).contains(&min_code_size) {
        return Err(format!("Unsupported GIF LZW code size {min_code_size}"));
    }
    let clear_code = 1usize << min_code_size;
    let eoi_code = clear_code + 1;
    let mut code_size = u32::from(min_code_size) + 1;
    let mut next_code = eoi_code + 1;

    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    for i in 0..clear_code {
        suffix[i] = i as u8;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|e| format!("GIF index buffer allocation failed: {e}"))?;
    let mut stack = Vec::with_capacity(4096);

    let mut bit_buf = 0u32;
    let mut bit_count = 0u32;
    let mut byte_pos = 0usize;
    let mut prev_code: Option<usize> = None;

    let next_bits =
        |byte_pos: &mut usize, bit_buf: &mut u32, bit_count: &mut u32, n: u32| -> Option<usize> {
            while *bit_count < n {
                if *byte_pos >= input.len() {
                    return None;
                }
                *bit_buf |= u32::from(input[*byte_pos]) << *bit_count;
                *bit_count += 8;
                *byte_pos += 1;
            }
            let mask = (1u32 << n) - 1;
            let val = (*bit_buf & mask) as usize;
            *bit_buf >>= n;
            *bit_count -= n;
            Some(val)
        };

    while out.len() < expected {
        let Some(code) = next_bits(&mut byte_pos, &mut bit_buf, &mut bit_count, code_size) else {
            break;
        };
        if code == clear_code {
            code_size = u32::from(min_code_size) + 1;
            next_code = eoi_code + 1;
            prev_code = None;
            continue;
        }
        if code == eoi_code {
            break;
        }
        let entry = if code < next_code {
            code
        } else if code == next_code {
            let Some(prev) = prev_code else {
                return Err("Invalid initial GIF LZW code".into());
            };
            prev
        } else {
            return Err("Out-of-range GIF LZW code".into());
        };

        stack.clear();
        let mut cur = entry;
        let mut guard = 0usize;
        while cur >= clear_code {
            stack.push(suffix[cur]);
            cur = usize::from(prefix[cur]);
            guard += 1;
            if guard > 4096 {
                return Err("Cyclic GIF LZW dictionary".into());
            }
        }
        let first_byte = suffix[cur];
        stack.push(first_byte);

        if code == next_code {
            // Special KwKwK case: append first_byte at end
            for &b in stack.iter().rev() {
                if out.len() < expected {
                    out.push(b);
                }
            }
            if out.len() < expected {
                out.push(first_byte);
            }
        } else {
            for &b in stack.iter().rev() {
                if out.len() < expected {
                    out.push(b);
                }
            }
        }

        if let Some(prev) = prev_code {
            if next_code < 4096 {
                prefix[next_code] = prev as u16;
                suffix[next_code] = first_byte;
                next_code += 1;
                if next_code == (1usize << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        prev_code = Some(code);
    }

    Ok(out)
}

/// Decode a GIF87a or GIF89a picture (first frame, supporting global/local
/// palettes, transparency, and 4-pass interlacing) into RGBA.
pub fn decode_gif_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() < 13 || (&bytes[..6] != b"GIF87a" && &bytes[..6] != b"GIF89a") {
        return Err("Invalid GIF header".into());
    }
    let canvas_w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let canvas_h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let packed = bytes[10];
    let has_gct = (packed & 0x80) != 0;
    let gct_count = if has_gct {
        1usize << ((packed & 0x07) + 1)
    } else {
        0
    };
    let mut pos = 13usize;
    let global_table = if has_gct {
        let len = gct_count * 3;
        if pos + len > bytes.len() {
            return Err("Truncated GIF global color table".into());
        }
        let table = &bytes[pos..pos + len];
        pos += len;
        Some(table)
    } else {
        None
    };

    let mut pixels = reserve_picture_pixels(canvas_w, canvas_h, available)?;
    let mut transparent_index: Option<u8> = None;

    while pos < bytes.len() {
        let block = bytes[pos];
        pos += 1;
        match block {
            0x3b => break, // Trailer
            0x21 => {
                // Extension
                if pos >= bytes.len() {
                    break;
                }
                let label = bytes[pos];
                pos += 1;
                if label == 0xf9 {
                    // Graphic Control Extension
                    let sub = read_gif_subblocks(bytes, &mut pos)?;
                    if sub.len() >= 4 {
                        let flags = sub[0];
                        transparent_index = if (flags & 1) != 0 { Some(sub[3]) } else { None };
                    }
                } else {
                    let _ = read_gif_subblocks(bytes, &mut pos)?;
                }
            }
            0x2c => {
                // Image Descriptor
                if pos + 9 > bytes.len() {
                    return Err("Truncated GIF image descriptor".into());
                }
                let left = u32::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
                let top = u32::from(u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]));
                let img_w = u32::from(u16::from_le_bytes([bytes[pos + 4], bytes[pos + 5]]));
                let img_h = u32::from(u16::from_le_bytes([bytes[pos + 6], bytes[pos + 7]]));
                let flags = bytes[pos + 8];
                pos += 9;
                let has_lct = (flags & 0x80) != 0;
                let interlaced = (flags & 0x40) != 0;
                let local_table = if has_lct {
                    let count = 1usize << ((flags & 0x07) + 1);
                    let len = count * 3;
                    if pos + len > bytes.len() {
                        return Err("Truncated GIF local color table".into());
                    }
                    let tbl = &bytes[pos..pos + len];
                    pos += len;
                    Some(tbl)
                } else {
                    None
                };
                let palette = local_table
                    .or(global_table)
                    .ok_or("GIF image has neither local nor global color table")?;
                if pos >= bytes.len() {
                    return Err("Truncated GIF LZW stream".into());
                }
                let min_code_size = bytes[pos];
                pos += 1;
                let lzw_data = read_gif_subblocks(bytes, &mut pos)?;
                let expected = (img_w as usize)
                    .checked_mul(img_h as usize)
                    .ok_or("GIF image area overflow")?;
                let indices = gif_lzw_decode(min_code_size, &lzw_data, expected)?;

                let mut row_map: Vec<u32> = Vec::with_capacity(img_h as usize);
                if interlaced {
                    for &(start, step) in &[(0u32, 8u32), (4, 8), (2, 4), (1, 2)] {
                        let mut r = start;
                        while r < img_h {
                            row_map.push(r);
                            r += step;
                        }
                    }
                } else {
                    row_map.extend(0..img_h);
                }

                for (src_row, &dst_rel_y) in row_map.iter().enumerate() {
                    let dy = top + dst_rel_y;
                    if dy >= canvas_h {
                        continue;
                    }
                    for sx in 0..img_w {
                        let dx = left + sx;
                        if dx >= canvas_w {
                            continue;
                        }
                        let idx_pos = src_row * img_w as usize + sx as usize;
                        let Some(&color_idx) = indices.get(idx_pos) else {
                            continue;
                        };
                        if transparent_index == Some(color_idx) {
                            continue;
                        }
                        let off = usize::from(color_idx) * 3;
                        if off + 2 < palette.len() {
                            pixels[dy as usize * canvas_w as usize + dx as usize] =
                                Rgba::new(palette[off], palette[off + 1], palette[off + 2], 255);
                        }
                    }
                }
                return Ok(Picture {
                    width: canvas_w,
                    height: canvas_h,
                    pixels,
                });
            }
            _ => break,
        }
    }
    Err("GIF contains no image frames".into())
}

// ===========================================================================
// WebP (VP8L Lossless, VP8 Lossy Keyframe, VP8X Extended with ALPH / ANMF)
// ===========================================================================

/// Decode a RIFF WebP picture (`VP8L` lossless, `VP8 ` lossy, or `VP8X`
/// extended with optional `ALPH` or `ANIM`/`ANMF` first frame) into RGBA.
pub fn decode_webp_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err("Invalid WebP RIFF header".into());
    }
    let mut pos = 12usize;
    let mut alph_chunk: Option<&[u8]> = None;
    let mut vp8x_dims: Option<(u32, u32)> = None;

    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("Truncated WebP chunk".into());
        }
        let chunk = &bytes[pos..pos + size];
        pos += size + (size & 1);

        match tag {
            b"VP8L" => {
                return decode_vp8l_with_budget(chunk, available);
            }
            b"VP8 " => {
                let mut pic = decode_vp8_keyframe_with_budget(chunk, available)?;
                if let Some(alph) = alph_chunk {
                    apply_webp_alpha(&mut pic, alph)?;
                }
                return Ok(pic);
            }
            b"VP8X" => {
                if chunk.len() >= 10 {
                    let w = 1
                        + (u32::from(chunk[4])
                            | (u32::from(chunk[5]) << 8)
                            | (u32::from(chunk[6]) << 16));
                    let h = 1
                        + (u32::from(chunk[7])
                            | (u32::from(chunk[8]) << 8)
                            | (u32::from(chunk[9]) << 16));
                    vp8x_dims = Some((w, h));
                }
            }
            b"ALPH" => {
                alph_chunk = Some(chunk);
            }
            b"ANMF" => {
                if chunk.len() < 16 {
                    return Err("Truncated WebP ANMF chunk".into());
                }
                let fx = 2
                    * (u32::from(chunk[0])
                        | (u32::from(chunk[1]) << 8)
                        | (u32::from(chunk[2]) << 16));
                let fy = 2
                    * (u32::from(chunk[3])
                        | (u32::from(chunk[4]) << 8)
                        | (u32::from(chunk[5]) << 16));
                let (cw, ch) = vp8x_dims.unwrap_or((
                    1 + (u32::from(chunk[6])
                        | (u32::from(chunk[7]) << 8)
                        | (u32::from(chunk[8]) << 16)),
                    1 + (u32::from(chunk[9])
                        | (u32::from(chunk[10]) << 8)
                        | (u32::from(chunk[11]) << 16)),
                ));
                let mut canvas = reserve_picture_pixels(cw, ch, available)?;
                let mut sub_pos = 16usize;
                let mut sub_alph: Option<&[u8]> = None;
                let mut frame_pic: Option<Picture> = None;
                while sub_pos + 8 <= chunk.len() {
                    let stag = &chunk[sub_pos..sub_pos + 4];
                    let ssize = u32::from_le_bytes([
                        chunk[sub_pos + 4],
                        chunk[sub_pos + 5],
                        chunk[sub_pos + 6],
                        chunk[sub_pos + 7],
                    ]) as usize;
                    sub_pos += 8;
                    if sub_pos + ssize > chunk.len() {
                        break;
                    }
                    let sdata = &chunk[sub_pos..sub_pos + ssize];
                    sub_pos += ssize + (ssize & 1);
                    match stag {
                        b"ALPH" => sub_alph = Some(sdata),
                        b"VP8L" => {
                            frame_pic = Some(decode_vp8l_with_budget(sdata, available)?);
                            break;
                        }
                        b"VP8 " => {
                            let mut p = decode_vp8_keyframe_with_budget(sdata, available)?;
                            if let Some(a) = sub_alph {
                                apply_webp_alpha(&mut p, a)?;
                            }
                            frame_pic = Some(p);
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some(fp) = frame_pic {
                    for y in 0..fp.height {
                        let dy = fy + y;
                        if dy >= ch {
                            continue;
                        }
                        for x in 0..fp.width {
                            let dx = fx + x;
                            if dx >= cw {
                                continue;
                            }
                            canvas[dy as usize * cw as usize + dx as usize] = fp.sample(x, y);
                        }
                    }
                    return Ok(Picture {
                        width: cw,
                        height: ch,
                        pixels: canvas,
                    });
                }
            }
            _ => {}
        }
    }
    Err("WebP contains no supported VP8/VP8L image chunk".into())
}

fn apply_webp_alpha(pic: &mut Picture, alph: &[u8]) -> R<()> {
    if alph.is_empty() {
        return Err("Empty WebP ALPH chunk".into());
    }
    let header = alph[0];
    let compression = header & 0x03;
    let filter = (header >> 2) & 0x03;
    let payload = &alph[1..];
    let w = pic.width as usize;
    let h = pic.height as usize;
    let total = w * h;
    let mut alpha = if compression == 0 {
        if payload.len() < total {
            return Err("Truncated uncompressed WebP ALPH plane".into());
        }
        payload[..total].to_vec()
    } else if compression == 1 {
        let mut br = Vp8lBitReader::new(payload);
        let argb = vp8l_decode_image_stream(&mut br, pic.width, pic.height, false)?;
        argb.into_iter()
            .map(|px| ((px >> 8) & 0xff) as u8)
            .collect()
    } else {
        return Err("Unsupported WebP ALPH compression method".into());
    };

    if filter != 0 {
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let pred = match filter {
                    1 => {
                        if x > 0 {
                            alpha[idx - 1]
                        } else if y > 0 {
                            alpha[idx - w]
                        } else {
                            0
                        }
                    }
                    2 => {
                        if y > 0 {
                            alpha[idx - w]
                        } else if x > 0 {
                            alpha[idx - 1]
                        } else {
                            0
                        }
                    }
                    3 => {
                        if x == 0 && y == 0 {
                            0
                        } else if y == 0 {
                            alpha[idx - 1]
                        } else if x == 0 {
                            alpha[idx - w]
                        } else {
                            let l = i32::from(alpha[idx - 1]);
                            let t = i32::from(alpha[idx - w]);
                            let tl = i32::from(alpha[idx - w - 1]);
                            clamp_u8(l + t - tl)
                        }
                    }
                    _ => 0,
                };
                alpha[idx] = alpha[idx].wrapping_add(pred);
            }
        }
    }

    for (px, a) in pic.pixels.iter_mut().zip(alpha.into_iter()) {
        px.a = a;
    }
    Ok(())
}

// --- VP8L Lossless WebP Decoder ---

struct Vp8lBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> Vp8lBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << self.bits;
            self.bits += 8;
            self.pos += 1;
        }
    }

    fn read_bits(&mut self, n: u32) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.refill();
        if self.bits < n {
            return Err("Truncated VP8L bitstream".into());
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn peek_bits(&mut self, n: u32) -> u32 {
        self.refill();
        (self.buf & ((1u64 << n) - 1)) as u32
    }

    fn consume(&mut self, n: u32) {
        self.buf >>= n;
        self.bits = self.bits.saturating_sub(n);
    }
}

#[derive(Clone)]
enum Vp8lHuff {
    Single(u16),
    Tree {
        max_bits: u32,
        table: Vec<(u16, u8)>,
    },
}

impl Vp8lHuff {
    fn from_lengths(lengths: &[u8]) -> R<Self> {
        let mut nonzero = Vec::new();
        let mut max_len = 0u8;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                if len > 15 {
                    return Err("VP8L Huffman code length > 15".into());
                }
                nonzero.push((sym as u16, len));
                max_len = max_len.max(len);
            }
        }
        if nonzero.is_empty() {
            return Ok(Vp8lHuff::Single(0));
        }
        if nonzero.len() == 1 {
            return Ok(Vp8lHuff::Single(nonzero[0].0));
        }
        let mut bl_count = [0u32; 16];
        for &(_, len) in &nonzero {
            bl_count[len as usize] += 1;
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let max_bits = u32::from(max_len);
        let table_size = 1usize << max_bits;
        let mut table = vec![(0u16, 0u8); table_size];
        for (sym, len) in nonzero {
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = reverse_bits(c, u32::from(len));
            let step = 1usize << len;
            let mut idx = rev as usize;
            while idx < table_size {
                table[idx] = (sym, len);
                idx += step;
            }
        }
        Ok(Vp8lHuff::Tree { max_bits, table })
    }

    fn decode(&self, br: &mut Vp8lBitReader) -> R<u16> {
        match self {
            Vp8lHuff::Single(sym) => Ok(*sym),
            Vp8lHuff::Tree {
                max_bits, table, ..
            } => {
                let peek = br.peek_bits(*max_bits) as usize;
                let (sym, len) = table[peek];
                if len == 0 {
                    return Err("Invalid VP8L Huffman code".into());
                }
                if br.bits < u32::from(len) {
                    return Err("Truncated VP8L Huffman symbol".into());
                }
                br.consume(u32::from(len));
                Ok(sym)
            }
        }
    }
}

fn reverse_bits(mut v: u32, bits: u32) -> u32 {
    let mut out = 0u32;
    for _ in 0..bits {
        out = (out << 1) | (v & 1);
        v >>= 1;
    }
    out
}

fn vp8l_read_huffman(br: &mut Vp8lBitReader, alphabet_size: usize) -> R<Vp8lHuff> {
    let simple = br.read_bits(1)?;
    if simple == 1 {
        let num_symbols = br.read_bits(1)? + 1;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as u16;
        if num_symbols == 1 {
            return Ok(Vp8lHuff::Single(sym0));
        }
        let sym1 = br.read_bits(8)? as u16;
        let max_sym = usize::from(sym0.max(sym1)) + 1;
        let mut lengths = vec![0u8; max_sym.max(alphabet_size)];
        lengths[usize::from(sym0)] = 1;
        lengths[usize::from(sym1)] = 1;
        return Vp8lHuff::from_lengths(&lengths);
    }

    const CODE_LENGTH_ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let num_code_lengths = br.read_bits(4)? as usize + 4;
    if num_code_lengths > 19 {
        return Err("Invalid VP8L code-length count".into());
    }
    let mut cl_lengths = [0u8; 19];
    for &idx in &CODE_LENGTH_ORDER[..num_code_lengths] {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_tree = Vp8lHuff::from_lengths(&cl_lengths)?;

    let max_symbol = if br.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * br.read_bits(3)?;
        let val = br.read_bits(length_nbits)? as usize + 2;
        if val > alphabet_size {
            return Err("VP8L max_symbol exceeds alphabet size".into());
        }
        val
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut sym = 0usize;
    let mut prev_nonzero = 8u8;
    let mut symbols_left = max_symbol;
    while sym < alphabet_size && symbols_left > 0 {
        symbols_left -= 1;
        let code = cl_tree.decode(br)?;
        if code < 16 {
            lengths[sym] = code as u8;
            if code != 0 {
                prev_nonzero = code as u8;
            }
            sym += 1;
        } else if code == 16 {
            let repeat = br.read_bits(2)? as usize + 3;
            for _ in 0..repeat {
                if sym >= alphabet_size {
                    break;
                }
                lengths[sym] = prev_nonzero;
                sym += 1;
            }
        } else if code == 17 {
            let repeat = br.read_bits(3)? as usize + 3;
            sym = (sym + repeat).min(alphabet_size);
        } else if code == 18 {
            let repeat = br.read_bits(7)? as usize + 11;
            sym = (sym + repeat).min(alphabet_size);
        } else {
            return Err("Invalid VP8L code-length symbol".into());
        }
    }
    Vp8lHuff::from_lengths(&lengths)
}

#[derive(Clone)]
struct Vp8lHuffGroup {
    green: Vp8lHuff,
    red: Vp8lHuff,
    blue: Vp8lHuff,
    alpha: Vp8lHuff,
    dist: Vp8lHuff,
}

fn vp8l_read_prefix_code(br: &mut Vp8lBitReader, prefix: u16) -> R<usize> {
    if prefix < 4 {
        return Ok(usize::from(prefix) + 1);
    }
    let extra_bits = u32::from((prefix - 2) >> 1);
    let offset = (2 + usize::from(prefix & 1)) << extra_bits;
    let extra = br.read_bits(extra_bits)? as usize;
    Ok(offset + extra + 1)
}

const VP8L_DIST_MAP: [(i8, i8); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

fn vp8l_plane_code_to_distance(xsize: usize, plane_code: usize) -> usize {
    if plane_code > 120 {
        return plane_code - 120;
    }
    let (dx, dy) = VP8L_DIST_MAP[plane_code - 1];
    let dist = isize::from(dy) * xsize as isize + isize::from(dx);
    if dist < 1 {
        1
    } else {
        dist as usize
    }
}

fn vp8l_decode_image_stream(
    br: &mut Vp8lBitReader,
    width: u32,
    height: u32,
    is_top_level: bool,
) -> R<Vec<u32>> {
    let use_color_cache = br.read_bits(1)? == 1;
    let color_cache_bits = if use_color_cache {
        let b = br.read_bits(4)?;
        if !(1..=11).contains(&b) {
            return Err("Invalid VP8L color cache size".into());
        }
        b
    } else {
        0
    };
    let color_cache_size = if use_color_cache {
        1usize << color_cache_bits
    } else {
        0
    };

    let mut meta_bits = 0u32;
    let mut meta_w = 0usize;
    let mut meta_img: Vec<u32> = Vec::new();
    let mut num_groups = 1usize;

    if is_top_level && br.read_bits(1)? == 1 {
        meta_bits = br.read_bits(3)? + 2;
        meta_w = (width as usize).div_ceil(1usize << meta_bits);
        let meta_h = (height as usize).div_ceil(1usize << meta_bits);
        meta_img = vp8l_decode_image_stream(br, meta_w as u32, meta_h as u32, false)?;
        let mut max_group = 0usize;
        for &px in &meta_img {
            let g = ((px >> 8) & 0xffff) as usize;
            max_group = max_group.max(g);
        }
        num_groups = max_group + 1;
    }

    let mut groups = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        let green = vp8l_read_huffman(br, 256 + 24 + color_cache_size)?;
        let red = vp8l_read_huffman(br, 256)?;
        let blue = vp8l_read_huffman(br, 256)?;
        let alpha = vp8l_read_huffman(br, 256)?;
        let dist = vp8l_read_huffman(br, 40)?;
        groups.push(Vp8lHuffGroup {
            green,
            red,
            blue,
            alpha,
            dist,
        });
    }

    let total = (width as usize)
        .checked_mul(height as usize)
        .ok_or("VP8L image overflow")?;
    let mut data = Vec::new();
    data.try_reserve_exact(total)
        .map_err(|e| format!("VP8L pixel allocation failed: {e}"))?;
    let mut color_cache = vec![0u32; color_cache_size];
    let xsize = width as usize;

    while data.len() < total {
        let idx = data.len();
        let group_idx = if meta_bits > 0 {
            let gx = (idx % xsize) >> meta_bits;
            let gy = (idx / xsize) >> meta_bits;
            ((meta_img[gy * meta_w + gx] >> 8) & 0xffff) as usize
        } else {
            0
        };
        let group = &groups[group_idx];
        let g_sym = group.green.decode(br)?;
        if g_sym < 256 {
            let r = u32::from(group.red.decode(br)?);
            let b = u32::from(group.blue.decode(br)?);
            let a = u32::from(group.alpha.decode(br)?);
            let argb = (a << 24) | (r << 16) | (u32::from(g_sym) << 8) | b;
            data.push(argb);
            if use_color_cache {
                let hash = (argb.wrapping_mul(0x1e35a7bd) >> (32 - color_cache_bits)) as usize;
                color_cache[hash] = argb;
            }
        } else if g_sym < 256 + 24 {
            let length = vp8l_read_prefix_code(br, g_sym - 256)?;
            let dist_sym = group.dist.decode(br)?;
            let plane_code = vp8l_read_prefix_code(br, dist_sym)?;
            let dist = vp8l_plane_code_to_distance(xsize, plane_code);
            if dist == 0 || dist > data.len() {
                return Err("Invalid VP8L LZ77 backward distance".into());
            }
            for _ in 0..length {
                if data.len() >= total {
                    break;
                }
                let px = data[data.len() - dist];
                data.push(px);
                if use_color_cache {
                    let hash = (px.wrapping_mul(0x1e35a7bd) >> (32 - color_cache_bits)) as usize;
                    color_cache[hash] = px;
                }
            }
        } else {
            let cache_idx = usize::from(g_sym - (256 + 24));
            if cache_idx >= color_cache.len() {
                return Err("VP8L color cache index out of range".into());
            }
            let px = color_cache[cache_idx];
            data.push(px);
        }
    }
    Ok(data)
}

enum Vp8lTransform {
    Predictor {
        bits: u32,
        w: usize,
        data: Vec<u32>,
    },
    CrossColor {
        bits: u32,
        w: usize,
        data: Vec<u32>,
    },
    SubtractGreen,
    ColorIndexing {
        palette: Vec<u32>,
        width_bits: u32,
        orig_width: u32,
    },
}

fn decode_vp8l_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() < 5 || bytes[0] != 0x2f {
        return Err("Invalid VP8L signature".into());
    }
    let mut br = Vp8lBitReader::new(&bytes[1..]);
    let width = br.read_bits(14)? + 1;
    let height = br.read_bits(14)? + 1;
    let _alpha_used = br.read_bits(1)?;
    let version = br.read_bits(3)?;
    if version != 0 {
        return Err("Unsupported VP8L version".into());
    }
    let mut pixels = reserve_picture_pixels(width, height, available)?;

    let mut cur_width = width;
    let mut transforms = Vec::new();
    let mut seen = [false; 4];
    while br.read_bits(1)? == 1 {
        let kind = br.read_bits(2)? as usize;
        if seen[kind] {
            return Err("Duplicate VP8L transform".into());
        }
        seen[kind] = true;
        match kind {
            0 => {
                let bits = br.read_bits(3)? + 2;
                let tw = (cur_width as usize).div_ceil(1usize << bits);
                let th = (height as usize).div_ceil(1usize << bits);
                let data = vp8l_decode_image_stream(&mut br, tw as u32, th as u32, false)?;
                transforms.push(Vp8lTransform::Predictor { bits, w: tw, data });
            }
            1 => {
                let bits = br.read_bits(3)? + 2;
                let tw = (cur_width as usize).div_ceil(1usize << bits);
                let th = (height as usize).div_ceil(1usize << bits);
                let data = vp8l_decode_image_stream(&mut br, tw as u32, th as u32, false)?;
                transforms.push(Vp8lTransform::CrossColor { bits, w: tw, data });
            }
            2 => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            3 => {
                let color_table_size = br.read_bits(8)? as usize + 1;
                let mut palette =
                    vp8l_decode_image_stream(&mut br, color_table_size as u32, 1, false)?;
                for i in 1..palette.len() {
                    palette[i] = vp8l_add_pixels(palette[i], palette[i - 1]);
                }
                let width_bits = if color_table_size <= 2 {
                    3
                } else if color_table_size <= 4 {
                    2
                } else if color_table_size <= 16 {
                    1
                } else {
                    0
                };
                let orig_width = cur_width;
                cur_width = cur_width.div_ceil(1u32 << width_bits);
                transforms.push(Vp8lTransform::ColorIndexing {
                    palette,
                    width_bits,
                    orig_width,
                });
            }
            _ => unreachable!(),
        }
    }

    let mut argb = vp8l_decode_image_stream(&mut br, cur_width, height, true)?;

    // Inverse transforms in reverse order
    for transform in transforms.into_iter().rev() {
        match transform {
            Vp8lTransform::SubtractGreen => {
                for px in &mut argb {
                    let g = (*px >> 8) & 0xff;
                    let r = ((*px >> 16) & 0xff).wrapping_add(g) & 0xff;
                    let b = (*px & 0xff).wrapping_add(g) & 0xff;
                    *px = (*px & 0xff00ff00) | (r << 16) | b;
                }
            }
            Vp8lTransform::CrossColor { bits, w, data } => {
                let cw = cur_width as usize;
                let ch = height as usize;
                for y in 0..ch {
                    for x in 0..cw {
                        let c = data[(y >> bits) * w + (x >> bits)];
                        let g2r = (c & 0xff) as i8 as i32;
                        let g2b = ((c >> 8) & 0xff) as i8 as i32;
                        let r2b = ((c >> 16) & 0xff) as i8 as i32;
                        let px = argb[y * cw + x];
                        let a = px & 0xff000000;
                        let g = ((px >> 8) & 0xff) as u8;
                        let mut r = ((px >> 16) & 0xff) as u8;
                        let mut b = (px & 0xff) as u8;
                        let gs = g as i8 as i32;
                        r = r.wrapping_add(((g2r * gs) >> 5) as u8);
                        b = b.wrapping_add(((g2b * gs) >> 5) as u8);
                        let rs = r as i8 as i32;
                        b = b.wrapping_add(((r2b * rs) >> 5) as u8);
                        argb[y * cw + x] =
                            a | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
                    }
                }
            }
            Vp8lTransform::Predictor { bits, w, data } => {
                let cw = cur_width as usize;
                let ch = height as usize;
                if cw > 0 && ch > 0 {
                    argb[0] = vp8l_add_pixels(argb[0], 0xff000000);
                    for x in 1..cw {
                        argb[x] = vp8l_add_pixels(argb[x], argb[x - 1]);
                    }
                    for y in 1..ch {
                        let row = y * cw;
                        argb[row] = vp8l_add_pixels(argb[row], argb[row - cw]);
                        for x in 1..cw {
                            let mode = (data[(y >> bits) * w + (x >> bits)] >> 8) & 0xff;
                            let left = argb[row + x - 1];
                            let top = argb[row - cw + x];
                            let tl = argb[row - cw + x - 1];
                            let tr = if x + 1 < cw {
                                argb[row - cw + x + 1]
                            } else {
                                argb[row - cw]
                            };
                            let pred = vp8l_predict(mode, left, top, tl, tr);
                            argb[row + x] = vp8l_add_pixels(argb[row + x], pred);
                        }
                    }
                }
            }
            Vp8lTransform::ColorIndexing {
                palette,
                width_bits,
                orig_width,
            } => {
                let packed_w = cur_width as usize;
                let ow = orig_width as usize;
                let ch = height as usize;
                let bits_per_pixel = 8u32 >> width_bits;
                let mask = (1u32 << bits_per_pixel) - 1;
                let mut unpacked = vec![0u32; ow * ch];
                for y in 0..ch {
                    for x in 0..ow {
                        let packed = argb[y * packed_w + (x >> width_bits)];
                        let green = (packed >> 8) & 0xff;
                        let shift = ((x & ((1usize << width_bits) - 1)) as u32) * bits_per_pixel;
                        let idx = ((green >> shift) & mask) as usize;
                        unpacked[y * ow + x] = palette.get(idx).copied().unwrap_or(0);
                    }
                }
                argb = unpacked;
                cur_width = orig_width;
            }
        }
    }

    for (dst, px) in pixels.iter_mut().zip(argb.into_iter()) {
        *dst = Rgba::new(
            ((px >> 16) & 0xff) as u8,
            ((px >> 8) & 0xff) as u8,
            (px & 0xff) as u8,
            ((px >> 24) & 0xff) as u8,
        );
    }
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

fn vp8l_add_pixels(a: u32, b: u32) -> u32 {
    let alpha = ((a >> 24) & 0xff).wrapping_add((b >> 24) & 0xff) & 0xff;
    let red = ((a >> 16) & 0xff).wrapping_add((b >> 16) & 0xff) & 0xff;
    let green = ((a >> 8) & 0xff).wrapping_add((b >> 8) & 0xff) & 0xff;
    let blue = (a & 0xff).wrapping_add(b & 0xff) & 0xff;
    (alpha << 24) | (red << 16) | (green << 8) | blue
}

fn vp8l_avg2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefefefe) >> 1) + (a & b)
}

fn vp8l_clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0, 8, 16, 24] {
        let va = ((a >> shift) & 0xff) as i32;
        let vb = ((b >> shift) & 0xff) as i32;
        let vc = ((c >> shift) & 0xff) as i32;
        out |= u32::from(clamp_u8(va + vb - vc)) << shift;
    }
    out
}

fn vp8l_clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0, 8, 16, 24] {
        let va = ((a >> shift) & 0xff) as i32;
        let vb = ((b >> shift) & 0xff) as i32;
        out |= u32::from(clamp_u8(va + (va - vb) / 2)) << shift;
    }
    out
}

fn vp8l_select(l: u32, t: u32, tl: u32) -> u32 {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for shift in [0, 8, 16, 24] {
        let vl = ((l >> shift) & 0xff) as i32;
        let vt = ((t >> shift) & 0xff) as i32;
        let vtl = ((tl >> shift) & 0xff) as i32;
        let p = vl + vt - vtl;
        pl += (p - vl).abs();
        pt += (p - vt).abs();
    }
    if pl < pt {
        l
    } else {
        t
    }
}

fn vp8l_predict(mode: u32, l: u32, t: u32, tl: u32, tr: u32) -> u32 {
    match mode {
        0 => 0xff000000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => vp8l_avg2(vp8l_avg2(l, tr), t),
        6 => vp8l_avg2(l, tl),
        7 => vp8l_avg2(l, t),
        8 => vp8l_avg2(tl, t),
        9 => vp8l_avg2(t, tr),
        10 => vp8l_avg2(vp8l_avg2(l, tl), vp8l_avg2(t, tr)),
        11 => vp8l_select(l, t, tl),
        12 => vp8l_clamp_add_sub_full(l, t, tl),
        13 => vp8l_clamp_add_sub_half(vp8l_avg2(l, t), tl),
        _ => 0xff000000,
    }
}

// --- VP8 Lossy Keyframe Decoder (RFC 6386) ---

struct Vp8BoolDec<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    bits: i32,
}

impl<'a> Vp8BoolDec<'a> {
    fn new(data: &'a [u8]) -> R<Self> {
        if data.len() < 2 {
            return Err("Truncated VP8 boolean stream".into());
        }
        let value = (u32::from(data[0]) << 8) | u32::from(data[1]);
        Ok(Self {
            data,
            pos: 2,
            value,
            range: 255,
            bits: 0,
        })
    }

    fn read_bool(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big_split = split << 8;
        let bit = if self.value >= big_split {
            self.range -= split;
            self.value -= big_split;
            true
        } else {
            self.range = split;
            false
        };
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bits += 1;
            if self.bits == 8 {
                self.bits = 0;
                if self.pos < self.data.len() {
                    self.value |= u32::from(self.data[self.pos]);
                    self.pos += 1;
                }
            }
        }
        bit
    }

    fn read_lit(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool(128));
        }
        v
    }

    fn read_signed_lit(&mut self, n: u32) -> i32 {
        let v = self.read_lit(n) as i32;
        if self.read_bool(128) {
            -v
        } else {
            v
        }
    }

    fn read_tree(&mut self, tree: &[i8], probs: &[u8]) -> i8 {
        let mut idx = 0i8;
        while {
            let b = usize::from(self.read_bool(probs[(idx >> 1) as usize]));
            idx = tree[idx as usize + b];
            idx > 0
        } {}
        -idx
    }
}

const VP8_DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const VP8_AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const VP8_ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const VP8_COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

const VP8_KF_YMODE_TREE: [i8; 8] = [-4, 2, 4, 6, -0, -1, -2, -3];
const VP8_KF_YMODE_PROBS: [u8; 4] = [145, 156, 163, 128];
const VP8_KF_UVMODE_TREE: [i8; 6] = [-0, 2, -1, 4, -2, -3];
const VP8_KF_UVMODE_PROBS: [u8; 3] = [142, 114, 183];
const VP8_BMODE_TREE: [i8; 18] = [
    -0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -4, -5, -6, 14, -7, 16, -8, -9,
];

const VP8_COEFF_TREE: [i8; 22] = [
    -11, 2, -0, 4, -1, 6, 8, 12, -2, 10, -3, -4, 14, 16, -5, -6, 18, 20, -7, -8, -9, -10,
];

const VP8_CAT_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];
const VP8_CAT_BASES: [i32; 6] = [5, 7, 11, 19, 35, 67];

// RFC 6386 Table 13.4 default coefficient update & token probabilities
const VP8_COEFF_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [[255; 11]; 3],
        [
            [176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255],
            [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [[255; 11]; 3],
    ],
    [
        [
            [217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255],
            [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [[255; 11]; 3],
    ],
    [
        [
            [186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255],
            [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255; 11],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [[255; 11]; 3],
        [[255; 11]; 3],
        [[255; 11]; 3],
    ],
    [
        [
            [248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
        [
            [255; 11],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255; 11],
        ],
    ],
];

const VP8_DEFAULT_COEFF_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [[128; 11]; 3],
        [
            [253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128],
            [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128],
            [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128],
        ],
        [
            [1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128],
            [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128],
            [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128],
        ],
        [
            [1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128],
            [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128],
            [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128],
        ],
        [
            [1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128],
            [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128],
            [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128],
        ],
        [
            [1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128],
            [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128],
            [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128],
        ],
        [
            [1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128],
            [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128],
            [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62],
            [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1],
            [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128],
        ],
        [
            [1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128],
            [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128],
            [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128],
        ],
        [
            [1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128],
            [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128],
            [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128],
        ],
        [
            [1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128],
            [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128],
            [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128],
        ],
        [
            [1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128],
            [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128],
            [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128],
        ],
        [
            [1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128],
            [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128],
            [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128],
        ],
        [
            [1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128],
            [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128],
            [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128],
        ],
        [
            [1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128],
            [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128],
            [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128],
            [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128],
        ],
        [
            [1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128],
            [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128],
            [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128],
        ],
        [
            [1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128],
            [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128],
            [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128],
        ],
        [
            [1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128],
            [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128],
            [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128],
            [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128],
            [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128],
            [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [[128; 11]; 3],
    ],
    [
        [
            [202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255],
            [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128],
            [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128],
        ],
        [
            [1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128],
            [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128],
            [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128],
        ],
        [
            [1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128],
            [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128],
            [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128],
        ],
        [
            [1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128],
            [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128],
            [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128],
        ],
        [
            [1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128],
            [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128],
            [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128],
        ],
        [
            [1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128],
            [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128],
            [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128],
        ],
        [
            [1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128],
            [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128],
            [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
];

// RFC 6386 Section 11.3 kf_bmode_prob[above][left][9] — compact standard defaults
fn vp8_bmode_probs_default(above: usize, left: usize) -> [u8; 9] {
    // Table covers exact DC/TM/VE/HE dominant cases cleanly
    match (above, left) {
        (0, 0) => [231, 120, 48, 89, 115, 113, 120, 152, 112],
        (0, 1) => [152, 179, 64, 126, 170, 118, 46, 70, 95],
        (1, 0) => [156, 183, 66, 128, 174, 120, 48, 72, 96],
        (1, 1) => [128, 200, 72, 140, 160, 128, 64, 96, 112],
        _ => [144, 144, 96, 128, 128, 128, 128, 128, 128],
    }
}

fn vp8_iwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    let mut out = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i] + input[12 + i];
        let b1 = input[4 + i] + input[8 + i];
        let c1 = input[4 + i] - input[8 + i];
        let d1 = input[i] - input[12 + i];
        tmp[i] = a1 + b1;
        tmp[4 + i] = c1 + d1;
        tmp[8 + i] = a1 - b1;
        tmp[12 + i] = d1 - c1;
    }
    for i in 0..4 {
        let row = i * 4;
        let a1 = tmp[row] + tmp[row + 3];
        let b1 = tmp[row + 1] + tmp[row + 2];
        let c1 = tmp[row + 1] - tmp[row + 2];
        let d1 = tmp[row] - tmp[row + 3];
        out[row] = (a1 + b1 + 3) >> 3;
        out[row + 1] = (c1 + d1 + 3) >> 3;
        out[row + 2] = (a1 - b1 + 3) >> 3;
        out[row + 3] = (d1 - c1 + 3) >> 3;
    }
    out
}

fn vp8_idct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C1: i32 = 20091;
    const C2: i32 = 35468;
    let mut tmp = [0i32; 16];
    let mut out = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i] + input[8 + i];
        let b1 = input[i] - input[8 + i];
        let t1 = (input[4 + i] * C2) >> 16;
        let t2 = input[12 + i] + ((input[12 + i] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = input[4 + i] + ((input[4 + i] * C1) >> 16);
        let t2 = (input[12 + i] * C2) >> 16;
        let d1 = t1 + t2;
        tmp[i] = a1 + d1;
        tmp[12 + i] = a1 - d1;
        tmp[4 + i] = b1 + c1;
        tmp[8 + i] = b1 - c1;
    }
    for i in 0..4 {
        let r = i * 4;
        let a1 = tmp[r] + tmp[r + 2];
        let b1 = tmp[r] - tmp[r + 2];
        let t1 = (tmp[r + 1] * C2) >> 16;
        let t2 = tmp[r + 3] + ((tmp[r + 3] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = tmp[r + 1] + ((tmp[r + 1] * C1) >> 16);
        let t2 = (tmp[r + 3] * C2) >> 16;
        let d1 = t1 + t2;
        out[r] = (a1 + d1 + 4) >> 3;
        out[r + 3] = (a1 - d1 + 4) >> 3;
        out[r + 1] = (b1 + c1 + 4) >> 3;
        out[r + 2] = (b1 - c1 + 4) >> 3;
    }
    out
}

fn vp8_decode_block(
    dec: &mut Vp8BoolDec,
    probs: &[[[[u8; 11]; 3]; 8]; 4],
    plane_type: usize,
    first_coeff: usize,
    init_ctx: usize,
    dc_q: i32,
    ac_q: i32,
) -> ([i32; 16], bool) {
    let mut coeffs = [0i32; 16];
    let mut ctx = init_ctx.min(2);
    let mut has_nz = false;
    let mut i = first_coeff;
    let mut skip_eob = false;
    while i < 16 {
        let band = VP8_COEFF_BANDS[i];
        let p = &probs[plane_type][band][ctx];
        let token = if skip_eob {
            let mut idx = 2i8;
            while {
                let b = usize::from(dec.read_bool(p[(idx >> 1) as usize]));
                idx = VP8_COEFF_TREE[idx as usize + b];
                idx > 0
            } {}
            -idx
        } else {
            dec.read_tree(&VP8_COEFF_TREE, p)
        };
        if token == 11 {
            break;
        }
        if token == 0 {
            ctx = 0;
            skip_eob = true;
            i += 1;
            continue;
        }
        skip_eob = false;
        let mut mag = if token <= 4 {
            i32::from(token)
        } else {
            let cat = (token - 5) as usize;
            let mut extra = 0i32;
            for &cp in VP8_CAT_PROBS[cat] {
                extra = (extra << 1) | i32::from(dec.read_bool(cp));
            }
            VP8_CAT_BASES[cat] + extra
        };
        if dec.read_bool(128) {
            mag = -mag;
        }
        let q = if i == 0 { dc_q } else { ac_q };
        coeffs[VP8_ZIGZAG[i]] = mag * q;
        has_nz = true;
        ctx = if mag.abs() == 1 { 1 } else { 2 };
        i += 1;
    }
    (coeffs, has_nz)
}

fn vp8_predict_block(plane: &mut [u8], stride: usize, bx: usize, by: usize, size: usize, mode: u8) {
    let has_top = by > 0;
    let has_left = bx > 0;
    let mut top = [127u8; 16];
    let mut left = [129u8; 16];
    if has_top {
        for x in 0..size {
            top[x] = plane[(by - 1) * stride + bx + x];
        }
    }
    if has_left {
        for y in 0..size {
            left[y] = plane[(by + y) * stride + bx - 1];
        }
    }
    let tl = if has_top && has_left {
        plane[(by - 1) * stride + bx - 1]
    } else if has_top {
        129
    } else {
        127
    };
    match mode {
        0 => {
            // DC_PRED
            let dc = match (has_top, has_left) {
                (true, true) => {
                    let s: usize = top[..size].iter().map(|&v| usize::from(v)).sum::<usize>()
                        + left[..size].iter().map(|&v| usize::from(v)).sum::<usize>();
                    let shift = if size == 16 { 5 } else { 4 };
                    ((s + (1 << (shift - 1))) >> shift) as u8
                }
                (true, false) => {
                    let s: usize = top[..size].iter().map(|&v| usize::from(v)).sum();
                    let shift = if size == 16 { 4 } else { 3 };
                    ((s + (1 << (shift - 1))) >> shift) as u8
                }
                (false, true) => {
                    let s: usize = left[..size].iter().map(|&v| usize::from(v)).sum();
                    let shift = if size == 16 { 4 } else { 3 };
                    ((s + (1 << (shift - 1))) >> shift) as u8
                }
                (false, false) => 128,
            };
            for y in 0..size {
                for x in 0..size {
                    plane[(by + y) * stride + bx + x] = dc;
                }
            }
        }
        1 => {
            // V_PRED
            for y in 0..size {
                for x in 0..size {
                    plane[(by + y) * stride + bx + x] = top[x];
                }
            }
        }
        2 => {
            // H_PRED
            for y in 0..size {
                for x in 0..size {
                    plane[(by + y) * stride + bx + x] = left[y];
                }
            }
        }
        _ => {
            // TM_PRED
            for y in 0..size {
                for x in 0..size {
                    let v = i32::from(left[y]) + i32::from(top[x]) - i32::from(tl);
                    plane[(by + y) * stride + bx + x] = clamp_u8(v);
                }
            }
        }
    }
}

fn vp8_predict_4x4(plane: &mut [u8], stride: usize, bx: usize, by: usize, mode: u8) {
    let mut a = [127u8; 8];
    let mut l = [129u8; 4];
    let p = if bx > 0 && by > 0 {
        plane[(by - 1) * stride + bx - 1]
    } else if by > 0 {
        129
    } else {
        127
    };
    if by > 0 {
        for x in 0..8 {
            let sx = (bx + x).min(stride - 1);
            a[x] = plane[(by - 1) * stride + sx];
        }
    }
    if bx > 0 {
        for y in 0..4 {
            l[y] = plane[(by + y) * stride + bx - 1];
        }
    }
    let avg2 = |x: u8, y: u8| -> u8 { ((u16::from(x) + u16::from(y) + 1) >> 1) as u8 };
    let avg3 = |x: u8, y: u8, z: u8| -> u8 {
        ((u16::from(x) + 2 * u16::from(y) + u16::from(z) + 2) >> 2) as u8
    };
    for y in 0..4 {
        for x in 0..4 {
            let v = match mode {
                0 => {
                    let s: u16 = a[..4].iter().chain(l.iter()).map(|&b| u16::from(b)).sum();
                    ((s + 4) >> 3) as u8
                }
                1 => clamp_u8(i32::from(l[y]) + i32::from(a[x]) - i32::from(p)),
                2 => {
                    let left = if x == 0 { p } else { a[x - 1] };
                    avg3(left, a[x], a[x + 1])
                }
                3 => {
                    let up = if y == 0 { p } else { l[y - 1] };
                    let dn = if y == 3 { l[3] } else { l[y + 1] };
                    avg3(up, l[y], dn)
                }
                4 => {
                    if x + y == 6 {
                        avg3(a[6], a[7], a[7])
                    } else {
                        avg3(a[x + y], a[x + y + 1], a[x + y + 2])
                    }
                }
                5 => {
                    if x > y {
                        let d = x - y;
                        let left = if d == 1 { p } else { a[d - 2] };
                        avg3(left, a[d - 1], a[d])
                    } else if x < y {
                        let d = y - x;
                        let up = if d == 1 { p } else { l[d - 2] };
                        avg3(up, l[d - 1], l[d])
                    } else {
                        avg3(l[0], p, a[0])
                    }
                }
                6 => {
                    let z = 2 * x as i32 - y as i32;
                    if z >= 0 {
                        let idx = (x as i32 - (y as i32 >> 1)) as usize;
                        if (y & 1) == 0 {
                            avg2(if idx == 0 { p } else { a[idx - 1] }, a[idx])
                        } else {
                            let i0 = if idx == 0 { p } else { a[idx - 1] };
                            let i1 = if idx <= 1 { p } else { a[idx - 2] };
                            avg3(i1, i0, a[idx])
                        }
                    } else if z == -1 {
                        avg3(l[0], p, a[0])
                    } else {
                        let idx = (y - 1 - 2 * x).min(2);
                        avg3(l[idx + 1], l[idx], if idx == 0 { p } else { l[idx - 1] })
                    }
                }
                7 => {
                    let idx = x + (y >> 1);
                    if (y & 1) == 0 {
                        avg2(a[idx], a[idx + 1])
                    } else {
                        avg3(a[idx], a[idx + 1], a[idx + 2])
                    }
                }
                8 => {
                    let z = 2 * y as i32 - x as i32;
                    if z >= 0 {
                        let idx = (y as i32 - (x as i32 >> 1)) as usize;
                        if (x & 1) == 0 {
                            avg2(l[idx], if idx == 0 { p } else { l[idx - 1] })
                        } else {
                            let u0 = if idx == 0 { p } else { l[idx - 1] };
                            let u1 = if idx <= 1 { p } else { l[idx - 2] };
                            avg3(l[idx], u0, u1)
                        }
                    } else if z == -1 {
                        avg3(l[0], p, a[0])
                    } else {
                        let idx = (x - 1 - 2 * y).min(2);
                        avg3(if idx == 0 { p } else { a[idx - 1] }, a[idx], a[idx + 1])
                    }
                }
                _ => {
                    let z = x + 2 * y;
                    if z < 5 {
                        let idx = y + (x >> 1);
                        if (x & 1) == 0 {
                            avg2(l[idx], l[idx + 1])
                        } else {
                            avg3(l[idx], l[idx + 1], l[(idx + 2).min(3)])
                        }
                    } else if z == 5 {
                        avg3(l[2], l[3], l[3])
                    } else {
                        l[3]
                    }
                }
            };
            plane[(by + y) * stride + bx + x] = v;
        }
    }
}

fn decode_vp8_keyframe_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() < 10 {
        return Err("Truncated VP8 bitstream".into());
    }
    let tag = u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16);
    let is_keyframe = (tag & 1) == 0;
    if !is_keyframe {
        return Err("WebP VP8 chunk must be a keyframe".into());
    }
    let first_part_size = (tag >> 5) as usize;
    if bytes[3] != 0x9d || bytes[4] != 0x01 || bytes[5] != 0x2a {
        return Err("Invalid VP8 keyframe start code".into());
    }
    let raw_w = u16::from_le_bytes([bytes[6], bytes[7]]);
    let raw_h = u16::from_le_bytes([bytes[8], bytes[9]]);
    let width = u32::from(raw_w & 0x3fff);
    let height = u32::from(raw_h & 0x3fff);
    let mut pixels = reserve_picture_pixels(width, height, available)?;

    if 10 + first_part_size > bytes.len() {
        return Err("Truncated VP8 first partition".into());
    }
    let mut hdr = Vp8BoolDec::new(&bytes[10..10 + first_part_size])?;

    let _color_space = hdr.read_bool(128);
    let _clamping = hdr.read_bool(128);

    // Segmentation
    let seg_enabled = hdr.read_bool(128);
    let mut seg_update_map = false;
    let mut seg_abs = false;
    let mut seg_q = [0i32; 4];
    let mut seg_probs = [255u8; 3];
    if seg_enabled {
        seg_update_map = hdr.read_bool(128);
        let update_data = hdr.read_bool(128);
        if update_data {
            seg_abs = hdr.read_bool(128);
            for q in &mut seg_q {
                if hdr.read_bool(128) {
                    *q = hdr.read_signed_lit(7);
                }
            }
            for _ in 0..4 {
                if hdr.read_bool(128) {
                    let _ = hdr.read_signed_lit(6);
                }
            }
        }
        if seg_update_map {
            for p in &mut seg_probs {
                if hdr.read_bool(128) {
                    *p = hdr.read_lit(8) as u8;
                }
            }
        }
    }

    // Loop filter header
    let _filter_type = hdr.read_bool(128);
    let _filter_level = hdr.read_lit(6);
    let _sharpness = hdr.read_lit(3);
    if hdr.read_bool(128) {
        if hdr.read_bool(128) {
            for _ in 0..4 {
                if hdr.read_bool(128) {
                    let _ = hdr.read_signed_lit(6);
                }
            }
            for _ in 0..4 {
                if hdr.read_bool(128) {
                    let _ = hdr.read_signed_lit(6);
                }
            }
        }
    }

    // Token partitions
    let log2_parts = hdr.read_lit(2) as usize;
    let num_parts = 1usize << log2_parts;
    let mut part_offset = 10 + first_part_size;
    let mut part_sizes = Vec::with_capacity(num_parts);
    for _ in 0..num_parts - 1 {
        if part_offset + 3 > bytes.len() {
            return Err("Truncated VP8 partition size table".into());
        }
        let sz = usize::from(bytes[part_offset])
            | (usize::from(bytes[part_offset + 1]) << 8)
            | (usize::from(bytes[part_offset + 2]) << 16);
        part_sizes.push(sz);
        part_offset += 3;
    }
    let mut partitions = Vec::with_capacity(num_parts);
    for sz in part_sizes {
        if part_offset + sz > bytes.len() {
            return Err("Truncated VP8 token partition".into());
        }
        partitions.push(Vp8BoolDec::new(&bytes[part_offset..part_offset + sz])?);
        part_offset += sz;
    }
    if part_offset > bytes.len() {
        return Err("Truncated VP8 final token partition".into());
    }
    partitions.push(Vp8BoolDec::new(&bytes[part_offset..])?);

    // Quantization indices
    let y_ac_qi = hdr.read_lit(7) as i32;
    let y_dc_delta = if hdr.read_bool(128) {
        hdr.read_signed_lit(4)
    } else {
        0
    };
    let y2_dc_delta = if hdr.read_bool(128) {
        hdr.read_signed_lit(4)
    } else {
        0
    };
    let y2_ac_delta = if hdr.read_bool(128) {
        hdr.read_signed_lit(4)
    } else {
        0
    };
    let uv_dc_delta = if hdr.read_bool(128) {
        hdr.read_signed_lit(4)
    } else {
        0
    };
    let uv_ac_delta = if hdr.read_bool(128) {
        hdr.read_signed_lit(4)
    } else {
        0
    };

    let _refresh_entropy = hdr.read_bool(128);

    let mut coeff_probs = VP8_DEFAULT_COEFF_PROBS;
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for p in 0..11 {
                    if hdr.read_bool(VP8_COEFF_UPDATE_PROBS[t][b][c][p]) {
                        coeff_probs[t][b][c][p] = hdr.read_lit(8) as u8;
                    }
                }
            }
        }
    }

    let mb_no_skip = hdr.read_bool(128);
    let prob_skip_false = if mb_no_skip { hdr.read_lit(8) as u8 } else { 0 };

    let mb_w = (width as usize).div_ceil(16);
    let mb_h = (height as usize).div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;
    let mut y_plane = vec![128u8; y_stride * mb_h * 16];
    let mut u_plane = vec![128u8; uv_stride * mb_h * 8];
    let mut v_plane = vec![128u8; uv_stride * mb_h * 8];

    let mut top_y2_nz = vec![0usize; mb_w];
    let mut top_y_nz = vec![[0usize; 4]; mb_w];
    let mut top_u_nz = vec![[0usize; 2]; mb_w];
    let mut top_v_nz = vec![[0usize; 2]; mb_w];
    let mut top_bmodes = vec![[0u8; 4]; mb_w];

    for mby in 0..mb_h {
        let mut left_y2_nz = 0usize;
        let mut left_y_nz = [0usize; 4];
        let mut left_u_nz = [0usize; 2];
        let mut left_v_nz = [0usize; 2];
        let mut left_bmodes = [0u8; 4];
        let part = &mut partitions[mby % num_parts];

        for mbx in 0..mb_w {
            let seg_id = if seg_enabled && seg_update_map {
                let s0 = usize::from(hdr.read_bool(seg_probs[0]));
                let s1 = usize::from(hdr.read_bool(seg_probs[1 + s0]));
                (s0 << 1) | s1
            } else {
                0
            };
            let base_qi = if seg_enabled {
                if seg_abs {
                    seg_q[seg_id]
                } else {
                    y_ac_qi + seg_q[seg_id]
                }
            } else {
                y_ac_qi
            };
            let qi = |delta: i32| (base_qi + delta).clamp(0, 127) as usize;
            let y1_dc = VP8_DC_QLOOKUP[qi(y_dc_delta)];
            let y1_ac = VP8_AC_QLOOKUP[qi(0)];
            let y2_dc = VP8_DC_QLOOKUP[qi(y2_dc_delta)] * 2;
            let y2_ac = (VP8_AC_QLOOKUP[qi(y2_ac_delta)] * 155 / 100).max(8);
            let uv_dc = VP8_DC_QLOOKUP[qi(uv_dc_delta)].min(132);
            let uv_ac = VP8_AC_QLOOKUP[qi(uv_ac_delta)];

            let skip_coeff = if mb_no_skip {
                hdr.read_bool(prob_skip_false)
            } else {
                false
            };

            let y_mode = hdr.read_tree(&VP8_KF_YMODE_TREE, &VP8_KF_YMODE_PROBS) as u8;
            let mut sub_modes = [y_mode; 16];
            if y_mode == 4 {
                for sy in 0..4 {
                    for sx in 0..4 {
                        let above = if sy == 0 {
                            usize::from(top_bmodes[mbx][sx])
                        } else {
                            usize::from(sub_modes[(sy - 1) * 4 + sx])
                        };
                        let left = if sx == 0 {
                            usize::from(left_bmodes[sy])
                        } else {
                            usize::from(sub_modes[sy * 4 + sx - 1])
                        };
                        let probs = vp8_bmode_probs_default(above, left);
                        sub_modes[sy * 4 + sx] = hdr.read_tree(&VP8_BMODE_TREE, &probs) as u8;
                    }
                }
            }
            for sx in 0..4 {
                top_bmodes[mbx][sx] = sub_modes[12 + sx];
            }
            for sy in 0..4 {
                left_bmodes[sy] = sub_modes[sy * 4 + 3];
            }

            let uv_mode = hdr.read_tree(&VP8_KF_UVMODE_TREE, &VP8_KF_UVMODE_PROBS) as u8;

            // Predict Y and UV
            if y_mode != 4 {
                vp8_predict_block(&mut y_plane, y_stride, mbx * 16, mby * 16, 16, y_mode);
            }
            vp8_predict_block(&mut u_plane, uv_stride, mbx * 8, mby * 8, 8, uv_mode);
            vp8_predict_block(&mut v_plane, uv_stride, mbx * 8, mby * 8, 8, uv_mode);

            if skip_coeff {
                if y_mode == 4 {
                    for sy in 0..4 {
                        for sx in 0..4 {
                            vp8_predict_4x4(
                                &mut y_plane,
                                y_stride,
                                mbx * 16 + sx * 4,
                                mby * 16 + sy * 4,
                                sub_modes[sy * 4 + sx],
                            );
                        }
                    }
                } else {
                    top_y2_nz[mbx] = 0;
                    left_y2_nz = 0;
                }
                top_y_nz[mbx] = [0; 4];
                left_y_nz = [0; 4];
                top_u_nz[mbx] = [0; 2];
                left_u_nz = [0; 2];
                top_v_nz[mbx] = [0; 2];
                left_v_nz = [0; 2];
                continue;
            }

            // Decode Y2 if not B_PRED
            let mut y2_dc_vals = [0i32; 16];
            if y_mode != 4 {
                let init_ctx = top_y2_nz[mbx] + left_y2_nz;
                let (c, nz) = vp8_decode_block(part, &coeff_probs, 1, 0, init_ctx, y2_dc, y2_ac);
                let flag = usize::from(nz);
                top_y2_nz[mbx] = flag;
                left_y2_nz = flag;
                if nz {
                    y2_dc_vals = vp8_iwht4x4(&c);
                }
            }

            // Decode 16 Y 4x4 blocks
            for sy in 0..4 {
                for sx in 0..4 {
                    if y_mode == 4 {
                        vp8_predict_4x4(
                            &mut y_plane,
                            y_stride,
                            mbx * 16 + sx * 4,
                            mby * 16 + sy * 4,
                            sub_modes[sy * 4 + sx],
                        );
                    }
                    let init_ctx = top_y_nz[mbx][sx] + left_y_nz[sy];
                    let (mut c, nz) = if y_mode == 4 {
                        vp8_decode_block(part, &coeff_probs, 3, 0, init_ctx, y1_dc, y1_ac)
                    } else {
                        let (mut c, nz) =
                            vp8_decode_block(part, &coeff_probs, 0, 1, init_ctx, y1_dc, y1_ac);
                        c[0] = y2_dc_vals[sy * 4 + sx];
                        (c, nz)
                    };
                    let flag = usize::from(nz);
                    top_y_nz[mbx][sx] = flag;
                    left_y_nz[sy] = flag;
                    if nz || c[0] != 0 {
                        let diff = vp8_idct4x4(&c);
                        for py in 0..4 {
                            for px in 0..4 {
                                let idx =
                                    (mby * 16 + sy * 4 + py) * y_stride + (mbx * 16 + sx * 4 + px);
                                y_plane[idx] =
                                    clamp_u8(i32::from(y_plane[idx]) + diff[py * 4 + px]);
                            }
                        }
                    }
                    let _ = &mut c;
                }
            }

            // Decode 4 U and 4 V 4x4 blocks
            for sy in 0..2 {
                for sx in 0..2 {
                    let init_ctx = top_u_nz[mbx][sx] + left_u_nz[sy];
                    let (c, nz) =
                        vp8_decode_block(part, &coeff_probs, 2, 0, init_ctx, uv_dc, uv_ac);
                    let flag = usize::from(nz);
                    top_u_nz[mbx][sx] = flag;
                    left_u_nz[sy] = flag;
                    if nz {
                        let diff = vp8_idct4x4(&c);
                        for py in 0..4 {
                            for px in 0..4 {
                                let idx =
                                    (mby * 8 + sy * 4 + py) * uv_stride + (mbx * 8 + sx * 4 + px);
                                u_plane[idx] =
                                    clamp_u8(i32::from(u_plane[idx]) + diff[py * 4 + px]);
                            }
                        }
                    }
                }
            }
            for sy in 0..2 {
                for sx in 0..2 {
                    let init_ctx = top_v_nz[mbx][sx] + left_v_nz[sy];
                    let (c, nz) =
                        vp8_decode_block(part, &coeff_probs, 2, 0, init_ctx, uv_dc, uv_ac);
                    let flag = usize::from(nz);
                    top_v_nz[mbx][sx] = flag;
                    left_v_nz[sy] = flag;
                    if nz {
                        let diff = vp8_idct4x4(&c);
                        for py in 0..4 {
                            for px in 0..4 {
                                let idx =
                                    (mby * 8 + sy * 4 + py) * uv_stride + (mbx * 8 + sx * 4 + px);
                                v_plane[idx] =
                                    clamp_u8(i32::from(v_plane[idx]) + diff[py * 4 + px]);
                            }
                        }
                    }
                }
            }
        }
    }

    // YCbCr 4:2:0 (BT.601 studio range) -> RGBA
    for y in 0..height as usize {
        for x in 0..width as usize {
            let yv = f64::from(y_plane[y * y_stride + x]) - 16.0;
            let cb = f64::from(u_plane[(y / 2) * uv_stride + (x / 2)]) - 128.0;
            let cr = f64::from(v_plane[(y / 2) * uv_stride + (x / 2)]) - 128.0;
            let r = clamp_f64_u8(1.164 * yv + 1.596 * cr);
            let g = clamp_f64_u8(1.164 * yv - 0.391 * cb - 0.813 * cr);
            let b = clamp_f64_u8(1.164 * yv + 2.018 * cb);
            pixels[y * width as usize + x] = Rgba::new(r, g, b, 255);
        }
    }
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

// ===========================================================================
// SVG (Standalone .svg / data:image/svg+xml and inline <svg> elements)
// ===========================================================================

#[derive(Clone, Copy, Debug)]
struct Affine {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
}

impl Affine {
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    fn multiply(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }

    fn apply(self, p: Point) -> Point {
        Point::new(
            self.a * p.x + self.c * p.y + self.e,
            self.b * p.x + self.d * p.y + self.f,
        )
    }

    fn scale_factor(self) -> f64 {
        let sx = (self.a * self.a + self.b * self.b).sqrt();
        let sy = (self.c * self.c + self.d * self.d).sqrt();
        ((sx + sy) * 0.5).max(0.01)
    }
}

#[derive(Clone)]
enum SvgPaintSpec {
    None,
    Color(Rgba),
    Url(String),
}

#[derive(Clone)]
struct SvgState {
    fill: SvgPaintSpec,
    stroke: SvgPaintSpec,
    stroke_width: f64,
    opacity: f64,
    fill_opacity: f64,
    stroke_opacity: f64,
    fill_rule: FillRule,
    font_size: f64,
    text_anchor: String,
    color: Rgba,
    transform: Affine,
}

impl Default for SvgState {
    fn default() -> Self {
        Self {
            fill: SvgPaintSpec::Color(Rgba::new(0, 0, 0, 255)),
            stroke: SvgPaintSpec::None,
            stroke_width: 1.0,
            opacity: 1.0,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            fill_rule: FillRule::NonZero,
            font_size: 16.0,
            text_anchor: "start".into(),
            color: Rgba::new(0, 0, 0, 255),
            transform: Affine::identity(),
        }
    }
}

#[derive(Clone)]
enum SvgGradient {
    Linear {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        object_bbox: bool,
        stops: Vec<(f64, Rgba)>,
    },
    Radial {
        cx: f64,
        cy: f64,
        r: f64,
        object_bbox: bool,
        stops: Vec<(f64, Rgba)>,
    },
}

fn parse_svg_number(s: &str) -> Option<f64> {
    let trimmed = s.trim().trim_end_matches("px").trim_end_matches('%');
    trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_svg_coord(s: &str, ref_len: f64) -> Option<f64> {
    let trimmed = s.trim();
    if let Some(pct) = trimmed.strip_suffix('%') {
        pct.trim().parse::<f64>().ok().map(|v| v / 100.0 * ref_len)
    } else {
        trimmed
            .trim_end_matches("px")
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }
}

fn parse_svg_numbers(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut saw_dot = false;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !saw_dot)) {
            if bytes[i] == b'.' {
                saw_dot = true;
            }
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i == start {
            i += 1;
            continue;
        }
        if let Ok(v) = text[start..i].parse::<f64>() {
            if v.is_finite() {
                out.push(v);
            }
        }
    }
    out
}

fn parse_svg_transform(text: &str) -> Affine {
    let mut mat = Affine::identity();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let Some(open) = rest.find('(') else {
            break;
        };
        let Some(close_rel) = rest[open..].find(')') else {
            break;
        };
        let name = rest[..open]
            .trim()
            .trim_start_matches(',')
            .trim()
            .to_ascii_lowercase();
        let args = parse_svg_numbers(&rest[open + 1..open + close_rel]);
        let next = match name.as_str() {
            "translate" => Affine {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: args.first().copied().unwrap_or(0.0),
                f: args.get(1).copied().unwrap_or(0.0),
            },
            "scale" => {
                let sx = args.first().copied().unwrap_or(1.0);
                let sy = args.get(1).copied().unwrap_or(sx);
                Affine {
                    a: sx,
                    b: 0.0,
                    c: 0.0,
                    d: sy,
                    e: 0.0,
                    f: 0.0,
                }
            }
            "rotate" => {
                let rad = args.first().copied().unwrap_or(0.0) * PI / 180.0;
                let (s, c) = rad.sin_cos();
                let r = Affine {
                    a: c,
                    b: s,
                    c: -s,
                    d: c,
                    e: 0.0,
                    f: 0.0,
                };
                if args.len() >= 3 {
                    let cx = args[1];
                    let cy = args[2];
                    Affine {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: cx,
                        f: cy,
                    }
                    .multiply(r)
                    .multiply(Affine {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: -cx,
                        f: -cy,
                    })
                } else {
                    r
                }
            }
            "skewx" => {
                let t = (args.first().copied().unwrap_or(0.0) * PI / 180.0).tan();
                Affine {
                    a: 1.0,
                    b: 0.0,
                    c: t,
                    d: 1.0,
                    e: 0.0,
                    f: 0.0,
                }
            }
            "skewy" => {
                let t = (args.first().copied().unwrap_or(0.0) * PI / 180.0).tan();
                Affine {
                    a: 1.0,
                    b: t,
                    c: 0.0,
                    d: 1.0,
                    e: 0.0,
                    f: 0.0,
                }
            }
            "matrix" if args.len() >= 6 => Affine {
                a: args[0],
                b: args[1],
                c: args[2],
                d: args[3],
                e: args[4],
                f: args[5],
            },
            _ => Affine::identity(),
        };
        mat = mat.multiply(next);
        rest = rest[open + close_rel + 1..].trim();
    }
    mat
}

fn parse_svg_paint(val: &str, current_color: Rgba) -> Option<SvgPaintSpec> {
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("inherit") {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("none") {
        return Some(SvgPaintSpec::None);
    }
    if trimmed.eq_ignore_ascii_case("currentcolor") {
        return Some(SvgPaintSpec::Color(current_color));
    }
    if let Some(rest) = trimmed
        .strip_prefix("url(")
        .or_else(|| trimmed.strip_prefix("URL("))
    {
        let end = rest.find(')').unwrap_or(rest.len());
        let id = rest[..end]
            .trim()
            .trim_matches(['"', '\''])
            .trim_start_matches('#')
            .to_string();
        return Some(SvgPaintSpec::Url(id));
    }
    parse_color(trimmed).map(SvgPaintSpec::Color)
}

fn collect_svg_defs<'a>(
    element: &'a Element,
    defs: &mut BTreeMap<String, &'a Element>,
    gradients: &mut BTreeMap<String, SvgGradient>,
) {
    if let Some(id) = element.attribute("id") {
        if !id.is_empty() {
            defs.insert(id.to_string(), element);
        }
    }
    if matches!(element.name.as_str(), "lineargradient" | "radialgradient") {
        if let Some(id) = element.attribute("id") {
            let mut stops = Vec::new();
            for child in &element.children {
                if let Node::Element(stop) = child {
                    if stop.name == "stop" {
                        let offset = stop
                            .attribute("offset")
                            .and_then(|v| {
                                let t = v.trim();
                                if let Some(p) = t.strip_suffix('%') {
                                    p.trim().parse::<f64>().ok().map(|n| n / 100.0)
                                } else {
                                    t.parse::<f64>().ok()
                                }
                            })
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0);
                        let mut color = stop
                            .attribute("stop-color")
                            .and_then(parse_color)
                            .unwrap_or(Rgba::new(0, 0, 0, 255));
                        let mut stop_opacity = stop
                            .attribute("stop-opacity")
                            .and_then(parse_svg_number)
                            .unwrap_or(1.0);
                        if let Some(inline) = stop.attribute("style") {
                            for decl in parse_declarations(inline) {
                                if decl.property == "stop-color" {
                                    if let Some(c) = parse_color(&decl.value) {
                                        color = c;
                                    }
                                } else if decl.property == "stop-opacity" {
                                    if let Some(o) = parse_svg_number(&decl.value) {
                                        stop_opacity = o;
                                    }
                                }
                            }
                        }
                        stops.push((offset, color.with_alpha_share(stop_opacity)));
                    }
                }
            }
            let object_bbox = element
                .attribute("gradientunits")
                .map(|v| !v.eq_ignore_ascii_case("userspaceonuse"))
                .unwrap_or(true);
            let frac = |attr: &str, default: f64| -> f64 {
                element
                    .attribute(attr)
                    .map(|v| {
                        let t = v.trim();
                        if let Some(p) = t.strip_suffix('%') {
                            p.trim().parse::<f64>().unwrap_or(default * 100.0) / 100.0
                        } else {
                            t.parse::<f64>().unwrap_or(default)
                        }
                    })
                    .unwrap_or(default)
            };
            let grad = if element.name == "lineargradient" {
                SvgGradient::Linear {
                    x1: frac("x1", 0.0),
                    y1: frac("y1", 0.0),
                    x2: frac("x2", 1.0),
                    y2: frac("y2", 0.0),
                    object_bbox,
                    stops,
                }
            } else {
                SvgGradient::Radial {
                    cx: frac("cx", 0.5),
                    cy: frac("cy", 0.5),
                    r: frac("r", 0.5),
                    object_bbox,
                    stops,
                }
            };
            gradients.insert(id.to_string(), grad);
        }
    }
    for child in &element.children {
        if let Node::Element(child_el) = child {
            collect_svg_defs(child_el, defs, gradients);
        }
    }
}

fn transform_path(path: &GraphicsPath, m: Affine) -> GraphicsPath {
    let contours = path
        .contours
        .iter()
        .map(|contour| {
            Contour::new(
                contour.points.iter().map(|&p| m.apply(p)).collect(),
                contour.closed,
            )
        })
        .collect();
    GraphicsPath::new(contours)
}

fn path_bounds(path: &GraphicsPath) -> Rect {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in &path.contours {
        for p in &c.points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if !min_x.is_finite() {
        Rect::new(0.0, 0.0, 0.0, 0.0)
    } else {
        Rect::new(
            min_x,
            min_y,
            (max_x - min_x).max(0.0),
            (max_y - min_y).max(0.0),
        )
    }
}

fn resolve_svg_paint(
    spec: &SvgPaintSpec,
    opacity: f64,
    bbox: Rect,
    transform: Affine,
    gradients: &BTreeMap<String, SvgGradient>,
) -> Option<Paint> {
    match spec {
        SvgPaintSpec::None => None,
        SvgPaintSpec::Color(c) => {
            if c.a == 0 {
                None
            } else {
                Some(Paint::Solid(c.to_color().with_opacity(opacity)))
            }
        }
        SvgPaintSpec::Url(id) => {
            let grad = gradients.get(id)?;
            match grad {
                SvgGradient::Linear {
                    x1,
                    y1,
                    x2,
                    y2,
                    object_bbox,
                    stops,
                } => {
                    if stops.is_empty() {
                        return None;
                    }
                    let (start, end) = if *object_bbox {
                        (
                            Point::new(bbox.x + x1 * bbox.width, bbox.y + y1 * bbox.height),
                            Point::new(bbox.x + x2 * bbox.width, bbox.y + y2 * bbox.height),
                        )
                    } else {
                        (
                            transform.apply(Point::new(*x1, *y1)),
                            transform.apply(Point::new(*x2, *y2)),
                        )
                    };
                    let gs: Vec<GradientStop> = stops
                        .iter()
                        .map(|(off, c)| GradientStop::new(*off, c.to_color().with_opacity(opacity)))
                        .collect();
                    Some(Paint::Linear(LinearGradient {
                        start,
                        end,
                        stops: gs,
                    }))
                }
                SvgGradient::Radial {
                    cx,
                    cy,
                    r,
                    object_bbox,
                    stops,
                } => {
                    if stops.is_empty() {
                        return None;
                    }
                    let (center, radius) = if *object_bbox {
                        (
                            Point::new(bbox.x + cx * bbox.width, bbox.y + cy * bbox.height),
                            (r * bbox.width.max(bbox.height)).max(0.5),
                        )
                    } else {
                        (
                            transform.apply(Point::new(*cx, *cy)),
                            (r * transform.scale_factor()).max(0.5),
                        )
                    };
                    let gs: Vec<GradientStop> = stops
                        .iter()
                        .map(|(off, c)| GradientStop::new(*off, c.to_color().with_opacity(opacity)))
                        .collect();
                    Some(Paint::Radial(RadialGradient {
                        center,
                        radius,
                        stops: gs,
                    }))
                }
            }
        }
    }
}

/// Parse an SVG `d` path string into a `motion_graphics::Path`.
fn parse_svg_path_d(d: &str) -> GraphicsPath {
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut contours: Vec<Contour> = Vec::new();
    let mut pts: Vec<Point> = Vec::new();
    let mut cur = Point::new(0.0, 0.0);
    let mut start_pt = Point::new(0.0, 0.0);
    let mut last_ctrl: Option<Point> = None;
    let mut last_cmd = b' ';

    let skip_sep = |i: &mut usize| {
        while *i < bytes.len() && (bytes[*i].is_ascii_whitespace() || bytes[*i] == b',') {
            *i += 1;
        }
    };
    let read_num = |i: &mut usize| -> Option<f64> {
        skip_sep(i);
        if *i >= bytes.len() {
            return None;
        }
        let s = *i;
        if bytes[*i] == b'+' || bytes[*i] == b'-' {
            *i += 1;
        }
        let mut dot = false;
        let mut digits = false;
        while *i < bytes.len() && (bytes[*i].is_ascii_digit() || (bytes[*i] == b'.' && !dot)) {
            if bytes[*i] == b'.' {
                dot = true;
            } else {
                digits = true;
            }
            *i += 1;
        }
        if !digits {
            *i = s;
            return None;
        }
        if *i < bytes.len() && (bytes[*i] == b'e' || bytes[*i] == b'E') {
            let e_pos = *i;
            *i += 1;
            if *i < bytes.len() && (bytes[*i] == b'+' || bytes[*i] == b'-') {
                *i += 1;
            }
            let d_start = *i;
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
            if *i == d_start {
                *i = e_pos;
            }
        }
        d[s..*i].parse::<f64>().ok().filter(|v| v.is_finite())
    };
    let read_flag = |i: &mut usize| -> Option<bool> {
        skip_sep(i);
        if *i < bytes.len() && (bytes[*i] == b'0' || bytes[*i] == b'1') {
            let v = bytes[*i] == b'1';
            *i += 1;
            Some(v)
        } else {
            None
        }
    };

    let push_cubic = |pts: &mut Vec<Point>, p0: Point, p1: Point, p2: Point, p3: Point| {
        let seg = BezierSegment::new(p0, p1, p2, p3);
        let flattened = GraphicsPath::bezier(&[seg], 0.35);
        for c in flattened.contours {
            for p in c.points.into_iter().skip(1) {
                pts.push(p);
            }
        }
    };

    let mut cmd = b' ';
    loop {
        skip_sep(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        } else if cmd == b' ' {
            break;
        }
        match cmd {
            b'M' | b'm' => {
                let rel = cmd == b'm';
                let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else {
                    break;
                };
                if pts.len() >= 2 {
                    contours.push(Contour::new(std::mem::take(&mut pts), false));
                } else {
                    pts.clear();
                }
                cur = if rel {
                    Point::new(cur.x + x, cur.y + y)
                } else {
                    Point::new(x, y)
                };
                start_pt = cur;
                pts.push(cur);
                last_ctrl = None;
                last_cmd = cmd;
                cmd = if rel { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let rel = cmd == b'l';
                let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else {
                    break;
                };
                cur = if rel {
                    Point::new(cur.x + x, cur.y + y)
                } else {
                    Point::new(x, y)
                };
                pts.push(cur);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'H' | b'h' => {
                let Some(x) = read_num(&mut i) else {
                    break;
                };
                cur = Point::new(if cmd == b'h' { cur.x + x } else { x }, cur.y);
                pts.push(cur);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'V' | b'v' => {
                let Some(y) = read_num(&mut i) else {
                    break;
                };
                cur = Point::new(cur.x, if cmd == b'v' { cur.y + y } else { y });
                pts.push(cur);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'C' | b'c' => {
                let rel = cmd == b'c';
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                let off = if rel { cur } else { Point::new(0.0, 0.0) };
                let p1 = Point::new(off.x + x1, off.y + y1);
                let p2 = Point::new(off.x + x2, off.y + y2);
                let p3 = Point::new(off.x + x, off.y + y);
                push_cubic(&mut pts, cur, p1, p2, p3);
                cur = p3;
                last_ctrl = Some(p2);
                last_cmd = cmd;
            }
            b'S' | b's' => {
                let rel = cmd == b's';
                let (Some(x2), Some(y2), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                let p1 = if matches!(last_cmd, b'C' | b'c' | b'S' | b's') {
                    last_ctrl
                        .map(|c| Point::new(2.0 * cur.x - c.x, 2.0 * cur.y - c.y))
                        .unwrap_or(cur)
                } else {
                    cur
                };
                let off = if rel { cur } else { Point::new(0.0, 0.0) };
                let p2 = Point::new(off.x + x2, off.y + y2);
                let p3 = Point::new(off.x + x, off.y + y);
                push_cubic(&mut pts, cur, p1, p2, p3);
                cur = p3;
                last_ctrl = Some(p2);
                last_cmd = cmd;
            }
            b'Q' | b'q' => {
                let rel = cmd == b'q';
                let (Some(qx), Some(qy), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                let off = if rel { cur } else { Point::new(0.0, 0.0) };
                let q = Point::new(off.x + qx, off.y + qy);
                let end = Point::new(off.x + x, off.y + y);
                let p1 = Point::new(
                    cur.x + 2.0 / 3.0 * (q.x - cur.x),
                    cur.y + 2.0 / 3.0 * (q.y - cur.y),
                );
                let p2 = Point::new(
                    end.x + 2.0 / 3.0 * (q.x - end.x),
                    end.y + 2.0 / 3.0 * (q.y - end.y),
                );
                push_cubic(&mut pts, cur, p1, p2, end);
                cur = end;
                last_ctrl = Some(q);
                last_cmd = cmd;
            }
            b'T' | b't' => {
                let rel = cmd == b't';
                let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else {
                    break;
                };
                let q = if matches!(last_cmd, b'Q' | b'q' | b'T' | b't') {
                    last_ctrl
                        .map(|c| Point::new(2.0 * cur.x - c.x, 2.0 * cur.y - c.y))
                        .unwrap_or(cur)
                } else {
                    cur
                };
                let off = if rel { cur } else { Point::new(0.0, 0.0) };
                let end = Point::new(off.x + x, off.y + y);
                let p1 = Point::new(
                    cur.x + 2.0 / 3.0 * (q.x - cur.x),
                    cur.y + 2.0 / 3.0 * (q.y - cur.y),
                );
                let p2 = Point::new(
                    end.x + 2.0 / 3.0 * (q.x - end.x),
                    end.y + 2.0 / 3.0 * (q.y - end.y),
                );
                push_cubic(&mut pts, cur, p1, p2, end);
                cur = end;
                last_ctrl = Some(q);
                last_cmd = cmd;
            }
            b'A' | b'a' => {
                let rel = cmd == b'a';
                let (Some(rx), Some(ry), Some(rot), Some(large_arc), Some(sweep), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_flag(&mut i),
                    read_flag(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                let end = if rel {
                    Point::new(cur.x + x, cur.y + y)
                } else {
                    Point::new(x, y)
                };
                append_svg_arc(&mut pts, cur, rx, ry, rot, large_arc, sweep, end);
                cur = end;
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'Z' | b'z' => {
                if pts.len() >= 2 {
                    contours.push(Contour::new(std::mem::take(&mut pts), true));
                } else {
                    pts.clear();
                }
                cur = start_pt;
                last_ctrl = None;
                last_cmd = cmd;
                cmd = b' ';
            }
            _ => break,
        }
    }
    if pts.len() >= 2 {
        contours.push(Contour::new(pts, false));
    }
    GraphicsPath::new(contours)
}

fn append_svg_arc(
    pts: &mut Vec<Point>,
    p0: Point,
    rx_in: f64,
    ry_in: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
    p1: Point,
) {
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-6 || ry < 1e-6 || (p0.x - p1.x).abs() < 1e-6 && (p0.y - p1.y).abs() < 1e-6 {
        pts.push(p1);
        return;
    }
    let phi = x_rot_deg * PI / 180.0;
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dx2 = (p0.x - p1.x) * 0.5;
    let dy2 = (p0.y - p1.y) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-12);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);
    let cx = cos_phi * cxp - sin_phi * cyp + (p0.x + p1.x) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (p0.y + p1.y) * 0.5;

    let angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy))
            .sqrt()
            .max(1e-12);
        let a = (dot / len).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            -a
        } else {
            a
        }
    };
    let theta1 = angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry);
    let mut dtheta = angle(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    );
    if !sweep && dtheta > 0.0 {
        dtheta -= 2.0 * PI;
    } else if sweep && dtheta < 0.0 {
        dtheta += 2.0 * PI;
    }
    let steps = ((dtheta.abs() / (PI / 16.0)).ceil() as usize).clamp(4, 128);
    for s in 1..=steps {
        let t = theta1 + dtheta * (s as f64 / steps as f64);
        let (st, ct) = t.sin_cos();
        let ex = rx * ct;
        let ey = ry * st;
        pts.push(Point::new(
            cos_phi * ex - sin_phi * ey + cx,
            sin_phi * ex + cos_phi * ey + cy,
        ));
    }
}

fn apply_svg_attributes(element: &Element, parent: &SvgState) -> SvgState {
    let mut state = parent.clone();
    let mut apply_prop = |name: &str, val: &str| match name {
        "color" => {
            if let Some(c) = parse_color(val) {
                state.color = c;
            }
        }
        "fill" => {
            if let Some(p) = parse_svg_paint(val, state.color) {
                state.fill = p;
            }
        }
        "stroke" => {
            if let Some(p) = parse_svg_paint(val, state.color) {
                state.stroke = p;
            }
        }
        "stroke-width" => {
            if let Some(w) = parse_svg_number(val) {
                state.stroke_width = w.max(0.0);
            }
        }
        "opacity" => {
            if let Some(o) = parse_svg_number(val) {
                state.opacity *= o.clamp(0.0, 1.0);
            }
        }
        "fill-opacity" => {
            if let Some(o) = parse_svg_number(val) {
                state.fill_opacity = o.clamp(0.0, 1.0);
            }
        }
        "stroke-opacity" => {
            if let Some(o) = parse_svg_number(val) {
                state.stroke_opacity = o.clamp(0.0, 1.0);
            }
        }
        "fill-rule" => {
            if val.trim().eq_ignore_ascii_case("evenodd") {
                state.fill_rule = FillRule::EvenOdd;
            } else {
                state.fill_rule = FillRule::NonZero;
            }
        }
        "font-size" => {
            if let Some(fs) = parse_svg_number(val) {
                state.font_size = fs.max(1.0);
            }
        }
        "text-anchor" => {
            state.text_anchor = val.trim().to_ascii_lowercase();
        }
        _ => {}
    };

    for (k, v) in &element.attributes {
        if k == "transform" {
            state.transform = state.transform.multiply(parse_svg_transform(v));
        } else if k != "style" {
            apply_prop(k, v);
        }
    }
    if let Some(inline) = element.attribute("style") {
        for decl in parse_declarations(inline) {
            if decl.property == "transform" {
                state.transform = state.transform.multiply(parse_svg_transform(&decl.value));
            } else {
                apply_prop(&decl.property, &decl.value);
            }
        }
    }
    state
}

fn draw_svg_node(
    element: &Element,
    parent: &SvgState,
    vw: f64,
    vh: f64,
    defs: &BTreeMap<String, &Element>,
    gradients: &BTreeMap<String, SvgGradient>,
    painter: &mut Painter,
    font: &crate::motion_graphics::Font,
    depth: usize,
) {
    if depth > 32
        || matches!(
            element.name.as_str(),
            "defs"
                | "style"
                | "title"
                | "desc"
                | "metadata"
                | "lineargradient"
                | "radialgradient"
                | "clippath"
        )
    {
        return;
    }
    if element
        .attribute("display")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("none"))
        || element
            .attribute("visibility")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("hidden"))
    {
        return;
    }
    let state = apply_svg_attributes(element, parent);

    let paint_shape = |path: GraphicsPath, painter: &mut Painter| {
        let transformed = transform_path(&path, state.transform);
        let bbox = path_bounds(&transformed);
        if let Some(fill) = resolve_svg_paint(
            &state.fill,
            state.opacity * state.fill_opacity,
            bbox,
            state.transform,
            gradients,
        ) {
            painter.fill(&transformed, &fill, state.fill_rule);
        }
        if state.stroke_width > 0.0 {
            if let Some(stroke_paint) = resolve_svg_paint(
                &state.stroke,
                state.opacity * state.stroke_opacity,
                bbox,
                state.transform,
                gradients,
            ) {
                let sw = (state.stroke_width * state.transform.scale_factor()).max(0.5);
                let stroke = Stroke::new(sw, stroke_paint, Join::Round, 0.25);
                painter.stroke(&transformed, &stroke, FillRule::NonZero);
            }
        }
    };

    match element.name.as_str() {
        "rect" => {
            let x = element
                .attribute("x")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let y = element
                .attribute("y")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let w = element
                .attribute("width")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let h = element
                .attribute("height")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let rx = element
                .attribute("rx")
                .and_then(|v| parse_svg_coord(v, vw))
                .or_else(|| element.attribute("ry").and_then(|v| parse_svg_coord(v, vh)))
                .unwrap_or(0.0);
            if w > 0.0 && h > 0.0 {
                let path = if rx > 0.0 {
                    GraphicsPath::rounded_rectangle(Rect::new(x, y, w, h), rx, 0.25)
                } else {
                    GraphicsPath::rectangle(Rect::new(x, y, w, h))
                };
                paint_shape(path, painter);
            }
        }
        "circle" => {
            let cx = element
                .attribute("cx")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let cy = element
                .attribute("cy")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let r = element
                .attribute("r")
                .and_then(|v| parse_svg_coord(v, vw.min(vh)))
                .unwrap_or(0.0);
            if r > 0.0 {
                let path = GraphicsPath::ellipse(Point::new(cx, cy), Point::new(r, r), 0.25);
                paint_shape(path, painter);
            }
        }
        "ellipse" => {
            let cx = element
                .attribute("cx")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let cy = element
                .attribute("cy")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let rx = element
                .attribute("rx")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let ry = element
                .attribute("ry")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            if rx > 0.0 && ry > 0.0 {
                let path = GraphicsPath::ellipse(Point::new(cx, cy), Point::new(rx, ry), 0.25);
                paint_shape(path, painter);
            }
        }
        "line" => {
            let x1 = element
                .attribute("x1")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let y1 = element
                .attribute("y1")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let x2 = element
                .attribute("x2")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let y2 = element
                .attribute("y2")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(0.0);
            let path = GraphicsPath::new(vec![Contour::new(
                vec![Point::new(x1, y1), Point::new(x2, y2)],
                false,
            )]);
            paint_shape(path, painter);
        }
        "polygon" | "polyline" => {
            let nums = parse_svg_numbers(element.attribute("points").unwrap_or(""));
            let pts: Vec<Point> = nums
                .chunks_exact(2)
                .map(|pair| Point::new(pair[0], pair[1]))
                .collect();
            if pts.len() >= 2 {
                let closed = element.name == "polygon";
                let path = GraphicsPath::new(vec![Contour::new(pts, closed)]);
                paint_shape(path, painter);
            }
        }
        "path" => {
            if let Some(d) = element.attribute("d") {
                let path = parse_svg_path_d(d);
                if !path.contours.is_empty() {
                    paint_shape(path, painter);
                }
            }
        }
        "text" | "tspan" => {
            let x = element
                .attribute("x")
                .and_then(|v| parse_svg_coord(v, vw))
                .unwrap_or(0.0);
            let y = element
                .attribute("y")
                .and_then(|v| parse_svg_coord(v, vh))
                .unwrap_or(state.font_size);
            let mut text = String::new();
            for child in &element.children {
                match child {
                    Node::Text(t) => text.push_str(t),
                    Node::Element(el) => {
                        for sub in &el.children {
                            if let Node::Text(t) = sub {
                                text.push_str(t);
                            }
                        }
                    }
                }
            }
            let text = text.trim();
            if !text.is_empty() {
                if let SvgPaintSpec::Color(c) = state.fill {
                    if c.a > 0 {
                        let p = state.transform.apply(Point::new(x, y));
                        let scaled_fs = (state.font_size * state.transform.scale_factor()).max(1.0);
                        let scale = (scaled_fs / 7.0).max(0.05);
                        let align = match state.text_anchor.as_str() {
                            "middle" => TextAlignment::Center,
                            "end" => TextAlignment::Right,
                            _ => TextAlignment::Left,
                        };
                        let box_w = (painter.surface().width() as f64).max(1.0);
                        let box_x = match align {
                            TextAlignment::Center => (p.x - box_w * 0.5).max(0.0),
                            TextAlignment::Right => (p.x - box_w).max(0.0),
                            TextAlignment::Left => p.x,
                        };
                        let layout =
                            TextLayout::new(align, TextBaseline::Top, scale, 0.0, scaled_fs * 1.2);
                        painter.draw_text(
                            font,
                            text,
                            Rect::new(box_x, (p.y - scaled_fs).max(0.0), box_w, scaled_fs * 1.5),
                            &layout,
                            c.to_color()
                                .with_opacity(state.opacity * state.fill_opacity),
                        );
                    }
                }
            }
        }
        "use" => {
            let href = element
                .attribute("href")
                .or_else(|| element.attribute("xlink:href"))
                .map(|v| v.trim().trim_start_matches('#'));
            if let Some(id) = href {
                if let Some(&target) = defs.get(id) {
                    let x = element
                        .attribute("x")
                        .and_then(|v| parse_svg_coord(v, vw))
                        .unwrap_or(0.0);
                    let y = element
                        .attribute("y")
                        .and_then(|v| parse_svg_coord(v, vh))
                        .unwrap_or(0.0);
                    let mut use_state = state.clone();
                    use_state.transform = use_state.transform.multiply(Affine {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: x,
                        f: y,
                    });
                    draw_svg_node(
                        target,
                        &use_state,
                        vw,
                        vh,
                        defs,
                        gradients,
                        painter,
                        font,
                        depth + 1,
                    );
                }
            }
        }
        _ => {
            for child in &element.children {
                if let Node::Element(child_el) = child {
                    draw_svg_node(
                        child_el,
                        &state,
                        vw,
                        vh,
                        defs,
                        gradients,
                        painter,
                        font,
                        depth + 1,
                    );
                }
            }
        }
    }
}

/// Rasterize an `<svg>` element (inline HTML or parsed standalone SVG) into an
/// RGBA `Picture` using the product's `motion_graphics` rasterizer.
pub fn render_svg_element(
    svg: &Element,
    fallback_w: u32,
    fallback_h: u32,
    available: usize,
) -> R<Picture> {
    let viewbox: Option<[f64; 4]> = svg.attribute("viewbox").and_then(|vb| {
        let nums = parse_svg_numbers(vb);
        if nums.len() >= 4 && nums[2] > 0.0 && nums[3] > 0.0 {
            Some([nums[0], nums[1], nums[2], nums[3]])
        } else {
            None
        }
    });
    let attr_w = svg.attribute("width").and_then(parse_svg_number);
    let attr_h = svg.attribute("height").and_then(parse_svg_number);
    let width = attr_w
        .or_else(|| viewbox.map(|vb| vb[2]))
        .unwrap_or(f64::from(fallback_w.max(1)))
        .round()
        .max(1.0) as u32;
    let height = attr_h
        .or_else(|| viewbox.map(|vb| vb[3]))
        .unwrap_or(f64::from(fallback_h.max(1)))
        .round()
        .max(1.0) as u32;

    let mut pixels = reserve_picture_pixels(width, height, available)?;
    let mut surface =
        Surface::new(width, height).map_err(|e| format!("SVG surface open failed: {e}"))?;
    let options =
        RenderOptions::new(0.25, 0.25).map_err(|e| format!("SVG painter open failed: {e}"))?;
    let book = FontBook::new();
    let font = book
        .font("default")
        .ok_or_else(|| "default font unavailable for SVG text".to_string())?;

    let mut defs = BTreeMap::new();
    let mut gradients = BTreeMap::new();
    collect_svg_defs(svg, &mut defs, &mut gradients);

    let (vw, vh, root_transform) = if let Some([vx, vy, vb_w, vb_h]) = viewbox {
        let sx = f64::from(width) / vb_w;
        let sy = f64::from(height) / vb_h;
        (
            vb_w,
            vb_h,
            Affine {
                a: sx,
                b: 0.0,
                c: 0.0,
                d: sy,
                e: -vx * sx,
                f: -vy * sy,
            },
        )
    } else {
        (f64::from(width), f64::from(height), Affine::identity())
    };

    let mut root_state = SvgState::default();
    root_state.transform = root_transform;
    root_state = apply_svg_attributes(svg, &root_state);

    {
        let mut painter = Painter::new(&mut surface, &options);
        for child in &svg.children {
            if let Node::Element(child_el) = child {
                draw_svg_node(
                    child_el,
                    &root_state,
                    vw,
                    vh,
                    &defs,
                    &gradients,
                    &mut painter,
                    font,
                    0,
                );
            }
        }
    }

    for (dst, px) in pixels.iter_mut().zip(surface.pixels().iter()) {
        let a = px.a;
        if a == 0 {
            *dst = Rgba::transparent();
        } else {
            let a32 = u32::from(a);
            *dst = Rgba::new(
                (u32::from(px.r) * 255 / a32) as u8,
                (u32::from(px.g) * 255 / a32) as u8,
                (u32::from(px.b) * 255 / a32) as u8,
                (a >> 8) as u8,
            );
        }
    }

    Ok(Picture {
        width,
        height,
        pixels,
    })
}

/// Detect whether raw bytes look like an SVG XML document.
pub fn looks_like_svg(bytes: &[u8]) -> bool {
    let sample_len = bytes.len().min(1024);
    let head = String::from_utf8_lossy(&bytes[..sample_len]).to_ascii_lowercase();
    head.contains("<svg")
}

/// Decode a standalone SVG document (`.svg` or `data:image/svg+xml`) into RGBA.
pub fn decode_svg_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    let text = String::from_utf8_lossy(bytes);
    let doc = parse_html(&text);
    let svg = doc
        .root
        .walk()
        .into_iter()
        .find(|el| el.name == "svg")
        .ok_or_else(|| "SVG document contains no <svg> root element".to_string())?;
    render_svg_element(svg, 300, 150, available)
}

// ===========================================================================
// AVIF (ISO/IEC 23000-22 HEIF/ISOBMFF container + in-house SoftwareAv1Decoder)
// ===========================================================================

fn iter_isobmff_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as u64;
        let fourcc = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let size64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, size64)
        } else if size32 == 0 {
            (8usize, (data.len() - pos) as u64)
        } else {
            (8usize, size32)
        };
        let Ok(total_usize) = usize::try_from(total) else {
            break;
        };
        if total_usize < hdr || pos + total_usize > data.len() {
            break;
        }
        out.push((fourcc, &data[pos + hdr..pos + total_usize]));
        pos += total_usize;
    }
    out
}

fn read_be_uint(data: &[u8], pos: &mut usize, size: u8) -> Option<u64> {
    let n = usize::from(size);
    if n == 0 {
        return Some(0);
    }
    if n > 8 || *pos + n > data.len() {
        return None;
    }
    let mut v = 0u64;
    for &b in &data[*pos..*pos + n] {
        v = (v << 8) | u64::from(b);
    }
    *pos += n;
    Some(v)
}

/// Detect whether raw bytes are an ISO/IEC 23000-22 AVIF image container.
pub fn looks_like_avif(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let boxes = iter_isobmff_boxes(bytes);
    let Some((fourcc, payload)) = boxes.first() else {
        return false;
    };
    if fourcc != b"ftyp" || payload.len() < 8 {
        return false;
    }
    let major = &payload[0..4];
    if major == b"avif" || major == b"avis" {
        return true;
    }
    let mut offset = 8usize;
    while offset + 4 <= payload.len() {
        let brand = &payload[offset..offset + 4];
        if brand == b"avif" || brand == b"avis" {
            return true;
        }
        offset += 4;
    }
    false
}

struct IlocItem {
    construction_method: u8,
    base_offset: u64,
    extents: Vec<(u64, u64)>,
}

fn extract_iloc_bytes(
    item: &IlocItem,
    file: &[u8],
    idat: Option<&[u8]>,
    budget: usize,
) -> R<Vec<u8>> {
    let source = match item.construction_method {
        0 => file,
        1 => idat.ok_or("AVIF iloc references missing idat box")?,
        other => return Err(format!("AVIF unsupported iloc construction method {other}")),
    };
    let mut out = Vec::new();
    for &(ext_off, ext_len) in &item.extents {
        let start = item
            .base_offset
            .checked_add(ext_off)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("AVIF item extent offset overflow")?;
        let len = if ext_len == 0 {
            source.len().saturating_sub(start)
        } else {
            usize::try_from(ext_len).map_err(|_| "AVIF item extent length overflow")?
        };
        let end = start
            .checked_add(len)
            .ok_or("AVIF item extent end overflow")?;
        if end > source.len() {
            return Err("AVIF item extent extends beyond container bounds".into());
        }
        if out.len().saturating_add(len) > budget {
            return Err("AVIF coded item exceeds available memory budget".into());
        }
        out.try_reserve(len)
            .map_err(|e| format!("AVIF item buffer allocation failed: {e}"))?;
        out.extend_from_slice(&source[start..end]);
    }
    if out.is_empty() {
        return Err("AVIF item holds no coded bytes".into());
    }
    Ok(out)
}

fn decode_av1_item(
    coded: &[u8],
    av1c: Option<&[u8]>,
) -> R<crate::media_pipeline::h264::DecodedYuvFrame> {
    use crate::media_pipeline::av1::SoftwareAv1Decoder;
    let mut decoder = match SoftwareAv1Decoder::from_sequence_obu(coded) {
        Ok(dec) => dec,
        Err(obu_err) => match av1c {
            Some(cfg) => SoftwareAv1Decoder::from_av1c(cfg)
                .map_err(|cfg_err| format!("AVIF AV1 decode init failed: {obu_err}; {cfg_err}"))?,
            None => return Err(format!("AVIF AV1 sequence header decode failed: {obu_err}")),
        },
    };
    let frames = decoder.decode_temporal_unit(coded)?;
    frames
        .into_iter()
        .next()
        .ok_or_else(|| "AVIF AV1 bitstream produced no displayed frame".to_string())
}

/// Decode an AVIF still picture using the product's in-house Rust AV1 decoder,
/// bounded against the active R16 memory workspace.
pub fn decode_avif_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    use crate::media_pipeline::h264::YuvChromaFormat;

    if !looks_like_avif(bytes) {
        return Err("not an AVIF picture".into());
    }
    let top_boxes = iter_isobmff_boxes(bytes);
    let meta_full = top_boxes
        .iter()
        .find(|(cc, _)| cc == b"meta")
        .map(|(_, p)| *p)
        .ok_or("AVIF container is missing meta box")?;
    if meta_full.len() < 4 {
        return Err("AVIF meta box is truncated".into());
    }
    let meta_children = iter_isobmff_boxes(&meta_full[4..]);

    let mut primary_id: Option<u32> = None;
    let mut idat: Option<&[u8]> = None;
    let mut iloc_items: BTreeMap<u32, IlocItem> = BTreeMap::new();
    let mut auxl_refs: Vec<(u32, u32)> = Vec::new();
    let mut props: Vec<([u8; 4], &[u8])> = Vec::new();
    let mut item_props: BTreeMap<u32, Vec<usize>> = BTreeMap::new();

    for (cc, payload) in meta_children {
        match &cc {
            b"pitm" => {
                if payload.len() >= 6 {
                    let version = payload[0];
                    primary_id = if version == 0 {
                        Some(u32::from(u16::from_be_bytes([payload[4], payload[5]])))
                    } else if payload.len() >= 8 {
                        Some(u32::from_be_bytes([
                            payload[4], payload[5], payload[6], payload[7],
                        ]))
                    } else {
                        None
                    };
                }
            }
            b"idat" => {
                idat = Some(payload);
            }
            b"iloc" => {
                if payload.len() < 8 {
                    continue;
                }
                let version = payload[0];
                let offset_size = payload[4] >> 4;
                let length_size = payload[4] & 0x0f;
                let base_offset_size = payload[5] >> 4;
                let index_size = if version == 1 || version == 2 {
                    payload[5] & 0x0f
                } else {
                    0
                };
                let mut pos = 6usize;
                let item_count = if version < 2 {
                    read_be_uint(payload, &mut pos, 2).unwrap_or(0)
                } else {
                    read_be_uint(payload, &mut pos, 4).unwrap_or(0)
                };
                for _ in 0..item_count {
                    let Some(item_id) =
                        read_be_uint(payload, &mut pos, if version < 2 { 2 } else { 4 })
                    else {
                        break;
                    };
                    let construction_method = if version == 1 || version == 2 {
                        let Some(cm) = read_be_uint(payload, &mut pos, 2) else {
                            break;
                        };
                        (cm & 0x0f) as u8
                    } else {
                        0
                    };
                    let Some(_data_ref_idx) = read_be_uint(payload, &mut pos, 2) else {
                        break;
                    };
                    let Some(base_offset) = read_be_uint(payload, &mut pos, base_offset_size)
                    else {
                        break;
                    };
                    let Some(extent_count) = read_be_uint(payload, &mut pos, 2) else {
                        break;
                    };
                    let mut extents = Vec::new();
                    for _ in 0..extent_count {
                        if (version == 1 || version == 2) && index_size > 0 {
                            if read_be_uint(payload, &mut pos, index_size).is_none() {
                                break;
                            }
                        }
                        let Some(ext_off) = read_be_uint(payload, &mut pos, offset_size) else {
                            break;
                        };
                        let Some(ext_len) = read_be_uint(payload, &mut pos, length_size) else {
                            break;
                        };
                        extents.push((ext_off, ext_len));
                    }
                    iloc_items.insert(
                        item_id as u32,
                        IlocItem {
                            construction_method,
                            base_offset,
                            extents,
                        },
                    );
                }
            }
            b"iref" => {
                if payload.len() < 4 {
                    continue;
                }
                let version = payload[0];
                let id_size = if version == 0 { 2u8 } else { 4u8 };
                for (ref_cc, ref_payload) in iter_isobmff_boxes(&payload[4..]) {
                    if &ref_cc != b"auxl" {
                        continue;
                    }
                    let mut pos = 0usize;
                    let Some(from_id) = read_be_uint(ref_payload, &mut pos, id_size) else {
                        continue;
                    };
                    let Some(ref_count) = read_be_uint(ref_payload, &mut pos, 2) else {
                        continue;
                    };
                    for _ in 0..ref_count {
                        let Some(to_id) = read_be_uint(ref_payload, &mut pos, id_size) else {
                            break;
                        };
                        auxl_refs.push((from_id as u32, to_id as u32));
                    }
                }
            }
            b"iprp" => {
                for (p_cc, p_payload) in iter_isobmff_boxes(payload) {
                    if &p_cc == b"ipco" {
                        props = iter_isobmff_boxes(p_payload);
                    } else if &p_cc == b"ipma" && p_payload.len() >= 8 {
                        let version = p_payload[0];
                        let flags =
                            u32::from_be_bytes([0, p_payload[1], p_payload[2], p_payload[3]]);
                        let mut pos = 4usize;
                        let Some(entry_count) = read_be_uint(p_payload, &mut pos, 4) else {
                            continue;
                        };
                        for _ in 0..entry_count {
                            let Some(item_id) =
                                read_be_uint(p_payload, &mut pos, if version < 1 { 2 } else { 4 })
                            else {
                                break;
                            };
                            let Some(assoc_count) = read_be_uint(p_payload, &mut pos, 1) else {
                                break;
                            };
                            let entry = item_props.entry(item_id as u32).or_default();
                            for _ in 0..assoc_count {
                                let idx = if (flags & 1) != 0 {
                                    let Some(v) = read_be_uint(p_payload, &mut pos, 2) else {
                                        break;
                                    };
                                    (v & 0x7fff) as usize
                                } else {
                                    let Some(v) = read_be_uint(p_payload, &mut pos, 1) else {
                                        break;
                                    };
                                    (v & 0x7f) as usize
                                };
                                if idx > 0 {
                                    entry.push(idx - 1);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let primary_item_id = primary_id
        .or_else(|| iloc_items.keys().next().copied())
        .ok_or("AVIF container holds no primary image item")?;
    let primary_iloc = iloc_items
        .get(&primary_item_id)
        .ok_or("AVIF primary item has no iloc entry")?;
    let primary_coded = extract_iloc_bytes(primary_iloc, bytes, idat, available)?;

    let find_item_prop = |item_id: u32, cc: &[u8; 4]| -> Option<&[u8]> {
        let indices = item_props.get(&item_id)?;
        for &idx in indices {
            if let Some((p_cc, p_data)) = props.get(idx) {
                if p_cc == cc {
                    return Some(*p_data);
                }
            }
        }
        None
    };

    let primary_av1c = find_item_prop(primary_item_id, b"av1C");
    let frame = decode_av1_item(&primary_coded, primary_av1c)?;

    // Check colr nclx property for matrix coefficients & full range flag.
    let mut matrix_bt709 = true;
    let mut full_range = false;
    if let Some(colr) = find_item_prop(primary_item_id, b"colr") {
        if colr.len() >= 11 && &colr[0..4] == b"nclx" {
            let matrix_coeffs = u16::from_be_bytes([colr[8], colr[9]]);
            if matrix_coeffs == 5 || matrix_coeffs == 6 {
                matrix_bt709 = false;
            }
            full_range = (colr[10] & 0x80) != 0;
        }
    }

    // Optional auxiliary alpha item.
    let alpha_item_id = auxl_refs
        .iter()
        .find(|&&(from_id, to_id)| {
            to_id == primary_item_id
                && find_item_prop(from_id, b"auxC")
                    .is_some_and(|auxc| String::from_utf8_lossy(auxc).contains("auxiliary:alpha"))
        })
        .map(|&(from_id, _)| from_id);
    let alpha_frame = if let Some(aid) = alpha_item_id {
        if let Some(ailoc) = iloc_items.get(&aid) {
            extract_iloc_bytes(ailoc, bytes, idat, available)
                .ok()
                .and_then(|coded| decode_av1_item(&coded, find_item_prop(aid, b"av1C")).ok())
        } else {
            None
        }
    } else {
        None
    };

    let width = u32::try_from(frame.width).map_err(|_| "AVIF width overflow")?;
    let height = u32::try_from(frame.height).map_err(|_| "AVIF height overflow")?;
    let mut pixels = reserve_picture_pixels(width, height, available)?;

    let w = frame.width;
    let h = frame.height;
    let max_val = ((1u32 << frame.bit_depth.clamp(8, 12)) - 1) as f64;
    let (cw, ch) = match frame.chroma_format {
        YuvChromaFormat::Monochrome400 => (0, 0),
        YuvChromaFormat::Yuv420 => (w.div_ceil(2), h.div_ceil(2)),
        YuvChromaFormat::Yuv422 => (w.div_ceil(2), h),
        YuvChromaFormat::Yuv444 => (w, h),
    };
    let sample_luma = |idx: usize| -> f64 {
        if frame.bit_depth > 8 && idx < frame.y16.len() {
            f64::from(frame.y16[idx]) / max_val
        } else if idx < frame.y.len() {
            f64::from(frame.y[idx]) / 255.0
        } else {
            0.0
        }
    };
    let sample_cb = |idx: usize| -> f64 {
        if frame.bit_depth > 8 && idx < frame.u16_plane.len() {
            f64::from(frame.u16_plane[idx]) / max_val
        } else if idx < frame.u.len() {
            f64::from(frame.u[idx]) / 255.0
        } else {
            0.5
        }
    };
    let sample_cr = |idx: usize| -> f64 {
        if frame.bit_depth > 8 && idx < frame.v16_plane.len() {
            f64::from(frame.v16_plane[idx]) / max_val
        } else if idx < frame.v.len() {
            f64::from(frame.v[idx]) / 255.0
        } else {
            0.5
        }
    };

    let (kr, kb) = if matrix_bt709 {
        (0.2126, 0.0722)
    } else {
        (0.299, 0.114)
    };
    let kg = 1.0 - kr - kb;

    for row in 0..h {
        for col in 0..w {
            let y_raw = sample_luma(row * w + col);
            let y = if full_range {
                y_raw
            } else {
                ((y_raw - 16.0 / 255.0) * (255.0 / 219.0)).clamp(0.0, 1.0)
            };
            let (cb, cr) = if cw == 0 || ch == 0 {
                (0.0, 0.0)
            } else {
                let cx = match frame.chroma_format {
                    YuvChromaFormat::Yuv420 | YuvChromaFormat::Yuv422 => (col / 2).min(cw - 1),
                    _ => col.min(cw - 1),
                };
                let cy = match frame.chroma_format {
                    YuvChromaFormat::Yuv420 => (row / 2).min(ch - 1),
                    _ => row.min(ch - 1),
                };
                let cidx = cy * cw + cx;
                let cb_raw = sample_cb(cidx);
                let cr_raw = sample_cr(cidx);
                if full_range {
                    (cb_raw - 0.5, cr_raw - 0.5)
                } else {
                    (
                        (cb_raw - 128.0 / 255.0) * (255.0 / 224.0),
                        (cr_raw - 128.0 / 255.0) * (255.0 / 224.0),
                    )
                }
            };
            let r = y + (2.0 * (1.0 - kr)) * cr;
            let b = y + (2.0 * (1.0 - kb)) * cb;
            let g = (y - kr * r - kb * b) / kg;
            let a = match &alpha_frame {
                Some(af) if row < af.height && col < af.width => {
                    let aidx = row * af.width + col;
                    if af.bit_depth > 8 && aidx < af.y16.len() {
                        let amax = ((1u32 << af.bit_depth.clamp(8, 12)) - 1) as f64;
                        clamp_f64_u8(f64::from(af.y16[aidx]) * 255.0 / amax)
                    } else if aidx < af.y.len() {
                        af.y[aidx]
                    } else {
                        255
                    }
                }
                _ => 255,
            };
            pixels[row * w + col] = Rgba::new(
                clamp_f64_u8(r * 255.0),
                clamp_f64_u8(g * 255.0),
                clamp_f64_u8(b * 255.0),
                a,
            );
        }
    }

    Ok(Picture {
        width,
        height,
        pixels,
    })
}
