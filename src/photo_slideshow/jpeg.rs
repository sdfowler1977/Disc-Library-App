//! JPEG pictures for the photo slideshow.
//!
//! A baseline sequential stream, interleaved grayscale or YCbCr, is decoded
//! one MCU at a time with the camera orientation applied as pixels enter the
//! canvas. A progressive stream is read by the product's own reader, which
//! takes every kind of stream the format defines.
use super::{Picture, R};
use crate::capture_select::{jpeg_basis, JPEG_ZIGZAG};

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> R<&'a [u8]> {
    let (part, rest) = bytes.split_at_checked(n).ok_or("Truncated JPEG")?;
    *bytes = rest;
    Ok(part)
}
fn byte(bytes: &mut &[u8]) -> R<u8> {
    Ok(take(bytes, 1)?[0])
}
fn word(bytes: &mut &[u8]) -> R<usize> {
    let v = take(bytes, 2)?;
    Ok(u16::from_be_bytes([v[0], v[1]]) as usize)
}
fn marker(bytes: &mut &[u8]) -> R<u8> {
    if byte(bytes)? != 255 {
        return Err("Missing JPEG marker".into());
    }
    loop {
        let id = byte(bytes)?;
        if id != 255 {
            return Ok(id);
        }
    }
}

fn orientation(app: &[u8]) -> Option<u16> {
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
    let offset = tiff.get(4..8)?.try_into().ok()?;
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

struct Bits<'a> {
    data: &'a [u8],
    current: u8,
    left: u8,
}
impl Bits<'_> {
    fn bit(&mut self) -> R<i32> {
        if self.left == 0 {
            self.current = byte(&mut self.data)?;
            if self.current == 255 && byte(&mut self.data)? != 0 {
                return Err("Unexpected JPEG marker inside a block".into());
            }
            self.left = 8;
        }
        self.left -= 1;
        Ok(i32::from((self.current >> self.left) & 1))
    }
    fn signed(&mut self, size: u8) -> R<i32> {
        if size == 0 {
            return Ok(0);
        }
        if size > 11 {
            return Err("Invalid JPEG coefficient size".into());
        }
        let mut n = 0;
        for _ in 0..size {
            n = n * 2 + self.bit()?;
        }
        Ok(if n < 1 << (size - 1) {
            n + 1 - (1 << size)
        } else {
            n
        })
    }
}

#[derive(Default)]
struct Codes {
    counts: [u8; 16],
    symbols: Vec<u8>,
}
impl Codes {
    fn read(&self, bits: &mut Bits) -> R<u8> {
        let (mut code, mut base) = (0, 0);
        for &n in &self.counts {
            code = (code << 1) + bits.bit()?;
            if code < i32::from(n) {
                return Ok(self.symbols[base + code as usize]);
            }
            code -= i32::from(n);
            base += n as usize;
        }
        Err("Invalid JPEG Huffman code".into())
    }
}
struct Component {
    id: u8,
    x: usize,
    y: usize,
    table: usize,
    dc: usize,
    ac: usize,
    predictor: i32,
    blocks: Vec<[f64; 64]>,
}

fn block(
    bits: &mut Bits,
    dc: &Codes,
    ac: &Codes,
    prev: &mut i32,
    q: &[u8; 64],
    basis: &[[f64; 8]; 8],
) -> R<[f64; 64]> {
    let mut coeff = [0.; 64];
    let size = dc.read(bits)?;
    *prev = prev
        .checked_add(bits.signed(size)?)
        .ok_or("JPEG predictor overflow")?;
    coeff[0] = *prev as f64 * q[0] as f64;
    let mut k = 1;
    while k < 64 {
        let symbol = ac.read(bits)?;
        if symbol == 0 {
            break;
        }
        if symbol == 0xf0 {
            k += 16;
            if k > 64 {
                return Err("Invalid JPEG zero run".into());
            }
            continue;
        }
        k += (symbol >> 4) as usize;
        if k >= 64 || !(1..=10).contains(&(symbol & 15)) {
            return Err("Invalid JPEG AC run".into());
        }
        coeff[JPEG_ZIGZAG[k]] = bits.signed(symbol & 15)? as f64 * q[k] as f64;
        k += 1;
    }
    if k == 1 {
        return Ok([coeff[0] / 8.; 64]);
    }
    let mut tmp = [0.; 64];
    let mut out = [0.; 64];
    for y in 0..8 {
        for x in 0..8 {
            for u in 0..8 {
                tmp[y * 8 + x] += coeff[y * 8 + u] * basis[u][x];
            }
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            for v in 0..8 {
                out[y * 8 + x] += tmp[v * 8 + x] * basis[v][y];
            }
        }
    }
    Ok(out)
}

/// The frame marker the stream carries.
///
/// The marker names the kind of stream: `0xc0` for a baseline picture and
/// `0xc2` for a progressive one.
fn frame_marker(data: &[u8]) -> Option<u8> {
    let mut body = data;
    if marker(&mut body).ok()? != 0xd8 {
        return None;
    }
    loop {
        let id = marker(&mut body).ok()?;
        match id {
            0xc0 | 0xc1 | 0xc2 => return Some(id),
            0xd9 | 0xda => return None,
            _ => {}
        }
        let len = word(&mut body).ok()?.checked_sub(2)?;
        take(&mut body, len).ok()?;
    }
}

/// Read one JPEG picture.
///
/// The baseline stream is read by the decoder below. A progressive stream is
/// read by the product's own reader, which takes every kind of stream the
/// format defines, so a sequence the exporter writes comes back whole.
pub(crate) fn decode(data: &[u8]) -> R<Picture> {
    match frame_marker(data) {
        Some(0xc1) | Some(0xc2) => decode_progressive(data),
        Some(0xc0) => decode_baseline(data),
        Some(_) => Err("Unsupported JPEG process. Use a baseline JPEG or PNG".into()),
        None => decode_baseline(data),
    }
}

/// Read a progressive picture with the product's own reader.
///
/// The reader does not read the camera orientation. The exporter writes no
/// orientation tag, so the pictures a sequence carries come back as they
/// went in.
fn decode_progressive(data: &[u8]) -> R<Picture> {
    let (width, height, samples) = crate::jpeg::decode_to_rgba16(data)?;
    Picture::new(width, height, samples)
}

fn decode_baseline(mut data: &[u8]) -> R<Picture> {
    if marker(&mut data)? != 0xd8 {
        return Err("Invalid JPEG start".into());
    }
    let mut tables: [Codes; 8] = std::array::from_fn(|_| Codes::default());
    let mut quant = [[0u8; 64]; 4];
    let mut channels = Vec::<Component>::new();
    let (mut w, mut h, mut restart, mut rotate) = (0, 0, 0, 1);
    loop {
        let id = marker(&mut data)?;
        let len = word(&mut data)?
            .checked_sub(2)
            .ok_or("Invalid JPEG segment length")?;
        let mut body = take(&mut data, len)?;
        match id {
            0xe1 => rotate = orientation(body).unwrap_or(rotate),
            0xdb => {
                while !body.is_empty() {
                    let idx = byte(&mut body)? as usize;
                    let q = quant
                        .get_mut(idx)
                        .ok_or("Unsupported JPEG quantization table")?;
                    q.copy_from_slice(take(&mut body, 64)?);
                }
            }
            0xc4 => {
                while !body.is_empty() {
                    let idx = byte(&mut body)?;
                    if idx & !0x13 != 0 {
                        return Err("Invalid JPEG code table".into());
                    }
                    let t = &mut tables[((idx >> 4) * 4 + (idx & 3)) as usize];
                    t.counts.copy_from_slice(take(&mut body, 16)?);
                    let n = t.counts.iter().map(|&v| v as usize).sum::<usize>();
                    if n > 256 {
                        return Err("Invalid JPEG symbol count".into());
                    }
                    t.symbols = take(&mut body, n)?.to_vec();
                }
            }
            0xdd => restart = word(&mut body)?,
            0xc0 => {
                let depth = byte(&mut body)?;
                h = word(&mut body)?;
                w = word(&mut body)?;
                let n = byte(&mut body)?;
                if !channels.is_empty() || depth != 8 || w == 0 || h == 0 || !matches!(n, 1 | 3) {
                    return Err("Expected an 8-bit grayscale or YCbCr JPEG".into());
                }
                for _ in 0..n {
                    let id = byte(&mut body)?;
                    let factors = byte(&mut body)?;
                    let (x, y) = ((factors >> 4) as usize, (factors & 15) as usize);
                    let table = byte(&mut body)? as usize;
                    if !(1..=4).contains(&x) || !(1..=4).contains(&y) || table >= 4 {
                        return Err("Invalid JPEG sampling".into());
                    }
                    channels.push(Component {
                        id,
                        x,
                        y,
                        table,
                        dc: 0,
                        ac: 0,
                        predictor: 0,
                        blocks: vec![[0.; 64]; x * y],
                    });
                }
            }
            0xda => {
                if channels.is_empty() || byte(&mut body)? as usize != channels.len() {
                    return Err("Expected one interleaved JPEG scan".into());
                }
                for c in &mut channels {
                    if byte(&mut body)? != c.id {
                        return Err("Unsupported JPEG scan order".into());
                    }
                    let pair = byte(&mut body)?;
                    if pair & !0x33 != 0 || quant[c.table].contains(&0) {
                        return Err("Invalid JPEG tables".into());
                    }
                    c.dc = (pair >> 4) as usize;
                    c.ac = 4 + (pair & 3) as usize;
                }
                if body != [0, 63, 0] {
                    return Err("Expected sequential JPEG coefficients".into());
                }
                break;
            }
            0xe0..=0xef | 0xfe => (),
            _ => return Err("Unsupported JPEG process. Use a baseline JPEG or PNG".into()),
        }
    }
    let mx = channels.iter().map(|c| c.x).max().unwrap();
    let my = channels.iter().map(|c| c.y).max().unwrap();
    // Even a flat block needs a DC code and an AC end-of-block code.
    // Reject impossible dimensions before reserving the oriented canvas.
    let units = w.div_ceil(8 * mx) * h.div_ceil(8 * my);
    let blocks = channels.iter().map(|c| c.blocks.len()).sum::<usize>();
    if (units * blocks).div_ceil(4) > data.len() {
        return Err("Truncated JPEG scan for the declared dimensions".into());
    }
    let swap = matches!(rotate, 5..=8);
    let (width, height) = if swap { (h, w) } else { (w, h) };
    let mut pixels = Vec::new();
    if w as u64 * h as u64 * 8 > crate::memory_budget::shared_policy().system_ceiling() {
        return Err("JPEG exceeds the available memory budget".into());
    }
    pixels
        .try_reserve_exact(w * h * 4)
        .map_err(|e| e.to_string())?;
    pixels.resize(w * h * 4, u16::MAX);
    let basis = jpeg_basis();
    let mut bits = Bits {
        data,
        current: 0,
        left: 0,
    };
    let mut mcu = 0;
    for y0 in (0..h).step_by(my * 8) {
        for x0 in (0..w).step_by(mx * 8) {
            if restart != 0 && mcu != 0 && mcu % restart == 0 {
                bits.left = 0;
                if marker(&mut bits.data)? != 0xd0 + ((mcu / restart - 1) % 8) as u8 {
                    return Err("Missing JPEG restart".into());
                }
                for c in &mut channels {
                    c.predictor = 0;
                }
            }
            mcu += 1;
            for c in &mut channels {
                for b in &mut c.blocks {
                    *b = block(
                        &mut bits,
                        &tables[c.dc],
                        &tables[c.ac],
                        &mut c.predictor,
                        &quant[c.table],
                        &basis,
                    )?;
                }
            }
            for y in y0..h.min(y0 + 8 * my) {
                for x in x0..w.min(x0 + 8 * mx) {
                    let sample = |i: usize| {
                        let Some(c) = channels.get(i) else {
                            return 0.;
                        };
                        let (u, v) = ((x - x0) * c.x / mx, (y - y0) * c.y / my);
                        c.blocks[v / 8 * c.x + u / 8][v % 8 * 8 + u % 8]
                    };
                    let (l, cb, cr) = (sample(0) + 128., sample(1), sample(2));
                    let tx = if matches!(rotate, 2 | 3 | 7 | 8) {
                        w - 1 - x
                    } else {
                        x
                    };
                    let ty = if matches!(rotate, 3 | 4 | 6 | 7) {
                        h - 1 - y
                    } else {
                        y
                    };
                    let pos = if swap {
                        tx * width + ty
                    } else {
                        ty * width + tx
                    };
                    let rgb = [
                        l + 1.402 * cr,
                        l - 0.344136 * cb - 0.714136 * cr,
                        l + 1.772 * cb,
                    ];
                    pixels[pos * 4..pos * 4 + 3]
                        .copy_from_slice(&rgb.map(|n| (n * 257.).round() as u16));
                }
            }
        }
    }
    if marker(&mut bits.data)? != 0xd9 {
        return Err("Missing JPEG end marker".into());
    }
    Picture::new(width as u32, height as u32, pixels)
}
