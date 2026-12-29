//! Web font containers. Reconstruct only the table representation consumed
//! by the outline reader. Offsets in reconstructed loca are always long.
use super::R;
use std::collections::BTreeMap;
type Tables = BTreeMap<[u8; 4], Vec<u8>>;

#[derive(Clone, Copy)]
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or("truncated web font")?;
        self.0 = tail;
        Ok(head)
    }
    fn byte(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn short(&mut self) -> R<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn size(&mut self) -> R<usize> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn tag(&mut self) -> R<[u8; 4]> {
        Ok(self.take(4)?.try_into().unwrap())
    }
    fn base128(&mut self) -> R<usize> {
        let mut v = 0u32;
        for i in 0..5 {
            let byte = self.byte()?;
            if (i == 0 && byte == 128) || v >> 25 != 0 {
                break;
            }
            v = (v << 7) | u32::from(byte & 127);
            if byte < 128 {
                return Ok(v as usize);
            }
        }
        Err("invalid WOFF2 table length".into())
    }
    fn small(&mut self) -> R<usize> {
        Ok(match self.byte()? {
            253 => self.short()? as usize,
            254 => 506 + self.byte()? as usize,
            255 => 253 + self.byte()? as usize,
            v => v as usize,
        })
    }
}

pub(super) fn unpack(bytes: &[u8]) -> R<Tables> {
    let mut r = Reader(bytes);
    let signature = r.tag()?;
    let flavor = r.tag()?;
    let collection = signature == *b"wOF2" && flavor == *b"ttcf";
    if !collection && flavor != [0, 1, 0, 0] && flavor != *b"true" {
        return Err("web font requires TrueType outlines".into());
    }
    if r.size()? != bytes.len() {
        return Err("web font length mismatch".into());
    }
    let count = r.short()? as usize;
    r.take(2)?;
    let limit = super::image_workspace();
    if r.size()? > limit {
        return Err("web font exceeds available workspace".into());
    }
    let mut tables = Tables::new();
    let mut total = 0usize;
    if signature == *b"wOFF" {
        r.take(24)?;
        for _ in 0..count {
            let tag = r.tag()?;
            let start = r.size()?;
            let compressed = r.size()?;
            let size = r.size()?;
            r.take(4)?;
            if compressed > size
                || size > limit - total
                || start % 4 != 0
                || start < 44 + 20 * count
            {
                return Err("invalid WOFF directory".into());
            }
            total += size;
            let data = bytes
                .get(start..start + compressed)
                .ok_or("truncated WOFF table")?;
            let body = if compressed == size {
                data.to_vec()
            } else {
                let mut buf = Vec::new();
                crate::preview_media_io::inflate_zlib_into_public(data, &mut buf, size)?;
                buf
            };
            if body.len() != size || tables.insert(tag, body).is_some() {
                return Err("invalid WOFF table".into());
            }
        }
        return Ok(tables);
    }
    let compressed = r.size()?;
    r.take(24)?;
    // The predefined tag dictionary from the WOFF2 directory.
    const TAGS:&[u8;252]=b"cmapheadhheahmtxmaxpnameOS/2postcvt fpgmglyflocaprepCFF VORGEBDTEBLCgasphdmxkernLTSHPCLTVDMXvheavmtxBASEGDEFGPOSGSUBEBSCJSTFMATHCBDTCBLCCOLRCPALSVG sbixacntavarbdatblocbslncvarfdscfeatfmtxfvargvarhstyjustlcarmortmorxopbdproptrakZapfSilfGlatGlocFeatSill";
    let mut directory = Vec::new();
    for _ in 0..count {
        let flags = r.byte()?;
        let idx = (flags & 63) as usize;
        let tag = if idx == 63 {
            r.tag()?
        } else {
            TAGS[idx * 4..idx * 4 + 4].try_into().unwrap()
        };
        let orig = r.base128()?;
        let version = flags >> 6;
        let transformed = match (&tag, version) {
            (b"glyf" | b"loca", 0) | (b"hmtx", 1) => true,
            (b"glyf" | b"loca", 3) => false,
            (b"glyf" | b"loca", _) => return Err("unknown outline transform".into()),
            (_, 0) => false,
            _ => return Err("unknown WOFF2 transform".into()),
        };
        let size = if transformed { r.base128()? } else { orig };
        if size > limit - total || (transformed && tag == *b"loca" && size != 0) {
            return Err("invalid WOFF2 table size".into());
        }
        total += size;
        directory.push((tag, size, transformed));
    }
    // Collection members index the shared directory. Resolve the first
    // TrueType face, consuming the remaining entries before the stream.
    let mut selected = vec![!collection; count];
    if collection {
        if !matches!(r.size()?, 0x10000 | 0x20000) {
            return Err("Invalid collection header".into());
        }
        let mut chosen = false;
        for _ in 0..r.small()? {
            let table_count = r.small()?;
            let member = r.tag()?;
            let select = !chosen && (member == [0, 1, 0, 0] || member == *b"true");
            for _ in 0..table_count {
                let slot = selected
                    .get_mut(r.small()?)
                    .ok_or("Invalid collection table index")?;
                if select && std::mem::replace(slot, true) {
                    return Err("Duplicate collection table".into());
                }
            }
            chosen |= select;
        }
        if !chosen {
            return Err("No TrueType face in collection".into());
        }
    }
    let stream = super::brotli::decode(r.take(compressed)?, total)?;
    if stream.len() != total {
        return Err("WOFF2 table stream length mismatch".into());
    }
    let mut data = Reader(&stream);
    for (i, &(tag, size, _)) in directory.iter().enumerate() {
        let body = data.take(size)?;
        if selected[i] && tables.insert(tag, body.to_vec()).is_some() {
            return Err("duplicate WOFF2 table".into());
        }
    }
    let transformed = |name| {
        directory
            .iter()
            .enumerate()
            .any(|(i, &(tag, _, t))| selected[i] && tag == name && t)
    };
    if transformed(*b"glyf") != transformed(*b"loca") {
        return Err("inconsistent WOFF2 loca transform".into());
    }
    if transformed(*b"glyf") {
        let (glyf, loca) = outlines(&tables[b"glyf"], limit)?;
        tables.insert(*b"glyf", glyf);
        tables.insert(*b"loca", loca);
        tables
            .get_mut(b"head")
            .and_then(|v| v.get_mut(50..52))
            .ok_or("missing head format")?
            .copy_from_slice(&1u16.to_be_bytes());
    }
    if transformed(*b"hmtx") {
        let metrics = metrics(&tables)?;
        tables.insert(*b"hmtx", metrics);
    }
    Ok(tables)
}

fn metrics(t: &Tables) -> R<Vec<u8>> {
    let get = |tag: &[u8; 4], pos| {
        t.get(tag)
            .and_then(|v| v.get(pos..))
            .map(Reader)
            .ok_or("missing metrics data")
    };
    let mut r = get(b"hmtx", 0)?;
    let flags = r.byte()?;
    if !(1..=3).contains(&flags) {
        return Err("invalid metrics flags".into());
    }
    let n = get(b"maxp", 4)?.short()? as usize;
    let m = get(b"hhea", 34)?.short()? as usize;
    if m == 0 || m > n {
        return Err("invalid metric count".into());
    }
    let advances = r.take(2 * m)?;
    let mut offsets = get(b"loca", 0)?;
    let long = get(b"head", 50)?.short()? != 0;
    let mut offset = || {
        if long {
            offsets.size()
        } else {
            Ok(2 * offsets.short()? as usize)
        }
    };
    let mut start = offset()?;
    let mut result = Vec::new();
    for i in 0..n {
        let end = offset()?;
        if i < m {
            result.extend(&advances[i * 2..i * 2 + 2]);
        }
        let bearing = if flags & (if i < m { 1 } else { 2 }) == 0 {
            r.short()?
        } else if end == start {
            0
        } else {
            get(b"glyf", start + 2)?.short()?
        };
        result.extend(bearing.to_be_bytes());
        start = end;
    }
    Ok(result)
}

// Decode the variable-width coordinate triplets in a simple glyph.
fn point(r: &mut Reader, f: u8) -> R<(i32, i32)> {
    let sign = |v: i32, bit| if f & bit == 0 { -v } else { v };
    let a = i32::from(f);
    let (x, y) = match f {
        0..=9 => return Ok((0, sign(((a & 14) << 7) + i32::from(r.byte()?), 1))),
        10..=19 => return Ok((sign((((a - 10) & 14) << 7) + i32::from(r.byte()?), 1), 0)),
        20..=83 => {
            let b = i32::from(r.byte()?);
            (
                1 + ((a - 20) & 48) + (b >> 4),
                1 + (((a - 20) & 12) << 2) + (b & 15),
            )
        }
        84..=119 => {
            let k = a - 84;
            (
                1 + (k / 12) * 256 + i32::from(r.byte()?),
                1 + ((k % 12) >> 2) * 256 + i32::from(r.byte()?),
            )
        }
        120..=123 => {
            let b = r.take(3)?;
            (
                (i32::from(b[0]) << 4) + (i32::from(b[1]) >> 4),
                ((i32::from(b[1]) & 15) << 8) + i32::from(b[2]),
            )
        }
        _ => (i32::from(r.short()?), i32::from(r.short()?)),
    };
    Ok((sign(x, 1), sign(y, 2)))
}

fn outlines(bytes: &[u8], limit: usize) -> R<(Vec<u8>, Vec<u8>)> {
    let mut h = Reader(bytes);
    if h.short()? != 0 {
        return Err("unknown WOFF2 outline version".into());
    }
    let flags = h.short()?;
    let n = h.short()? as usize;
    h.short()?;
    let mut streams = Reader(h.0.get(28..).ok_or("missing glyph streams")?);
    let mut stream = || Ok::<_, String>(Reader(streams.take(h.size()?)?));
    let (mut contours, mut points, mut codes, mut coords, mut parts, mut boxes, mut instructions) = (
        stream()?,
        stream()?,
        stream()?,
        stream()?,
        stream()?,
        stream()?,
        stream()?,
    );
    let bitmap = boxes.take(n.div_ceil(32) * 4)?;
    let overlap = if flags & 1 != 0 {
        Some(streams.take(n.div_ceil(8))?)
    } else {
        None
    };
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for i in 0..n {
        loca.extend(
            u32::try_from(glyf.len())
                .map_err(|_| "glyph offsets overflow")?
                .to_be_bytes(),
        );
        let count = contours.short()?;
        if count == 0 {
            continue;
        }
        let explicit = bitmap[i / 8] & (128 >> (i % 8)) != 0;
        let mut bbox = [i16::MAX, i16::MAX, i16::MIN, i16::MIN];
        let mut body = Vec::new();
        if count == u16::MAX {
            if !explicit {
                return Err("missing composite bounds".into());
            }
            let mut hints = false;
            loop {
                let flags = parts.short()?;
                hints |= flags & 256 != 0;
                let len = 2
                    + if flags & 1 != 0 { 4 } else { 2 }
                    + if flags & 8 != 0 {
                        2
                    } else if flags & 64 != 0 {
                        4
                    } else if flags & 128 != 0 {
                        8
                    } else {
                        0
                    };
                body.extend(flags.to_be_bytes());
                body.extend(parts.take(len)?);
                if flags & 32 == 0 {
                    break;
                }
            }
            if hints {
                let len = coords.small()?;
                body.extend((len as u16).to_be_bytes());
                body.extend(instructions.take(len)?);
            }
        } else {
            let mut num = 0;
            for _ in 0..count {
                let size = points.small()?;
                num += size;
                if size == 0 || num > 65536 {
                    return Err("invalid contour endpoint".into());
                }
                body.extend(((num - 1) as u16).to_be_bytes());
            }
            let mut x = 0i32;
            let mut y = 0i32;
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut tags = Vec::new();
            for &code in codes.take(num)? {
                let (dx, dy) = point(&mut coords, code & 127)?;
                x += dx;
                y += dy;
                let px = i16::try_from(x).map_err(|_| "glyph x overflow")?;
                let py = i16::try_from(y).map_err(|_| "glyph y overflow")?;
                bbox = [
                    bbox[0].min(px),
                    bbox[1].min(py),
                    bbox[2].max(px),
                    bbox[3].max(py),
                ];
                tags.push(1 - (code >> 7));
                xs.extend((dx as i16).to_be_bytes());
                ys.extend((dy as i16).to_be_bytes());
            }
            if overlap.is_some_and(|o| o[i / 8] & (128 >> (i % 8)) != 0) {
                tags[0] |= 64;
            }
            let len = coords.small()?;
            body.extend((len as u16).to_be_bytes());
            body.extend(instructions.take(len)?);
            body.extend(tags);
            body.extend(xs);
            body.extend(ys);
        }
        if glyf.len() + 10 + body.len() > limit {
            return Err("glyphs exceed available workspace".into());
        }
        glyf.extend(count.to_be_bytes());
        if explicit {
            glyf.extend(boxes.take(8)?);
        } else {
            for v in bbox {
                glyf.extend(v.to_be_bytes());
            }
        }
        glyf.extend(body);
    }
    loca.extend(
        u32::try_from(glyf.len())
            .map_err(|_| "glyph offsets overflow")?
            .to_be_bytes(),
    );
    Ok((glyf, loca))
}
