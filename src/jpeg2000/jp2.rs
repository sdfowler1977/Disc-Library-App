//! ISO/IEC 15444-1 Annex I JP2 file format reader and writer.
//!
//! Reads and writes `jP  `, `ftyp`, `jp2h` (`ihdr`, `bpcc`, `colr`, `cdef`,
//! `pclr`, `cmap`), and `jp2c` boxes. Never writes `xml `, `uuid`, `uinf`,
//! encoder strings, watermarks, or geodata.

use super::codestream::{
    decode_codestream_with_options, encode_codestream_with_stats, probe_codestream, ChannelRole,
    CodestreamEncodeParams, CodestreamExecStats, CodestreamInfo, ColorSpace, Component, J2kImage,
};
use super::{reserve_decode_memory, try_alloc_zeroed};

/// 12-byte JP2 signature box (`jP  ` + `\r\n\x87\n`).
pub const JP2_SIGNATURE: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// Enumerated color space codes (ISO/IEC 15444-1 Table I.10).
pub const ENUM_CS_SRGB: u32 = 16;
pub const ENUM_CS_GRAYSCALE: u32 = 17;
pub const ENUM_CS_SYCC: u32 = 18;

/// Channel definition entry from a JP2 `cdef` box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelDef {
    pub channel_index: u16,
    /// `0` = color, `1` = opacity/alpha, `2` = premultiplied opacity, `65535` = unspecified.
    pub channel_type: u16,
    /// `0` = whole image, `1..=N` = associated color channel, `65535` = unassociated.
    pub association: u16,
}

/// Parsed JP2 header (`jp2h`) metadata.
#[derive(Clone, Debug)]
pub struct Jp2HeaderInfo {
    pub width: u32,
    pub height: u32,
    pub num_components: u16,
    pub bpc: u8,
    pub bpcc: Vec<u8>,
    pub color_space: ColorSpace,
    pub channel_defs: Vec<ChannelDef>,
    pub palette: Option<PaletteInfo>,
    pub cmap: Vec<(u16, u8, u8)>,
    pub has_provenance_boxes: bool,
}

#[derive(Clone, Debug)]
pub struct PaletteInfo {
    pub num_entries: usize,
    pub bit_depths: Vec<(u8, bool)>,
    pub table: Vec<Vec<i64>>, // [entry][col]
}

/// Combined probe info for a JP2 file.
#[derive(Clone, Debug)]
pub struct Jp2ProbeInfo {
    pub jp2_header: Jp2HeaderInfo,
    pub codestream: CodestreamInfo,
}

/// Returns true if `data` starts with the 12-byte JP2 signature box.
pub fn is_jp2(data: &[u8]) -> bool {
    data.len() >= 12 && data[..12] == JP2_SIGNATURE
}

/// Returns true if `data` starts with a raw J2K codestream SOC marker (`0xFF4F`).
pub fn is_j2k_codestream(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0xFF && data[1] == 0x4F
}

/// Iterates ISO BMFF / JP2 boxes within `buf`.
pub fn parse_boxes(buf: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let lbox = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as u64;
        let tbox: [u8; 4] = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (header_len, total_len) = if lbox == 0 {
            (8usize, buf.len() - pos)
        } else if lbox == 1 {
            if pos + 16 > buf.len() {
                return Err("truncated extended-length JP2 box".into());
            }
            let xl = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]);
            if xl < 16 || (xl as usize) > buf.len() - pos {
                return Err("invalid extended JP2 box length".into());
            }
            (16usize, xl as usize)
        } else {
            let l = lbox as usize;
            if l < 8 || l > buf.len() - pos {
                return Err(format!(
                    "invalid JP2 box '{}' length {l} at offset {pos}",
                    String::from_utf8_lossy(&tbox)
                ));
            }
            (8usize, l)
        };
        out.push((tbox, &buf[pos + header_len..pos + total_len]));
        pos += total_len;
    }
    Ok(out)
}

/// Writes a standard 4-byte length JP2/ISOBMFF box (automatically switching to
/// 64-bit `xlbox` when payload exceeds `u32::MAX - 8`).
pub fn write_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    let total = 8u64 + payload.len() as u64;
    if total <= u32::MAX as u64 {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(total + 8).to_be_bytes());
    }
    out.extend_from_slice(payload);
}

/// Builds a `jp2h` superbox payload (`ihdr` + optional `bpcc` + `colr` + optional `cdef`)
/// for reuse in both JP2 files and Motion JPEG 2000 MP4/MOV `mjp2` sample entries!
pub fn build_jp2h_payload(image: &J2kImage) -> Vec<u8> {
    let mut jp2h = Vec::new();

    // 1. ihdr (14 bytes)
    let first = &image.components[0];
    let uniform_bpc = image
        .components
        .iter()
        .all(|c| c.bit_depth == first.bit_depth && c.signed == first.signed);
    let bpc = if uniform_bpc {
        ((first.bit_depth - 1) & 0x7F) | if first.signed { 0x80 } else { 0 }
    } else {
        0xFF
    };
    let mut ihdr = Vec::with_capacity(14);
    ihdr.extend_from_slice(&(image.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&(image.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(image.components.len() as u16).to_be_bytes());
    ihdr.push(bpc);
    ihdr.push(7); // Compression type = 7 (JPEG 2000)
    ihdr.push(0); // ColorSpace unknown = 0
    ihdr.push(0); // Intellectual property = 0
    write_box(&mut jp2h, b"ihdr", &ihdr);

    // 2. bpcc (if bit depths or signedness vary across components)
    if !uniform_bpc {
        let bpcc: Vec<u8> = image
            .components
            .iter()
            .map(|c| ((c.bit_depth - 1) & 0x7F) | if c.signed { 0x80 } else { 0 })
            .collect();
        write_box(&mut jp2h, b"bpcc", &bpcc);
    }

    // 3. colr
    let mut colr = Vec::new();
    match &image.color_space {
        ColorSpace::Icc(profile) if !profile.is_empty() => {
            colr.push(2); // Restricted ICC profile
            colr.push(0);
            colr.push(0);
            colr.extend_from_slice(profile);
        }
        other => {
            let enum_cs = match other {
                ColorSpace::Grayscale => ENUM_CS_GRAYSCALE,
                ColorSpace::Sycc => ENUM_CS_SYCC,
                ColorSpace::Srgb => ENUM_CS_SRGB,
                _ => {
                    let color_count = image
                        .components
                        .iter()
                        .filter(|c| matches!(c.role, ChannelRole::Color(_)))
                        .count();
                    if color_count <= 1 {
                        ENUM_CS_GRAYSCALE
                    } else {
                        ENUM_CS_SRGB
                    }
                }
            };
            colr.push(1); // Enumerated colorspace
            colr.push(0);
            colr.push(0);
            colr.extend_from_slice(&enum_cs.to_be_bytes());
        }
    }
    write_box(&mut jp2h, b"colr", &colr);

    // 4. cdef (emitted whenever alpha / premultiplied alpha exists, or whenever
    // 2-channel / 4-channel non-alpha or unspecified roles need explicit disambiguation)
    let needs_cdef = image.has_alpha()
        || matches!(image.components.len(), 2 | 4)
        || image
            .components
            .iter()
            .any(|c| matches!(c.role, ChannelRole::Unspecified));
    if needs_cdef {
        let mut cdef = Vec::with_capacity(2 + image.components.len() * 6);
        cdef.extend_from_slice(&(image.components.len() as u16).to_be_bytes());
        for (idx, comp) in image.components.iter().enumerate() {
            let (typ, asoc) = match comp.role {
                ChannelRole::Color(assoc) => (0u16, assoc),
                ChannelRole::Alpha => (1u16, 0u16),
                ChannelRole::PremultipliedAlpha => (2u16, 0u16),
                ChannelRole::Unspecified => (65535u16, 65535u16),
            };
            cdef.extend_from_slice(&(idx as u16).to_be_bytes());
            cdef.extend_from_slice(&typ.to_be_bytes());
            cdef.extend_from_slice(&asoc.to_be_bytes());
        }
        write_box(&mut jp2h, b"cdef", &cdef);
    }

    jp2h
}

/// Parses a `jp2h` superbox payload.
pub fn parse_jp2h(payload: &[u8]) -> Result<Jp2HeaderInfo, String> {
    let boxes = parse_boxes(payload)?;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut num_components = 0u16;
    let mut bpc = 0u8;
    let mut saw_ihdr = false;
    let mut bpcc = Vec::new();
    let mut color_space = ColorSpace::Unspecified;
    let mut channel_defs = Vec::new();
    let mut palette = None;
    let mut cmap = Vec::new();

    for (kind, body) in boxes {
        match &kind {
            b"ihdr" => {
                if body.len() < 14 {
                    return Err("truncated JP2 ihdr box".into());
                }
                height = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                width = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                num_components = u16::from_be_bytes([body[8], body[9]]);
                bpc = body[10];
                saw_ihdr = true;
            }
            b"bpcc" => {
                bpcc = body.to_vec();
            }
            b"colr" => {
                if body.len() >= 3 {
                    match body[0] {
                        1 if body.len() >= 7 => {
                            let ecs = u32::from_be_bytes([body[3], body[4], body[5], body[6]]);
                            color_space = match ecs {
                                ENUM_CS_SRGB => ColorSpace::Srgb,
                                ENUM_CS_GRAYSCALE => ColorSpace::Grayscale,
                                ENUM_CS_SYCC => ColorSpace::Sycc,
                                _ => ColorSpace::Unspecified,
                            };
                        }
                        2 => {
                            color_space = ColorSpace::Icc(body[3..].to_vec());
                        }
                        _ => {}
                    }
                }
            }
            b"cdef" => {
                if body.len() < 2 {
                    return Err("truncated JP2 cdef box".into());
                }
                let n = u16::from_be_bytes([body[0], body[1]]) as usize;
                let needed = n
                    .checked_mul(6)
                    .and_then(|v| v.checked_add(2))
                    .ok_or("JP2 cdef entry count overflow")?;
                if needed > body.len() {
                    return Err(format!(
                        "truncated JP2 cdef box: declared {n} entries ({needed} bytes), have {}",
                        body.len()
                    ));
                }
                channel_defs.reserve(n);
                for i in 0..n {
                    let off = 2 + i * 6;
                    channel_defs.push(ChannelDef {
                        channel_index: u16::from_be_bytes([body[off], body[off + 1]]),
                        channel_type: u16::from_be_bytes([body[off + 2], body[off + 3]]),
                        association: u16::from_be_bytes([body[off + 4], body[off + 5]]),
                    });
                }
            }
            b"pclr" => {
                if body.len() < 3 {
                    return Err("truncated JP2 pclr box".into());
                }
                let ne = u16::from_be_bytes([body[0], body[1]]) as usize;
                let npc = body[2] as usize;
                if ne == 0 || npc == 0 || body.len() < 3 + npc {
                    return Err("invalid or truncated JP2 pclr box header".into());
                }
                let mut bit_depths = Vec::with_capacity(npc);
                let mut row_bytes = 0usize;
                for i in 0..npc {
                    let b = body[3 + i];
                    let bd = (b & 0x7F) + 1;
                    if bd > 38 {
                        return Err(format!("JP2 pclr column {i} bit depth {bd} exceeds 38"));
                    }
                    let nbytes = (bd as usize).div_ceil(8);
                    row_bytes = row_bytes
                        .checked_add(nbytes)
                        .ok_or("JP2 pclr row size overflow")?;
                    bit_depths.push((bd, (b & 0x80) != 0));
                }
                let table_bytes = ne
                    .checked_mul(row_bytes)
                    .and_then(|v| v.checked_add(3 + npc))
                    .ok_or("JP2 pclr table size overflow")?;
                if table_bytes > body.len() {
                    return Err(format!(
                        "truncated JP2 pclr table: need {table_bytes} bytes, have {}",
                        body.len()
                    ));
                }
                let mem_bytes = (ne as u64)
                    .checked_mul(npc as u64)
                    .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
                    .ok_or("JP2 pclr memory accounting overflow")?;
                let _pclr_lease = reserve_decode_memory("jpeg2000.jp2_pclr", mem_bytes, false)?;
                let mut pos = 3 + npc;
                let mut table = Vec::new();
                table
                    .try_reserve_exact(ne)
                    .map_err(|e| format!("cannot allocate JP2 pclr table: {e}"))?;
                for _ in 0..ne {
                    let mut row = Vec::new();
                    row.try_reserve_exact(npc)
                        .map_err(|e| format!("cannot allocate JP2 pclr row: {e}"))?;
                    for &(bd, signed) in &bit_depths {
                        let nbytes = (bd as usize).div_ceil(8);
                        let mut v = 0u64;
                        for k in 0..nbytes {
                            v = (v << 8) | (body[pos + k] as u64);
                        }
                        pos += nbytes;
                        let sample = if signed && bd < 64 && (v & (1u64 << (bd - 1))) != 0 {
                            (v as i64) - (1i64 << bd)
                        } else {
                            v as i64
                        };
                        row.push(sample);
                    }
                    table.push(row);
                }
                palette = Some(PaletteInfo {
                    num_entries: ne,
                    bit_depths,
                    table,
                });
            }
            b"cmap" => {
                let mut pos = 0;
                while pos + 4 <= body.len() {
                    let cmp = u16::from_be_bytes([body[pos], body[pos + 1]]);
                    let mtyp = body[pos + 2];
                    let pcol = body[pos + 3];
                    cmap.push((cmp, mtyp, pcol));
                    pos += 4;
                }
            }
            _ => {}
        }
    }

    if !saw_ihdr {
        return Err("JP2 header (jp2h) missing ihdr box".into());
    }
    Ok(Jp2HeaderInfo {
        width,
        height,
        num_components,
        bpc,
        bpcc,
        color_space,
        channel_defs,
        palette,
        cmap,
        has_provenance_boxes: false,
    })
}

/// Extracts `(Option<Jp2HeaderInfo>, codestream_slice)` from a JP2 file,
/// a `jp2c` box, or a raw J2K codestream.
pub fn unwrap_jp2_or_j2k(data: &[u8]) -> Result<(Option<Jp2HeaderInfo>, &[u8]), String> {
    if is_j2k_codestream(data) {
        return Ok((None, data));
    }
    // Single `jp2c` box (as carried inside Motion JPEG 2000 MP4/MOV samples)
    if data.len() >= 8 && &data[4..8] == b"jp2c" {
        let boxes = parse_boxes(data)?;
        if let Some((_, body)) = boxes.into_iter().find(|(k, _)| k == b"jp2c") {
            return Ok((None, body));
        }
    }
    if !is_jp2(data) {
        return Err("input is neither a JP2 file nor a JPEG 2000 codestream".into());
    }
    let boxes = parse_boxes(data)?;
    let mut header: Option<Jp2HeaderInfo> = None;
    let mut codestream: Option<&[u8]> = None;
    let mut provenance = false;
    for (kind, body) in boxes {
        match &kind {
            b"jp2h" => header = Some(parse_jp2h(body)?),
            b"jp2c" => {
                if codestream.is_none() {
                    codestream = Some(body);
                }
            }
            b"xml " | b"uuid" | b"uinf" | b"url " | b"ulst" => provenance = true,
            _ => {}
        }
    }
    if let Some(ref mut h) = header {
        h.has_provenance_boxes = provenance;
    }
    let cs = codestream.ok_or("JP2 file missing jp2c codestream box")?;
    Ok((header, cs))
}

/// Encodes a `J2kImage` into a complete, clean ISO/IEC 15444-1 JP2 file,
/// returning both the JP2 bytes and measured execution statistics.
pub fn encode_jp2_with_stats(
    image: &J2kImage,
    params: &CodestreamEncodeParams,
) -> Result<(Vec<u8>, CodestreamExecStats), String> {
    let (codestream, stats) = encode_codestream_with_stats(image, params)?;
    let mut out = Vec::with_capacity(128 + codestream.len());
    out.extend_from_slice(&JP2_SIGNATURE);

    // ftyp box: brand='jp2 ', min_version=0, compat=['jp2 ']
    let mut ftyp = Vec::with_capacity(12);
    ftyp.extend_from_slice(b"jp2 ");
    ftyp.extend_from_slice(&0u32.to_be_bytes());
    ftyp.extend_from_slice(b"jp2 ");
    write_box(&mut out, b"ftyp", &ftyp);

    // jp2h superbox
    let jp2h = build_jp2h_payload(image);
    write_box(&mut out, b"jp2h", &jp2h);

    // jp2c codestream box
    write_box(&mut out, b"jp2c", &codestream);
    Ok((out, stats))
}

/// Encodes a `J2kImage` into a complete, clean ISO/IEC 15444-1 JP2 file.
/// Writes only `jP  `, `ftyp`, `jp2h` (`ihdr`, optional `bpcc`, `colr`, optional `cdef`),
/// and `jp2c`. Zero watermarks, geodata, XML, UUID, or encoder strings.
pub fn encode_jp2(image: &J2kImage, params: &CodestreamEncodeParams) -> Result<Vec<u8>, String> {
    encode_jp2_with_stats(image, params).map(|(bytes, _)| bytes)
}

/// Decodes a JP2 file, `jp2c` box, or raw J2K codestream into a `J2kImage`,
/// honoring the active runtime memory policy (or lifting software caps when `yolo` is true).
pub fn decode_jp2_or_j2k_with_options(
    data: &[u8],
    workers: usize,
    yolo: bool,
) -> Result<(J2kImage, CodestreamExecStats), String> {
    let (header, cs) = unwrap_jp2_or_j2k(data)?;
    let (mut img, stats) = decode_codestream_with_options(cs, workers, yolo)?;
    if let Some(hdr) = header {
        // Apply palette expansion if pclr + cmap present, checking total expanded memory upfront.
        if let (Some(pal), false) = (hdr.palette.as_ref(), hdr.cmap.is_empty()) {
            let mut total_expanded_samples: usize = 0;
            for &(cmp, _, _) in &hdr.cmap {
                let src = img
                    .components
                    .get(cmp as usize)
                    .ok_or("JP2 cmap references out-of-range component")?;
                total_expanded_samples = total_expanded_samples
                    .checked_add(src.samples.len())
                    .ok_or("JP2 palette expansion sample count overflow")?;
            }
            let expanded_bytes = (total_expanded_samples as u64)
                .checked_mul(std::mem::size_of::<i64>() as u64)
                .ok_or("JP2 palette expansion allocation overflow")?;
            let _expand_lease =
                reserve_decode_memory("jpeg2000.jp2_palette_expand", expanded_bytes, yolo)?;

            let mut expanded = Vec::with_capacity(hdr.cmap.len());
            for (out_idx, &(cmp, mtyp, pcol)) in hdr.cmap.iter().enumerate() {
                let src = img
                    .components
                    .get(cmp as usize)
                    .ok_or("JP2 cmap references out-of-range component")?;
                if mtyp == 0 {
                    let (mut samples, _lease) = try_alloc_zeroed::<i64>(
                        src.samples.len(),
                        "jpeg2000.jp2_cmap",
                        "JP2 direct component copy",
                        yolo,
                    )?;
                    samples.copy_from_slice(&src.samples);
                    expanded.push(Component {
                        width: src.width,
                        height: src.height,
                        bit_depth: src.bit_depth,
                        signed: src.signed,
                        xrsiz: src.xrsiz,
                        yrsiz: src.yrsiz,
                        role: src.role,
                        samples,
                    });
                } else {
                    let (bd, signed) = pal
                        .bit_depths
                        .get(pcol as usize)
                        .copied()
                        .unwrap_or((8, false));
                    let (mut samples, _lease) = try_alloc_zeroed::<i64>(
                        src.samples.len(),
                        "jpeg2000.jp2_cmap",
                        "JP2 palette expanded plane",
                        yolo,
                    )?;
                    for (dst, &idx) in samples.iter_mut().zip(src.samples.iter()) {
                        let row = pal
                            .table
                            .get((idx.max(0) as usize).min(pal.num_entries.saturating_sub(1)));
                        *dst = row
                            .and_then(|r| r.get(pcol as usize))
                            .copied()
                            .unwrap_or(0);
                    }
                    expanded.push(Component {
                        width: src.width,
                        height: src.height,
                        bit_depth: bd,
                        signed,
                        xrsiz: src.xrsiz,
                        yrsiz: src.yrsiz,
                        role: ChannelRole::Color((out_idx + 1) as u16),
                        samples,
                    });
                }
            }
            img.components = expanded;
        }

        if hdr.color_space != ColorSpace::Unspecified {
            img.color_space = hdr.color_space;
        }

        // Apply cdef channel roles.
        for cd in &hdr.channel_defs {
            if let Some(comp) = img.components.get_mut(cd.channel_index as usize) {
                comp.role = match cd.channel_type {
                    0 => ChannelRole::Color(cd.association),
                    1 => ChannelRole::Alpha,
                    2 => ChannelRole::PremultipliedAlpha,
                    _ => ChannelRole::Unspecified,
                };
            }
        }
    }
    Ok((img, stats))
}

/// Decodes a JP2 file, `jp2c` box, or raw J2K codestream into a `J2kImage`,
/// returning both the decoded image and measured execution statistics.
pub fn decode_jp2_or_j2k_with_stats(
    data: &[u8],
    workers: usize,
) -> Result<(J2kImage, CodestreamExecStats), String> {
    decode_jp2_or_j2k_with_options(data, workers, false)
}

/// Decodes a JP2 file, `jp2c` box, or raw J2K codestream into a `J2kImage`,
/// applying `colr`, `cdef`, and `pclr`/`cmap` palette expansion if present.
pub fn decode_jp2_or_j2k(data: &[u8], workers: usize) -> Result<J2kImage, String> {
    decode_jp2_or_j2k_with_stats(data, workers).map(|(img, _)| img)
}

/// Probes a JP2 file (both JP2 header boxes and underlying codestream header).
pub fn probe_jp2(data: &[u8]) -> Result<Jp2ProbeInfo, String> {
    let (hdr, cs) = unwrap_jp2_or_j2k(data)?;
    let jp2_header = hdr.ok_or("input is not a JP2 container")?;
    let codestream = probe_codestream(cs)?;
    Ok(Jp2ProbeInfo {
        jp2_header,
        codestream,
    })
}
