//! Menu still rendering from the menu VOB, PGC color table and PCI highlight.
use disc_library::title_set::Clut;
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

use super::{encode_rgba_png, subpicture};

fn be16(b: &[u8], at: usize) -> Result<usize, String> {
    Ok(u16::from_be_bytes(
        b.get(at..at + 2)
            .ok_or("Truncated menu data")?
            .try_into()
            .map_err(|_| "Truncated menu data")?,
    ) as usize)
}
fn be32(b: &[u8], at: usize) -> Result<usize, String> {
    Ok(u32::from_be_bytes(
        b.get(at..at + 4)
            .ok_or("Truncated menu data")?
            .try_into()
            .map_err(|_| "Truncated menu data")?,
    ) as usize)
}

fn menu_pgc(ifo: &[u8], title_set: u8, number: usize) -> Result<usize, String> {
    let table = be32(ifo, if title_set == 0 { 0xc8 } else { 0xd0 })?
        .checked_mul(2048)
        .ok_or("Menu table overflow")?;
    if table == 0 || be16(ifo, table)? == 0 {
        return Err("Disc has no menu language unit".into());
    }
    let lu = table
        .checked_add(be32(ifo, table + 12)?)
        .ok_or("Menu language offset overflow")?;
    let count = be16(ifo, lu)?;
    if number == 0 || number > count {
        return Err("Menu number is unavailable".into());
    }
    let entry = lu
        .checked_add(8 + (number - 1) * 8)
        .ok_or("Menu entry overflow")?;
    let pgc = lu
        .checked_add(be32(ifo, entry + 4)?)
        .ok_or("Menu PGC overflow")?;
    if ifo.get(pgc..pgc + 0xec).is_none() {
        return Err("Truncated menu PGC".into());
    }
    Ok(pgc)
}

fn cell_duration(bytes: &[u8]) -> Result<u64, String> {
    let decimal = |n: u8| -> Result<u64, String> {
        if n & 15 > 9 || n >> 4 > 9 {
            return Err("Invalid menu playback time".into());
        }
        Ok(u64::from(n >> 4) * 10 + u64::from(n & 15))
    };
    let seconds = decimal(bytes[0])? * 3600 + decimal(bytes[1])? * 60 + decimal(bytes[2])?;
    let frames = decimal(bytes[3] & 63)?;
    let ticks = match bytes[3] >> 6 {
        1 => frames * 3600,
        3 => frames * 3003,
        _ if frames == 0 => 0,
        _ => return Err("Invalid menu cell frame rate".into()),
    };
    Ok(seconds * 1000 + (ticks + 45) / 90)
}

fn palette(ifo: &[u8], pgc: usize) -> Result<Clut, String> {
    let mut colors = [[0; 3]; 16];
    for (index, color) in colors.iter_mut().enumerate() {
        let word = ifo
            .get(pgc + 0xa4 + index * 4..pgc + 0xa8 + index * 4)
            .ok_or("Truncated menu palette")?;
        *color = [word[1], word[3], word[2]];
    }
    Ok(Clut::new(colors))
}

fn pci(data: &[u8], millis: u64) -> Option<&[u8]> {
    let mut chosen = None;
    let clock = subpicture::first_video_pts(data)
        .unwrap_or(0)
        .saturating_add(millis.saturating_mul(90));
    for sector in data.chunks_exact(2048) {
        let mut at = 0;
        while at + 7 < sector.len() {
            if sector[at..at + 4] == [0, 0, 1, 0xbf] {
                let len = u16::from_be_bytes([sector[at + 4], sector[at + 5]]) as usize;
                let packet = sector.get(at + 7..at + 6 + len)?;
                if sector[at + 6] == 0 && packet.len() >= 0x316 {
                    let status = be16(packet, 0x60).ok()? & 3;
                    if status == 0 {
                        at += 6 + len;
                        continue;
                    }
                    let start = be32(packet, 0x62).ok()? as u64;
                    let end = be32(packet, 0x66).ok()? as u64;
                    if status == 1 && (start == 0 || (clock >= start && (end == 0 || clock <= end)))
                    {
                        chosen = Some(packet);
                    }
                }
                at += 6 + len;
            } else {
                at += 1;
            }
        }
    }
    chosen
}

pub(super) fn render(input: &Value) -> Result<Value, String> {
    menu_preview(input).map(|(result, _, _, _)| result)
}

pub(super) fn menu_preview(input: &Value) -> Result<(Value, usize, usize, Vec<u8>), String> {
    let source = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("menu_picture requires source")?;
    let output = input
        .get("output")
        .and_then(Value::as_str)
        .ok_or("menu_picture requires output")?;
    if !Path::new(output)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        return Err("Menu picture output requires a PNG path".into());
    }
    let integer = |key: &str, default| match input.get(key) {
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("Invalid menu field {key}")),
        None => Ok(default),
    };
    let title_set = integer("menu_title", 0)?;
    let title_set = u8::try_from(title_set).map_err(|_| "Invalid menu title set")?;
    let number = integer("menu_number", 1)?;
    let number = usize::try_from(number).map_err(|_| "Invalid menu number")?;
    let mut millis = integer("millis", 0)?;
    let button = integer("button", 0)?;
    let button = usize::try_from(button).map_err(|_| "Invalid menu button")?;
    let state = match input.get("state") {
        None => "selected",
        Some(state) => state.as_str().ok_or("Invalid menu state")?,
    };
    if !matches!(state, "selected" | "activated" | "plain") {
        return Err("Invalid menu state".into());
    }
    let root = Path::new(source);
    if root.is_file() {
        return Err("ISO menu source is not supported by the current DVD file reader".into());
    }
    let dir = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    let (ifo_name, vob_name) = if title_set == 0 {
        ("VIDEO_TS.IFO".to_string(), "VIDEO_TS.VOB".to_string())
    } else {
        (
            format!("VTS_{title_set:02}_0.IFO"),
            format!("VTS_{title_set:02}_0.VOB"),
        )
    };
    let ifo = fs::read(dir.join(ifo_name)).map_err(|e| e.to_string())?;
    let pgc = menu_pgc(&ifo, title_set, number)?;
    let clut = palette(&ifo, pgc)?;
    let cell_offset = be16(&ifo, pgc + 0xe8)?;
    if cell_offset == 0 {
        return Err("Menu PGC has no cell playback table".into());
    }
    let mut cell = pgc + cell_offset;
    let cells = usize::from(ifo[pgc + 3]);
    if cells == 0 {
        return Err("Menu has no playback cells".into());
    }
    for _ in 1..cells {
        let row = ifo.get(cell..cell + 24).ok_or("Truncated menu cell")?;
        let duration = cell_duration(&row[4..8])?;
        let still = u64::from(row[2]);
        if still == 255 || millis < duration + still * 1000 {
            break;
        }
        millis -= duration + still * 1000;
        cell += 24;
    }
    let first = be32(&ifo, cell + 8)?;
    let last = be32(&ifo, cell + 20)?;
    if last < first {
        return Err("Invalid menu cell sectors".into());
    }
    let mut vob = fs::File::open(dir.join(vob_name)).map_err(|e| e.to_string())?;
    let start = first as u64 * 2048;
    let end = (last as u64 + 1) * 2048;
    if end > vob.metadata().map_err(|e| e.to_string())?.len() {
        return Err("Menu cell exceeds VOB".into());
    }
    vob.seek(SeekFrom::Start(start))
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    vob.take(end - start)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 != end - start {
        return Err("Truncated menu VOB".into());
    }
    let data = bytes.as_slice();
    let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
    decoder.push(data);
    decoder.finish();
    let (rate, scale) =
        crate::media_pipeline::mpeg2::frame_rate(data).ok_or("Missing menu video clock")?;
    let mut remaining = millis.saturating_mul(u64::from(rate)) / (1000 * u64::from(scale));
    let mut current = None;
    loop {
        let mut pictures = decoder.next_pictures()?;
        if pictures.is_empty() {
            break;
        }
        if remaining < pictures.len() as u64 {
            current = Some(pictures.swap_remove(remaining as usize));
            break;
        }
        remaining -= pictures.len() as u64;
        current = pictures.pop();
    }
    let picture = current.ok_or("Menu VOB has no decoded frame")?;
    let (width, height) = (picture.width, picture.height);
    let frame = crate::media_pipeline::color::yuv420p_to_rgb24(
        &picture.y,
        &picture.cb,
        &picture.cr,
        width,
        height,
    )?;
    let mut pixels = Vec::with_capacity(width * height * 4);
    for rgb in frame.chunks_exact(3) {
        pixels.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    let origin = subpicture::first_video_pts(data).ok_or("Menu VOB has no video clock")?;
    let cues = subpicture::extract_subpictures(data, 0x20, &clut, origin)?;
    let nav = pci(data, millis);
    if state != "plain" && nav.is_none() {
        return Err("Menu VOB has no timed PCI highlight".into());
    }
    let mut buttons = 0;
    let mut color = None;
    let mut area = None;
    if let Some(nav) = nav {
        buttons = usize::from(nav[0x71]);
        if state != "plain" {
            if button >= buttons {
                return Err("Menu button is unavailable".into());
            }
            let entry = nav
                .get(0x8e + button * 18..0x8e + (button + 1) * 18)
                .ok_or("Truncated menu button")?;
            let table = usize::from(entry[0] >> 6);
            if table == 0 || table > 3 {
                return Err("Menu button has no color table".into());
            }
            let x0 = (usize::from(entry[0] & 0x3f) << 4) | usize::from(entry[1] >> 4);
            let x1 = (usize::from(entry[1] & 3) << 8) | usize::from(entry[2]);
            let y0 = (usize::from(entry[3] & 0x3f) << 4) | usize::from(entry[4] >> 4);
            let y1 = (usize::from(entry[4] & 3) << 8) | usize::from(entry[5]);
            area = Some((x0, x1, y0, y1));
            color = Some(
                &nav[0x76 + (table - 1) * 8 + if state == "activated" { 4 } else { 0 }..][..4],
            );
        }
    }
    let mut composed = 0usize;
    for (index, cue) in cues.iter().enumerate() {
        let end = if cue.picture.end_ms <= cue.picture.start_ms {
            cues.get(index + 1).map_or(u64::MAX, |next| next.start_ms)
        } else {
            cue.end_ms
        };
        if millis < cue.start_ms || millis >= end {
            continue;
        }
        for y in 0..cue.picture.height as usize {
            for x in 0..cue.picture.width as usize {
                let dx = cue.picture.x as usize + x;
                let dy = cue.picture.y as usize + y;
                if dx >= width || dy >= height {
                    continue;
                }
                let src = (y * cue.picture.width as usize + x) * 4;
                let dst = (dy * width + dx) * 4;
                let mut rgba = [0u8; 4];
                rgba.copy_from_slice(&cue.rgba[src..src + 4]);
                if let (Some((x0, x1, y0, y1)), Some(words)) = (area, color) {
                    if dx >= x0 && dx <= x1 && dy >= y0 && dy <= y1 {
                        let code =
                            usize::from(cue.picture.bitmap[y * cue.picture.width as usize + x]);
                        let colors = u16::from_be_bytes([words[0], words[1]]);
                        let opacity = u16::from_be_bytes([words[2], words[3]]);
                        let index = usize::from((colors >> (code * 4)) & 15);
                        let alpha = ((opacity >> (code * 4)) & 15) as u8;
                        rgba[..3].copy_from_slice(&clut.rgb(index)?);
                        rgba[3] = alpha * 17;
                    }
                }
                let a = u16::from(rgba[3]);
                for channel in 0..3 {
                    pixels[dst + channel] = ((u16::from(rgba[channel]) * a
                        + u16::from(pixels[dst + channel]) * (255 - a)
                        + 127)
                        / 255) as u8;
                }
                if a != 0 {
                    composed += 1;
                }
            }
        }
    }
    if state != "plain" && composed == 0 {
        return Err("No timed menu subpicture at requested time".into());
    }
    let png = encode_rgba_png(width as u32, height as u32, &pixels)?;
    let out = Path::new(output);
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|e| e.to_string())?;
    file.write_all(&png).map_err(|e| e.to_string())?;
    Ok((
        json!({"path":output,"width":width,"height":height,"buttons":buttons,"button":button,"state":state,"subpictures":cues.len()}),
        width,
        height,
        pixels,
    ))
}
