//! DVD private-stream subpicture assembly and timed picture compositing.
use crate::footage::Clip;
use disc_library::title_set::{parse_spu, Clut, SpuSubPicture};

/// Read the sixteen presentation colors from the selected DVD program chain.
pub fn program_palette(ifo: &[u8], program: usize) -> Result<Clut, String> {
    let word = |at: usize| -> Result<usize, String> {
        let bytes = ifo
            .get(at..at + 4)
            .ok_or("IFO palette table is truncated")?;
        Ok(u32::from_be_bytes(bytes.try_into().map_err(|_| "IFO word is truncated")?) as usize)
    };
    let table = word(0xcc)?
        .checked_mul(2048)
        .ok_or("IFO table offset overflow")?;
    let count = ifo
        .get(table..table + 2)
        .ok_or("IFO program table is truncated")?;
    let count = u16::from_be_bytes([count[0], count[1]]) as usize;
    if program == 0 || program > count {
        return Err("DVD program is out of range".into());
    }
    let entry = table
        .checked_add(8 + (program - 1) * 8)
        .ok_or("IFO program offset overflow")?;
    let pgc = table
        .checked_add(word(entry + 4)?)
        .ok_or("IFO program offset overflow")?;
    let bytes = ifo
        .get(pgc + 0xa4..pgc + 0xe4)
        .ok_or("IFO color table is truncated")?;
    let mut entries = [[0u8; 3]; 16];
    for (index, color) in entries.iter_mut().enumerate() {
        let word = &bytes[index * 4..index * 4 + 4];
        *color = [word[1], word[3], word[2]]; // DVD palette stores Y, Cr, Cb.
    }
    Ok(Clut::new(entries))
}

#[derive(Debug, Clone)]
pub struct TimedSubpicture {
    pub start_ms: u64,
    pub end_ms: u64,
    pub picture: SpuSubPicture,
    pub rgba: Vec<u8>,
}

fn pts(header: &[u8]) -> Option<u64> {
    if header.len() < 5 || header[0] & 1 != 1 || header[2] & 1 != 1 || header[4] & 1 != 1 {
        return None;
    }
    Some(
        (u64::from(header[0] & 0x0e) << 29)
            | (u64::from(header[1]) << 22)
            | (u64::from(header[2] & 0xfe) << 14)
            | (u64::from(header[3]) << 7)
            | u64::from(header[4] >> 1),
    )
}

pub fn first_video_pts(data: &[u8]) -> Option<u64> {
    let mut pos = 0;
    while pos + 14 < data.len() {
        if data[pos..pos + 3] != [0, 0, 1] {
            pos += 1;
            continue;
        }
        let id = data[pos + 3];
        if id == 0xba {
            pos += 14 + usize::from(data[pos + 13] & 7);
            continue;
        }
        if id == 0xb9 {
            break;
        }
        let size = u16::from_be_bytes([data[pos + 4], data[pos + 5]]) as usize;
        if size == 0 {
            pos += 4;
            continue;
        }
        let end = pos.checked_add(6)?.checked_add(size)?;
        if end > data.len() {
            break;
        }
        if (0xe0..=0xef).contains(&id) && pos + 14 <= end && data[pos + 7] & 0x80 != 0 {
            if let Some(clock) = pts(&data[pos + 9..pos + 14]) {
                return Some(clock);
            }
        }
        pos = end;
    }
    None
}

/// Assemble selected SPU units from DVD private-stream PES packets. `origin_pts`
/// is the first video presentation tick in the extracted title, in 90 kHz.
pub fn extract_subpictures(
    data: &[u8],
    substream: u8,
    clut: &Clut,
    origin_pts: u64,
) -> Result<Vec<TimedSubpicture>, String> {
    if !(0x20..=0x3f).contains(&substream) {
        return Err("Invalid DVD subpicture stream".into());
    }
    let mut pos = 0usize;
    let mut pending = Vec::new();
    let mut base_pts = 0u64;
    let mut cues = Vec::new();
    while pos + 6 <= data.len() {
        if data[pos..pos + 3] != [0, 0, 1] {
            pos += 1;
            continue;
        }
        let id = data[pos + 3];
        if id == 0xba {
            if pos + 14 > data.len() {
                break;
            }
            pos += 14 + usize::from(data[pos + 13] & 7);
            continue;
        }
        if id == 0xb9 {
            break;
        }
        let size = u16::from_be_bytes([data[pos + 4], data[pos + 5]]) as usize;
        if size == 0 {
            pos += 4;
            continue;
        }
        let end = pos
            .checked_add(6)
            .and_then(|v| v.checked_add(size))
            .ok_or("PES length overflow")?;
        if end > data.len() {
            return Err("Truncated DVD PES packet".into());
        }
        if id == 0xbd && size >= 4 {
            let body = &data[pos + 6..end];
            if body[0] & 0xc0 == 0x80 {
                let header_len = usize::from(body[2]);
                if let Some(payload) = body.get(3 + header_len..) {
                    if payload.first() == Some(&substream) {
                        let clock = if body[1] & 0x80 != 0 {
                            pts(body.get(3..8).unwrap_or(&[]))
                        } else {
                            None
                        };
                        let bytes = &payload[1..];
                        if pending.is_empty() {
                            base_pts = clock.unwrap_or(origin_pts);
                        }
                        pending.extend_from_slice(bytes);
                        loop {
                            if pending.len() < 4 {
                                break;
                            }
                            let unit_len = u16::from_be_bytes([pending[0], pending[1]]) as usize;
                            if unit_len < 4 {
                                return Err("Invalid DVD subpicture unit length".into());
                            }
                            if pending.len() < unit_len {
                                break;
                            }
                            for picture in parse_spu(&pending[..unit_len])? {
                                let offset_ticks =
                                    base_pts.wrapping_sub(origin_pts) & ((1u64 << 33) - 1);
                                let offset_ms = offset_ticks.saturating_mul(1000) / 90_000;
                                let start_ms = offset_ms.saturating_add(picture.start_ms);
                                let end_ms = offset_ms
                                    .saturating_add(picture.end_ms)
                                    .max(start_ms.saturating_add(1));
                                let rgba = picture.paint_rgba(clut)?;
                                cues.push(TimedSubpicture {
                                    start_ms,
                                    end_ms,
                                    picture,
                                    rgba,
                                });
                            }
                            pending.drain(..unit_len);
                            base_pts = clock.unwrap_or(base_pts);
                        }
                    }
                }
            }
        }
        pos = end;
    }
    if !pending.is_empty() {
        return Err("Truncated DVD subpicture unit in selected stream".into());
    }
    cues.sort_by_key(|cue| cue.start_ms);
    Ok(cues)
}

/// Blend active DVD subpictures into decoded RGB24 frames at their display times.
pub fn composite_subpictures(clip: &mut Clip, cues: &[TimedSubpicture]) -> Result<(), String> {
    let stride = clip
        .width
        .checked_mul(3)
        .ok_or("Picture dimensions overflow")?;
    let len = stride
        .checked_mul(clip.height)
        .ok_or("Picture dimensions overflow")?;
    let (num, den) = clip.fps;
    if num == 0 || den == 0 {
        return Err("Invalid picture clock".into());
    }
    for (index, frame) in clip.frames.iter_mut().enumerate() {
        if frame.len() != len {
            return Err("Invalid decoded picture size".into());
        }
        let time = (index as u128)
            .saturating_mul(u128::from(den))
            .saturating_mul(1000)
            / u128::from(num);
        for cue in cues
            .iter()
            .filter(|cue| u128::from(cue.start_ms) <= time && time < u128::from(cue.end_ms))
        {
            let width = cue.picture.width as usize;
            let height = cue.picture.height as usize;
            if cue.rgba.len()
                != width
                    .checked_mul(height)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or("Subpicture dimensions overflow")?
            {
                return Err("Invalid subpicture bitmap size".into());
            }
            for y in 0..height {
                let dest_y = cue.picture.y as usize + y;
                if dest_y >= clip.height {
                    continue;
                }
                for x in 0..width {
                    let dest_x = cue.picture.x as usize + x;
                    if dest_x >= clip.width {
                        continue;
                    }
                    let src = (y * width + x) * 4;
                    let dst = dest_y * stride + dest_x * 3;
                    let alpha = u16::from(cue.rgba[src + 3]);
                    for channel in 0..3 {
                        let foreground = u16::from(cue.rgba[src + channel]);
                        let background = u16::from(frame[dst + channel]);
                        frame[dst + channel] =
                            ((foreground * alpha + background * (255 - alpha) + 127) / 255) as u8;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn unit() -> Vec<u8> {
        let mut p = vec![
            0, 0, 0, 4, 0, 90, 0, 0, 0, 1, 2, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0,
            30, 0, 33, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
        ];
        let len = p.len() as u16;
        p[..2].copy_from_slice(&len.to_be_bytes());
        p
    }
    fn pes(id: u8, data: &[u8]) -> Vec<u8> {
        let mut packet = vec![0, 0, 1, 0xbd];
        packet.extend_from_slice(&((data.len() + 9) as u16).to_be_bytes());
        packet.extend_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1, id]);
        packet.extend_from_slice(data);
        packet
    }
    #[test]
    fn assembles_split_private_stream_unit_and_blends_only_active_frames() {
        let unit = unit();
        let mut movie = vec![0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0];
        movie.extend(pes(0x20, &unit[..16]));
        movie.extend(pes(0x21, &unit));
        movie.extend(pes(0x20, &unit[16..]));
        let mut entries = [[0, 128, 128]; 16];
        entries[2] = [255, 128, 128];
        let cues = extract_subpictures(&movie, 0x20, &Clut::new(entries), 0).unwrap();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].start_ms, 1024);
        let mut clip = Clip {
            width: 4,
            height: 2,
            fps: (125, 128),
            frames: vec![vec![10; 24]; 3],
            audio: Vec::new(),
        };
        composite_subpictures(&mut clip, &cues).unwrap();
        assert_eq!(clip.frames[0], vec![10; 24]);
        assert_ne!(clip.frames[1], vec![10; 24]);
        assert_eq!(clip.frames[2], vec![10; 24]);
    }
    #[test]
    fn selected_stream_truncation_is_local_and_clock_wrap_is_relative() {
        let colors = Clut::new([[128, 128, 128]; 16]);
        let packet = pes(0x20, &unit()[..12]);
        assert!(extract_subpictures(&packet, 0x20, &colors, 0)
            .unwrap_err()
            .contains("Truncated"));
        assert!(extract_subpictures(&packet, 0x21, &colors, 0)
            .unwrap()
            .is_empty());
        let cues =
            extract_subpictures(&pes(0x20, &unit()), 0x20, &colors, (1u64 << 33) - 90_000).unwrap();
        assert_eq!(cues[0].start_ms, 2_024);
    }
}
