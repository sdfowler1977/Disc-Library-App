//! Decoding for owned legacy footage paths used by the editor.
use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;
use std::path::Path;

mod asf;
mod bink;
mod dv;
mod smacker;
pub(crate) mod hevc;

fn u16le(data: &[u8], at: usize) -> Result<u16, String> {
    Ok(u16::from_le_bytes(
        data.get(at..at + 2)
            .ok_or("Truncated AVI field")?
            .try_into()
            .map_err(|_| "Truncated AVI field")?,
    ))
}
fn u32le(data: &[u8], at: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        data.get(at..at + 4)
            .ok_or("Truncated AVI field")?
            .try_into()
            .map_err(|_| "Truncated AVI field")?,
    ))
}
fn chunks<'a>(
    data: &'a [u8],
    mut at: usize,
    end: usize,
    mut visit: impl FnMut(&[u8; 4], &'a [u8]) -> Result<(), String>,
) -> Result<(), String> {
    while at < end {
        let header = data.get(at..at + 8).ok_or("Truncated AVI chunk")?;
        let tag: &[u8; 4] = header[..4].try_into().map_err(|_| "Invalid AVI tag")?;
        let size = u32le(header, 4)? as usize;
        let start = at.checked_add(8).ok_or("AVI offset overflow")?;
        let finish = start.checked_add(size).ok_or("AVI size overflow")?;
        if finish > end {
            return Err("AVI chunk exceeds its parent".into());
        }
        visit(tag, &data[start..finish])?;
        at = finish
            .checked_add(size & 1)
            .ok_or("AVI alignment overflow")?;
    }
    if at != end {
        return Err("Invalid AVI chunk alignment".into());
    }
    Ok(())
}

#[derive(Default)]
struct Stream {
    kind: [u8; 4],
    handler: [u8; 4],
    scale: u32,
    rate: u32,
    format: Vec<u8>,
}

fn stream(data: &[u8]) -> Result<Stream, String> {
    let mut result = Stream::default();
    chunks(data, 0, data.len(), |tag, payload| {
        match tag {
            b"strh" => {
                if payload.len() < 32 {
                    return Err("Truncated AVI stream header".into());
                }
                result.kind.copy_from_slice(&payload[..4]);
                result.handler.copy_from_slice(&payload[4..8]);
                result.scale = u32le(payload, 20)?;
                result.rate = u32le(payload, 24)?;
            }
            b"strf" => result.format = payload.to_vec(),
            _ => {}
        }
        Ok(())
    })?;
    Ok(result)
}

fn frame_rgb(
    data: &[u8],
    width: usize,
    height: usize,
    depth: u16,
    top_down: bool,
) -> Result<Vec<u8>, String> {
    let pixel_bytes = usize::from(depth / 8);
    let row = width.checked_mul(pixel_bytes).ok_or("AVI row overflow")?;
    let stride = row.checked_add(3).ok_or("AVI stride overflow")? & !3;
    let needed = stride.checked_mul(height).ok_or("AVI frame overflow")?;
    if data.len() < needed {
        return Err("Truncated AVI frame".into());
    }
    let len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("AVI frame overflow")?;
    let mut rgb = vec![0; len];
    for y in 0..height {
        let source_y = if top_down { y } else { height - 1 - y };
        for x in 0..width {
            let input = source_y * stride + x * pixel_bytes;
            let output = (y * width + x) * 3;
            rgb[output..output + 3].copy_from_slice(&[
                data[input + 2],
                data[input + 1],
                data[input],
            ]);
        }
    }
    Ok(rgb)
}

fn pcm_samples(data: &[u8], format: u16, bits: u16) -> Result<Vec<f32>, String> {
    let width = usize::from(bits / 8);
    if width == 0 || data.len() % width != 0 {
        return Err("Invalid AVI PCM sample alignment".into());
    }
    data.chunks_exact(width)
        .map(|sample| match (format, bits) {
            (1, 8) => Ok((f32::from(sample[0]) - 128.0) / 128.0),
            (1, 16) => Ok(f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0),
            (1, 24) => {
                let raw = i32::from_le_bytes([
                    sample[0],
                    sample[1],
                    sample[2],
                    if sample[2] & 128 != 0 { 255 } else { 0 },
                ]);
                Ok(raw as f32 / 8_388_608.0)
            }
            (1, 32) => Ok(
                i32::from_le_bytes(sample.try_into().map_err(|_| "Invalid PCM sample")?) as f32
                    / 2_147_483_648.0,
            ),
            (3, 32) => {
                let value =
                    f32::from_le_bytes(sample.try_into().map_err(|_| "Invalid float sample")?);
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err("Nonfinite AVI audio sample".into())
                }
            }
            _ => Err(format!(
                "Unsupported AVI audio format {format}, {bits} bits"
            )),
        })
        .collect()
}

fn read_avi(path: &Path) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.get(..4) != Some(b"RIFF") || data.get(8..12) != Some(b"AVI ") {
        return Err("Not an AVI file".into());
    }
    let end = 8usize
        .checked_add(u32le(&data, 4)? as usize)
        .ok_or("AVI size overflow")?;
    if end > data.len() {
        return Err("Truncated AVI RIFF".into());
    }
    let mut streams = Vec::new();
    let mut movie = None;
    chunks(&data, 12, end, |tag, payload| {
        if tag == b"LIST" {
            let kind = payload.get(..4).ok_or("Truncated AVI list")?;
            if kind == b"hdrl" {
                chunks(payload, 4, payload.len(), |child, body| {
                    if child == b"LIST" && body.get(..4) == Some(b"strl") {
                        streams.push(stream(&body[4..])?);
                    }
                    Ok(())
                })?;
            } else if kind == b"movi" {
                movie = Some(&payload[4..]);
            }
        }
        Ok(())
    })?;
    let video_index = streams
        .iter()
        .position(|s| s.kind == *b"vids")
        .ok_or("AVI has no video stream")?;
    let video = &streams[video_index];
    let mpeg2 = matches!(&video.handler, b"MPG2" | b"mpg2" | b"MPEG");
    let digital_video = matches!(&video.handler, b"dvsd" | b"DVSD" | b"dv25" | b"DV25");
    let avc = matches!(&video.handler, b"H264" | b"h264" | b"AVC1" | b"avc1");
    if !mpeg2 && !digital_video && !avc && video.handler != [0; 4] && video.handler != *b"DIB " {
        return Err(format!(
            "Unsupported AVI video codec {}",
            String::from_utf8_lossy(&video.handler)
        ));
    }
    if video.format.len() < 40 {
        return Err("Truncated AVI bitmap header".into());
    }
    let mut width = u32le(&video.format, 4)? as usize;
    let raw_height = u32le(&video.format, 8)? as i32;
    let mut height = raw_height.unsigned_abs() as usize;
    let depth = u16le(&video.format, 14)?;
    if width == 0 || height == 0 || (!mpeg2 && !digital_video && !avc && (!matches!(depth, 24 | 32) || u32le(&video.format, 16)? != 0)) {
        return Err("Unsupported AVI bitmap format".into());
    }
    if video.scale == 0 || video.rate == 0 {
        return Err("Invalid AVI frame rate".into());
    }
    let mut audio_bytes = vec![Vec::new(); streams.len()];
    let mut audio_packets = vec![Vec::new(); streams.len()];
    let mut frames = Vec::new();
    let mut avc_decoder = if avc {
        let header_len = u32le(&video.format, 0)? as usize;
        let config = video
            .format
            .get(header_len..)
            .ok_or("AVI AVC configuration offset exceeds stream format")?;
        if config.first() == Some(&1) {
            Some(crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(config)?)
        } else {
            None
        }
    } else {
        None
    };
    let mut compressed_video = Vec::new();
    if avc && avc_decoder.is_none() {
        let header_len = u32le(&video.format, 0)? as usize;
        if let Some(extra) = video.format.get(header_len..) {
            compressed_video.extend_from_slice(extra);
        }
    }
    let movi = movie.ok_or("AVI has no movie data")?;
    chunks(movi, 0, movi.len(), |tag, payload| {
        let index = std::str::from_utf8(&tag[..2])
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if index == Some(video_index) && (if digital_video { &tag[2..] == b"dc" } else { &tag[2..] == b"db" || &tag[2..] == b"dc" }) {
            if mpeg2 || digital_video || (avc && avc_decoder.is_none()) {
                compressed_video.extend_from_slice(payload);
            } else if let Some(decoder) = avc_decoder.as_mut() {
                let picture = decoder.decode_avcc_sample(payload)?;
                if (picture.width, picture.height) != (width, height) { return Err("AVI AVC picture dimensions change".into()); }
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(&picture.y, &picture.u, &picture.v, width, height)?);
            } else { frames.push(frame_rgb(payload, width, height, depth, raw_height < 0)?); }
        }
        if &tag[2..] == b"wb" {
            if let Some(index) = index.filter(|&index| streams.get(index).is_some_and(|s| s.kind == *b"auds")) {
                audio_bytes[index].extend_from_slice(payload);
                audio_packets[index].push(payload.to_vec());
            }
        }
        Ok(())
    })?;
    if avc && avc_decoder.is_none() && !compressed_video.is_empty() {
        let mut decoder =
            crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&compressed_video)?;
        let pictures = decoder.decode_annexb_stream(&compressed_video)?;
        for picture in pictures {
            if (picture.width, picture.height) != (width, height) {
                return Err("AVI AVC picture dimensions change".into());
            }
            frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                &picture.y,
                &picture.u,
                &picture.v,
                width,
                height,
            )?);
        }
    }
    if mpeg2 {
        let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
        decoder.push(&compressed_video);
        decoder.finish();
        loop {
            let pictures = decoder.next_pictures()?;
            if pictures.is_empty() { break; }
            for picture in pictures {
                if (picture.width, picture.height) != (width, height) { return Err("AVI MPEG-2 picture dimensions change".into()); }
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(&picture.y, &picture.cb, &picture.cr, width, height)?);
            }
        }
    }
    let mut embedded_audio = Vec::new();
    if digital_video {
        let decoded = dv::decode(&compressed_video)?;
        width = decoded.width;
        height = decoded.height;
        frames = decoded.frames;
        embedded_audio = decoded.audio;
    }
    if frames.is_empty() {
        return Err("AVI contains no decodable frames".into());
    }
    let mut audio = Vec::new();
    for (index, track) in streams.iter().enumerate().filter(|(_, s)| s.kind == *b"auds") {
        if audio_bytes[index].is_empty() { continue; }
        let format = &track.format;
        if format.len() < 16 {
            return Err("Truncated AVI audio format".into());
        }
        let codec = u16le(format, 0)?;
        let channels = u16le(format, 2)? as usize;
        let rate = u32le(format, 4)?;
        let bits = u16le(format, 14)?;
        if channels == 0 || rate == 0 {
            return Err("Invalid AVI audio format".into());
        }
        let (mut sound_rate, mut sound_channels) = (rate, channels);
        let samples = match codec {
            0x00ff => {
                if format.len() >= 18 {
                    let cb_size = usize::from(u16le(format, 16)?);
                    if cb_size >= 2 {
                        let extra = format
                            .get(18..18 + cb_size)
                            .ok_or("Truncated AVI AAC configuration")?;
                        crate::media_pipeline::aac_lc::validate_aac_lc_config(extra)?;
                    }
                }
                crate::media_pipeline::aac_lc::decode_audio_with_rate(&audio_packets[index], channels, rate)?
            }
            0x0050 => {
                let decoded = crate::media_pipeline::mp2::decode_pcm(&audio_bytes[index])?;
                sound_rate = decoded.sample_rate;
                sound_channels = decoded.channels;
                decoded.samples
            }
            0x0055 => {
                let decoded =
                    disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&audio_bytes[index])?;
                sound_rate = decoded.sample_rate;
                sound_channels = decoded.channels;
                decoded.samples
            }
            0x2000 => {
                let decoded = crate::media_pipeline::ac3::decode_pcm(&audio_bytes[index])?;
                if decoded.sample_rate != rate || decoded.channels != channels { return Err("AVI AC-3 audio format disagrees with stream header".into()); }
                let count = decoded.planes.first().map_or(0, Vec::len);
                let mut pcm = Vec::with_capacity(count * channels);
                for frame in 0..count { for plane in &decoded.planes { pcm.push(f32::from(plane[frame]) / 32768.0); } }
                pcm
            }
            _ => pcm_samples(&audio_bytes[index], codec, bits)?,
        };
        if samples.len() % sound_channels != 0 {
            return Err("AVI audio channel alignment mismatch".into());
        }
        let mut sound = Soundtrack::new(sound_rate, sound_channels, samples);
        sound.name = format!("Sound {}", index + 1);
        audio.push(sound);
    }
    audio.extend(embedded_audio);
    Ok(Clip {
        width,
        height,
        fps: (video.rate, video.scale),
        frames,
        audio,
    })
}

fn read_flv(path: &Path) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.get(..3) != Some(b"FLV") || data.len() < 13 {
        return Err("Not a complete FLV file".into());
    }
    let mut at =
        u32::from_be_bytes(data[5..9].try_into().map_err(|_| "Truncated FLV header")?) as usize;
    if at.checked_add(4).is_none_or(|end| end > data.len()) {
        return Err("Truncated FLV header".into());
    }
    at += 4;
    let mut decoder = None;
    let mut frames = Vec::new();
    let mut timestamps = Vec::new();
    let mut audio = Vec::new();
    let mut sound_format = None;
    let mut aac_packets = Vec::new();
    let mut aac_config = None;
    let mut dimensions = None;
    while at < data.len() {
        let tag = data.get(at..at + 11).ok_or("Truncated FLV tag")?;
        let kind = tag[0];
        let size = (usize::from(tag[1]) << 16) | (usize::from(tag[2]) << 8) | usize::from(tag[3]);
        let stamp = (u32::from(tag[7]) << 24)
            | (u32::from(tag[4]) << 16)
            | (u32::from(tag[5]) << 8)
            | u32::from(tag[6]);
        let start = at.checked_add(11).ok_or("FLV offset overflow")?;
        let end = start.checked_add(size).ok_or("FLV size overflow")?;
        let payload = data.get(start..end).ok_or("Truncated FLV payload")?;
        if kind == 9 {
            if payload.len() < 5 || payload[0] & 15 != 7 {
                return Err("Unsupported FLV video codec".into());
            }
            match payload[1] {
                0 => {
                    decoder = Some(crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(
                        &payload[5..],
                    )?)
                }
                1 => {
                    let decoded = decoder
                        .as_mut()
                        .ok_or("FLV AVC sample precedes decoder configuration")?
                        .decode_avcc_sample(&payload[5..])?;
                    let shape = (decoded.width, decoded.height);
                    if dimensions.is_some_and(|previous| previous != shape) {
                        return Err("FLV picture dimensions change within source".into());
                    }
                    dimensions = Some(shape);
                    frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                        &decoded.y,
                        &decoded.u,
                        &decoded.v,
                        decoded.width,
                        decoded.height,
                    )?);
                    timestamps.push(stamp);
                }
                2 => {}
                _ => return Err("Unsupported FLV AVC packet type".into()),
            }
        } else if kind == 8 {
            let flags = *payload.first().ok_or("Empty FLV audio tag")?;
            let format = flags >> 4;
            if !matches!(format, 0 | 3 | 10) {
                return Err(format!("Unsupported FLV audio codec {format}"));
            }
            let bits = if flags & 2 != 0 { 16 } else { 8 };
            let channels = if flags & 1 != 0 { 2 } else { 1 };
            let rate = [5512, 11025, 22050, 44100][usize::from((flags >> 2) & 3)];
            if format == 10 {
                let payload = payload.get(1..).ok_or("Truncated FLV AAC packet")?;
                match payload.first().copied() {
                    Some(0) => aac_config = Some(payload[1..].to_vec()),
                    Some(1) => aac_packets.push(payload[1..].to_vec()),
                    _ => return Err("Invalid FLV AAC packet type".into()),
                }
                at = end.checked_add(4).ok_or("FLV tag alignment overflow")?;
                if at > data.len() {
                    return Err("Truncated FLV previous-tag size".into());
                }
                continue;
            }
            let descriptor = (format, bits, channels, rate);
            if sound_format.is_some_and(|prior| prior != descriptor) {
                return Err("FLV audio format changes within source".into());
            }
            sound_format = Some(descriptor);
            audio.extend_from_slice(&payload[1..]);
        }
        at = end.checked_add(4).ok_or("FLV tag alignment overflow")?;
        if at > data.len() {
            return Err("Truncated FLV previous-tag size".into());
        }
    }
    if frames.is_empty() {
        return Err("FLV has no decodable AVC frames".into());
    }
    let (width, height) = dimensions.ok_or("FLV has no picture geometry")?;
    let fps = if timestamps.len() > 1 {
        let elapsed = timestamps
            .last()
            .copied()
            .unwrap_or(0)
            .saturating_sub(timestamps[0]);
        if elapsed == 0 {
            return Err("FLV frame timestamps do not advance".into());
        }
        (
            u32::try_from(
                (timestamps.len() - 1)
                    .checked_mul(1000)
                    .ok_or("FLV frame rate overflow")?,
            )
            .map_err(|_| "FLV frame rate overflow")?,
            elapsed,
        )
    } else {
        (25, 1)
    };
    let audio = if !aac_packets.is_empty() {
        if sound_format.is_some() {
            return Err("FLV mixes incompatible audio tracks".into());
        }
        let config = aac_config.ok_or("FLV AAC samples lack decoder configuration")?;
        let (rate, channels) = crate::media_pipeline::aac_lc::validate_aac_lc_config(&config)?;
        let channels = usize::from(channels);
        let samples =
            crate::media_pipeline::aac_lc::decode_audio_with_rate(&aac_packets, channels, rate)?;
        Some(Soundtrack::new(rate, channels, samples))
    } else if let Some((format, bits, channels, rate)) = sound_format {
        let mut samples = pcm_samples(&audio, 1, bits)?;
        if format == 0 && bits == 16 {
            samples = audio
                .chunks_exact(2)
                .map(|chunk| f32::from(i16::from_be_bytes([chunk[0], chunk[1]])) / 32768.0)
                .collect();
        }
        if samples.len() % channels != 0 {
            return Err("FLV sound channel alignment mismatch".into());
        }
        Some(Soundtrack::new(rate, channels, samples))
    } else {
        None
    };
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio: audio.into_iter().collect(),
    })
}

fn ebml_number(data: &[u8], at: usize, id: bool) -> Result<(u64, usize), String> {
    let first = *data.get(at).ok_or("Truncated Matroska element")?;
    let width = (first.leading_zeros() as usize) + 1;
    if width > 8 || at.checked_add(width).is_none_or(|end| end > data.len()) {
        return Err("Invalid Matroska variable integer".into());
    }
    let mut value = if id {
        u64::from(first)
    } else {
        u64::from(first) & (0xffu64 >> width)
    };
    for &byte in &data[at + 1..at + width] {
        value = (value << 8) | u64::from(byte);
    }
    Ok((value, at + width))
}
fn ebml_size_opt(data: &[u8], at: usize) -> Result<(Option<u64>, usize), String> {
    let first = *data.get(at).ok_or("Truncated Matroska element")?;
    let width = (first.leading_zeros() as usize) + 1;
    if width > 8 || at.checked_add(width).is_none_or(|end| end > data.len()) {
        return Err("Invalid Matroska variable integer".into());
    }
    let mask = 0xffu64 >> width;
    let mut value = u64::from(first) & mask;
    let mut all_ones = value == mask;
    for &byte in &data[at + 1..at + width] {
        if byte != 0xFF {
            all_ones = false;
        }
        value = (value << 8) | u64::from(byte);
    }
    Ok((if all_ones { None } else { Some(value) }, at + width))
}
fn elements(
    data: &[u8],
    mut at: usize,
    end: usize,
    mut visit: impl FnMut(u64, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    while at < end {
        if data[at] == 0 {
            while at < end && data[at] == 0 {
                at += 1;
            }
            if at >= end {
                break;
            }
        }
        let (id, next) = ebml_number(data, at, true)?;
        let (size_opt, start) = ebml_size_opt(data, next)?;
        let finish = match size_opt {
            Some(size) => {
                let f = start
                    .checked_add(usize::try_from(size).map_err(|_| "Matroska element too large")?)
                    .ok_or("Matroska element overflow")?;
                if f > end {
                    return Err("Matroska element exceeds parent".into());
                }
                f
            }
            None => {
                if !matches!(id, 0x1853_8067 | 0x1F43_B675) {
                    return Err("Matroska non-streaming element has unknown size".into());
                }
                crate::media_pipeline::mkv::find_unknown_ebml_end(id as u32, data, start, end)
            }
        };
        visit(id, &data[start..finish])?;
        at = finish;
    }
    Ok(())
}
fn ebml_uint(data: &[u8]) -> Result<u64, String> {
    if data.len() > 8 {
        return Err("Matroska integer too large".into());
    }
    Ok(data
        .iter()
        .fold(0u64, |value, byte| (value << 8) | u64::from(*byte)))
}
fn block_frames(p: &[u8]) -> Result<(u64, i16, Vec<&[u8]>), String> {
    let (number, mut at) = ebml_number(p, 0, false)?;
    let header = p.get(at..at + 3).ok_or("Truncated Matroska block")?;
    let relative = i16::from_be_bytes([header[0], header[1]]);
    let mode = header[2] & 6;
    at += 3;
    if mode == 0 {
        return Ok((number, relative, vec![&p[at..]]));
    }
    let count = usize::from(*p.get(at).ok_or("Truncated Matroska lace count")?) + 1;
    if count < 2 {
        return Err("Invalid single-frame Matroska lace".into());
    }
    at += 1;
    let mut lengths = Vec::with_capacity(count);
    match mode {
        2 => {
            for _ in 0..count - 1 {
                let mut size = 0usize;
                loop {
                    let byte = *p.get(at).ok_or("Truncated Xiph lace size")?;
                    at += 1;
                    size = size
                        .checked_add(usize::from(byte))
                        .ok_or("Xiph lace size overflow")?;
                    if byte != 255 {
                        break;
                    }
                }
                lengths.push(size);
            }
        }
        4 => {
            let remaining = p.len().checked_sub(at).ok_or("Invalid fixed lace")?;
            if remaining % count != 0 {
                return Err("Fixed lace has unequal frame sizes".into());
            }
            lengths.resize(count - 1, remaining / count);
        }
        6 => {
            let (first, next) = ebml_number(p, at, false)?;
            at = next;
            let first = usize::try_from(first).map_err(|_| "EBML lace size overflow")?;
            lengths.push(first);
            let mut previous = first as i128;
            for _ in 1..count - 1 {
                let start = at;
                let (encoded, next) = ebml_number(p, at, false)?;
                at = next;
                let width = next - start;
                let bias = (1i128 << (7 * width - 1)) - 1;
                let size = previous
                    .checked_add(i128::from(encoded) - bias)
                    .ok_or("EBML lace size overflow")?;
                if size < 0 || size > usize::MAX as i128 {
                    return Err("Invalid EBML lace size".into());
                }
                lengths.push(size as usize);
                previous = size;
            }
        }
        _ => return Err("Invalid Matroska lacing mode".into()),
    }
    let used = lengths.iter().try_fold(0usize, |sum, size| {
        sum.checked_add(*size).ok_or("Matroska lace overflow")
    })?;
    let remaining = p.len().checked_sub(at).ok_or("Matroska lace overflow")?;
    if used > remaining {
        return Err("Matroska lace exceeds block".into());
    }
    lengths.push(remaining - used);
    let mut frames = Vec::with_capacity(count);
    for length in lengths {
        let end = at.checked_add(length).ok_or("Matroska lace overflow")?;
        frames.push(p.get(at..end).ok_or("Matroska lace exceeds block")?);
        at = end;
    }
    if at != p.len() {
        return Err("Matroska lace alignment mismatch".into());
    }
    Ok((number, relative, frames))
}
#[derive(Default)]
struct MkvTrack {
    number: u64,
    kind: u64,
    codec: String,
    private: Vec<u8>,
    width: usize,
    height: usize,
    channels: usize,
    rate: u32,
    output_rate: u32,
    depth: u64,
    default_duration: u64,
    codec_delay: u64,
    language: [u8; 3],
    name: String,
    default_track: bool,
}
fn mkv_track(data: &[u8]) -> Result<MkvTrack, String> {
    let mut t = MkvTrack {
        language: *b"eng",
        default_track: true,
        ..MkvTrack::default()
    };
    let mut has_bcp47 = false;
    elements(data, 0, data.len(), |id, p| {
        match id {
            0xD7 => t.number = ebml_uint(p)?,
            0x83 => t.kind = ebml_uint(p)?,
            0x88 => t.default_track = ebml_uint(p)? != 0,
            0x86 => {
                t.codec = std::str::from_utf8(p)
                    .map_err(|_| "Invalid Matroska codec name")?
                    .trim_end_matches('\0')
                    .to_string()
            }
            0x63A2 => t.private = p.to_vec(),
            0x23E383 => t.default_duration = ebml_uint(p)?,
            0x56AA => t.codec_delay = ebml_uint(p)?,
            0x22B59C => {
                if !has_bcp47 {
                    if let Ok(s) = std::str::from_utf8(p) {
                        let trimmed = s.trim_end_matches('\0').trim();
                        if !trimmed.is_empty() {
                            t.language = disc_library::audio_codecs::normalize_language_code(trimmed);
                        }
                    }
                }
            }
            0x22B59D => {
                if let Ok(s) = std::str::from_utf8(p) {
                    let trimmed = s.trim_end_matches('\0').trim();
                    if !trimmed.is_empty() {
                        t.language = disc_library::audio_codecs::normalize_language_code(trimmed);
                        has_bcp47 = true;
                    }
                }
            }
            0x536E => {
                t.name = std::str::from_utf8(p)
                    .map_err(|_| "Invalid Matroska track name")?
                    .trim_end_matches('\0')
                    .to_owned()
            }
            0xE0 => elements(p, 0, p.len(), |id, value| {
                match id {
                    0xB0 => t.width = ebml_uint(value)? as usize,
                    0xBA => t.height = ebml_uint(value)? as usize,
                    _ => {}
                }
                Ok(())
            })?,
            0xE1 => elements(p, 0, p.len(), |id, value| {
                match id {
                    0x9F => t.channels = ebml_uint(value)? as usize,
                    0x6264 => t.depth = ebml_uint(value)?,
                    0xB5 => {
                        t.rate = match value.len() {
                            4 => f32::from_be_bytes(
                                value.try_into().map_err(|_| "Invalid sampling rate")?,
                            ) as u32,
                            8 => f64::from_be_bytes(
                                value.try_into().map_err(|_| "Invalid sampling rate")?,
                            ) as u32,
                            _ => return Err("Invalid Matroska sampling rate".into()),
                        }
                    }
                    0x78B5 => {
                        t.output_rate = match value.len() {
                            4 => f32::from_be_bytes(
                                value.try_into().map_err(|_| "Invalid output sampling rate")?,
                            ) as u32,
                            8 => f64::from_be_bytes(
                                value.try_into().map_err(|_| "Invalid output sampling rate")?,
                            ) as u32,
                            _ => return Err("Invalid Matroska output sampling rate".into()),
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?,
            _ => {}
        }
        Ok(())
    })?;
    // RFC 9559 Matroska TrackEntry Audio defaults: Channels = 1, SamplingFrequency = 8000.0.
    if t.kind == 2 {
        if t.channels == 0 {
            t.channels = 1;
        }
        if t.rate == 0 {
            t.rate = 8_000;
        }
    }
    Ok(t)
}

pub(crate) fn matroska_compressed_audio(
    path: &Path,
) -> Result<Option<Vec<crate::footage::CompressedAudioTrack>>, String> {
    let data = std::fs::read(path).map_err(|error| error.to_string())?;
    let mut tracks = Vec::new();
    let mut clusters = Vec::new();
    let mut scale = 1_000_000u64;
    elements(&data, 0, data.len(), |id, payload| {
        if id == 0x18538067 {
            elements(payload, 0, payload.len(), |child, body| {
                match child {
                    0x1549A966 => elements(body, 0, body.len(), |key, value| {
                        if key == 0x2AD7B1 { scale = ebml_uint(value)?; }
                        Ok(())
                    })?,
                    0x1654AE6B => elements(body, 0, body.len(), |key, value| {
                        if key == 0xAE { tracks.push(mkv_track(value)?); }
                        Ok(())
                    })?,
                    0x1F43B675 => clusters.push(body.to_vec()),
                    _ => {}
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
    if scale == 0 { return Err("Invalid Matroska timestamp scale".into()); }
    let audio: Vec<_> = tracks.iter().filter(|track| track.kind == 2).collect();
    let video_number = tracks.iter().find(|track| track.kind == 1).map(|track| track.number)
        .ok_or("Matroska has no video track")?;
    if audio.iter().any(|track| track.codec != "A_AAC") { return Ok(None); }
    let mut output = Vec::with_capacity(audio.len());
    for track in &audio {
        if track.output_rate > 0 && track.output_rate != track.rate {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let prefix = track.private.get(..2)
            .ok_or("Matroska AAC configuration is truncated")?;
        let config = [prefix[0], prefix[1]];
        if track.private.len() > 2 {
            // The two-byte AudioSpecificConfig is followed by an optional
            // sync extension. MP4's compact configuration can retain this
            // stream only when that extension declares SBR absent.
            let extension = track.private.get(2..5)
                .ok_or("Matroska AAC extension is truncated")?;
            let header = u16::from_be_bytes([extension[0], extension[1]]);
            if header >> 5 != 0x2b7 || header & 31 != 5
                || extension[2] != 0 || track.private[5..].iter().any(|byte| *byte != 0) {
                return Err("Matroska AAC extension cannot be represented by the MP4 audio track".into());
            }
        }
        let (rate, channels) = mkv_aac_format(config)?;
        if rate != track.rate || usize::from(channels) != track.channels {
            return Err("Matroska AAC configuration differs from its track format".into());
        }
        let delay = u128::from(track.codec_delay) * u128::from(rate);
        if delay % 1_000_000_000 != 0 {
            return Err("Matroska AAC codec delay is not sample aligned".into());
        }
        output.push(crate::footage::CompressedAudioTrack {
            spec: crate::media_pipeline::mp4::AudioTrackSpec::aac(
                if track.name.is_empty() { "Sound" } else { &track.name },
                track.language, rate, channels, config),
            samples: Vec::new(),
            durations: Vec::new(),
            media_start: u64::try_from(delay / 1_000_000_000)
                .map_err(|_| "Matroska AAC codec delay exceeds track precision")?,
            video_delay_ms: 0,
        });
    }
    let mut first_time = vec![None; audio.len()];
    let mut first_video_time = None;
    for cluster in clusters {
        let mut base = 0u64;
        elements(&cluster, 0, cluster.len(), |id, payload| {
            if id == 0xE7 { base = ebml_uint(payload)?; }
            let block = if id == 0xA3 { Some(payload.to_vec()) } else if id == 0xA0 {
                let mut found = None;
                elements(payload, 0, payload.len(), |key, value| {
                    if key == 0xA1 { found = Some(value.to_vec()); }
                    Ok(())
                })?;
                found
            } else { None };
            if let Some(block) = block {
                let (number, relative, parts) = block_frames(&block)?;
                if number == video_number && first_video_time.is_none() {
                    let timestamp = i128::from(base) + i128::from(relative);
                    if timestamp < 0 { return Err("Negative Matroska picture timestamp".into()); }
                    first_video_time = Some(timestamp * i128::from(scale));
                }
                if let Some(index) = audio.iter().position(|track| track.number == number) {
                    let timestamp = i128::from(base) + i128::from(relative);
                    if timestamp < 0 { return Err("Negative Matroska AAC timestamp".into()); }
                    let timestamp_ns = timestamp * i128::from(scale);
                    let first = *first_time[index].get_or_insert(timestamp_ns);
                    let sample_count = output[index].samples.len() as i128;
                    let expected_ns = first + sample_count * 1024 * 1_000_000_000
                        / i128::from(output[index].spec.sample_rate);
                    if (timestamp_ns - expected_ns).abs() > i128::from(scale) + 1_000_000 {
                        return Err("Matroska AAC timestamps are not continuous".into());
                    }
                    for part in parts {
                        if part.is_empty() { return Err("Empty Matroska AAC access unit".into()); }
                        output[index].samples.push(part.to_vec());
                        output[index].durations.push(1024);
                    }
                }
            }
            Ok(())
        })?;
    }
    if output.iter().any(|track| track.samples.is_empty()) {
        return Err("Matroska AAC track contains no access units".into());
    }
    let video_time = first_video_time.ok_or("Matroska has no picture blocks")?;
    for (track, audio_time) in output.iter_mut().zip(first_time) {
        let audio_time = audio_time.ok_or("Matroska AAC track has no timestamp")?;
        let delay_ns = video_time - audio_time;
        if delay_ns < 0 {
            return Err("Matroska audio begins after the first picture; its offset cannot be represented".into())
        }
        track.video_delay_ms = u64::try_from((delay_ns + 500_000) / 1_000_000)
            .map_err(|_| "Matroska picture delay exceeds output precision")?;
    }
    Ok(Some(output))
}

fn mkv_aac_format(config: [u8; 2]) -> Result<(u32, u16), String> {
    if config[0] >> 3 != 2 { return Err("Matroska AAC is not low complexity audio".into()); }
    let index = usize::from(((config[0] & 7) << 1) | (config[1] >> 7));
    let rate = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000,
        22_050, 16_000, 12_000, 11_025, 8_000, 7_350]
        .get(index).copied().ok_or("Unsupported Matroska AAC sample rate")?;
    let channels = u16::from((config[1] >> 3) & 15);
    if !matches!(channels, 1 | 2 | 6) { return Err("Unsupported Matroska AAC channel layout".into()); }
    Ok((rate, channels))
}
fn append_mkv_block(
    p: &[u8],
    base: u64,
    duration: Option<u64>,
    default_frame_ticks: Option<u64>,
    video_number: u64,
    audio_numbers: &[u64],
    decoder: &mut Option<crate::media_pipeline::h264::BaselineH264Decoder>,
    frames: &mut Vec<Vec<u8>>,
    video_samples: &mut Vec<Vec<u8>>,
    samples: &mut [Vec<Vec<u8>>],
    ticks: &mut Vec<i64>,
    shape: &mut Option<(usize, usize)>,
) -> Result<(), String> {
    let (number, relative, parts) = block_frames(p)?;
    let time = i64::try_from(base)
        .map_err(|_| "Matroska timestamp overflow")?
        .checked_add(i64::from(relative))
        .ok_or("Matroska timestamp overflow")?;
    if number == video_number {
        let duration = duration.or_else(|| {
            default_frame_ticks.and_then(|ticks| ticks.checked_mul(parts.len() as u64))
        });
        if parts.len() > 1 && duration.is_none() {
            return Err("Laced video block has no frame duration".into());
        }
        for (index, body) in parts.iter().enumerate() {
            if let Some(decoder) = decoder.as_mut() {
                let frame = decoder.decode_avcc_sample(body)?;
                let dimensions = (frame.width, frame.height);
                if shape.is_some_and(|previous| previous != dimensions) {
                    return Err("Matroska picture dimensions change".into());
                }
                *shape = Some(dimensions);
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                    &frame.y, &frame.u, &frame.v, frame.width, frame.height,
                )?);
            } else {
                video_samples.push(body.to_vec());
            }
            let offset = duration
                .unwrap_or(0)
                .checked_mul(index as u64)
                .ok_or("Matroska frame duration overflow")?
                / parts.len() as u64;
            let offset = i64::try_from(offset).map_err(|_| "Matroska frame duration overflow")?;
            ticks.push(
                time.checked_add(offset)
                    .ok_or("Matroska timestamp overflow")?,
            );
        }
    } else if let Some(index) = audio_numbers.iter().position(|&n| n == number) {
        for body in parts {
            samples[index].push(body.to_vec());
        }
    }
    Ok(())
}
/// Pre-decode media footprint probed directly from container headers and
/// packet headers without allocating decoded video frames or decoded PCM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MediaFootprint {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub decoded_audio_pcm_bytes: u64,
    pub compressed_audio_bytes: u64,
    pub passthrough_aac_eligible: bool,
}

fn read_stream_vint(
    reader: &mut (impl std::io::Read + std::io::Seek),
    end: u64,
    keep_marker: bool,
) -> Result<Option<(u64, u64, bool)>, String> {
    let pos = reader.stream_position().map_err(|e| e.to_string())?;
    if pos >= end {
        return Ok(None);
    }
    let mut first = [0u8; 1];
    reader.read_exact(&mut first).map_err(|e| e.to_string())?;
    let b0 = first[0];
    if b0 == 0 {
        return Err("Invalid EBML variable integer".into());
    }
    let width = usize::try_from(b0.leading_zeros()).unwrap_or(8) + 1;
    let max_width = if keep_marker { 4 } else { 8 };
    if width > max_width || pos + (width as u64) > end {
        return Err("Truncated EBML variable integer".into());
    }
    let mut rest = [0u8; 8];
    if width > 1 {
        reader
            .read_exact(&mut rest[..width - 1])
            .map_err(|e| e.to_string())?;
    }
    let mut raw = u64::from(b0);
    for &b in &rest[..width - 1] {
        raw = (raw << 8) | u64::from(b);
    }
    let mask = if width == 8 {
        u64::MAX >> 8
    } else {
        (1u64 << (7 * width)) - 1
    };
    let val = if keep_marker { raw } else { raw & mask };
    let unknown = !keep_marker && val == mask;
    Ok(Some((val, width as u64, unknown)))
}

fn probe_mkv_block_header(
    reader: &mut (impl std::io::Read + std::io::Seek),
    block_end: u64,
) -> Result<(u64, usize, u64), String> {
    let start = reader.stream_position().map_err(|e| e.to_string())?;
    let Some((track_num, _, _)) = read_stream_vint(reader, block_end, false)? else {
        return Err("Truncated Matroska block track number".into());
    };
    let mut hdr = [0u8; 3];
    if reader.stream_position().map_err(|e| e.to_string())? + 3 > block_end {
        return Err("Truncated Matroska block header".into());
    }
    reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let lace_mode = hdr[2] & 6;
    let frame_count = if lace_mode == 0 {
        1usize
    } else {
        let mut cnt = [0u8; 1];
        if reader.stream_position().map_err(|e| e.to_string())? + 1 > block_end {
            return Err("Truncated Matroska lace header".into());
        }
        reader.read_exact(&mut cnt).map_err(|e| e.to_string())?;
        usize::from(cnt[0]) + 1
    };
    let after_hdr = reader.stream_position().map_err(|e| e.to_string())?;
    let payload_bytes = block_end.saturating_sub(after_hdr.max(start));
    Ok((track_num, frame_count, payload_bytes))
}

fn estimate_mkv_audio_pcm_bytes(
    track: &MkvTrack,
    packet_count: u64,
    raw_payload_bytes: u64,
    duration_secs: Option<f64>,
) -> u64 {
    let ch = track.channels.max(1) as u64;
    let rate = u64::from(track.rate.max(8_000));
    let by_duration = duration_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| (d * (rate as f64)).ceil() as u64)
        .unwrap_or(0)
        .saturating_mul(ch)
        .saturating_mul(4);
    let by_packets = match track.codec.as_str() {
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" => {
            let bps = ((track.depth.max(8) + 7) / 8).max(1);
            (raw_payload_bytes / bps).saturating_mul(4)
        }
        "A_PCM/FLOAT/IEEE" => {
            let bps = if track.depth == 64 { 8 } else { 4 };
            (raw_payload_bytes / bps).saturating_mul(4)
        }
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
            packet_count.saturating_mul(1024).saturating_mul(ch).saturating_mul(4)
        }
        "A_AC3" => packet_count.saturating_mul(1536).saturating_mul(ch).saturating_mul(4),
        "A_OPUS" => {
            // Opus packets carry up to 120ms, typically 20ms (960 samples @ 48 kHz).
            packet_count.saturating_mul(960).saturating_mul(ch).saturating_mul(4)
        }
        "A_FLAC" | "A_ALAC" => {
            packet_count.saturating_mul(4096).saturating_mul(ch).saturating_mul(4)
        }
        _ => packet_count.saturating_mul(1152).saturating_mul(ch).saturating_mul(4),
    };
    by_duration.max(by_packets)
}

/// Probe Matroska decoded video geometry, frame count, and audio PCM memory
/// footprint by streaming EBML headers and block headers with `Seek`, never
/// decoding video frames or loading full cluster payloads into memory.
pub(crate) fn probe_matroska_footprint(
    path: &Path,
    decode_sound: bool,
) -> Result<MediaFootprint, String> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let mut scale_ns = 1_000_000u64;
    let mut duration_ticks: Option<f64> = None;
    let mut tracks: Vec<MkvTrack> = Vec::new();
    let mut video_number = u64::MAX;
    let mut audio_numbers: Vec<u64> = Vec::new();
    let mut video_frames = 0usize;
    let mut audio_packets: Vec<u64> = Vec::new();
    let mut audio_raw_bytes: Vec<u64> = Vec::new();
    let mut tracks_indexed = false;

    while let Some((top_id, _, _)) = read_stream_vint(&mut reader, file_len, true)? {
        let Some((top_size, _, top_unknown)) = read_stream_vint(&mut reader, file_len, false)?
        else {
            break;
        };
        let top_start = reader.stream_position().map_err(|e| e.to_string())?;
        let top_end = if top_unknown {
            file_len
        } else {
            top_start.saturating_add(top_size).min(file_len)
        };
        if top_id != 0x1853_8067 {
            reader.seek(SeekFrom::Start(top_end)).map_err(|e| e.to_string())?;
            continue;
        }
        // Walk top-level Segment children without buffering Cluster payloads.
        while let Some((child_id, _, _)) = read_stream_vint(&mut reader, top_end, true)? {
            let Some((child_size, _, child_unknown)) =
                read_stream_vint(&mut reader, top_end, false)?
            else {
                break;
            };
            let child_start = reader.stream_position().map_err(|e| e.to_string())?;
            let child_end = if child_unknown {
                top_end
            } else {
                child_start.saturating_add(child_size).min(top_end)
            };
            match child_id {
                0x1549_A966 => {
                    let len = usize::try_from(child_end.saturating_sub(child_start))
                        .map_err(|_| "Matroska Info exceeds memory")?;
                    if len <= 1024 * 1024 {
                        let mut buf = vec![0u8; len];
                        reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
                        elements(&buf, 0, buf.len(), |id, value| {
                            match id {
                                0x2AD7B1 => scale_ns = ebml_uint(value)?,
                                0x4489 => {
                                    duration_ticks = match value.len() {
                                        4 => Some(f64::from(f32::from_be_bytes(
                                            value.try_into().map_err(|_| "Invalid MKV duration")?,
                                        ))),
                                        8 => Some(f64::from_be_bytes(
                                            value.try_into().map_err(|_| "Invalid MKV duration")?,
                                        )),
                                        _ => None,
                                    };
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                    } else {
                        reader.seek(SeekFrom::Start(child_end)).map_err(|e| e.to_string())?;
                    }
                }
                0x1654_AE6B => {
                    let len = usize::try_from(child_end.saturating_sub(child_start))
                        .map_err(|_| "Matroska Tracks exceeds memory")?;
                    if len <= 4 * 1024 * 1024 {
                        let mut buf = vec![0u8; len];
                        reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
                        elements(&buf, 0, buf.len(), |id, value| {
                            if id == 0xAE {
                                tracks.push(mkv_track(value)?);
                            }
                            Ok(())
                        })?;
                        if let Some(v) = tracks.iter().find(|t| t.kind == 1) {
                            video_number = v.number;
                        }
                        audio_numbers = tracks
                            .iter()
                            .filter(|t| t.kind == 2)
                            .map(|t| t.number)
                            .collect();
                        audio_packets.resize(audio_numbers.len(), 0);
                        audio_raw_bytes.resize(audio_numbers.len(), 0);
                        tracks_indexed = true;
                    } else {
                        reader.seek(SeekFrom::Start(child_end)).map_err(|e| e.to_string())?;
                    }
                }
                0x1F43_B675 => {
                    // Stream Cluster children, reading only block headers and seeking past payloads.
                    while let Some((sub_id, _, _)) = read_stream_vint(&mut reader, child_end, true)? {
                        // Unknown-size Cluster ends at the next top-level Segment child ID.
                        if child_unknown
                            && matches!(
                                sub_id,
                                0x1F43_B675
                                    | 0x1C53_BB6B
                                    | 0x1043_A770
                                    | 0x1254_C367
                                    | 0x1941_A469
                                    | 0x114D_9B74
                                    | 0x1549_A966
                                    | 0x1654_AE6B
                            )
                        {
                            // Step back before this top-level ID so the outer loop sees it.
                            let id_len = if sub_id > 0xFF_FFFF {
                                4
                            } else if sub_id > 0xFFFF {
                                3
                            } else if sub_id > 0xFF {
                                2
                            } else {
                                1
                            };
                            let cur = reader.stream_position().map_err(|e| e.to_string())?;
                            reader
                                .seek(SeekFrom::Start(cur.saturating_sub(id_len)))
                                .map_err(|e| e.to_string())?;
                            break;
                        }
                        let Some((sub_size, _, sub_unknown)) =
                            read_stream_vint(&mut reader, child_end, false)?
                        else {
                            break;
                        };
                        let sub_start = reader.stream_position().map_err(|e| e.to_string())?;
                        let sub_end = if sub_unknown {
                            child_end
                        } else {
                            sub_start.saturating_add(sub_size).min(child_end)
                        };
                        if sub_id == 0xA3 {
                            if let Ok((track_num, count, payload_bytes)) =
                                probe_mkv_block_header(&mut reader, sub_end)
                            {
                                if track_num == video_number {
                                    video_frames = video_frames.saturating_add(count);
                                } else if let Some(aidx) =
                                    audio_numbers.iter().position(|&n| n == track_num)
                                {
                                    audio_packets[aidx] =
                                        audio_packets[aidx].saturating_add(count as u64);
                                    audio_raw_bytes[aidx] =
                                        audio_raw_bytes[aidx].saturating_add(payload_bytes);
                                }
                            }
                            reader.seek(SeekFrom::Start(sub_end)).map_err(|e| e.to_string())?;
                        } else if sub_id == 0xA0 {
                            while let Some((bg_id, _, _)) =
                                read_stream_vint(&mut reader, sub_end, true)?
                            {
                                let Some((bg_size, _, bg_unknown)) =
                                    read_stream_vint(&mut reader, sub_end, false)?
                                else {
                                    break;
                                };
                                let bg_start =
                                    reader.stream_position().map_err(|e| e.to_string())?;
                                let bg_end = if bg_unknown {
                                    sub_end
                                } else {
                                    bg_start.saturating_add(bg_size).min(sub_end)
                                };
                                if bg_id == 0xA1 {
                                    if let Ok((track_num, count, payload_bytes)) =
                                        probe_mkv_block_header(&mut reader, bg_end)
                                    {
                                        if track_num == video_number {
                                            video_frames = video_frames.saturating_add(count);
                                        } else if let Some(aidx) =
                                            audio_numbers.iter().position(|&n| n == track_num)
                                        {
                                            audio_packets[aidx] =
                                                audio_packets[aidx].saturating_add(count as u64);
                                            audio_raw_bytes[aidx] =
                                                audio_raw_bytes[aidx].saturating_add(payload_bytes);
                                        }
                                    }
                                }
                                reader.seek(SeekFrom::Start(bg_end)).map_err(|e| e.to_string())?;
                            }
                        } else {
                            reader.seek(SeekFrom::Start(sub_end)).map_err(|e| e.to_string())?;
                        }
                    }
                }
                _ => {
                    reader.seek(SeekFrom::Start(child_end)).map_err(|e| e.to_string())?;
                }
            }
        }
        break;
    }

    if !tracks_indexed {
        return Err("Matroska has no track header".into());
    }
    let video = tracks
        .iter()
        .find(|t| t.kind == 1)
        .ok_or("Matroska has no video track")?;
    let mut width = u32::try_from(video.width).unwrap_or(0);
    let mut height = u32::try_from(video.height).unwrap_or(0);
    if (width == 0 || height == 0) && video.codec == "V_MPEGH/ISO/HEVC" && !video.private.is_empty()
    {
        if let Ok(cfg) = crate::hevc_av1::parse_hvcc(&video.private) {
            for arr in &cfg.arrays {
                if arr.unit_type == crate::hevc_av1::SEQUENCE_PARAMETER_SET {
                    if let Some(sps) = arr.units.first() {
                        if let Ok((w, h)) = hevc::probe_sps_dimensions(sps) {
                            width = w as u32;
                            height = h as u32;
                        }
                    }
                }
            }
        }
    }
    if width == 0 || height == 0 {
        return Err("Matroska video track has no picture dimensions".into());
    }
    let duration_secs = duration_ticks
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| d * (scale_ns as f64) / 1_000_000_000.0);
    if video_frames == 0 {
        if let Some(dur) = duration_secs {
            if video.default_duration > 0 {
                video_frames =
                    ((dur * 1_000_000_000.0) / (video.default_duration as f64)).round().max(1.0)
                        as usize;
            }
        }
    }
    if video_frames == 0 {
        return Err("Matroska contains no video frames".into());
    }

    let audio_tracks: Vec<&MkvTrack> = tracks.iter().filter(|t| t.kind == 2).collect();
    let passthrough_aac_eligible = !audio_tracks.is_empty()
        && audio_tracks
            .iter()
            .all(|t| t.codec == "A_AAC" && t.codec_delay == 0 && t.private.len() >= 2);
    let compressed_audio_bytes = audio_raw_bytes
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let decoded_audio_pcm_bytes = if decode_sound || !passthrough_aac_eligible {
        audio_tracks
            .iter()
            .enumerate()
            .fold(0u64, |acc, (idx, track)| {
                let pkts = audio_packets.get(idx).copied().unwrap_or(0);
                let raw = audio_raw_bytes.get(idx).copied().unwrap_or(0);
                acc.saturating_add(estimate_mkv_audio_pcm_bytes(
                    track,
                    pkts,
                    raw,
                    duration_secs,
                ))
            })
    } else {
        0
    };

    Ok(MediaFootprint {
        width,
        height,
        frames: video_frames,
        decoded_audio_pcm_bytes,
        compressed_audio_bytes,
        passthrough_aac_eligible,
    })
}

/// Probe AVI decoded geometry, frame count, and audio PCM footprint from the
/// RIFF `hdrl` header without reading `movi` frame payloads into memory.
pub(crate) fn probe_avi_footprint(path: &Path) -> Result<MediaFootprint, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut riff = [0u8; 12];
    file.read_exact(&mut riff).map_err(|e| e.to_string())?;
    if &riff[..4] != b"RIFF" || &riff[8..12] != b"AVI " {
        return Err("Not an AVI file".into());
    }
    let riff_end = 8u64
        .saturating_add(u64::from(u32::from_le_bytes([
            riff[4], riff[5], riff[6], riff[7],
        ])))
        .min(file_len);

    let mut width = 0u32;
    let mut height = 0u32;
    let mut frames = 0usize;
    let mut video_duration_secs = 0.0f64;
    let mut decoded_audio_pcm_bytes = 0u64;

    let mut pos = 12u64;
    while pos + 8 <= riff_end {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut hdr = [0u8; 8];
        file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let tag = &hdr[..4];
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(size).min(riff_end);
        if tag == b"LIST" && size >= 4 {
            let mut list_kind = [0u8; 4];
            file.read_exact(&mut list_kind).map_err(|e| e.to_string())?;
            if &list_kind == b"hdrl" && size <= 2 * 1024 * 1024 {
                let mut buf = vec![0u8; (payload_end - payload_start - 4) as usize];
                file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                let mut audio_tracks: Vec<(u32, u16, u64)> = Vec::new();
                chunks(&buf, 0, buf.len(), |child, body| {
                    if child == b"avih" && body.len() >= 40 {
                        let total = u32le(body, 16)? as usize;
                        let w = u32le(body, 32)?;
                        let h = u32le(body, 36)?;
                        if frames == 0 {
                            frames = total;
                        }
                        if width == 0 {
                            width = w;
                        }
                        if height == 0 {
                            height = h;
                        }
                    } else if child == b"LIST" && body.get(..4) == Some(b"strl") {
                        let st = stream(&body[4..])?;
                        if st.kind == *b"vids" {
                            if st.format.len() >= 12 {
                                width = u32le(&st.format, 4)?;
                                height = (u32le(&st.format, 8)? as i32).unsigned_abs();
                            }
                            if st.scale > 0 && st.rate > 0 && frames > 0 {
                                video_duration_secs =
                                    (frames as f64) * (st.scale as f64) / (st.rate as f64);
                            }
                        } else if st.kind == *b"auds" && st.format.len() >= 16 {
                            let ch = u16le(&st.format, 2)?.max(1);
                            let rate = u32le(&st.format, 4)?.max(8_000);
                            let scale = u64::from(st.scale.max(1));
                            audio_tracks.push((rate, ch, scale));
                        }
                    }
                    Ok(())
                })?;
                if video_duration_secs > 0.0 {
                    for (rate, ch, _) in audio_tracks {
                        decoded_audio_pcm_bytes = decoded_audio_pcm_bytes.saturating_add(
                            ((video_duration_secs * f64::from(rate)).ceil() as u64)
                                .saturating_mul(u64::from(ch))
                                .saturating_mul(4),
                        );
                    }
                }
                break;
            }
        }
        pos = payload_end.saturating_add(size & 1);
    }

    if width == 0 || height == 0 || frames == 0 {
        return Err("AVI header carries no picture geometry or frame count".into());
    }
    Ok(MediaFootprint {
        width,
        height,
        frames,
        decoded_audio_pcm_bytes,
        compressed_audio_bytes: 0,
        passthrough_aac_eligible: false,
    })
}

fn read_matroska(path: &Path) -> Result<Clip, String> {
    read_matroska_inner(path, true, true, true)
}

pub(crate) fn read_matroska_picture_only(path: &Path) -> Result<Clip, String> {
    read_matroska_inner_precision(path, true, false, false).map(|p| p.clip)
}

pub(crate) fn read_matroska_for_edit(path: &Path, decode_sound: bool) -> Result<Clip, String> {
    read_matroska_inner_precision(path, true, decode_sound, false).map(|p| p.clip)
}

pub(crate) fn read_matroska_for_edit_precision(
    path: &Path,
    decode_sound: bool,
) -> Result<crate::footage::PrecisionClip, String> {
    read_matroska_inner_precision(path, true, decode_sound, false)
}

pub(crate) fn read_matroska_audio_only(path: &Path) -> Result<Vec<Soundtrack>, String> {
    Ok(read_matroska_inner_precision(path, false, true, true)?.clip.audio)
}

fn read_matroska_inner(
    path: &Path,
    decode_video: bool,
    decode_sound: bool,
    playback_order: bool,
) -> Result<Clip, String> {
    read_matroska_inner_precision(path, decode_video, decode_sound, playback_order).map(|p| p.clip)
}

fn read_matroska_inner_precision(
    path: &Path,
    decode_video: bool,
    decode_sound: bool,
    playback_order: bool,
) -> Result<crate::footage::PrecisionClip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut tracks = Vec::new();
    let mut clusters = Vec::new();
    let mut scale = 1_000_000u64;
    elements(&data, 0, data.len(), |id, p| {
        if id == 0x18538067 {
            elements(p, 0, p.len(), |child, body| {
                match child {
                    0x1549A966 => elements(body, 0, body.len(), |id, value| {
                        if id == 0x2AD7B1 {
                            scale = ebml_uint(value)?;
                        }
                        Ok(())
                    })?,
                    0x1654AE6B => elements(body, 0, body.len(), |id, value| {
                        if id == 0xAE {
                            tracks.push(mkv_track(value)?);
                        }
                        Ok(())
                    })?,
                    0x1F43B675 => clusters.push(body.to_vec()),
                    _ => {}
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
    let video = if decode_video {
        tracks.iter().find(|t| t.kind == 1)
    } else {
        None
    };
    let mut audio: Vec<_> = tracks.iter().filter(|t| t.kind == 2).collect();
    if video.is_none() && (!decode_sound || audio.is_empty()) {
        return Err(if decode_video {
            "Matroska has no video track".into()
        } else {
            "Matroska has no audio track".into()
        });
    }
    if let Some(video) = video {
        if !matches!(
            video.codec.as_str(),
            "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC" | "V_PRORES" | "V_UNCOMPRESSED"
        ) {
            return Err(format!("Unsupported Matroska video codec {}", video.codec));
        }
    }
    let mut decoder = match video {
        Some(v) if v.codec == "V_MPEG4/ISO/AVC" => Some(
            crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&v.private)?,
        ),
        _ => None,
    };
    if playback_order {
        audio.sort_by_key(|track| {
            (!track.language.eq_ignore_ascii_case(b"eng"), !track.default_track)
        });
    }
    if decode_sound {
        for track in &audio {
            match track.codec.as_str() {
                "A_PCM/FLOAT/IEEE"
                | "A_PCM/INT/LIT"
                | "A_PCM/INT/BIG"
                | "A_AC3"
                | "A_FLAC"
                | "A_OPUS"
                | "A_VORBIS"
                | "A_ALAC"
                | "A_MPEG/L3"
                | "A_MPEG/L2"
                | "A_MPEG/L1" => {}
                "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                    if track.output_rate > 0 && track.output_rate != track.rate {
                        return Err("Only AAC-LC audio is decodable".into());
                    }
                    if !track.private.is_empty() {
                        let (asc_rate, asc_channels) =
                            crate::media_pipeline::aac_lc::validate_aac_lc_config(&track.private)?;
                        if asc_rate != track.rate
                            || (asc_channels != 0 && usize::from(asc_channels) != track.channels)
                        {
                            return Err("Only AAC-LC audio is decodable".into());
                        }
                    }
                }
                s if s.starts_with("A_AAC/") => {
                    return Err("Only AAC-LC audio is decodable".into());
                }
                _ => {
                    return Err(format!("Unsupported Matroska audio codec {}", track.codec));
                }
            }
        }
    }
    let mut frames = Vec::new();
    let mut video_samples = Vec::new();
    let audio_numbers: Vec<_> = audio.iter().map(|t| t.number).collect();
    let mut samples = vec![Vec::new(); audio.len()];
    let mut ticks = Vec::new();
    let mut shape = None;
    let video_number = video.map_or(u64::MAX, |v| v.number);
    let default_frame_ticks = video
        .and_then(|v| (v.default_duration > 0 && scale > 0).then(|| v.default_duration / scale))
        .filter(|v| *v > 0);
    for cluster in clusters {
        let mut base = 0u64;
        elements(&cluster, 0, cluster.len(), |id, p| {
            if id == 0xE7 {
                base = ebml_uint(p)?;
            }
            if id == 0xA3 {
                append_mkv_block(
                    p,
                    base,
                    None,
                    default_frame_ticks,
                    video_number,
                    &audio_numbers,
                    &mut decoder,
                    &mut frames,
                    &mut video_samples,
                    &mut samples,
                    &mut ticks,
                    &mut shape,
                )?;
            } else if id == 0xA0 {
                let mut block = None;
                let mut duration = None;
                elements(p, 0, p.len(), |child, body| {
                    match child {
                        0xA1 => {
                            if block.replace(body.to_vec()).is_some() {
                                return Err("BlockGroup contains multiple Blocks".into());
                            }
                        }
                        0x9B => duration = Some(ebml_uint(body)?),
                        _ => {}
                    }
                    Ok(())
                })?;
                let block = block.ok_or("BlockGroup has no Block")?;
                append_mkv_block(
                    &block,
                    base,
                    duration,
                    default_frame_ticks,
                    video_number,
                    &audio_numbers,
                    &mut decoder,
                    &mut frames,
                    &mut video_samples,
                    &mut samples,
                    &mut ticks,
                    &mut shape,
                )?;
            }
            Ok(())
        })?;
    }
    let (width, height, fps, frames_10bit, source_bit_depth) = if let Some(video) = video {
        let mut native_10bit: Option<Vec<disc_library::media_pipeline::mezzanine::Yuv422p10Frame>> =
            None;
        let mut bit_depth = 8u8;
        if decoder.is_none() {
            match video.codec.as_str() {
                "V_MPEGH/ISO/HEVC" => {
                    let (w, h, decoded) = hevc::decode_hvcc_samples(&video.private, &video_samples)?;
                    shape = Some((w, h));
                    frames = decoded;
                }
                "V_PRORES" => {
                    let mut yuv10_list = Vec::with_capacity(video_samples.len());
                    let mut rgb_list = Vec::with_capacity(video_samples.len());
                    for sample in &video_samples {
                        let yuv = disc_library::media_pipeline::mezzanine::decode_prores_frame(sample)?;
                        shape.get_or_insert((yuv.width, yuv.height));
                        rgb_list.push(disc_library::media_pipeline::mezzanine::yuv422p10_to_rgb24(&yuv)?);
                        yuv10_list.push(yuv);
                    }
                    native_10bit = Some(yuv10_list);
                    bit_depth = 10;
                    frames = rgb_list;
                }
                "V_UNCOMPRESSED" => {
                    let w = video.width;
                    let h = video.height;
                    if w == 0 || h == 0 {
                        return Err("Matroska uncompressed track has no pixel geometry".into());
                    }
                    shape = Some((w, h));
                    let mut yuv10_list = Vec::with_capacity(video_samples.len());
                    let mut rgb_list = Vec::with_capacity(video_samples.len());
                    for sample in &video_samples {
                        let yuv = disc_library::media_pipeline::mezzanine::decode_v210_frame(sample, w, h)?;
                        rgb_list.push(disc_library::media_pipeline::mezzanine::yuv422p10_to_rgb24(&yuv)?);
                        yuv10_list.push(yuv);
                    }
                    native_10bit = Some(yuv10_list);
                    bit_depth = 10;
                    frames = rgb_list;
                }
                other => return Err(format!("Unsupported Matroska video codec {other}")),
            }
        }
        if frames.is_empty() {
            return Err("Matroska contains no decodable pictures".into());
        }
        if frames.len() == ticks.len() && frames.len() > 1 {
            let mut y10_iter = native_10bit.map(Vec::into_iter);
            let mut ordered: Vec<(i64, usize, Vec<u8>, Option<disc_library::media_pipeline::mezzanine::Yuv422p10Frame>)> =
                ticks
                    .iter()
                    .copied()
                    .enumerate()
                    .zip(frames)
                    .map(|((idx, tick), frame)| (tick, idx, frame, y10_iter.as_mut().and_then(Iterator::next)))
                    .collect();
            ordered.sort_by_key(|(tick, idx, _, _)| (*tick, *idx));
            ticks.clear();
            frames = Vec::with_capacity(ordered.len());
            let mut rebuilt_10 = (bit_depth >= 10).then(|| Vec::with_capacity(ordered.len()));
            for (tick, _, frame, y10) in ordered {
                ticks.push(tick);
                frames.push(frame);
                if let (Some(dst), Some(f10)) = (rebuilt_10.as_mut(), y10) {
                    dst.push(f10);
                }
            }
            native_10bit = rebuilt_10;
        }
        let (width, height) = shape.ok_or("Matroska has no picture geometry")?;
        let fps = if ticks.len() > 1 {
            let elapsed = ticks.last().copied().unwrap_or(0) - ticks[0];
            if elapsed <= 0 || scale == 0 {
                return Err("Invalid Matroska picture timestamps".into());
            }
            let numerator = u64::try_from(ticks.len() - 1)
                .map_err(|_| "Matroska frame rate overflow")?
                .checked_mul(1_000_000_000)
                .ok_or("Matroska frame rate overflow")?;
            let denominator = u64::try_from(elapsed)
                .map_err(|_| "Matroska timestamp overflow")?
                .checked_mul(scale)
                .ok_or("Matroska frame rate overflow")?;
            let mut a = numerator;
            let mut b = denominator;
            while b != 0 {
                let remainder = a % b;
                a = b;
                b = remainder;
            }
            (
                u32::try_from(numerator / a).map_err(|_| "Matroska frame rate overflow")?,
                u32::try_from(denominator / a).map_err(|_| "Matroska frame rate overflow")?,
            )
        } else {
            (25, 1)
        };
        (width, height, fps, native_10bit, bit_depth)
    } else {
        (0, 0, (0, 1), None, 8)
    };
    let mut soundtracks = Vec::new();
    if decode_sound {
    for (track, samples) in audio.iter().zip(samples.into_iter()) {
        if track.channels == 0 || track.rate == 0 {
            return Err("Invalid Matroska audio format".into());
        }
        let mut pcm = Vec::new();
        let mut sound = match track.codec.as_str() {
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                let data = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &samples,
                    track.channels,
                    track.rate,
                )?;
                Soundtrack::new(track.rate, track.channels, data)
            }
            "A_MPEG/L3" => {
                let bytes = samples.concat();
                let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            "A_MPEG/L2" | "A_MPEG/L1" => {
                let bytes = samples.concat();
                if let Ok(decoded) = crate::media_pipeline::mp2::decode_pcm(&bytes) {
                    Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
                } else {
                    let decoded =
                        disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
                    Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
                }
            }
            "A_FLAC" => {
                let decoded = disc_library::audio_codecs::flac::decode_flac_packets(
                    &track.private,
                    &samples,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            "A_OPUS" => {
                let decoded = disc_library::audio_codecs::opus::decode_opus_packets(
                    &track.private,
                    &samples,
                    None,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            "A_VORBIS" => {
                let [id_pkt, cmt_pkt, setup_pkt] =
                    crate::media_pipeline::mkv::unlace_vorbis_headers(&track.private)?;
                let decoded = disc_library::audio_codecs::ogg::decode_vorbis_packets(
                    &id_pkt, &cmt_pkt, &setup_pkt, &samples, None,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            "A_ALAC" => {
                let decoded = disc_library::audio_codecs::alac::decode_alac_packets(
                    &track.private,
                    &samples,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            "A_AC3" => {
                let bytes = samples.concat();
                let decoded = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
                let count = decoded.planes.first().map_or(0, Vec::len);
                for index in 0..count {
                    for channel in &decoded.planes {
                        pcm.push(f32::from(channel[index]) / 32768.0);
                    }
                }
                Soundtrack::new(decoded.sample_rate, decoded.channels, pcm)
            }
            "A_PCM/FLOAT/IEEE" if track.depth == 32 => {
                for sample in samples {
                    for value in sample.chunks_exact(4) {
                        let f = f32::from_le_bytes(
                            value.try_into().map_err(|_| "Invalid float sample")?,
                        );
                        if !f.is_finite() {
                            return Err("Nonfinite Matroska audio".into());
                        }
                        pcm.push(f);
                    }
                }
                Soundtrack::new(track.rate, track.channels, pcm)
            }
            "A_PCM/FLOAT/IEEE" if track.depth == 64 => {
                for sample in samples {
                    for value in sample.chunks_exact(8) {
                        let f = f64::from_le_bytes(
                            value.try_into().map_err(|_| "Invalid float sample")?,
                        ) as f32;
                        if !f.is_finite() {
                            return Err("Nonfinite Matroska audio".into());
                        }
                        pcm.push(f);
                    }
                }
                Soundtrack::new(track.rate, track.channels, pcm)
            }
            "A_PCM/INT/LIT" => {
                for sample in samples {
                    pcm.extend(pcm_samples(&sample, 1, track.depth as u16)?);
                }
                Soundtrack::new(track.rate, track.channels, pcm)
            }
            "A_PCM/INT/BIG" => {
                for sample in samples {
                    match track.depth {
                        16 => {
                            for c in sample.chunks_exact(2) {
                                pcm.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
                            }
                        }
                        24 => {
                            for c in sample.chunks_exact(3) {
                                let v = ((i32::from(c[0]) << 24)
                                    | (i32::from(c[1]) << 16)
                                    | (i32::from(c[2]) << 8))
                                    >> 8;
                                pcm.push((f64::from(v) / 8_388_608.0) as f32);
                            }
                        }
                        32 => {
                            for c in sample.chunks_exact(4) {
                                pcm.push(
                                    i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32
                                        / 2_147_483_648.0,
                                );
                            }
                        }
                        _ => return Err(format!("Unsupported Matroska audio depth {}", track.depth)),
                    }
                }
                Soundtrack::new(track.rate, track.channels, pcm)
            }
            _ => return Err(format!("Unsupported Matroska audio depth {}", track.depth)),
        };
        if sound.samples.len() % sound.channels != 0 {
            return Err("Matroska audio channel alignment mismatch".into());
        }
        sound.language = track.language;
        if !track.name.is_empty() { sound.name = track.name.clone(); }
        soundtracks.push(sound);
    }
    }
    Ok(crate::footage::PrecisionClip {
        clip: Clip {
            width,
            height,
            fps,
            frames,
            audio: soundtracks,
        },
        frames_10bit,
        source_bit_depth,
    })
}

pub fn read(path: &Path) -> Result<Clip, String> {
    let kind = crate::media_pipeline::source::detect(path)?;
    match kind {
        crate::media_pipeline::source::SourceKind::Avi => read_avi(path),
        crate::media_pipeline::source::SourceKind::Matroska => read_matroska(path),
        crate::media_pipeline::source::SourceKind::Asf => asf::decode(&std::fs::read(path).map_err(|e| e.to_string())?),
        crate::media_pipeline::source::SourceKind::Legacy(crate::media_pipeline::legacy::Legacy::Bink1 | crate::media_pipeline::legacy::Legacy::Bink2) => bink::decode(&std::fs::read(path).map_err(|e| e.to_string())?),
        crate::media_pipeline::source::SourceKind::Legacy(crate::media_pipeline::legacy::Legacy::Smacker) => smacker::decode(&std::fs::read(path).map_err(|e| e.to_string())?),
        crate::media_pipeline::source::SourceKind::Legacy(crate::media_pipeline::legacy::Legacy::Dv) => dv::decode(&std::fs::read(path).map_err(|e| e.to_string())?),
        crate::media_pipeline::source::SourceKind::Legacy(
            crate::media_pipeline::legacy::Legacy::Flv,
        ) => read_flv(path),
        kind => Err(format!(
            "The {:?} source has no supported owned picture and sound decoder",
            kind
        )),
    }
}

pub(crate) fn read_hevc_annexb(path: &Path) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|error| error.to_string())?;
    let (width, height, numerator, denominator, frames) = hevc::decode_annexb_timed(&data)?;
    if numerator == 0 || denominator == 0 || frames.is_empty() {
        return Err("HEVC elementary stream has no usable picture timing or frames".into());
    }
    Ok(Clip { width, height, fps: (numerator, denominator), frames, audio: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 != 0 {
            out.push(0);
        }
        out
    }
    fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut content = kind.to_vec();
        content.extend_from_slice(body);
        chunk(b"LIST", &content)
    }
    #[test]
    fn decodes_avi_rgb_and_pcm() {
        let mut vh = vec![0; 56];
        vh[..4].copy_from_slice(b"vids");
        vh[4..8].copy_from_slice(b"DIB ");
        vh[20..24].copy_from_slice(&1u32.to_le_bytes());
        vh[24..28].copy_from_slice(&25u32.to_le_bytes());
        let mut bitmap = vec![0; 40];
        bitmap[..4].copy_from_slice(&40u32.to_le_bytes());
        bitmap[4..8].copy_from_slice(&2u32.to_le_bytes());
        bitmap[8..12].copy_from_slice(&2u32.to_le_bytes());
        bitmap[12..14].copy_from_slice(&1u16.to_le_bytes());
        bitmap[14..16].copy_from_slice(&24u16.to_le_bytes());
        let mut ah = vec![0; 56];
        ah[..4].copy_from_slice(b"auds");
        let mut wave = vec![0; 16];
        wave[..2].copy_from_slice(&1u16.to_le_bytes());
        wave[2..4].copy_from_slice(&1u16.to_le_bytes());
        wave[4..8].copy_from_slice(&8000u32.to_le_bytes());
        wave[14..16].copy_from_slice(&16u16.to_le_bytes());
        let mut headers = list(
            b"strl",
            &[chunk(b"strh", &vh), chunk(b"strf", &bitmap)].concat(),
        );
        headers.extend(list(
            b"strl",
            &[chunk(b"strh", &ah), chunk(b"strf", &wave)].concat(),
        ));
        headers.extend(list(
            b"strl",
            &[chunk(b"strh", &ah), chunk(b"strf", &wave)].concat(),
        ));
        let mut body = list(b"hdrl", &headers);
        let pixels = [0, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0, 255, 255, 255, 0, 0];
        body.extend(list(
            b"movi",
            &[chunk(b"00db", &pixels), chunk(b"01wb", &[0, 0, 255, 127]), chunk(b"02wb", &[0, 64])].concat(),
        ));
        let mut file = b"RIFF".to_vec();
        file.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        file.extend_from_slice(b"AVI ");
        file.extend(body);
        let path =
            Path::new("bloat/tmp").join(format!("legacy-footage-{}.avi", std::process::id()));
        std::fs::create_dir_all("bloat/tmp").expect("fixture directory");
        std::fs::write(&path, file).expect("write fixture");
        let clip = read_avi(&path).expect("decode fixture");
        assert_eq!((clip.width, clip.height, clip.fps), (2, 2, (25, 1)));
        assert_eq!(clip.frames[0][..3], [0, 0, 255]);
        assert_eq!(clip.audio.first().expect("sound").samples.len(), 2);
        assert_eq!(clip.audio.len(), 2);
        assert_eq!(clip.audio[1].samples.len(), 1);
    }
    #[test]
    fn parses_all_matroska_lacing_modes_and_blockgroup() {
        let cases: [(&[u8], Vec<&[u8]>); 3] = [
            (
                &[0x81, 0, 0, 2, 1, 2, 1, 2, 3, 4],
                vec![&[1, 2][..], &[3, 4][..]],
            ),
            (
                &[0x81, 0, 0, 4, 1, 1, 2, 3, 4],
                vec![&[1, 2][..], &[3, 4][..]],
            ),
            (
                &[0x81, 0, 0, 6, 1, 0x81, 1, 2, 3],
                vec![&[1][..], &[2, 3][..]],
            ),
        ];
        for (block, expected) in cases {
            let (track, time, frames) = block_frames(block).expect("valid lace");
            assert_eq!(track, 1);
            assert_eq!(time, 0);
            assert_eq!(frames, expected);
        }
        assert!(block_frames(&[0x81, 0, 0, 4, 1, 1, 2, 3]).is_err());
        let group = [0xA1, 0x85, 0x81, 0, 0, 0, 7];
        let mut extracted = None;
        elements(&group, 0, group.len(), |id, body| {
            if id == 0xA1 {
                extracted = Some(body.to_vec());
            }
            Ok(())
        })
        .expect("BlockGroup children");
        assert_eq!(
            block_frames(&extracted.expect("Block")).expect("block").2,
            vec![&[7][..]]
        );
    }
    #[test]
    fn reads_matroska_audio_identity() {
        let track = [0xD7, 0x81, 0x02, 0x83, 0x81, 0x02,
            0x22, 0xB5, 0x9C, 0x83, b'f', b'r', b'a',
            0x53, 0x6E, 0x86, b'F', b'r', b'e', b'n', b'c', b'h'];
        let parsed = mkv_track(&track).expect("track metadata");
        assert_eq!(parsed.number, 2);
        assert_eq!(parsed.language, *b"fra");
        assert_eq!(parsed.name, "French");
    }
}
