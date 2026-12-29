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
    let v210 = matches!(&video.handler, b"v210" | b"V210")
        || video.format.get(16..20).is_some_and(|c| c == b"v210" || c == b"V210");
    let yuv16_chroma = crate::footage::yuv16_chroma_for_fourcc(&video.handler)
        .or_else(|| video.format.get(16..20).and_then(crate::footage::yuv16_chroma_for_fourcc));
    if !mpeg2
        && !digital_video
        && !avc
        && !v210
        && yuv16_chroma.is_none()
        && video.handler != [0; 4]
        && video.handler != *b"DIB "
    {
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
    if width == 0
        || height == 0
        || (!mpeg2
            && !digital_video
            && !avc
            && !v210
            && yuv16_chroma.is_none()
            && (!matches!(depth, 24 | 32) || u32le(&video.format, 16)? != 0))
    {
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
            } else if v210 {
                let yuv = crate::footage::unpack_v210(payload, width, height, disc_library::time_remap::ColorMetadata::bt709())?;
                frames.push(yuv.to_rgb24());
            } else if let Some(chroma) = yuv16_chroma {
                let yuv = crate::footage::unpack_yuv16(
                    payload,
                    width,
                    height,
                    chroma,
                    disc_library::time_remap::ColorMetadata::bt709(),
                )?;
                frames.push(yuv.to_rgb24());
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
fn elements<'a>(
    data: &'a [u8],
    mut at: usize,
    end: usize,
    mut visit: impl FnMut(u64, &'a [u8]) -> Result<(), String>,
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
    uncompressed_fourcc: [u8; 4],
    color: Option<disc_library::time_remap::ColorMetadata>,
    video_bits_per_channel: u8,
    colour: MatroskaColour,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MatroskaColour {
    pub matrix: Option<u64>,
    pub primaries: Option<u64>,
    pub transfer: Option<u64>,
    pub range: Option<u64>,
    pub bits_per_channel: Option<u64>,
}

pub(crate) struct MatroskaVideoPackets {
    pub codec: String,
    pub config: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub colour: MatroskaColour,
    /// Original length-prefixed access units in container/decode order.
    pub packets: Vec<Vec<u8>>,
    /// Presentation times relative to the first displayed picture, in decode order.
    pub pts_ns: Vec<i64>,
    /// Maps a presentation-order ordinal to an index in `packets`.
    pub display_to_decode: Vec<usize>,
    /// End of the last picture relative to the first displayed picture, if known.
    pub duration_ns: Option<u64>,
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
                            t.language =
                                disc_library::audio_codecs::normalize_language_code(trimmed);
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
                    0x2EB524 if value.len() >= 4 => {
                        t.uncompressed_fourcc.copy_from_slice(&value[..4]);
                    }
                    0x55B0 => elements(value, 0, value.len(), |key, field| {
                        let number = ebml_uint(field)?;
                        match key {
                            0x55B1 => t.colour.matrix = Some(number),
                            0x55B2 => {
                                t.colour.bits_per_channel = Some(number);
                                t.video_bits_per_channel = number as u8;
                            }
                            0x55B9 => t.colour.range = Some(number),
                            0x55BA => t.colour.transfer = Some(number),
                            0x55BB => t.colour.primaries = Some(number),
                            _ => {}
                        }
                        Ok(())
                    })?,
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
                                value
                                    .try_into()
                                    .map_err(|_| "Invalid output sampling rate")?,
                            ) as u32,
                            8 => f64::from_be_bytes(
                                value
                                    .try_into()
                                    .map_err(|_| "Invalid output sampling rate")?,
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
    if t.colour.matrix.is_some()
        || t.colour.primaries.is_some()
        || t.colour.transfer.is_some()
        || t.colour.range.is_some()
    {
        let mut color = disc_library::time_remap::ColorMetadata::bt709();
        if let Some(value) = t.colour.matrix { color.matrix_coefficients = value as u16; }
        if let Some(value) = t.colour.primaries { color.primaries = value as u16; }
        if let Some(value) = t.colour.transfer { color.transfer_characteristics = value as u16; }
        if let Some(value) = t.colour.range { color.full_range = value == 2; }
        t.color = Some(color);
    }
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

fn mkv_container(data: &[u8]) -> Result<(Vec<MkvTrack>, Vec<&[u8]>, u64, Option<f64>), String> {
    let mut tracks = Vec::new();
    let mut clusters = Vec::new();
    let mut scale = 1_000_000u64;
    let mut segment_duration_ticks = None;
    elements(&data, 0, data.len(), |id, segment| {
        if id != 0x1853_8067 {
            return Ok(());
        }
        elements(segment, 0, segment.len(), |child, body| {
            match child {
                0x1549_A966 => elements(body, 0, body.len(), |key, value| {
                    match key {
                        0x2AD7_B1 => scale = ebml_uint(value)?,
                        0x4489 => {
                            let ticks = match value.len() {
                                4 => f64::from(f32::from_be_bytes(
                                    value.try_into().map_err(|_| "Invalid Matroska duration")?,
                                )),
                                8 => f64::from_be_bytes(
                                    value.try_into().map_err(|_| "Invalid Matroska duration")?,
                                ),
                                _ => return Err("Invalid Matroska duration".into()),
                            };
                            if !ticks.is_finite() || ticks < 0.0 {
                                return Err("Invalid Matroska duration".into());
                            }
                            segment_duration_ticks = Some(ticks);
                        }
                        _ => {}
                    }
                    Ok(())
                })?,
                0x1654_AE6B => elements(body, 0, body.len(), |key, value| {
                    if key == 0xAE {
                        tracks.push(mkv_track(value)?);
                    }
                    Ok(())
                })?,
                0x1F43_B675 => clusters.push(body),
                _ => {}
            }
            Ok(())
        })
    })?;
    if scale == 0 {
        return Err("Invalid Matroska timestamp scale".into());
    }
    Ok((tracks, clusters, scale, segment_duration_ticks))
}

pub(crate) fn matroska_video_packets(path: &Path) -> Result<MatroskaVideoPackets, String> {
    let data = std::fs::read(path).map_err(|error| error.to_string())?;
    let (tracks, clusters, scale, segment_duration_ticks) = mkv_container(&data)?;
    let track = tracks
        .iter()
        .find(|track| track.kind == 1)
        .ok_or("Matroska has no video track")?;
    if !matches!(track.codec.as_str(), "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC") {
        return Err(format!("Unsupported Matroska video codec {}", track.codec));
    }
    let mut packets = Vec::new();
    let mut times = Vec::new();
    let mut ends = Vec::new();
    for cluster in clusters {
        let mut base = 0u64;
        elements(cluster, 0, cluster.len(), |id, body| {
            if id == 0xE7 {
                base = ebml_uint(body)?;
                return Ok(());
            }
            let (block, duration_ticks) = match id {
                0xA3 => (body, None),
                0xA0 => {
                    let mut block = None;
                    let mut duration = None;
                    elements(body, 0, body.len(), |key, value| {
                        match key {
                            0xA1 => {
                                if block.replace(value).is_some() {
                                    return Err("BlockGroup contains multiple Blocks".into());
                                }
                            }
                            0x9B => duration = Some(ebml_uint(value)?),
                            _ => {}
                        }
                        Ok(())
                    })?;
                    (block.ok_or("BlockGroup has no Block")?, duration)
                }
                _ => return Ok(()),
            };
            let (number, relative, parts) = block_frames(block)?;
            if number != track.number {
                return Ok(());
            }
            let tick = i128::from(base) + i128::from(relative);
            let start = tick
                .checked_mul(i128::from(scale))
                .ok_or("Matroska timestamp overflow")?;
            let block_duration = duration_ticks
                .map(|duration| {
                    i128::from(duration)
                        .checked_mul(i128::from(scale))
                        .ok_or("Matroska duration overflow")
                })
                .transpose()?;
            let default_duration =
                (track.default_duration > 0).then_some(i128::from(track.default_duration));
            if parts.len() > 1 && block_duration.is_none() && default_duration.is_none() {
                return Err("Laced video block has no frame duration".into());
            }
            for (index, part) in parts.iter().enumerate() {
                if part.is_empty() {
                    return Err("Empty Matroska picture access unit".into());
                }
                let offset = if let Some(duration) = block_duration {
                    duration
                        .checked_mul(index as i128)
                        .ok_or("Matroska duration overflow")?
                        / parts.len() as i128
                } else {
                    default_duration
                        .unwrap_or(0)
                        .checked_mul(index as i128)
                        .ok_or("Matroska duration overflow")?
                };
                let pts = start
                    .checked_add(offset)
                    .ok_or("Matroska timestamp overflow")?;
                let frame_duration = block_duration
                    .map(|duration| duration / parts.len() as i128)
                    .or(default_duration);
                times.push(pts);
                ends.push(frame_duration.and_then(|duration| pts.checked_add(duration)));
                packets.push(part.to_vec());
            }
            Ok(())
        })?;
    }
    if packets.is_empty() {
        return Err("Matroska has no picture blocks".into());
    }
    let mut display_to_decode: Vec<usize> = (0..packets.len()).collect();
    display_to_decode.sort_by_key(|&index| (times[index], index));
    let origin = times[display_to_decode[0]];
    let pts_ns = times
        .into_iter()
        .map(|time| {
            i64::try_from(time - origin).map_err(|_| "Matroska timestamp overflow".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let known_end = ends.into_iter().flatten().max();
    let segment_end = segment_duration_ticks.and_then(|ticks| {
        let ns = ticks * scale as f64;
        (ns.is_finite() && ns >= 0.0 && ns <= i128::MAX as f64).then_some(ns.round() as i128)
    });
    let rel_known = known_end.and_then(|end| u64::try_from(end - origin).ok());
    let rel_segment = segment_end.and_then(|end| u64::try_from(end - origin).ok());
    let duration_ns = rel_known.into_iter().chain(rel_segment).max();
    Ok(MatroskaVideoPackets {
        codec: track.codec.clone(),
        config: track.private.clone(),
        width: track.width,
        height: track.height,
        colour: track.colour,
        packets,
        pts_ns,
        display_to_decode,
        duration_ns,
    })
}

pub(crate) fn matroska_compressed_audio(
    path: &Path,
) -> Result<Option<Vec<crate::footage::CompressedAudioTrack>>, String> {
    let data = std::fs::read(path).map_err(|error| error.to_string())?;
    let (tracks, clusters, scale, _) = mkv_container(&data)?;
    let audio: Vec<_> = tracks.iter().filter(|track| track.kind == 2).collect();
    let video_number = tracks
        .iter()
        .find(|track| track.kind == 1)
        .map(|track| track.number)
        .ok_or("Matroska has no video track")?;
    if audio.iter().any(|track| track.codec != "A_AAC") {
        return Ok(None);
    }
    let mut output = Vec::with_capacity(audio.len());
    for track in &audio {
        if track.output_rate > 0 && track.output_rate != track.rate {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let prefix = track
            .private
            .get(..2)
            .ok_or("Matroska AAC configuration is truncated")?;
        let config = [prefix[0], prefix[1]];
        if track.private.len() > 2 {
            // The two-byte AudioSpecificConfig is followed by an optional
            // sync extension. MP4's compact configuration can retain this
            // stream only when that extension declares SBR absent.
            let extension = track
                .private
                .get(2..5)
                .ok_or("Matroska AAC extension is truncated")?;
            let header = u16::from_be_bytes([extension[0], extension[1]]);
            if header >> 5 != 0x2b7
                || header & 31 != 5
                || extension[2] != 0
                || track.private[5..].iter().any(|byte| *byte != 0)
            {
                return Err(
                    "Matroska AAC extension cannot be represented by the MP4 audio track".into(),
                );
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
                if track.name.is_empty() {
                    "Sound"
                } else {
                    &track.name
                },
                track.language,
                rate,
                channels,
                config,
            ),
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
            if id == 0xE7 {
                base = ebml_uint(payload)?;
            }
            let block = if id == 0xA3 {
                Some(payload.to_vec())
            } else if id == 0xA0 {
                let mut found = None;
                elements(payload, 0, payload.len(), |key, value| {
                    if key == 0xA1 {
                        found = Some(value.to_vec());
                    }
                    Ok(())
                })?;
                found
            } else {
                None
            };
            if let Some(block) = block {
                let (number, relative, parts) = block_frames(&block)?;
                if number == video_number && first_video_time.is_none() {
                    let timestamp = i128::from(base) + i128::from(relative);
                    if timestamp < 0 {
                        return Err("Negative Matroska picture timestamp".into());
                    }
                    first_video_time = Some(timestamp * i128::from(scale));
                }
                if let Some(index) = audio.iter().position(|track| track.number == number) {
                    let timestamp = i128::from(base) + i128::from(relative);
                    if timestamp < 0 {
                        return Err("Negative Matroska AAC timestamp".into());
                    }
                    let timestamp_ns = timestamp * i128::from(scale);
                    let first = *first_time[index].get_or_insert(timestamp_ns);
                    let sample_count = output[index].samples.len() as i128;
                    let expected_ns = first
                        + sample_count * 1024 * 1_000_000_000
                            / i128::from(output[index].spec.sample_rate);
                    if (timestamp_ns - expected_ns).abs() > i128::from(scale) + 1_000_000 {
                        return Err("Matroska AAC timestamps are not continuous".into());
                    }
                    for part in parts {
                        if part.is_empty() {
                            return Err("Empty Matroska AAC access unit".into());
                        }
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
            return Err(
                "Matroska audio begins after the first picture; its offset cannot be represented"
                    .into(),
            );
        }
        track.video_delay_ms = u64::try_from((delay_ns + 500_000) / 1_000_000)
            .map_err(|_| "Matroska picture delay exceeds output precision")?;
    }
    Ok(Some(output))
}

fn mkv_aac_format(config: [u8; 2]) -> Result<(u32, u16), String> {
    if config[0] >> 3 != 2 {
        return Err("Matroska AAC is not low complexity audio".into());
    }
    let index = usize::from(((config[0] & 7) << 1) | (config[1] >> 7));
    let rate = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ]
    .get(index)
    .copied()
    .ok_or("Unsupported Matroska AAC sample rate")?;
    let channels = u16::from((config[1] >> 3) & 15);
    if !matches!(channels, 1 | 2 | 6) {
        return Err("Unsupported Matroska AAC channel layout".into());
    }
    Ok((rate, channels))
}
fn mkv_avc_colour(
    decoder: &crate::media_pipeline::h264::BaselineH264Decoder,
    colour: MatroskaColour,
    width: usize,
    height: usize,
) -> (u16, bool) {
    let primaries = decoder
        .vui_primaries()
        .map(u16::from)
        .filter(|&code| code != 2)
        .or_else(|| {
            colour
                .primaries
                .and_then(|code| u16::try_from(code).ok())
                .filter(|&code| code != 2)
        });
    let matrix = decoder
        .vui_matrix_coefficients()
        .map(u16::from)
        .filter(|&matrix| matrix != 2)
        .or_else(|| {
            colour
                .matrix
                .and_then(|matrix| u16::try_from(matrix).ok())
                .filter(|&matrix| matrix != 2)
        })
        .unwrap_or_else(|| {
            if primaries == Some(9) {
                9
            } else if width >= 1280 || height >= 720 {
                1
            } else {
                6
            }
        });
    let full_range = decoder
        .vui_full_range()
        .or_else(|| match colour.range {
            Some(1) => Some(false),
            Some(2) => Some(true),
            _ => None,
        })
        .unwrap_or(false);
    (matrix, full_range)
}
fn append_mkv_block(
    p: &[u8],
    base: u64,
    duration: Option<u64>,
    default_frame_ticks: Option<u64>,
    video_number: u64,
    colour: MatroskaColour,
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
                let (matrix, full_range) = mkv_avc_colour(decoder, colour, frame.width, frame.height);
                frames.push(crate::media_pipeline::color::yuv420p_matrix_to_rgb24(
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.width,
                    frame.height,
                    matrix,
                    full_range,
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
fn read_matroska(path: &Path) -> Result<Clip, String> {
    read_matroska_inner(path, true, true)
}

pub(crate) fn read_matroska_picture_only(path: &Path) -> Result<Clip, String> {
    read_matroska_inner(path, true, false)
}

pub(crate) fn read_matroska_audio_only(path: &Path) -> Result<Vec<Soundtrack>, String> {
    let mut out = Vec::new();
    let count = count_matroska_audio_tracks(path)?;
    for idx in 0..count {
        let (track, _, _) = read_matroska_audio_track(path, idx, None)?;
        out.push(track);
    }
    Ok(out)
}

fn validate_mkv_audio_track(track: &MkvTrack) -> Result<(), String> {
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
        | "A_MPEG/L1" => Ok(()),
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
            Ok(())
        }
        s if s.starts_with("A_AAC/") => Err("Only AAC-LC audio is decodable".into()),
        _ => Err(format!("Unsupported Matroska audio codec {}", track.codec)),
    }
}

fn decode_mkv_audio_samples(track: &MkvTrack, samples: Vec<Vec<u8>>) -> Result<Soundtrack, String> {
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
                let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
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
    if !track.name.is_empty() {
        sound.name = track.name.clone();
    }
    Ok(sound)
}

fn scan_matroska_header_and_clusters(
    file: &mut std::fs::File,
) -> Result<(Vec<MkvTrack>, Vec<(u64, u64)>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut tracks = Vec::new();
    let mut cluster_spans = Vec::new();
    let mut pos = 0u64;
    while pos < file_len {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let Some((id, id_len)) = read_vint_file(file, false)? else {
            break;
        };
        let Some((size, sz_len)) = read_vint_file(file, true)? else {
            break;
        };
        let body_start = pos + (id_len + sz_len) as u64;
        let body_end = if size == u64::MAX {
            file_len
        } else {
            body_start.saturating_add(size).min(file_len)
        };
        if id == 0x18538067 {
            let mut cpos = body_start;
            while cpos < body_end {
                file.seek(SeekFrom::Start(cpos)).map_err(|e| e.to_string())?;
                let Some((cid, cid_len)) = read_vint_file(file, false)? else {
                    break;
                };
                let Some((csize, csz_len)) = read_vint_file(file, true)? else {
                    break;
                };
                let cbody_start = cpos + (cid_len + csz_len) as u64;
                let cbody_end = if csize == u64::MAX {
                    body_end
                } else {
                    cbody_start.saturating_add(csize).min(body_end)
                };
                match cid {
                    0x1654AE6B if cbody_end - cbody_start <= 16 * 1024 * 1024 => {
                        let mut buf = vec![0u8; (cbody_end - cbody_start) as usize];
                        file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                        elements(&buf, 0, buf.len(), |k, v| {
                            if k == 0xAE {
                                tracks.push(mkv_track(v)?);
                            }
                            Ok(())
                        })?;
                    }
                    0x1F43B675 => cluster_spans.push((cbody_start, cbody_end)),
                    _ => {}
                }
                cpos = cbody_end;
            }
            break;
        }
        pos = body_end;
    }
    Ok((tracks, cluster_spans))
}

fn count_matroska_audio_tracks(path: &Path) -> Result<usize, String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (tracks, _) = scan_matroska_header_and_clusters(&mut file)?;
    Ok(tracks.iter().filter(|t| t.kind == 2).count())
}

/// Append one raw Matroska PCM packet directly into `pcm` without buffering the
/// full compressed track.
fn append_mkv_pcm_packet(track: &MkvTrack, packet: &[u8], pcm: &mut Vec<f32>) -> Result<(), String> {
    match track.codec.as_str() {
        "A_PCM/FLOAT/IEEE" if track.depth == 32 => {
            pcm.reserve(packet.len() / 4);
            for value in packet.chunks_exact(4) {
                let f = f32::from_le_bytes(value.try_into().map_err(|_| "Invalid float sample")?);
                if !f.is_finite() {
                    return Err("Nonfinite Matroska audio".into());
                }
                pcm.push(f);
            }
            Ok(())
        }
        "A_PCM/FLOAT/IEEE" if track.depth == 64 => {
            pcm.reserve(packet.len() / 8);
            for value in packet.chunks_exact(8) {
                let f = f64::from_le_bytes(value.try_into().map_err(|_| "Invalid float sample")?)
                    as f32;
                if !f.is_finite() {
                    return Err("Nonfinite Matroska audio".into());
                }
                pcm.push(f);
            }
            Ok(())
        }
        "A_PCM/INT/LIT" => {
            pcm.extend(pcm_samples(packet, 1, track.depth as u16)?);
            Ok(())
        }
        "A_PCM/INT/BIG" => {
            match track.depth {
                16 => {
                    pcm.reserve(packet.len() / 2);
                    for c in packet.chunks_exact(2) {
                        pcm.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
                    }
                }
                24 => {
                    pcm.reserve(packet.len() / 3);
                    for c in packet.chunks_exact(3) {
                        let v = ((i32::from(c[0]) << 24)
                            | (i32::from(c[1]) << 16)
                            | (i32::from(c[2]) << 8))
                            >> 8;
                        pcm.push((f64::from(v) / 8_388_608.0) as f32);
                    }
                }
                32 => {
                    pcm.reserve(packet.len() / 4);
                    for c in packet.chunks_exact(4) {
                        pcm.push(
                            i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0,
                        );
                    }
                }
                _ => return Err(format!("Unsupported big-endian Matroska PCM depth {}", track.depth)),
            }
            Ok(())
        }
        other => Err(format!("Unsupported streaming Matroska PCM codec {other}")),
    }
}

/// Streaming single-track Matroska audio reader: seeks through cluster headers
/// via `File::seek` without calling `std::fs::read` on the file or copying
/// video block payloads. AAC, ALAC, and PCM decode block-by-block with zero
/// full-track compressed overlap; codecs requiring a packet buffer enforce
/// `compressed_bytes + decoded_pcm_bytes <= budget_bytes` and return the true
/// `(Soundtrack, compressed_bytes_read, peak_decode_resident_bytes)`.
pub(crate) fn read_matroska_audio_track(
    path: &Path,
    track_index: usize,
    budget_bytes: Option<u64>,
) -> Result<(Soundtrack, u64, u64), String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (tracks, cluster_spans) = scan_matroska_header_and_clusters(&mut file)?;
    let mut audio_tracks: Vec<MkvTrack> = tracks.into_iter().filter(|t| t.kind == 2).collect();
    audio_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.default_track) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let track = audio_tracks
        .get(track_index)
        .ok_or_else(|| format!("Matroska audio track {track_index} does not exist"))?;
    validate_mkv_audio_track(track)?;
    if track.channels == 0 || track.rate == 0 {
        return Err("Invalid Matroska audio format".into());
    }

    enum MkvStreamDecode {
        Aac {
            dec: crate::media_pipeline::aac_lc::AacLcStreamDecoder,
            pcm: Vec<f32>,
        },
        Alac {
            dec: disc_library::audio_codecs::alac::AlacStreamDecoder,
            pcm: Vec<f32>,
        },
        Pcm {
            pcm: Vec<f32>,
        },
        FlatBytes(Vec<u8>),
        Packets(Vec<Vec<u8>>),
    }

    let mut sink = match track.codec.as_str() {
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => MkvStreamDecode::Aac {
            dec: crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(
                track.channels,
                track.rate,
            )?,
            pcm: Vec::new(),
        },
        "A_ALAC" => MkvStreamDecode::Alac {
            dec: disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.private)?,
            pcm: Vec::new(),
        },
        "A_PCM/FLOAT/IEEE" | "A_PCM/INT/LIT" | "A_PCM/INT/BIG" => {
            MkvStreamDecode::Pcm { pcm: Vec::new() }
        }
        "A_MPEG/L3" | "A_MPEG/L2" | "A_MPEG/L1" | "A_AC3" => {
            MkvStreamDecode::FlatBytes(Vec::new())
        }
        _ => MkvStreamDecode::Packets(Vec::new()),
    };

    let mut bytes_read = 0u64;
    let mut buffered_bytes = 0u64;
    let mut decode_peak_bytes = 0u64;

    let mut push_packet = |pkt: &[u8], block_overhead: u64| -> Result<(), String> {
        match &mut sink {
            MkvStreamDecode::Aac { dec, pcm } => {
                dec.decode_frame(pkt, pcm)?;
                let live = (pcm.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(block_overhead.max(pkt.len() as u64))
                    .saturating_add(dec.state_bytes());
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "Matroska AAC audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
            }
            MkvStreamDecode::Alac { dec, pcm } => {
                dec.decode_packet(pkt, pcm)?;
                let live = (pcm.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(block_overhead.max(pkt.len() as u64));
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "Matroska ALAC audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
            }
            MkvStreamDecode::Pcm { pcm } => {
                append_mkv_pcm_packet(track, pkt, pcm)?;
                let live = (pcm.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(block_overhead.max(pkt.len() as u64));
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "Matroska PCM audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
            }
            MkvStreamDecode::FlatBytes(buf) => {
                buffered_bytes = buffered_bytes.saturating_add(pkt.len() as u64);
                decode_peak_bytes = decode_peak_bytes.max(buffered_bytes);
                if let Some(limit) = budget_bytes {
                    if buffered_bytes > limit {
                        return Err(format!(
                            "Matroska audio track exceeds the current memory budget ({buffered_bytes} compressed bytes, ceiling {limit} bytes)"
                        ));
                    }
                }
                buf.extend_from_slice(pkt);
            }
            MkvStreamDecode::Packets(pkts) => {
                buffered_bytes = buffered_bytes.saturating_add(pkt.len() as u64);
                decode_peak_bytes = decode_peak_bytes.max(buffered_bytes);
                if let Some(limit) = budget_bytes {
                    if buffered_bytes > limit {
                        return Err(format!(
                            "Matroska audio track exceeds the current memory budget ({buffered_bytes} compressed bytes, ceiling {limit} bytes)"
                        ));
                    }
                }
                pkts.push(pkt.to_vec());
            }
        }
        Ok(())
    };

    for (cstart, cend) in cluster_spans {
        let mut p = cstart;
        while p < cend {
            file.seek(SeekFrom::Start(p)).map_err(|e| e.to_string())?;
            let Some((id, id_len)) = read_vint_file(&mut file, false)? else {
                break;
            };
            let Some((size, sz_len)) = read_vint_file(&mut file, true)? else {
                break;
            };
            let bstart = p + (id_len + sz_len) as u64;
            let bend = if size == u64::MAX {
                cend
            } else {
                bstart.saturating_add(size).min(cend)
            };
            if id == 0xA3 || id == 0xA0 {
                let blk_span = if id == 0xA3 {
                    Some((bstart, (bend - bstart) as usize))
                } else {
                    let mut gp = bstart;
                    let mut found = None;
                    while gp < bend {
                        file.seek(SeekFrom::Start(gp)).map_err(|e| e.to_string())?;
                        let Some((gid, gid_len)) = read_vint_file(&mut file, false)? else {
                            break;
                        };
                        let Some((gsize, gsz_len)) = read_vint_file(&mut file, true)? else {
                            break;
                        };
                        let gb_start = gp + (gid_len + gsz_len) as u64;
                        let gb_end = if gsize == u64::MAX {
                            bend
                        } else {
                            gb_start.saturating_add(gsize).min(bend)
                        };
                        if gid == 0xA1 {
                            found = Some((gb_start, (gb_end - gb_start) as usize));
                        }
                        gp = gb_end;
                    }
                    found
                };
                if let Some((blk_off, blk_len)) = blk_span {
                    if blk_len >= 4 {
                        file.seek(SeekFrom::Start(blk_off))
                            .map_err(|e| e.to_string())?;
                        if let Some((tnum, tv_len)) = read_vint_file(&mut file, true)? {
                            if tnum == track.number && tv_len + 3 <= blk_len {
                                let mut hdr3 = [0u8; 3];
                                file.read_exact(&mut hdr3).map_err(|e| e.to_string())?;
                                let lacing = (hdr3[2] >> 1) & 0x03;
                                if lacing == 0 {
                                    let payload_len = blk_len - (tv_len + 3);
                                    let mut payload = vec![0u8; payload_len];
                                    file.read_exact(&mut payload).map_err(|e| e.to_string())?;
                                    bytes_read = bytes_read.saturating_add(payload_len as u64);
                                    push_packet(&payload, payload_len as u64)?;
                                } else {
                                    let mut full = vec![0u8; blk_len];
                                    file.seek(SeekFrom::Start(blk_off))
                                        .map_err(|e| e.to_string())?;
                                    file.read_exact(&mut full).map_err(|e| e.to_string())?;
                                    bytes_read = bytes_read.saturating_add(blk_len as u64);
                                    let (_, _, parts) = block_frames(&full)?;
                                    for part in parts {
                                        push_packet(part, blk_len as u64)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            p = bend;
        }
    }

    let mut sound = match sink {
        MkvStreamDecode::Aac { pcm, .. } => {
            if pcm.is_empty() {
                return Err("Empty AAC track".into());
            }
            Soundtrack::new(track.rate, track.channels, pcm)
        }
        MkvStreamDecode::Alac { dec, pcm } => {
            if pcm.is_empty() {
                return Err("ALAC track decoded zero frames".into());
            }
            Soundtrack::new(dec.sample_rate(), dec.channels(), pcm)
        }
        MkvStreamDecode::Pcm { pcm } => {
            if pcm.len() % track.channels != 0 {
                return Err("Matroska audio channel alignment mismatch".into());
            }
            Soundtrack::new(track.rate, track.channels, pcm)
        }
        MkvStreamDecode::FlatBytes(bytes) => {
            // Preflight: compressed bytes + conservative decoded PCM lower bound
            // (at least 1x compressed size for lossy codecs) must fit budget before decode.
            if let Some(limit) = budget_bytes {
                let min_overlap = buffered_bytes.saturating_mul(2);
                if min_overlap > limit {
                    return Err(format!(
                        "Matroska audio track compressed+decoded overlap exceeds the current memory budget ({min_overlap} bytes minimum, ceiling {limit} bytes)"
                    ));
                }
            }
            let s = match track.codec.as_str() {
                "A_MPEG/L3" => {
                    let decoded =
                        disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
                    Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
                }
                "A_MPEG/L2" | "A_MPEG/L1" => {
                    if let Ok(decoded) = crate::media_pipeline::mp2::decode_pcm(&bytes) {
                        Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
                    } else {
                        let decoded =
                            disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
                        Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
                    }
                }
                "A_AC3" => {
                    let decoded = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
                    let count = decoded.planes.first().map_or(0, Vec::len);
                    let mut pcm = Vec::with_capacity(count * decoded.channels);
                    for index in 0..count {
                        for channel in &decoded.planes {
                            pcm.push(f32::from(channel[index]) / 32768.0);
                        }
                    }
                    Soundtrack::new(decoded.sample_rate, decoded.channels, pcm)
                }
                _ => unreachable!(),
            };
            let pcm_bytes =
                (s.samples.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
            decode_peak_bytes = decode_peak_bytes.max(buffered_bytes.saturating_add(pcm_bytes));
            s
        }
        MkvStreamDecode::Packets(samples) => {
            if let Some(limit) = budget_bytes {
                let min_overlap = buffered_bytes.saturating_mul(2);
                if min_overlap > limit {
                    return Err(format!(
                        "Matroska audio track compressed+decoded overlap exceeds the current memory budget ({min_overlap} bytes minimum, ceiling {limit} bytes)"
                    ));
                }
            }
            let s = decode_mkv_audio_samples(track, samples)?;
            let pcm_bytes =
                (s.samples.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
            decode_peak_bytes = decode_peak_bytes.max(buffered_bytes.saturating_add(pcm_bytes));
            s
        }
    };
    sound.language = track.language;
    sound.name = track.name.clone();
    if let Some(limit) = budget_bytes {
        if decode_peak_bytes > limit {
            return Err(format!(
                "Decoded Matroska audio track peak exceeds the current memory budget ({decode_peak_bytes} bytes, ceiling {limit} bytes)"
            ));
        }
    }
    Ok((sound, bytes_read, decode_peak_bytes))
}

fn read_matroska_inner(
    path: &Path,
    decode_video: bool,
    decode_sound: bool,
) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let (tracks, clusters, scale, _) = mkv_container(&data)?;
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
            "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC" | "V_UNCOMPRESSED"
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
    audio.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.default_track) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    if decode_sound {
        for track in &audio {
            match track.codec.as_str() {
                "A_PCM/FLOAT/IEEE" | "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_AC3" | "A_FLAC"
                | "A_OPUS" | "A_VORBIS" | "A_ALAC" | "A_MPEG/L3" | "A_MPEG/L2" | "A_MPEG/L1" => {}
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
    let video_colour = video.map_or(MatroskaColour::default(), |v| v.colour);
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
                    video_colour,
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
                    video_colour,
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
    let (width, height, fps) = if let Some(video) = video {
        if decoder.is_none() {
            if video.codec == "V_UNCOMPRESSED" {
                let fourcc = if video.uncompressed_fourcc != [0; 4] {
                    video.uncompressed_fourcc
                } else if video.private.len() >= 4 {
                    [video.private[0], video.private[1], video.private[2], video.private[3]]
                } else {
                    return Err("Matroska V_UNCOMPRESSED lacks FourCC".into());
                };
                let col = video
                    .color
                    .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
                shape = Some((video.width, video.height));
                for sample in &video_samples {
                    match &fourcc {
                        b"b64a" => {
                            let pic = crate::footage::unpack_b64a(sample, video.width, video.height)?;
                            frames.push(pic.to_rgb24());
                        }
                        b"v210" => {
                            let yuv = crate::footage::unpack_v210(sample, video.width, video.height, col)?;
                            frames.push(yuv.to_rgb24());
                        }
                        other if crate::footage::yuv16_chroma_for_fourcc(other).is_some() => {
                            let chroma = crate::footage::yuv16_chroma_for_fourcc(other).unwrap();
                            let yuv = crate::footage::unpack_yuv16(
                                sample,
                                video.width,
                                video.height,
                                chroma,
                                col,
                            )?;
                            frames.push(yuv.to_rgb24());
                        }
                        _ => {
                            return Err(format!(
                                "Unsupported Matroska uncompressed FourCC {}",
                                String::from_utf8_lossy(&fourcc)
                            ));
                        }
                    }
                }
            } else {
                let (w, h, decoded) = hevc::decode_hvcc_samples(&video.private, &video_samples)?;
                shape = Some((w, h));
                frames = decoded;
            }
        }
        if frames.is_empty() {
            return Err("Matroska contains no decodable pictures".into());
        }
        if frames.len() == ticks.len() && frames.len() > 1 {
            let mut ordered: Vec<(i64, usize, Vec<u8>)> = ticks
                .iter()
                .copied()
                .enumerate()
                .zip(frames)
                .map(|((idx, tick), frame)| (tick, idx, frame))
                .collect();
            ordered.sort_by_key(|(tick, idx, _)| (*tick, *idx));
            ticks.clear();
            frames = Vec::with_capacity(ordered.len());
            for (tick, _, frame) in ordered {
                ticks.push(tick);
                frames.push(frame);
            }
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
        (width, height, fps)
    } else {
        (0, 0, (0, 1))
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
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio: soundtracks,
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

/// Streaming RIFF AVI audio reader: walks `hdrl` and `movi` chunk headers via
/// `File::seek` without reading the whole file or video chunks into memory.
pub(crate) fn read_avi_audio_only(path: &Path) -> Result<Vec<Soundtrack>, String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (streams, _) = scan_avi_headers_streaming(&mut file)?;
    let audio_count = streams.iter().filter(|s| s.kind == *b"auds").count();
    let mut audio = Vec::with_capacity(audio_count);
    for idx in 0..audio_count {
        if let Some((sound, _, _)) = read_avi_audio_track_inner(path, idx, None)? {
            audio.push(sound);
        }
    }
    Ok(audio)
}

pub(crate) fn read_avi_audio_track(
    path: &Path,
    audio_track_index: usize,
    budget_bytes: Option<u64>,
) -> Result<(Soundtrack, u64, u64), String> {
    read_avi_audio_track_inner(path, audio_track_index, budget_bytes)?
        .ok_or_else(|| format!("AVI audio track {audio_track_index} contains no samples"))
}

fn scan_avi_headers_streaming(
    file: &mut std::fs::File,
) -> Result<(Vec<Stream>, Option<(u64, u64)>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 12 {
        return Err("Not an AVI file".into());
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut riff_hdr = [0u8; 12];
    file.read_exact(&mut riff_hdr).map_err(|e| e.to_string())?;
    if &riff_hdr[..4] != b"RIFF" || &riff_hdr[8..12] != b"AVI " {
        return Err("Not an AVI file".into());
    }
    let riff_end = 8u64
        .saturating_add(u64::from(u32::from_le_bytes([
            riff_hdr[4],
            riff_hdr[5],
            riff_hdr[6],
            riff_hdr[7],
        ])))
        .min(file_len);
    let mut streams = Vec::new();
    let mut movi_span = None;
    let mut pos = 12u64;
    while pos + 8 <= riff_end {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut ch = [0u8; 8];
        file.read_exact(&mut ch).map_err(|e| e.to_string())?;
        let tag = &ch[0..4];
        let size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        let bstart = pos + 8;
        let bend = bstart.saturating_add(size).min(riff_end);
        if tag == b"LIST" && bend >= bstart + 4 {
            let mut kind = [0u8; 4];
            file.read_exact(&mut kind).map_err(|e| e.to_string())?;
            if &kind == b"hdrl" && (bend - bstart) <= 16 * 1024 * 1024 {
                let mut hdrl = vec![0u8; (bend - bstart - 4) as usize];
                file.read_exact(&mut hdrl).map_err(|e| e.to_string())?;
                chunks(&hdrl, 0, hdrl.len(), |child, body| {
                    if child == b"LIST" && body.get(..4) == Some(b"strl") {
                        streams.push(stream(&body[4..])?);
                    }
                    Ok(())
                })?;
            } else if &kind == b"movi" {
                movi_span = Some((bstart + 4, bend));
            }
        }
        pos = bend + (size & 1);
    }
    Ok((streams, movi_span))
}

fn read_avi_audio_track_inner(
    path: &Path,
    audio_track_index: usize,
    budget_bytes: Option<u64>,
) -> Result<Option<(Soundtrack, u64, u64)>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (streams, movi_span) = scan_avi_headers_streaming(&mut file)?;
    let Some((target_stream_idx, s)) = streams
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == *b"auds")
        .nth(audio_track_index)
    else {
        return Err(format!("AVI audio track {audio_track_index} does not exist"));
    };
    let Some((mstart, mend)) = movi_span else {
        return Ok(None);
    };
    let format = &s.format;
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
    if codec == 0x00ff && format.len() >= 18 {
        let cb_size = usize::from(u16le(format, 16)?);
        if cb_size >= 2 {
            let extra = format
                .get(18..18 + cb_size)
                .ok_or("Truncated AVI AAC configuration")?;
            crate::media_pipeline::aac_lc::validate_aac_lc_config(extra)?;
        }
    }

    let is_aac = codec == 0x00ff;
    let is_raw_pcm = !matches!(codec, 0x00ff | 0x0050 | 0x0055 | 0x2000);
    let mut aac_dec = if is_aac {
        Some(crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(
            channels, rate,
        )?)
    } else {
        None
    };
    let mut audio_bytes: Vec<u8> = Vec::new();
    let mut pcm_stream: Vec<f32> = Vec::new();
    let mut bytes_read = 0u64;
    let mut decode_peak_bytes = 0u64;
    let mut mp = mstart;
    while mp + 8 <= mend {
        file.seek(SeekFrom::Start(mp)).map_err(|e| e.to_string())?;
        let mut ch = [0u8; 8];
        file.read_exact(&mut ch).map_err(|e| e.to_string())?;
        let tag = &ch[0..4];
        let size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        let bstart = mp + 8;
        let bend = bstart.saturating_add(size).min(mend);
        if tag == b"LIST" && size >= 4 {
            mp = bstart + 4;
            continue;
        }
        let idx_opt = std::str::from_utf8(&tag[..2])
            .ok()
            .and_then(|t| t.parse::<usize>().ok());
        if idx_opt == Some(target_stream_idx) && &tag[2..] == b"wb" {
            let chunk_len = (bend - bstart) as usize;
            let mut payload = vec![0u8; chunk_len];
            file.read_exact(&mut payload).map_err(|e| e.to_string())?;
            bytes_read = bytes_read.saturating_add(chunk_len as u64);
            if is_raw_pcm {
                let decoded_chunk = pcm_samples(&payload, codec, bits)?;
                pcm_stream.extend(decoded_chunk);
                let live = (pcm_stream.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(chunk_len as u64);
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "AVI audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
            } else if let Some(dec) = aac_dec.as_mut() {
                dec.decode_frame(&payload, &mut pcm_stream)?;
                let live = (pcm_stream.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(chunk_len as u64)
                    .saturating_add(dec.state_bytes());
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "AVI AAC audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
            } else {
                decode_peak_bytes = decode_peak_bytes.max(bytes_read);
                if let Some(limit) = budget_bytes {
                    if bytes_read > limit {
                        return Err(format!(
                            "AVI audio track exceeds the current memory budget ({bytes_read} compressed bytes, ceiling {limit} bytes)"
                        ));
                    }
                }
                audio_bytes.extend_from_slice(&payload);
            }
        }
        mp = bend + (size & 1);
    }

    if bytes_read == 0 {
        return Ok(None);
    }
    let (mut sound_rate, mut sound_channels) = (rate, channels);
    let samples = if is_raw_pcm || is_aac {
        pcm_stream
    } else {
        let decoded_pcm = match codec {
            0x0050 => {
                let decoded = crate::media_pipeline::mp2::decode_pcm(&audio_bytes)?;
                sound_rate = decoded.sample_rate;
                sound_channels = decoded.channels;
                decoded.samples
            }
            0x0055 => {
                let decoded =
                    disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&audio_bytes)?;
                sound_rate = decoded.sample_rate;
                sound_channels = decoded.channels;
                decoded.samples
            }
            0x2000 => {
                let decoded = crate::media_pipeline::ac3::decode_pcm(&audio_bytes)?;
                if decoded.sample_rate != rate || decoded.channels != channels {
                    return Err("AVI AC-3 audio format disagrees with stream header".into());
                }
                let count = decoded.planes.first().map_or(0, Vec::len);
                let mut pcm = Vec::with_capacity(count * channels);
                for frame in 0..count {
                    for plane in &decoded.planes {
                        pcm.push(f32::from(plane[frame]) / 32768.0);
                    }
                }
                pcm
            }
            _ => unreachable!(),
        };
        let pcm_bytes =
            (decoded_pcm.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
        decode_peak_bytes = decode_peak_bytes.max(bytes_read.saturating_add(pcm_bytes));
        decoded_pcm
    };
    if samples.len() % sound_channels != 0 {
        return Err("AVI audio channel alignment mismatch".into());
    }
    if let Some(limit) = budget_bytes {
        if decode_peak_bytes > limit {
            return Err(format!(
                "Decoded AVI audio track peak exceeds the current memory budget ({decode_peak_bytes} bytes, ceiling {limit} bytes)"
            ));
        }
    }
    let mut sound = Soundtrack::new(sound_rate, sound_channels, samples);
    sound.name = format!("Sound {}", audio_track_index + 1);
    sound.language = *b"und";
    Ok(Some((sound, bytes_read, decode_peak_bytes)))
}

/// Precision reader for RIFF AVI preserving 10-bit 4:2:2 `v210`, 32-bit BGRA alpha,
/// and planar H.264 YUV without unnecessary RGB24 truncation.
pub(crate) fn read_avi_precision(path: &Path) -> Result<crate::footage::PrecisionClip, String> {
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
    let v210 = matches!(&video.handler, b"v210" | b"V210")
        || video.format.get(16..20).is_some_and(|c| c == b"v210" || c == b"V210");
    let yuv16_chroma = crate::footage::yuv16_chroma_for_fourcc(&video.handler)
        .or_else(|| video.format.get(16..20).and_then(crate::footage::yuv16_chroma_for_fourcc));
    let raw_dib = (video.handler == [0; 4] || video.handler == *b"DIB ") && video.format.len() >= 40;
    let depth = if video.format.len() >= 16 { u16le(&video.format, 14)? } else { 0 };
    if v210 || yuv16_chroma.is_some() || (raw_dib && depth == 32 && u32le(&video.format, 16)? == 0) {
        let width = u32le(&video.format, 4)? as usize;
        let raw_height = u32le(&video.format, 8)? as i32;
        let height = raw_height.unsigned_abs() as usize;
        let top_down = raw_height < 0;
        let movi = movie.ok_or("AVI has no movie data")?;
        let mut frames = Vec::new();
        chunks(movi, 0, movi.len(), |tag, payload| {
            let index = std::str::from_utf8(&tag[..2])
                .ok()
                .and_then(|s| s.parse::<usize>().ok());
            if index == Some(video_index) && (&tag[2..] == b"db" || &tag[2..] == b"dc") {
                if v210 {
                    let yuv = crate::footage::unpack_v210(
                        payload,
                        width,
                        height,
                        disc_library::time_remap::ColorMetadata::bt709(),
                    )?;
                    frames.push(crate::footage::PrecisionFrame::Yuv(yuv));
                } else if let Some(chroma) = yuv16_chroma {
                    let yuv = crate::footage::unpack_yuv16(
                        payload,
                        width,
                        height,
                        chroma,
                        disc_library::time_remap::ColorMetadata::bt709(),
                    )?;
                    frames.push(crate::footage::PrecisionFrame::Yuv(yuv));
                } else {
                    let stride = (width * 4 + 3) & !3;
                    if payload.len() < stride * height {
                        return Err("Truncated 32-bit BGRA AVI frame".into());
                    }
                    let mut rgb = Vec::with_capacity(width * height);
                    let mut alpha = Vec::with_capacity(width * height);
                    for y in 0..height {
                        let sy = if top_down { y } else { height - 1 - y };
                        for x in 0..width {
                            let at = sy * stride + x * 4;
                            rgb.push(disc_library::time_remap::Colour::new(
                                u16::from(payload[at + 2]) * 257,
                                u16::from(payload[at + 1]) * 257,
                                u16::from(payload[at]) * 257,
                            ));
                            alpha.push(u16::from(payload[at + 3]) * 257);
                        }
                    }
                    frames.push(crate::footage::PrecisionFrame::Rgb16(
                        disc_library::time_remap::Picture::with_alpha(
                            width as u32,
                            height as u32,
                            rgb,
                            Some(alpha),
                        )
                        .map_err(|e| e.to_string())?,
                    ));
                }
            }
            Ok(())
        })?;
        if frames.is_empty() {
            return Err("AVI contains no decodable frames".into());
        }
        let standard = read_avi(path)?;
        return Ok(crate::footage::PrecisionClip {
            width,
            height,
            fps: (video.rate, video.scale),
            bit_depth: if yuv16_chroma.is_some() {
                16
            } else if v210 {
                10
            } else {
                8
            },
            chroma: if let Some(ch) = yuv16_chroma {
                ch
            } else if v210 {
                disc_library::time_remap::ChromaSubsampling::Yuv422
            } else {
                disc_library::time_remap::ChromaSubsampling::Yuv444
            },
            has_alpha: !v210 && yuv16_chroma.is_none(),
            color: disc_library::time_remap::ColorMetadata::bt709(),
            frames,
            audio: standard.audio,
        });
    }
    let standard = read_avi(path)?;
    let mut frames = Vec::with_capacity(standard.frames.len());
    for rgb in &standard.frames {
        frames.push(crate::footage::PrecisionFrame::Rgb16(
            disc_library::time_remap::Picture::from_rgb24(standard.width, standard.height, rgb)
                .map_err(|e| e.to_string())?,
        ));
    }
    Ok(crate::footage::PrecisionClip {
        width: standard.width,
        height: standard.height,
        fps: standard.fps,
        bit_depth: 8,
        chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
        has_alpha: false,
        color: disc_library::time_remap::ColorMetadata::bt709(),
        frames,
        audio: standard.audio,
    })
}

/// Precision reader for Matroska preserving 10/12-bit HEVC, 4:2:2/4:4:4 chroma,
/// 16-bit RGBA `b64a` / 10-bit `v210`, planar AVC, and EBML `Colour` metadata.
pub(crate) fn read_matroska_precision(path: &Path) -> Result<crate::footage::PrecisionClip, String> {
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
    let audio = read_matroska_audio_only(path).unwrap_or_default();
    let Some(video) = tracks.iter().find(|t| t.kind == 1) else {
        if audio.is_empty() {
            return Err("Matroska has no video or audio track".into());
        }
        return Ok(crate::footage::PrecisionClip {
            width: 0,
            height: 0,
            fps: (0, 1),
            bit_depth: 8,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
            has_alpha: false,
            color: disc_library::time_remap::ColorMetadata::bt709(),
            frames: Vec::new(),
            audio,
        });
    };
    let mut video_samples = Vec::new();
    let mut ticks = Vec::new();
    let default_frame_ticks = (video.default_duration > 0 && scale > 0)
        .then(|| video.default_duration / scale)
        .filter(|v| *v > 0);
    for cluster in clusters {
        let mut base = 0u64;
        elements(&cluster, 0, cluster.len(), |id, p| {
            if id == 0xE7 {
                base = ebml_uint(p)?;
            }
            let block_and_dur = if id == 0xA3 {
                Some((p.to_vec(), None))
            } else if id == 0xA0 {
                let mut blk = None;
                let mut dur = None;
                elements(p, 0, p.len(), |child, body| {
                    match child {
                        0xA1 => blk = Some(body.to_vec()),
                        0x9B => dur = Some(ebml_uint(body)?),
                        _ => {}
                    }
                    Ok(())
                })?;
                blk.map(|b| (b, dur))
            } else {
                None
            };
            if let Some((blk, dur)) = block_and_dur {
                let (number, relative, parts) = block_frames(&blk)?;
                if number == video.number {
                    let time = i64::try_from(base)
                        .map_err(|_| "Matroska timestamp overflow")?
                        .checked_add(i64::from(relative))
                        .ok_or("Matroska timestamp overflow")?;
                    let duration = dur.or_else(|| {
                        default_frame_ticks.and_then(|t| t.checked_mul(parts.len() as u64))
                    });
                    for (idx, body) in parts.iter().enumerate() {
                        video_samples.push(body.to_vec());
                        let offset = duration.unwrap_or(0).saturating_mul(idx as u64)
                            / parts.len().max(1) as u64;
                        ticks.push(time.saturating_add(offset as i64));
                    }
                }
            }
            Ok(())
        })?;
    }
    let container_color = video.color;
    let fallback_color = container_color.unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    let (width, height, bit_depth, chroma, has_alpha, color, mut frames) = match video.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let (w, h, decoded) = hevc::decode_hvcc_precision(&video.private, &video_samples)?;
            let first = decoded.first().ok_or("Matroska HEVC stream contains no pictures")?;
            let bd = first.bit_depth;
            let ch = first.chroma;
            let col = container_color.unwrap_or(first.color);
            let mut out = Vec::with_capacity(decoded.len());
            for f in decoded {
                out.push(crate::footage::PrecisionFrame::Yuv(
                    disc_library::time_remap::YuvPicture::new(
                        f.width as u32,
                        f.height as u32,
                        f.bit_depth,
                        f.chroma,
                        col,
                        f.y,
                        f.cb,
                        f.cr,
                        None,
                    )
                    .map_err(|e| e.to_string())?,
                ));
            }
            (w, h, bd, ch, false, col, out)
        }
        "V_MPEG4/ISO/AVC" => {
            let mut dec =
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.private)?;
            let mut out = Vec::with_capacity(video_samples.len());
            let mut dims = None;
            for sample in &video_samples {
                let f = dec.decode_avcc_sample(sample)?;
                dims = Some((f.width, f.height));
                out.push(crate::footage::PrecisionFrame::Yuv(
                    disc_library::time_remap::YuvPicture::from_yuv420p8(
                        f.width,
                        f.height,
                        fallback_color,
                        &f.y,
                        &f.u,
                        &f.v,
                    )
                    .map_err(|e| e.to_string())?,
                ));
            }
            let (w, h) = dims.ok_or("Matroska AVC contains no pictures")?;
            (
                w,
                h,
                8u8,
                disc_library::time_remap::ChromaSubsampling::Yuv420,
                false,
                fallback_color,
                out,
            )
        }
        "V_UNCOMPRESSED" => {
            let fourcc = if video.uncompressed_fourcc != [0; 4] {
                video.uncompressed_fourcc
            } else if video.private.len() >= 4 {
                [video.private[0], video.private[1], video.private[2], video.private[3]]
            } else {
                return Err("Matroska V_UNCOMPRESSED lacks FourCC".into());
            };
            match &fourcc {
                b"b64a" => {
                    let mut out = Vec::with_capacity(video_samples.len());
                    for sample in &video_samples {
                        out.push(crate::footage::PrecisionFrame::Rgb16(
                            crate::footage::unpack_b64a(sample, video.width, video.height)?,
                        ));
                    }
                    (
                        video.width,
                        video.height,
                        16u8,
                        disc_library::time_remap::ChromaSubsampling::Yuv444,
                        true,
                        fallback_color,
                        out,
                    )
                }
                b"v210" => {
                    let mut out = Vec::with_capacity(video_samples.len());
                    for sample in &video_samples {
                        out.push(crate::footage::PrecisionFrame::Yuv(
                            crate::footage::unpack_v210(sample, video.width, video.height, fallback_color)?,
                        ));
                    }
                    (
                        video.width,
                        video.height,
                        10u8,
                        disc_library::time_remap::ChromaSubsampling::Yuv422,
                        false,
                        fallback_color,
                        out,
                    )
                }
                other if crate::footage::yuv16_chroma_for_fourcc(other).is_some() => {
                    let chroma = crate::footage::yuv16_chroma_for_fourcc(other).unwrap();
                    let mut out = Vec::with_capacity(video_samples.len());
                    for sample in &video_samples {
                        out.push(crate::footage::PrecisionFrame::Yuv(
                            crate::footage::unpack_yuv16(
                                sample,
                                video.width,
                                video.height,
                                chroma,
                                fallback_color,
                            )?,
                        ));
                    }
                    (
                        video.width,
                        video.height,
                        16u8,
                        chroma,
                        false,
                        fallback_color,
                        out,
                    )
                }
                _ => {
                    return Err(format!(
                        "Unsupported Matroska uncompressed FourCC {}",
                        String::from_utf8_lossy(&fourcc)
                    ));
                }
            }
        }
        other => return Err(format!("Unsupported Matroska video codec {other}")),
    };
    if frames.is_empty() {
        return Err("Matroska contains no decodable pictures".into());
    }
    if frames.len() == ticks.len() && frames.len() > 1 {
        let mut ordered: Vec<(i64, usize, crate::footage::PrecisionFrame)> = ticks
            .iter()
            .copied()
            .enumerate()
            .zip(frames)
            .map(|((idx, tick), frame)| (tick, idx, frame))
            .collect();
        ordered.sort_by_key(|(tick, idx, _)| (*tick, *idx));
        ticks.clear();
        frames = Vec::with_capacity(ordered.len());
        for (tick, _, frame) in ordered {
            ticks.push(tick);
            frames.push(frame);
        }
    }
    let fps = if video.default_duration > 0 {
        let num = 1_000_000_000u64;
        let den = video.default_duration;
        let (mut a, mut b) = (num, den);
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        (
            u32::try_from(num / a).unwrap_or(25),
            u32::try_from(den / a).unwrap_or(1),
        )
    } else if ticks.len() > 1 {
        let elapsed = ticks.last().copied().unwrap_or(0) - ticks[0];
        if elapsed <= 0 || scale == 0 {
            (25, 1)
        } else {
            let num = (ticks.len() as u64 - 1).saturating_mul(1_000_000_000);
            let den = (elapsed as u64).saturating_mul(scale);
            let (mut a, mut b) = (num, den);
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            (
                u32::try_from(num / a).unwrap_or(25),
                u32::try_from(den / a).unwrap_or(1),
            )
        }
    } else {
        (25, 1)
    };
    Ok(crate::footage::PrecisionClip {
        width,
        height,
        fps,
        bit_depth,
        chroma,
        has_alpha,
        color,
        frames,
        audio,
    })
}

/// Video codec payload carried by the owned RIFF AVI writer.
pub(crate) enum AviVideoCodec<'a> {
    /// Uncompressed 24-bit BGR (`DIB `).
    Rgb24,
    /// Uncompressed 32-bit BGRA with alpha (`DIB `).
    Rgba32,
    /// 10-bit 4:2:2 packed `v210`.
    V210,
    /// Uncompressed 16-bit planar YCbCr (`P016`, `Y216`, or `Y416`).
    Yuv16 {
        chroma: disc_library::time_remap::ChromaSubsampling,
    },
    /// Length-prefixed H.264/AVC samples with `avcC` configuration extra bytes.
    H264 { avcc: &'a [u8] },
}

/// Lightweight file-offset index for on-demand Matroska frame decoding with
/// zero whole-clip frame residency.
pub(crate) struct MkvPrecisionIndex {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) fps: (u32, u32),
    pub(crate) bit_depth: u8,
    pub(crate) chroma: disc_library::time_remap::ChromaSubsampling,
    pub(crate) has_alpha: bool,
    pub(crate) color: disc_library::time_remap::ColorMetadata,
    pub(crate) codec: String,
    pub(crate) private: Vec<u8>,
    pub(crate) fourcc: [u8; 4],
    /// Display-ordered `(file_offset, byte_len, is_keyframe)` entries.
    pub(crate) frames: Vec<(u64, usize, bool)>,
    pub(crate) audio_tracks: usize,
    pub(crate) audio_track_estimated_bytes: Vec<u64>,
    pub(crate) audio_track_compressed_bytes: Vec<u64>,
    pub(crate) audio_track_decode_peak_bytes: Vec<u64>,
    pub(crate) estimated_audio_bytes: u64,
}

fn read_vint_file(file: &mut std::fs::File, mask: bool) -> Result<Option<(u64, usize)>, String> {
    use std::io::Read;
    let mut first = [0u8; 1];
    let n = file.read(&mut first).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    let b0 = first[0];
    if b0 == 0 {
        return Err("Invalid EBML VINT leading zero".into());
    }
    let len = b0.leading_zeros() as usize + 1;
    if len > 8 {
        return Err("Invalid EBML VINT length".into());
    }
    let mut val = if mask {
        u64::from(b0 & ((1u8 << (8 - len)) - 1))
    } else {
        u64::from(b0)
    };
    if len > 1 {
        let mut rest = [0u8; 7];
        file.read_exact(&mut rest[..len - 1])
            .map_err(|e| e.to_string())?;
        for &b in &rest[..len - 1] {
            val = (val << 8) | u64::from(b);
        }
    }
    let unknown = mask && val == ((1u64 << (7 * len)) - 1);
    Ok(Some((if unknown { u64::MAX } else { val }, len)))
}

/// Header-only Matroska indexer: reads only EBML `Info`, `Tracks`, and block
/// headers via `File` seeking without decoding pixels or buffering compressed
/// video frames in RAM.
pub(crate) fn probe_matroska_precision_index(path: &Path) -> Result<MkvPrecisionIndex, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut tracks = Vec::new();
    let mut scale = 1_000_000u64;
    let mut cluster_spans: Vec<(u64, u64)> = Vec::new();

    // Top-level walk: find Segment (0x18538067) and scan its children.
    let mut pos = 0u64;
    while pos < file_len {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let Some((id, id_len)) = read_vint_file(&mut file, false)? else {
            break;
        };
        let Some((size, sz_len)) = read_vint_file(&mut file, true)? else {
            break;
        };
        let body_start = pos + (id_len + sz_len) as u64;
        let body_end = if size == u64::MAX {
            file_len
        } else {
            body_start.saturating_add(size).min(file_len)
        };
        if id == 0x18538067 {
            let mut cpos = body_start;
            while cpos < body_end {
                file.seek(SeekFrom::Start(cpos)).map_err(|e| e.to_string())?;
                let Some((cid, cid_len)) = read_vint_file(&mut file, false)? else {
                    break;
                };
                let Some((csize, csz_len)) = read_vint_file(&mut file, true)? else {
                    break;
                };
                let cbody_start = cpos + (cid_len + csz_len) as u64;
                let cbody_end = if csize == u64::MAX {
                    body_end
                } else {
                    cbody_start.saturating_add(csize).min(body_end)
                };
                match cid {
                    0x1549A966 if cbody_end - cbody_start <= 4 * 1024 * 1024 => {
                        let mut buf = vec![0u8; (cbody_end - cbody_start) as usize];
                        file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                        elements(&buf, 0, buf.len(), |k, v| {
                            if k == 0x2AD7B1 {
                                scale = ebml_uint(v)?;
                            }
                            Ok(())
                        })?;
                    }
                    0x1654AE6B if cbody_end - cbody_start <= 16 * 1024 * 1024 => {
                        let mut buf = vec![0u8; (cbody_end - cbody_start) as usize];
                        file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                        elements(&buf, 0, buf.len(), |k, v| {
                            if k == 0xAE {
                                tracks.push(mkv_track(v)?);
                            }
                            Ok(())
                        })?;
                    }
                    0x1F43B675 => {
                        cluster_spans.push((cbody_start, cbody_end));
                    }
                    _ => {}
                }
                cpos = cbody_end;
            }
            break;
        }
        pos = body_end;
    }

    let video = tracks
        .iter()
        .find(|t| t.kind == 1)
        .ok_or("Matroska has no video track")?;
    let mut audio_tracks_meta: Vec<_> = tracks.iter().filter(|t| t.kind == 2).collect();
    audio_tracks_meta.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.default_track) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let mut audio_compressed_bytes = vec![0u64; audio_tracks_meta.len()];
    let mut audio_max_block_bytes = vec![0u64; audio_tracks_meta.len()];

    let default_frame_ticks = (video.default_duration > 0 && scale > 0)
        .then(|| video.default_duration / scale)
        .filter(|v| *v > 0);

    // Scan cluster headers & block headers only (seeking over payloads).
    let mut raw_entries: Vec<(i64, usize, u64, usize, bool)> = Vec::new();
    for (cstart, cend) in cluster_spans {
        let mut base = 0u64;
        let mut p = cstart;
        while p < cend {
            file.seek(SeekFrom::Start(p)).map_err(|e| e.to_string())?;
            let Some((id, id_len)) = read_vint_file(&mut file, false)? else {
                break;
            };
            let Some((size, sz_len)) = read_vint_file(&mut file, true)? else {
                break;
            };
            let bstart = p + (id_len + sz_len) as u64;
            let bend = if size == u64::MAX {
                cend
            } else {
                bstart.saturating_add(size).min(cend)
            };
            if id == 0xE7 && bend - bstart <= 8 {
                let mut buf = vec![0u8; (bend - bstart) as usize];
                file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                base = ebml_uint(&buf)?;
            } else if id == 0xA3 || id == 0xA0 {
                // Locate actual Block payload offset/len and optional BlockDuration
                let (blk_off, blk_len, blk_dur, is_simple) = if id == 0xA3 {
                    (bstart, (bend - bstart) as usize, None, true)
                } else {
                    let mut gp = bstart;
                    let mut found_blk = None;
                    let mut found_dur = None;
                    while gp < bend {
                        file.seek(SeekFrom::Start(gp)).map_err(|e| e.to_string())?;
                        let Some((gid, gid_len)) = read_vint_file(&mut file, false)? else {
                            break;
                        };
                        let Some((gsize, gsz_len)) = read_vint_file(&mut file, true)? else {
                            break;
                        };
                        let gb_start = gp + (gid_len + gsz_len) as u64;
                        let gb_end = if gsize == u64::MAX {
                            bend
                        } else {
                            gb_start.saturating_add(gsize).min(bend)
                        };
                        if gid == 0xA1 {
                            found_blk = Some((gb_start, (gb_end - gb_start) as usize));
                        } else if gid == 0x9B && gb_end - gb_start <= 8 {
                            let mut buf = vec![0u8; (gb_end - gb_start) as usize];
                            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                            found_dur = Some(ebml_uint(&buf)?);
                        }
                        gp = gb_end;
                    }
                    match found_blk {
                        Some((bo, bl)) => (bo, bl, found_dur, false),
                        None => {
                            p = bend;
                            continue;
                        }
                    }
                };
                if blk_len >= 4 {
                    file.seek(SeekFrom::Start(blk_off)).map_err(|e| e.to_string())?;
                    let Some((track_num, tv_len)) = read_vint_file(&mut file, true)? else {
                        p = bend;
                        continue;
                    };
                    if let Some(ai) = audio_tracks_meta.iter().position(|t| t.number == track_num) {
                        let payload_b = blk_len.saturating_sub(tv_len + 3) as u64;
                        audio_compressed_bytes[ai] =
                            audio_compressed_bytes[ai].saturating_add(payload_b);
                        audio_max_block_bytes[ai] = audio_max_block_bytes[ai].max(blk_len as u64);
                    }
                    if track_num == video.number && tv_len + 3 <= blk_len {
                        let mut hdr3 = [0u8; 3];
                        file.read_exact(&mut hdr3).map_err(|e| e.to_string())?;
                        let rel = i16::from_be_bytes([hdr3[0], hdr3[1]]);
                        let flags = hdr3[2];
                        let keyframe = if is_simple { (flags & 0x80) != 0 } else { true };
                        let lacing = (flags >> 1) & 0x03;
                        let time = i64::try_from(base)
                            .map_err(|_| "Matroska timestamp overflow")?
                            .checked_add(i64::from(rel))
                            .ok_or("Matroska timestamp overflow")?;
                        if lacing == 0 {
                            let payload_off = blk_off + (tv_len + 3) as u64;
                            let payload_len = blk_len - (tv_len + 3);
                            let idx = raw_entries.len();
                            raw_entries.push((time, idx, payload_off, payload_len, keyframe));
                        } else {
                            // Laced block: parse lace header only to record exact frame spans.
                            let mut full = vec![0u8; blk_len];
                            file.seek(SeekFrom::Start(blk_off)).map_err(|e| e.to_string())?;
                            file.read_exact(&mut full).map_err(|e| e.to_string())?;
                            let (_, _, parts) = block_frames(&full)?;
                            let dur = blk_dur.or_else(|| {
                                default_frame_ticks.and_then(|t| t.checked_mul(parts.len() as u64))
                            });
                            let base_ptr = full.as_ptr() as usize;
                            for (pi, part) in parts.iter().enumerate() {
                                let rel_off = (part.as_ptr() as usize) - base_ptr;
                                let off_t = dur.unwrap_or(0).saturating_mul(pi as u64)
                                    / parts.len().max(1) as u64;
                                let idx = raw_entries.len();
                                raw_entries.push((
                                    time.saturating_add(off_t as i64),
                                    idx,
                                    blk_off + rel_off as u64,
                                    part.len(),
                                    keyframe && pi == 0,
                                ));
                            }
                        }
                    }
                }
            }
            p = bend;
        }
    }
    if raw_entries.is_empty() {
        return Err("Matroska contains no video frames".into());
    }
    raw_entries.sort_by_key(|&(tick, idx, _, _, _)| (tick, idx));

    let fps = if video.default_duration > 0 {
        let num = 1_000_000_000u64;
        let den = video.default_duration;
        let (mut a, mut b) = (num, den);
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        (
            u32::try_from(num / a).unwrap_or(25),
            u32::try_from(den / a).unwrap_or(1),
        )
    } else if raw_entries.len() > 1 {
        let elapsed = raw_entries.last().map_or(0, |e| e.0) - raw_entries[0].0;
        if elapsed <= 0 || scale == 0 {
            (25, 1)
        } else {
            let num = (raw_entries.len() as u64 - 1).saturating_mul(1_000_000_000);
            let den = (elapsed as u64).saturating_mul(scale);
            let (mut a, mut b) = (num, den);
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            (
                u32::try_from(num / a).unwrap_or(25),
                u32::try_from(den / a).unwrap_or(1),
            )
        }
    } else {
        (25, 1)
    };

    let fallback_color = video
        .color
        .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    let fourcc = if video.uncompressed_fourcc != [0; 4] {
        video.uncompressed_fourcc
    } else if video.private.len() >= 4 {
        [
            video.private[0],
            video.private[1],
            video.private[2],
            video.private[3],
        ]
    } else {
        [0; 4]
    };

    let (bit_depth, chroma, has_alpha, color) = match video.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let cfg = crate::hevc_av1::parse_hvcc(&video.private)?;
            let ch = match cfg.chroma_format {
                2 => disc_library::time_remap::ChromaSubsampling::Yuv422,
                3 => disc_library::time_remap::ChromaSubsampling::Yuv444,
                _ => disc_library::time_remap::ChromaSubsampling::Yuv420,
            };
            let sps_col = cfg
                .arrays
                .iter()
                .filter(|a| a.unit_type == crate::hevc_av1::SEQUENCE_PARAMETER_SET)
                .flat_map(|a| a.units.iter())
                .find_map(|nal| hevc::probe_sps_color(nal).ok());
            (
                cfg.bit_depth_luma.max(8),
                ch,
                false,
                video.color.or(sps_col).unwrap_or(fallback_color),
            )
        }
        "V_MPEG4/ISO/AVC" => (
            8u8,
            disc_library::time_remap::ChromaSubsampling::Yuv420,
            false,
            fallback_color,
        ),
        "V_UNCOMPRESSED" => match &fourcc {
            b"b64a" => (
                16u8,
                disc_library::time_remap::ChromaSubsampling::Yuv444,
                true,
                fallback_color,
            ),
            b"v210" => (
                10u8,
                disc_library::time_remap::ChromaSubsampling::Yuv422,
                false,
                fallback_color,
            ),
            other if crate::footage::yuv16_chroma_for_fourcc(other).is_some() => (
                16u8,
                crate::footage::yuv16_chroma_for_fourcc(other).unwrap(),
                false,
                fallback_color,
            ),
            _ => {
                return Err(format!(
                    "Unsupported Matroska uncompressed FourCC {}",
                    String::from_utf8_lossy(&fourcc)
                ));
            }
        },
        other => return Err(format!("Unsupported Matroska video codec {other}")),
    };

    let duration_secs = (raw_entries.len() as f64) * f64::from(fps.1.max(1)) / f64::from(fps.0.max(1));
    let mut audio_track_estimated_bytes = Vec::with_capacity(audio_tracks_meta.len());
    let mut audio_track_decode_peak_bytes = Vec::with_capacity(audio_tracks_meta.len());
    for (ai, t) in audio_tracks_meta.iter().enumerate() {
        let sr = u64::from(t.rate.max(48_000));
        let ch = t.channels.max(1) as u64;
        let est_pcm = ((duration_secs * sr as f64).ceil() as u64).saturating_mul(ch * 4);
        let compressed = audio_compressed_bytes[ai];
        let max_blk = audio_max_block_bytes[ai];
        let streaming = matches!(
            t.codec.as_str(),
            "A_AAC"
                | "A_AAC/MPEG4/LC"
                | "A_AAC/MPEG2/LC"
                | "A_ALAC"
                | "A_PCM/FLOAT/IEEE"
                | "A_PCM/INT/LIT"
                | "A_PCM/INT/BIG"
        );
        let decode_peak = if streaming {
            est_pcm.saturating_add(max_blk.max(64 * 1024))
        } else {
            est_pcm.saturating_add(compressed)
        };
        audio_track_estimated_bytes.push(est_pcm);
        audio_track_decode_peak_bytes.push(decode_peak);
    }
    let estimated_audio_bytes: u64 = audio_track_estimated_bytes.iter().copied().sum();

    Ok(MkvPrecisionIndex {
        width: video.width,
        height: video.height,
        fps,
        bit_depth,
        chroma,
        has_alpha,
        color,
        codec: video.codec.clone(),
        private: video.private.clone(),
        fourcc,
        frames: raw_entries
            .into_iter()
            .map(|(_, _, off, len, kf)| (off, len, kf))
            .collect(),
        audio_tracks: audio_tracks_meta.len(),
        audio_track_estimated_bytes,
        audio_track_compressed_bytes: audio_compressed_bytes,
        audio_track_decode_peak_bytes,
        estimated_audio_bytes,
    })
}

/// Lightweight file-offset index for on-demand RIFF AVI frame decoding.
pub(crate) enum AviFrameEncoding {
    Rgb24 { top_down: bool },
    Rgba32 { top_down: bool },
    V210,
    Yuv16 { chroma: disc_library::time_remap::ChromaSubsampling },
    H264Avcc { avcc: Vec<u8> },
}

pub(crate) struct AviPrecisionIndex {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) fps: (u32, u32),
    pub(crate) bit_depth: u8,
    pub(crate) chroma: disc_library::time_remap::ChromaSubsampling,
    pub(crate) has_alpha: bool,
    pub(crate) encoding: AviFrameEncoding,
    pub(crate) frames: Vec<(u64, usize)>,
    pub(crate) audio_tracks: usize,
    pub(crate) audio_track_estimated_bytes: Vec<u64>,
    pub(crate) audio_track_compressed_bytes: Vec<u64>,
    pub(crate) audio_track_decode_peak_bytes: Vec<u64>,
    pub(crate) estimated_audio_bytes: u64,
}

/// Header-only AVI indexer: reads only `hdrl` and scans `movi` 8-byte chunk
/// headers via `File` seeking without buffering frame payloads in RAM.
pub(crate) fn probe_avi_precision_index(path: &Path) -> Result<Option<AviPrecisionIndex>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 12 {
        return Err("Not an AVI file".into());
    }
    let mut riff_hdr = [0u8; 12];
    file.read_exact(&mut riff_hdr).map_err(|e| e.to_string())?;
    if &riff_hdr[..4] != b"RIFF" || &riff_hdr[8..12] != b"AVI " {
        return Err("Not an AVI file".into());
    }
    let riff_end = 8u64
        .saturating_add(u64::from(u32::from_le_bytes([
            riff_hdr[4],
            riff_hdr[5],
            riff_hdr[6],
            riff_hdr[7],
        ])))
        .min(file_len);

    let mut streams = Vec::new();
    let mut movi_span: Option<(u64, u64)> = None;
    let mut pos = 12u64;
    while pos + 8 <= riff_end {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut ch = [0u8; 8];
        file.read_exact(&mut ch).map_err(|e| e.to_string())?;
        let tag = &ch[0..4];
        let size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(riff_end);
        if tag == b"LIST" && size >= 4 {
            let mut kind = [0u8; 4];
            file.read_exact(&mut kind).map_err(|e| e.to_string())?;
            if &kind == b"hdrl" && size <= 16 * 1024 * 1024 {
                let mut hdrl = vec![0u8; (body_end - body_start - 4) as usize];
                file.read_exact(&mut hdrl).map_err(|e| e.to_string())?;
                chunks(&hdrl, 0, hdrl.len(), |child, body| {
                    if child == b"LIST" && body.get(..4) == Some(b"strl") {
                        streams.push(stream(&body[4..])?);
                    }
                    Ok(())
                })?;
            } else if &kind == b"movi" {
                movi_span = Some((body_start + 4, body_end));
            }
        }
        pos = body_end + (size & 1);
    }

    let video_index = streams
        .iter()
        .position(|s| s.kind == *b"vids")
        .ok_or("AVI has no video stream")?;
    let video = &streams[video_index];
    if video.format.len() < 40 || video.rate == 0 || video.scale == 0 {
        return Ok(None);
    }
    let width = u32le(&video.format, 4)? as usize;
    let raw_height = u32le(&video.format, 8)? as i32;
    let height = raw_height.unsigned_abs() as usize;
    let top_down = raw_height < 0;
    let depth = u16le(&video.format, 14)?;
    let v210 = matches!(&video.handler, b"v210" | b"V210")
        || video.format.get(16..20).is_some_and(|c| c == b"v210" || c == b"V210");
    let yuv16_chroma = crate::footage::yuv16_chroma_for_fourcc(&video.handler)
        .or_else(|| video.format.get(16..20).and_then(crate::footage::yuv16_chroma_for_fourcc));
    let avc = matches!(&video.handler, b"H264" | b"h264" | b"AVC1" | b"avc1");
    let raw_dib = (video.handler == [0; 4] || video.handler == *b"DIB ")
        && u32le(&video.format, 16)? == 0;

    let (bit_depth, chroma, has_alpha, encoding) = if v210 {
        (
            10u8,
            disc_library::time_remap::ChromaSubsampling::Yuv422,
            false,
            AviFrameEncoding::V210,
        )
    } else if let Some(ch) = yuv16_chroma {
        (16u8, ch, false, AviFrameEncoding::Yuv16 { chroma: ch })
    } else if raw_dib && depth == 32 {
        (
            8u8,
            disc_library::time_remap::ChromaSubsampling::Yuv444,
            true,
            AviFrameEncoding::Rgba32 { top_down },
        )
    } else if raw_dib && depth == 24 {
        (
            8u8,
            disc_library::time_remap::ChromaSubsampling::Yuv420,
            false,
            AviFrameEncoding::Rgb24 { top_down },
        )
    } else if avc {
        let header_len = u32le(&video.format, 0)? as usize;
        let config = video.format.get(header_len..).unwrap_or(&[]);
        if config.first() == Some(&1) {
            (
                8u8,
                disc_library::time_remap::ChromaSubsampling::Yuv420,
                false,
                AviFrameEncoding::H264Avcc {
                    avcc: config.to_vec(),
                },
            )
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };

    let (mstart, mend) = movi_span.ok_or("AVI has no movie data")?;
    let mut frames = Vec::new();
    let mut audio_stream_bytes = vec![0u64; streams.len()];
    let mut audio_stream_max_chunk = vec![0u64; streams.len()];
    let mut mp = mstart;
    while mp + 8 <= mend {
        file.seek(SeekFrom::Start(mp)).map_err(|e| e.to_string())?;
        let mut ch = [0u8; 8];
        file.read_exact(&mut ch).map_err(|e| e.to_string())?;
        let tag = &ch[0..4];
        let size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        let bstart = mp + 8;
        let bend = bstart.saturating_add(size).min(mend);
        if tag == b"LIST" && size >= 4 {
            // `rec ` list inside movi
            mp = bstart + 4;
            continue;
        }
        let idx_opt = std::str::from_utf8(&tag[..2])
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if idx_opt == Some(video_index) && (&tag[2..] == b"db" || &tag[2..] == b"dc") {
            frames.push((bstart, (bend - bstart) as usize));
        } else if &tag[2..] == b"wb" {
            if let Some(si) = idx_opt {
                if si < audio_stream_bytes.len() {
                    audio_stream_bytes[si] = audio_stream_bytes[si].saturating_add(size);
                    audio_stream_max_chunk[si] = audio_stream_max_chunk[si].max(size);
                }
            }
        }
        mp = bend + (size & 1);
    }
    if frames.is_empty() {
        return Err("AVI contains no video frames".into());
    }
    let duration_secs =
        (frames.len() as f64) * f64::from(video.scale.max(1)) / f64::from(video.rate.max(1));
    let mut audio_track_estimated_bytes = Vec::new();
    let mut audio_track_compressed_bytes = Vec::new();
    let mut audio_track_decode_peak_bytes = Vec::new();
    for (si, s) in streams.iter().enumerate() {
        if s.kind == *b"auds" {
            let raw_b = audio_stream_bytes[si];
            let max_ch = audio_stream_max_chunk[si];
            let (est, whole_buf) = if s.format.len() >= 16 {
                let codec = u16le(&s.format, 0).unwrap_or(1);
                let channels = u16le(&s.format, 2).unwrap_or(2).max(1) as u64;
                let rate = u32le(&s.format, 4).unwrap_or(48_000).max(1) as u64;
                let bits = u16le(&s.format, 14).unwrap_or(16).max(8) as u64;
                if matches!(codec, 0x0001 | 0x0003) {
                    let bps = (bits / 8).max(1);
                    ((raw_b / bps).saturating_mul(4), false)
                } else {
                    let pcm = ((duration_secs * rate as f64).ceil() as u64)
                        .saturating_mul(channels * 4);
                    let buffered = matches!(codec, 0x0050 | 0x0055 | 0x2000);
                    (pcm, buffered)
                }
            } else {
                (raw_b.saturating_mul(2), true)
            };
            let decode_peak = if whole_buf {
                est.saturating_add(raw_b)
            } else {
                est.saturating_add(max_ch.max(64 * 1024))
            };
            audio_track_estimated_bytes.push(est);
            audio_track_compressed_bytes.push(raw_b);
            audio_track_decode_peak_bytes.push(decode_peak);
        }
    }
    let estimated_audio_bytes: u64 = audio_track_estimated_bytes.iter().copied().sum();
    let audio_tracks = audio_track_estimated_bytes.len();
    Ok(Some(AviPrecisionIndex {
        width,
        height,
        fps: (video.rate, video.scale),
        bit_depth,
        chroma,
        has_alpha,
        encoding,
        frames,
        audio_tracks,
        audio_track_estimated_bytes,
        audio_track_compressed_bytes,
        audio_track_decode_peak_bytes,
        estimated_audio_bytes,
    }))
}

/// Streaming RIFF AVI writer that writes video frames and audio PCM chunks
/// directly to disk without retaining all encoded frames in memory.
pub(crate) struct AviStreamWriter {
    file: std::fs::File,
    chunk_suffix: [u8; 2],
    riff_size_pos: u64,
    avih_frames_pos: u64,
    avih_max_size_pos: u64,
    v_strh_len_pos: u64,
    v_strh_max_size_pos: u64,
    v_strf_img_size_pos: u64,
    audio_strh_len_positions: Vec<u64>,
    movi_size_pos: u64,
    movi_body_start: u64,
    video_frames: u32,
    max_frame_size: u32,
}

impl AviStreamWriter {
    pub(crate) fn create(
        path: &Path,
        width: usize,
        height: usize,
        fps: (u32, u32),
        codec: AviVideoCodec<'_>,
        audio_specs: &[(u32, usize, u16)],
    ) -> Result<Self, String> {
        use std::io::Write;
        if path.exists() {
            return Err("The output already exists".into());
        }
        if width == 0 || height == 0 || fps.0 == 0 || fps.1 == 0 {
            return Err("Invalid AVI video parameters".into());
        }
        let (handler, bi_bits, bi_comp, extra_fmt, chunk_suffix, top_down_neg): (
            [u8; 4],
            u16,
            [u8; 4],
            &[u8],
            [u8; 2],
            bool,
        ) = match codec {
            AviVideoCodec::Rgb24 => (*b"DIB ", 24, [0; 4], &[], *b"db", true),
            AviVideoCodec::Rgba32 => (*b"DIB ", 32, [0; 4], &[], *b"db", true),
            AviVideoCodec::V210 => (*b"v210", 20, *b"v210", &[], *b"db", false),
            AviVideoCodec::Yuv16 { chroma } => {
                let fourcc = crate::footage::yuv16_fourcc(chroma);
                let bits = match chroma {
                    disc_library::time_remap::ChromaSubsampling::Yuv420 => 24,
                    disc_library::time_remap::ChromaSubsampling::Yuv422 => 32,
                    disc_library::time_remap::ChromaSubsampling::Yuv444 => 48,
                };
                (fourcc, bits, fourcc, &[], *b"db", false)
            }
            AviVideoCodec::H264 { avcc } => (*b"H264", 24, *b"H264", avcc, *b"dc", false),
        };

        let mut hdr = Vec::with_capacity(512 + extra_fmt.len() + audio_specs.len() * 128);
        hdr.extend_from_slice(b"RIFF");
        let riff_size_pos = hdr.len() as u64;
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(b"AVI ");

        // LIST hdrl
        hdr.extend_from_slice(b"LIST");
        let hdrl_size_at = hdr.len();
        hdr.extend_from_slice(&0u32.to_le_bytes());
        let hdrl_body_start = hdr.len();
        hdr.extend_from_slice(b"hdrl");

        // avih (56 bytes)
        let num_streams = (1 + audio_specs.len()) as u32;
        let usec_per_frame = ((u64::from(fps.1) * 1_000_000) / u64::from(fps.0.max(1)))
            .clamp(1, u64::from(u32::MAX)) as u32;
        hdr.extend_from_slice(b"avih");
        hdr.extend_from_slice(&56u32.to_le_bytes());
        let avih_start = hdr.len() as u64;
        let mut avih = [0u8; 56];
        avih[0..4].copy_from_slice(&usec_per_frame.to_le_bytes());
        avih[24..28].copy_from_slice(&num_streams.to_le_bytes());
        avih[32..36].copy_from_slice(&(width as u32).to_le_bytes());
        avih[36..40].copy_from_slice(&(height as u32).to_le_bytes());
        hdr.extend_from_slice(&avih);
        let avih_frames_pos = avih_start + 16;
        let avih_max_size_pos = avih_start + 28;

        // Video LIST strl
        let strf_len = 40 + extra_fmt.len();
        let strf_padded = strf_len + (strf_len & 1);
        let v_strl_size = (4 + 8 + 56 + 8 + strf_padded) as u32;
        hdr.extend_from_slice(b"LIST");
        hdr.extend_from_slice(&v_strl_size.to_le_bytes());
        hdr.extend_from_slice(b"strl");

        hdr.extend_from_slice(b"strh");
        hdr.extend_from_slice(&56u32.to_le_bytes());
        let v_strh_start = hdr.len() as u64;
        let mut v_strh = [0u8; 56];
        v_strh[0..4].copy_from_slice(b"vids");
        v_strh[4..8].copy_from_slice(&handler);
        v_strh[20..24].copy_from_slice(&fps.1.to_le_bytes());
        v_strh[24..28].copy_from_slice(&fps.0.to_le_bytes());
        hdr.extend_from_slice(&v_strh);
        let v_strh_len_pos = v_strh_start + 32;
        let v_strh_max_size_pos = v_strh_start + 36;

        hdr.extend_from_slice(b"strf");
        hdr.extend_from_slice(&(strf_len as u32).to_le_bytes());
        let v_strf_start = hdr.len() as u64;
        let mut v_strf = vec![0u8; strf_len];
        v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        v_strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
        let stored_h: i32 = if top_down_neg {
            -(height as i32)
        } else {
            height as i32
        };
        v_strf[8..12].copy_from_slice(&stored_h.to_le_bytes());
        v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
        v_strf[14..16].copy_from_slice(&bi_bits.to_le_bytes());
        v_strf[16..20].copy_from_slice(&bi_comp);
        if !extra_fmt.is_empty() {
            v_strf[40..].copy_from_slice(extra_fmt);
        }
        hdr.extend_from_slice(&v_strf);
        if strf_len & 1 != 0 {
            hdr.push(0);
        }
        let v_strf_img_size_pos = v_strf_start + 20;

        // Audio LIST strl headers
        let mut audio_strh_len_positions = Vec::with_capacity(audio_specs.len());
        for &(sample_rate, channels, bits_req) in audio_specs {
            let bits = if bits_req >= 24 { 24u16 } else { 16u16 };
            let bps = usize::from(bits / 8);
            let ch = channels.max(1);
            let block_align = (ch * bps) as u16;
            let avg_bytes_per_sec = sample_rate.saturating_mul(u32::from(block_align));
            let a_strl_size = (4 + 8 + 56 + 8 + 16) as u32;
            hdr.extend_from_slice(b"LIST");
            hdr.extend_from_slice(&a_strl_size.to_le_bytes());
            hdr.extend_from_slice(b"strl");

            hdr.extend_from_slice(b"strh");
            hdr.extend_from_slice(&56u32.to_le_bytes());
            let a_strh_start = hdr.len() as u64;
            let mut a_strh = [0u8; 56];
            a_strh[0..4].copy_from_slice(b"auds");
            a_strh[20..24].copy_from_slice(&u32::from(block_align).to_le_bytes());
            a_strh[24..28].copy_from_slice(&avg_bytes_per_sec.to_le_bytes());
            a_strh[44..48].copy_from_slice(&u32::from(block_align).to_le_bytes());
            hdr.extend_from_slice(&a_strh);
            audio_strh_len_positions.push(a_strh_start + 32);

            hdr.extend_from_slice(b"strf");
            hdr.extend_from_slice(&16u32.to_le_bytes());
            let mut a_strf = [0u8; 16];
            a_strf[0..2].copy_from_slice(&1u16.to_le_bytes());
            a_strf[2..4].copy_from_slice(&(ch as u16).to_le_bytes());
            a_strf[4..8].copy_from_slice(&sample_rate.to_le_bytes());
            a_strf[8..12].copy_from_slice(&avg_bytes_per_sec.to_le_bytes());
            a_strf[12..14].copy_from_slice(&block_align.to_le_bytes());
            a_strf[14..16].copy_from_slice(&bits.to_le_bytes());
            hdr.extend_from_slice(&a_strf);
        }

        let hdrl_size = (hdr.len() - hdrl_body_start) as u32;
        hdr[hdrl_size_at..hdrl_size_at + 4].copy_from_slice(&hdrl_size.to_le_bytes());

        // LIST movi header
        hdr.extend_from_slice(b"LIST");
        let movi_size_pos = hdr.len() as u64;
        hdr.extend_from_slice(&0u32.to_le_bytes());
        let movi_body_start = hdr.len() as u64;
        hdr.extend_from_slice(b"movi");

        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("Cannot create AVI output: {e}"))?;
        file.write_all(&hdr)
            .map_err(|e| format!("Cannot write AVI header: {e}"))?;

        Ok(Self {
            file,
            chunk_suffix,
            riff_size_pos,
            avih_frames_pos,
            avih_max_size_pos,
            v_strh_len_pos,
            v_strh_max_size_pos,
            v_strf_img_size_pos,
            audio_strh_len_positions,
            movi_size_pos,
            movi_body_start,
            video_frames: 0,
            max_frame_size: 0,
        })
    }

    pub(crate) fn push_video_frame(&mut self, payload: &[u8]) -> Result<(), String> {
        use std::io::Write;
        let len = u32::try_from(payload.len()).map_err(|_| "AVI video frame exceeds 4 GiB")?;
        let tag = [b'0', b'0', self.chunk_suffix[0], self.chunk_suffix[1]];
        self.file
            .write_all(&tag)
            .and_then(|_| self.file.write_all(&len.to_le_bytes()))
            .and_then(|_| self.file.write_all(payload))
            .map_err(|e| format!("Cannot write AVI video frame: {e}"))?;
        if payload.len() & 1 != 0 {
            self.file
                .write_all(&[0u8])
                .map_err(|e| format!("Cannot pad AVI video frame: {e}"))?;
        }
        self.video_frames = self.video_frames.saturating_add(1);
        self.max_frame_size = self.max_frame_size.max(len);
        Ok(())
    }

    pub(crate) fn push_audio_track(
        &mut self,
        audio_idx: usize,
        sound: &Soundtrack,
        bits_req: u16,
    ) -> Result<(), String> {
        use std::io::{Seek, SeekFrom, Write};
        let stream_num = audio_idx + 1;
        if stream_num > 99 || audio_idx >= self.audio_strh_len_positions.len() {
            return Ok(());
        }
        let bits = if bits_req >= 24 { 24u16 } else { 16u16 };
        let bps = usize::from(bits / 8);
        let ch = sound.channels.max(1);
        let frame_count = sound.samples.len() / ch;
        let total_bytes = u32::try_from(sound.samples.len().saturating_mul(bps))
            .map_err(|_| "AVI audio track exceeds 4 GiB RIFF limit")?;
        let tag = [
            b'0' + (stream_num / 10) as u8,
            b'0' + (stream_num % 10) as u8,
            b'w',
            b'b',
        ];
        self.file
            .write_all(&tag)
            .and_then(|_| self.file.write_all(&total_bytes.to_le_bytes()))
            .map_err(|e| format!("Cannot write AVI audio header: {e}"))?;
        // Stream PCM conversion in bounded 8192-sample chunks instead of full-track allocation.
        let mut buf = Vec::with_capacity(8192 * bps);
        for chunk in sound.samples.chunks(8192) {
            buf.clear();
            if bits == 24 {
                for &s in chunk {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_607.0).round() as i32;
                    let le = v.to_le_bytes();
                    buf.extend_from_slice(&le[..3]);
                }
            } else {
                for &s in chunk {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_767.0).round() as i16;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.file
                .write_all(&buf)
                .map_err(|e| format!("Cannot write AVI audio samples: {e}"))?;
        }
        if total_bytes & 1 != 0 {
            self.file
                .write_all(&[0u8])
                .map_err(|e| format!("Cannot pad AVI audio chunk: {e}"))?;
        }
        let cur_end = self.file.stream_position().map_err(|e| e.to_string())?;
        self.file
            .seek(SeekFrom::Start(self.audio_strh_len_positions[audio_idx]))
            .and_then(|_| self.file.write_all(&(frame_count as u32).to_le_bytes()))
            .and_then(|_| self.file.seek(SeekFrom::Start(cur_end)))
            .map_err(|e| format!("Cannot patch AVI audio length: {e}"))?;
        Ok(())
    }

    /// Stream an audio track into the AVI `movi` list from a bounded chunk
    /// producer (e.g. a disk spool) without materializing the full track in RAM.
    pub(crate) fn push_audio_track_streaming<F>(
        &mut self,
        audio_idx: usize,
        channels: usize,
        total_frames: usize,
        bits_req: u16,
        mut next_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(&mut Vec<f32>) -> Result<bool, String>,
    {
        use std::io::{Seek, SeekFrom, Write};
        let stream_num = audio_idx + 1;
        if stream_num > 99 || audio_idx >= self.audio_strh_len_positions.len() {
            return Ok(());
        }
        let bits = if bits_req >= 24 { 24u16 } else { 16u16 };
        let bps = usize::from(bits / 8);
        let ch = channels.max(1);
        let total_samples = total_frames.saturating_mul(ch);
        let total_bytes = u32::try_from(total_samples.saturating_mul(bps))
            .map_err(|_| "AVI audio track exceeds 4 GiB RIFF limit")?;
        let tag = [
            b'0' + (stream_num / 10) as u8,
            b'0' + (stream_num % 10) as u8,
            b'w',
            b'b',
        ];
        self.file
            .write_all(&tag)
            .and_then(|_| self.file.write_all(&total_bytes.to_le_bytes()))
            .map_err(|e| format!("Cannot write AVI audio header: {e}"))?;
        let mut chunk_f32: Vec<f32> = Vec::with_capacity(8192);
        let mut buf = Vec::with_capacity(8192 * bps);
        let mut written_samples = 0usize;
        while next_chunk(&mut chunk_f32)? {
            if chunk_f32.is_empty() {
                continue;
            }
            buf.clear();
            if bits == 24 {
                for &s in &chunk_f32 {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_607.0).round() as i32;
                    let le = v.to_le_bytes();
                    buf.extend_from_slice(&le[..3]);
                }
            } else {
                for &s in &chunk_f32 {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_767.0).round() as i16;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.file
                .write_all(&buf)
                .map_err(|e| format!("Cannot write AVI audio samples: {e}"))?;
            written_samples = written_samples.saturating_add(chunk_f32.len());
        }
        let actual_frames = written_samples / ch;
        let actual_bytes = u32::try_from(written_samples.saturating_mul(bps))
            .map_err(|_| "AVI audio track exceeds 4 GiB RIFF limit")?;
        if actual_bytes != total_bytes {
            // Patch the chunk size if actual differed from declared total.
            let cur_pos = self.file.stream_position().map_err(|e| e.to_string())?;
            let size_pos = cur_pos.saturating_sub(u64::from(actual_bytes) + 4);
            self.file
                .seek(SeekFrom::Start(size_pos))
                .and_then(|_| self.file.write_all(&actual_bytes.to_le_bytes()))
                .and_then(|_| self.file.seek(SeekFrom::Start(cur_pos)))
                .map_err(|e| format!("Cannot patch AVI audio size: {e}"))?;
        }
        if actual_bytes & 1 != 0 {
            self.file
                .write_all(&[0u8])
                .map_err(|e| format!("Cannot pad AVI audio chunk: {e}"))?;
        }
        let cur_end = self.file.stream_position().map_err(|e| e.to_string())?;
        self.file
            .seek(SeekFrom::Start(self.audio_strh_len_positions[audio_idx]))
            .and_then(|_| self.file.write_all(&(actual_frames as u32).to_le_bytes()))
            .and_then(|_| self.file.seek(SeekFrom::Start(cur_end)))
            .map_err(|e| format!("Cannot patch AVI audio length: {e}"))?;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        use std::io::{Seek, SeekFrom, Write};
        if self.video_frames == 0 {
            return Err("AVI output contains no video frames".into());
        }
        let end_pos = self.file.stream_position().map_err(|e| e.to_string())?;
        let riff_size = u32::try_from(end_pos.saturating_sub(8))
            .map_err(|_| "AVI output exceeds 4 GiB RIFF limit")?;
        let movi_size = u32::try_from(end_pos.saturating_sub(self.movi_body_start))
            .map_err(|_| "AVI movi chunk exceeds 4 GiB RIFF limit")?;
        for (pos, val) in [
            (self.riff_size_pos, riff_size),
            (self.avih_frames_pos, self.video_frames),
            (self.avih_max_size_pos, self.max_frame_size),
            (self.v_strh_len_pos, self.video_frames),
            (self.v_strh_max_size_pos, self.max_frame_size),
            (self.v_strf_img_size_pos, self.max_frame_size),
            (self.movi_size_pos, movi_size),
        ] {
            self.file
                .seek(SeekFrom::Start(pos))
                .and_then(|_| self.file.write_all(&val.to_le_bytes()))
                .map_err(|e| format!("Cannot finalize AVI header: {e}"))?;
        }
        self.file.flush().map_err(|e| format!("Cannot flush AVI output: {e}"))
    }
}

/// Write a playback-only RIFF AVI file with zero provenance metadata supporting
/// `DIB ` (RGB24 / RGBA32), `v210` (10-bit 4:2:2), `P016`/`Y216`/`Y416` (16-bit
/// YUV), or `H264` video plus multi-track PCM (16-bit or 24-bit LE) audio.
pub(crate) fn write_avi(
    path: &Path,
    width: usize,
    height: usize,
    fps: (u32, u32),
    codec: AviVideoCodec<'_>,
    video_frames: &[Vec<u8>],
    audio_tracks: &[(&Soundtrack, u16)],
) -> Result<(), String> {
    if video_frames.is_empty() {
        return Err("Invalid AVI video parameters".into());
    }
    let audio_specs: Vec<(u32, usize, u16)> = audio_tracks
        .iter()
        .map(|(s, bits)| (s.sample_rate, s.channels, *bits))
        .collect();
    let mut writer = AviStreamWriter::create(path, width, height, fps, codec, &audio_specs)?;
    for frame in video_frames {
        writer.push_video_frame(frame)?;
    }
    for (idx, (sound, bits)) in audio_tracks.iter().enumerate() {
        writer.push_audio_track(idx, sound, *bits)?;
    }
    writer.finish()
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
