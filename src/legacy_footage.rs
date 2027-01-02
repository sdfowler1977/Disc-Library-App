//! Decoding for owned legacy footage paths used by the editor.
use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;
use disc_library::parse_budget::{BoundedReader, ParseBudget};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(crate) mod asf;
pub(crate) mod avi_sound;
pub(crate) mod bink;
pub(crate) mod dv;
pub(crate) mod smacker;
pub(crate) mod matroska_stream;
    pub(crate) mod matroska_sound;
    pub(crate) mod matroska_audio;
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
#[derive(Clone, Copy)]
struct MediaSpan {
    start: u64,
    end: u64,
}

impl MediaSpan {
    fn len(self) -> Result<usize, String> {
        self.end.checked_sub(self.start)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| "Invalid media byte range".into())
    }

    fn reader(self, file: &mut File) -> Result<BoundedReader<&mut File>, String> {
        file.seek(SeekFrom::Start(self.start)).map_err(|e| e.to_string())?;
        Ok(BoundedReader::new(file, self.len()?))
    }

    fn read(self, file: &mut File, budget: &ParseBudget) -> Result<Vec<u8>, String> {
        let len = self.len()?;
        budget.check(len)?;
        self.reader(file)?.read_exact_vec(len, budget.remaining())
    }

    fn prefix<const N: usize>(self, file: &mut File) -> Result<[u8; N], String> {
        let mut data = [0; N];
        self.reader(file)?.read_exact(&mut data).map_err(|e| e.to_string())?;
        Ok(data)
    }
}

fn picture_bytes(width: usize, height: usize, bytes: usize) -> Result<usize, String> {
    if width == 0 || height == 0 || u32::try_from(width).is_err() || u32::try_from(height).is_err() {
        return Err("Invalid picture dimensions".into());
    }
    width.checked_mul(height).and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| "Picture allocation size overflow".into())
}

fn avi_chunks(
    file: &mut File,
    parent: MediaSpan,
    mut visit: impl FnMut(&mut File, &[u8; 4], MediaSpan) -> Result<(), String>,
) -> Result<(), String> {
    let mut pos = parent.start;
    while pos < parent.end {
        let header = MediaSpan { start: pos, end: parent.end }.prefix::<8>(file)?;
        let size = u64::from(u32le(&header, 4)?);
        let start = pos + 8;
        let end = start.checked_add(size).ok_or("AVI chunk size overflow")?;
        pos = end.checked_add(size & 1).ok_or("AVI chunk padding overflow")?;
        if pos > parent.end {
            return Err("AVI chunk exceeds its parent".into());
        }
        visit(file, header[..4].try_into().map_err(|_| "Invalid AVI tag")?, MediaSpan { start, end })?;
    }
    Ok(())
}

fn avi_list(file: &mut File, span: MediaSpan) -> Result<([u8; 4], MediaSpan), String> {
    let kind = span.prefix::<4>(file)?;
    Ok((kind, MediaSpan { start: span.start + 4, end: span.end }))
}

fn avi_movie(
    file: &mut File,
    movie: MediaSpan,
    mut visit: impl FnMut(&mut File, &[u8; 4], MediaSpan) -> Result<(), String>,
) -> Result<(), String> {
    avi_chunks(file, movie, |file, tag, span| {
        if tag == b"LIST" {
            let (kind, body) = avi_list(file, span)?;
            if &kind == b"rec " {
                // Respect the record's own end, even when more chunks follow it.
                avi_chunks(file, body, &mut visit)?;
            }
            Ok(())
        } else {
            visit(file, tag, span)
        }
    })
}

#[derive(Default)]
struct Stream {
    start: u32,
    kind: [u8; 4],
    handler: [u8; 4],
    scale: u32,
    rate: u32,
    format: Vec<u8>,
}

fn avi_stream(file: &mut File, span: MediaSpan, budget: &mut ParseBudget) -> Result<Stream, String> {
    let mut result = Stream::default();
    let mut format = None;
    avi_chunks(file, span, |file, tag, part| {
        match tag {
            b"strh" => {
                let payload = part.prefix::<32>(file)?;
                result.kind.copy_from_slice(&payload[..4]);
                result.handler.copy_from_slice(&payload[4..8]);
                result.scale = u32le(&payload, 20)?;
                result.rate = u32le(&payload, 24)?;
                result.start = u32le(&payload, 28)?;
            }
            b"strf" => format = Some(part),
            _ => {}
        }
        Ok(())
    })?;
    if let Some(mut body) = format {
        let bytes = match &result.kind {
            b"auds" => {
                if body.len()? >= 18 {
                    let wave = body.prefix::<18>(file)?;
                    18 + usize::from(u16le(&wave, 16)?)
                } else {
                    16
                }
            }
            b"vids" if matches!(&result.handler, b"H264" | b"h264" | b"AVC1" | b"avc1") => body.len()?,
            b"vids" => 40,
            _ => 0,
        };
        body.end = body.end.min(body.start + bytes as u64);
        result.format = body.read(file, budget)?;
        budget.claim(result.format.capacity())?;
    }
    Ok(result)
}

fn raw_picture_size(fourcc: &[u8; 4], width: usize, height: usize) -> Result<Option<usize>, String> {
    let bytes = match fourcc {
        b"b64a" => picture_bytes(width, height, 8)?,
        b"v210" | b"V210" => width.div_ceil(48).checked_mul(128)
            .and_then(|row| row.checked_mul(height)).ok_or("Packed picture size overflow")?,
        b"P016" | b"p016" => picture_bytes(width, height, 3)?,
        b"Y216" | b"y216" => picture_bytes(width, height, 4)?,
        b"Y416" | b"y416" => picture_bytes(width, height, 6)?,
        b"I420" | b"i420" | b"IYUV" | b"iyuv" | b"YV12" | b"yv12" => {
            if width % 2 != 0 || height % 2 != 0 {
                return Err("Planar YUV420 AVI requires even dimensions".into());
            }
            let y_len = width.checked_mul(height).ok_or("Packed picture size overflow")?;
            let c_len = (width / 2)
                .checked_mul(height / 2)
                .ok_or("Packed picture size overflow")?;
            y_len
                .checked_add(c_len.checked_mul(2).ok_or("Packed picture size overflow")?)
                .ok_or("Packed picture size overflow")?
        }
        _ => return Ok(None),
    };
    Ok(Some(bytes))
}

fn avi_picture_size(video: &Stream, width: usize, height: usize) -> Result<Option<usize>, String> {
    let bitmap = video.format.get(16..20).and_then(|v| v.try_into().ok()).unwrap_or([0; 4]);
    for code in [&video.handler, &bitmap] {
        if let Some(bytes) = raw_picture_size(code, width, height)? {
            return Ok(Some(bytes));
        }
    }
    if (video.handler == [0; 4] || video.handler == *b"DIB ") && bitmap == [0; 4] {
        let bytes = usize::from(u16le(&video.format, 14)?) / 8;
        let stride = width.checked_mul(bytes).and_then(|row| row.checked_add(3))
            .ok_or("AVI row overflow")? & !3;
        return Ok(Some(stride.checked_mul(height).ok_or("AVI picture size overflow")?));
    }
    Ok(None)
}

fn picture_span(mut span: MediaSpan, expected: Option<usize>, budget: &ParseBudget) -> Result<MediaSpan, String> {
    let bytes = span.len()?;
    if bytes == 0 || expected.is_some_and(|needed| bytes < needed) {
        return Err("Truncated video frame".into());
    }
    // Some uncompressed containers pad samples. Only read the image itself.
    if let Some(size) = expected {
        span.end = span.start + size as u64;
    }
    budget.check(span.len()?)?;
    Ok(span)
}

pub(crate) fn frame_rgb<const CHANNELS: usize>(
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
        .and_then(|n| n.checked_mul(CHANNELS))
        .ok_or("AVI frame overflow")?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(len).map_err(|e| format!("AVI picture allocation: {e}"))?;
    rgb.resize(len, 0);
    for y in 0..height {
        let source_y = if top_down { y } else { height - 1 - y };
        for x in 0..width {
            let input = source_y * stride + x * pixel_bytes;
            let output = (y * width + x) * CHANNELS;
            if CHANNELS == 4 {
                rgb[output + 3] = data[input + 3];
            }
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
    let mut output = Vec::new();
    append_pcm(data, format, bits, &mut output)?;
    Ok(output)
}

fn append_pcm(data: &[u8], format: u16, bits: u16, output: &mut Vec<f32>) -> Result<(), String> {
    let width = usize::from(bits / 8);
    if width == 0 || data.len() % width != 0 {
        return Err("Invalid AVI PCM sample alignment".into());
    }
    output.try_reserve_exact(data.len() / width).map_err(|_| "PCM allocation failed")?;
    for sample in data.chunks_exact(width) {
        let decoded: Result<f32, String> = match (format, bits) {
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
        };
        output.push(decoded?);
    }
    Ok(())
}


fn pcm_span(
    file: &mut File,
    span: MediaSpan,
    bits: u64,
    pcm: &mut Vec<f32>,
    limit: usize,
    mut decode: impl FnMut(&[u8], &mut Vec<f32>) -> Result<(), String>,
) -> Result<u64, String> {
    if !matches!(bits, 8 | 16 | 24 | 32 | 64) {
        return Err("Unsupported PCM sample size".into());
    }
    let width = (bits / 8) as usize;
    let bytes = span.len()?;
    if bytes % width != 0 {
        return Err("Invalid PCM sample alignment".into());
    }
    let samples = bytes / width;
    let end = pcm.len().checked_add(samples).ok_or("PCM sample count overflow")?;
    let mut budget = ParseBudget::new(limit);
    budget.claim_items::<f32>(end.max(pcm.capacity()))?;
    if samples == 0 {
        return Ok((limit - budget.remaining()) as u64);
    }
    let mut scratch = [0u8; 8192];
    let block = bytes.min(scratch.len()).min(budget.remaining()) / width * width;
    if block == 0 {
        return Err("PCM packet exceeds the current memory budget".into());
    }
    budget.claim(block)?;
    let mut reader = span.reader(file)?;
    pcm.try_reserve_exact(samples).map_err(|_| "PCM allocation failed")?;
    while reader.remaining() > 0 {
        let count = block.min(reader.remaining());
        reader.read_exact(&mut scratch[..count]).map_err(|e| e.to_string())?;
        decode(&scratch[..count], pcm)?;
    }
    Ok((limit - budget.remaining()) as u64)
}

pub(crate) struct AlphaVideo {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) fps: (u32, u32),
    pub(crate) frames: Vec<Vec<u8>>,
}

/// Preserve the fourth byte of straight-alpha bitmap video for scene overlays.
/// Ordinary footage imports continue to read RGB and separate audio.
pub(crate) fn alpha_video(path: &Path) -> Result<AlphaVideo, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut budget = ParseBudget::system();
    let (streams, movie) = scan_avi_headers_streaming(&mut file, &mut budget)?;
    let index = streams
        .iter()
        .position(|s| s.kind == *b"vids")
        .ok_or("AVI has no video stream")?;
    let movi = movie.ok_or("AVI has no movie data")?;
    let stream = &streams[index];
    let format = &stream.format;
    if format.len() < 40 || u16le(format, 14)? != 32 || u32le(format, 16)? != 0 {
        return Err("Embedded stingers require uncompressed 32-bit BGRA video".into());
    }
    let width = u32le(format, 4)?;
    let signed_height = u32le(format, 8)? as i32;
    let height = signed_height.unsigned_abs();
    if width == 0 || height == 0 || stream.rate == 0 || stream.scale == 0 {
        return Err("Invalid stinger dimensions or frame rate".into());
    }
    let rgba_bytes = picture_bytes(width as usize, height as usize, 4)?;
    budget.check(rgba_bytes)?;
    let expected = Some(rgba_bytes);
    let mut frames = Vec::new();
    avi_movie(&mut file, movi, |file, tag, span| {
        if matches!(&tag[2..], b"db" | b"dc")
            && std::str::from_utf8(&tag[..2]).ok().and_then(|n| n.parse().ok()) == Some(index)
        {
            let span = picture_span(span, expected, &budget)?;
            budget.claim(rgba_bytes)?;
            budget.reserve(&mut frames, 1)?;
            let packet = span.read(file, &budget)?;
            let rgba = frame_rgb::<4>(&packet, width as usize, height as usize, 32, signed_height < 0)?;
            frames.push(rgba);
        }
        Ok(())
    })?;
    Ok(AlphaVideo {
        width,
        height,
        fps: (stream.rate, stream.scale),
        frames,
    })
}

fn read_avi(path: &Path) -> Result<Clip, String> {
    read_avi_budgeted(path, &mut |_, _, _, _, _| Ok(()))
}

fn read_avi_budgeted(
    path: &Path,
    admit: &mut dyn FnMut(usize, usize, usize, u64, u64) -> Result<(), String>,
) -> Result<Clip, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let (streams, movie) = scan_avi_headers_streaming(&mut file, &mut budget)?;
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
    let i420 = matches!(&video.handler, b"I420" | b"i420" | b"IYUV" | b"iyuv")
        || video.format.get(16..20).is_some_and(|c| {
            matches!(c, b"I420" | b"i420" | b"IYUV" | b"iyuv")
        });
    let yv12 = matches!(&video.handler, b"YV12" | b"yv12")
        || video.format.get(16..20).is_some_and(|c| matches!(c, b"YV12" | b"yv12"));
    if !mpeg2
        && !digital_video
        && !avc
        && !v210
        && !i420
        && !yv12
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
            && !i420
            && !yv12
            && yuv16_chroma.is_none()
            && (!matches!(depth, 24 | 32) || u32le(&video.format, 16)? != 0))
    {
        return Err("Unsupported AVI bitmap format".into());
    }
    if video.scale == 0 || video.rate == 0 {
        return Err("Invalid AVI frame rate".into());
    }
    let rgb_bytes = picture_bytes(width, height, 3)?;
    budget.check(rgb_bytes)?;
    let expected = avi_picture_size(video, width, height)?;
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
            budget.reserve(&mut compressed_video, extra.len())?;
            compressed_video.extend_from_slice(extra);
        }
    }
    let movi = movie.ok_or("AVI has no movie data")?;
    avi_movie(&mut file, movi, |file, tag, span| {
        let index = std::str::from_utf8(&tag[..2])
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if index == Some(video_index) && (if digital_video { &tag[2..] == b"dc" } else { &tag[2..] == b"db" || &tag[2..] == b"dc" }) {
            let span = picture_span(span, expected, &budget)?;
            budget.claim(rgb_bytes)?;
            budget.reserve(&mut frames, 1)?;
            let packet = span.read(file, &budget)?;
            let payload = packet.as_slice();
            if mpeg2 || digital_video || (avc && avc_decoder.is_none()) {
                let next_compressed = compressed_video
                    .len()
                    .checked_add(payload.len())
                    .ok_or("AVI compressed video size overflow")?;
                admit(0, 0, 0, 0, u64::try_from(next_compressed).unwrap_or(u64::MAX))?;
                budget.reserve(&mut compressed_video, payload.len())?;
                compressed_video.extend_from_slice(payload);
            } else {
                let next_count = frames.len().checked_add(1).ok_or("AVI frame count overflow")?;
                let live_rgb = u64::try_from(rgb_bytes)
                    .ok()
                    .and_then(|b| b.checked_mul(u64::try_from(next_count).ok()?))
                    .and_then(|b| b.checked_add(u64::try_from(payload.len()).ok()?))
                    .ok_or("AVI video working set overflow")?;
                admit(width, height, next_count, 0, live_rgb)?;
                if let Some(decoder) = avc_decoder.as_mut() {
                    let picture = decoder.decode_avcc_sample(payload)?;
                    if (picture.width, picture.height) != (width, height) { return Err("AVI AVC picture dimensions change".into()); }
                    frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(&picture.y, &picture.u, &picture.v, width, height)?);
                } else if v210 {
                    let yuv = crate::footage::unpack_v210(payload, width, height, disc_library::time_remap::ColorMetadata::bt709())?;
                    frames.push(yuv.to_rgb24());
                } else if i420 || yv12 {
                    let y_len = width * height;
                    let c_len = (width / 2) * (height / 2);
                    if payload.len() < y_len + 2 * c_len {
                        return Err("Truncated planar YUV420 AVI frame".into());
                    }
                    let y = &payload[..y_len];
                    let (u, v) = if yv12 {
                        (
                            &payload[y_len + c_len..y_len + 2 * c_len],
                            &payload[y_len..y_len + c_len],
                        )
                    } else {
                        (
                            &payload[y_len..y_len + c_len],
                            &payload[y_len + c_len..y_len + 2 * c_len],
                        )
                    };
                    frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                        y, u, v, width, height,
                    )?);
                } else if let Some(chroma) = yuv16_chroma {
                    let yuv = crate::footage::unpack_yuv16(
                        payload,
                        width,
                        height,
                        chroma,
                        disc_library::time_remap::ColorMetadata::bt709(),
                    )?;
                    frames.push(yuv.to_rgb24());
                } else { frames.push(frame_rgb::<3>(payload, width, height, depth, raw_height < 0)?); }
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
            let next_count = frames.len().checked_add(1).ok_or("AVI frame count overflow")?;
            let live_rgb = u64::try_from(rgb_bytes)
                .ok()
                .and_then(|b| b.checked_mul(u64::try_from(next_count).ok()?))
                .and_then(|b| b.checked_add(u64::try_from(compressed_video.len()).ok()?))
                .ok_or("AVI AVC working set overflow")?;
            admit(width, height, next_count, 0, live_rgb)?;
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
            let pictures = decoder.next_pictures_admitted(|_, _| Ok(()))?;
            if pictures.is_empty() { break; }
            for picture in pictures {
                if (picture.width, picture.height) != (width, height) { return Err("AVI MPEG-2 picture dimensions change".into()); }
                let next_count = frames.len().checked_add(1).ok_or("AVI frame count overflow")?;
                let live_rgb = u64::try_from(rgb_bytes)
                    .ok()
                    .and_then(|b| b.checked_mul(u64::try_from(next_count).ok()?))
                    .and_then(|b| b.checked_add(u64::try_from(compressed_video.len()).ok()?))
                    .ok_or("AVI MPEG-2 working set overflow")?;
                admit(width, height, next_count, 0, live_rgb)?;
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
    let mut audio = read_avi_audio_tracks(path, &mut budget)?;
    for ((index, _), sound) in streams.iter().enumerate().filter(|(_, s)| s.kind == *b"auds").zip(&mut audio) {
        sound.name = format!("Sound {}", index + 1);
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
    use disc_library::media_pipeline::flv_audio::{
        format_fourcc, parse_enhanced_audio_tag, parse_on_metadata_audio_track_map,
        FlvAudioTrackMeta, AUDIO_PACKET_CODED_FRAMES, AUDIO_PACKET_MULTICHANNEL_CONFIG,
        AUDIO_PACKET_SEQUENCE_END, AUDIO_PACKET_SEQUENCE_START, LEGACY_SOUND_RATES_HZ,
        SOUND_FORMAT_AAC, SOUND_FORMAT_EX_HEADER, SOUND_FORMAT_MP3, SOUND_FORMAT_PCM_BE,
        SOUND_FORMAT_PCM_LE,
    };

    struct EnhancedFlvAudioTrack {
        fourcc: [u8; 4],
        config: Option<Vec<u8>>,
        packets: Vec<Vec<u8>>,
    }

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
    let mut mp3_bytes = Vec::new();
    let mut aac_packets = Vec::new();
    let mut aac_config = None;
    let mut enhanced_tracks: std::collections::BTreeMap<u8, EnhancedFlvAudioTrack> =
        std::collections::BTreeMap::new();
    let mut track_meta: std::collections::BTreeMap<u8, FlvAudioTrackMeta> =
        std::collections::BTreeMap::new();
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
            match format {
                SOUND_FORMAT_EX_HEADER => {
                    let segments = parse_enhanced_audio_tag(payload)?;
                    for seg in segments {
                        if !matches!(
                            &seg.fourcc,
                            b"mp4a" | b"Opus" | b"fLaC" | b".mp3" | b"ac-3"
                        ) {
                            return Err(format!(
                                "Unsupported Enhanced FLV audio codec {}",
                                format_fourcc(seg.fourcc)
                            ));
                        }
                        let body = &payload[seg.body_offset..seg.body_offset + seg.body_len];
                        let entry = enhanced_tracks.entry(seg.track_id).or_insert_with(|| {
                            EnhancedFlvAudioTrack {
                                fourcc: seg.fourcc,
                                config: None,
                                packets: Vec::new(),
                            }
                        });
                        if entry.fourcc != seg.fourcc {
                            return Err(
                                "Enhanced FLV audio track codec changes within source".into()
                            );
                        }
                        match seg.packet_type {
                            AUDIO_PACKET_SEQUENCE_START => {
                                entry.config = Some(body.to_vec());
                            }
                            AUDIO_PACKET_CODED_FRAMES => {
                                entry.packets.push(body.to_vec());
                            }
                            AUDIO_PACKET_SEQUENCE_END | AUDIO_PACKET_MULTICHANNEL_CONFIG => {}
                            other => {
                                return Err(format!(
                                    "Unsupported Enhanced FLV audio packet type {other}"
                                ));
                            }
                        }
                    }
                }
                SOUND_FORMAT_AAC => {
                    let aac_payload = payload.get(1..).ok_or("Truncated FLV AAC packet")?;
                    match aac_payload.first().copied() {
                        Some(0) => aac_config = Some(aac_payload[1..].to_vec()),
                        Some(1) => aac_packets.push(aac_payload[1..].to_vec()),
                        _ => return Err("Invalid FLV AAC packet type".into()),
                    }
                }
                SOUND_FORMAT_MP3 => {
                    mp3_bytes.extend_from_slice(&payload[1..]);
                }
                SOUND_FORMAT_PCM_BE | SOUND_FORMAT_PCM_LE => {
                    let bits = if flags & 2 != 0 { 16 } else { 8 };
                    let channels = if flags & 1 != 0 { 2 } else { 1 };
                    let rate = LEGACY_SOUND_RATES_HZ[usize::from((flags >> 2) & 3)];
                    let descriptor = (format, bits, channels, rate);
                    if sound_format.is_some_and(|prior| prior != descriptor) {
                        return Err("FLV audio format changes within source".into());
                    }
                    sound_format = Some(descriptor);
                    audio.extend_from_slice(&payload[1..]);
                }
                _ => return Err(format!("Unsupported FLV audio codec {format}")),
            }
        } else if kind == 18 {
            for (track_id, meta) in parse_on_metadata_audio_track_map(payload) {
                track_meta.insert(track_id, meta);
            }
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
    let legacy_track_kinds = usize::from(!aac_packets.is_empty())
        + usize::from(sound_format.is_some())
        + usize::from(!mp3_bytes.is_empty());
    if legacy_track_kinds > 1 {
        return Err("FLV mixes incompatible audio tracks".into());
    }
    if legacy_track_kinds > 0
        && enhanced_tracks
            .get(&0)
            .is_some_and(|track| !track.packets.is_empty())
    {
        return Err("FLV mixes incompatible audio tracks".into());
    }
    let mut soundtracks = Vec::new();
    if !aac_packets.is_empty() {
        let config = aac_config.ok_or("FLV AAC samples lack decoder configuration")?;
        let (rate, channels) = crate::media_pipeline::aac_lc::validate_aac_lc_config(&config)?;
        let channels = usize::from(channels);
        let samples =
            crate::media_pipeline::aac_lc::decode_audio_with_rate(&aac_packets, channels, rate)?;
        soundtracks.push(Soundtrack::new(rate, channels, samples));
    } else if !mp3_bytes.is_empty() {
        let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&mp3_bytes)?;
        soundtracks.push(Soundtrack::new(
            decoded.sample_rate,
            decoded.channels,
            decoded.samples,
        ));
    } else if let Some((format, bits, channels, rate)) = sound_format {
        let mut samples = pcm_samples(&audio, 1, bits)?;
        if format == SOUND_FORMAT_PCM_BE && bits == 16 {
            samples = audio
                .chunks_exact(2)
                .map(|chunk| f32::from(i16::from_be_bytes([chunk[0], chunk[1]])) / 32768.0)
                .collect();
        }
        if samples.len() % channels != 0 {
            return Err("FLV sound channel alignment mismatch".into());
        }
        soundtracks.push(Soundtrack::new(rate, channels, samples));
    }
    for (track_id, track) in enhanced_tracks {
        if track.packets.is_empty() {
            continue;
        }
        let mut sound = match &track.fourcc {
            b"mp4a" => {
                let config = track
                    .config
                    .ok_or("Enhanced FLV AAC samples lack decoder configuration")?;
                let (rate, channels) =
                    crate::media_pipeline::aac_lc::validate_aac_lc_config(&config)?;
                let channels = usize::from(channels);
                let samples = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &track.packets,
                    channels,
                    rate,
                )?;
                Soundtrack::new(rate, channels, samples)
            }
            b"Opus" => {
                let config = track.config.as_deref().unwrap_or(&[]);
                let decoded = disc_library::audio_codecs::opus::decode_opus_packets(
                    config,
                    &track.packets,
                    None,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            b"fLaC" => {
                let config = track.config.as_deref().unwrap_or(&[]);
                let decoded = disc_library::audio_codecs::flac::decode_flac_packets(
                    config,
                    &track.packets,
                )?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            b".mp3" => {
                let bytes = track.packets.concat();
                let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)?;
                Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
            }
            b"ac-3" => {
                let bytes = track.packets.concat();
                let decoded = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
                let count = decoded.planes.first().map_or(0, Vec::len);
                let mut pcm = Vec::with_capacity(count * decoded.channels);
                for index in 0..count {
                    for channel in &decoded.planes {
                        // Signed 16-bit PCM full-scale denominator (2^15 = 32768).
                        pcm.push(f32::from(channel[index]) / 32768.0);
                    }
                }
                Soundtrack::new(decoded.sample_rate, decoded.channels, pcm)
            }
            other => {
                return Err(format!(
                    "Unsupported Enhanced FLV audio codec {}",
                    format_fourcc(*other)
                ));
            }
        };
        if let Some(meta) = track_meta.get(&track_id) {
            if let Some(name) = &meta.name {
                sound.name = name.clone();
            }
            if let Some(lang) = meta.language {
                sound.language = lang;
            }
        }
        soundtracks.push(sound);
    }
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio: soundtracks,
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
            None => return Err("Matroska track metadata has unknown size".into()),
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
fn vint(reader: &mut impl Read, id: bool) -> Result<(u64, usize), String> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes[..1]).map_err(|_| "Truncated Matroska integer")?;
    let width = bytes[0].leading_zeros() as usize + 1;
    if width > if id { 4 } else { 8 } {
        return Err("Invalid Matroska integer width".into());
    }
    reader.read_exact(&mut bytes[1..width]).map_err(|_| "Truncated Matroska integer")?;
    ebml_number(&bytes[..width], 0, id)
}

fn ebml_field(file: &mut File, pos: u64, limit: u64) -> Result<(u64, MediaSpan, bool), String> {
    let mut reader = MediaSpan { start: pos, end: limit }.reader(file)?;
    let (id, _) = vint(&mut reader, true)?;
    let (size, width) = vint(&mut reader, false)?;
    let start = limit - reader.remaining() as u64;
    let unknown = size == (1u64 << (width * 7)) - 1;
    let end = if unknown {
        if !matches!(id, 0x1853_8067 | 0x1F43_B675) {
            return Err("Matroska non-streaming element has unknown size".into());
        }
        limit
    } else {
        start.checked_add(size).filter(|&end| end <= limit)
            .ok_or("Matroska element exceeds parent")?
    };
    Ok((id, MediaSpan { start, end }, unknown))
}

fn ebml_fields(
    file: &mut File, parent: MediaSpan,
    mut visit: impl FnMut(&mut File, u64, MediaSpan) -> Result<(), String>,
) -> Result<(), String> {
    let mut pos = parent.start;
    while pos < parent.end {
        let (id, body, unknown) = ebml_field(file, pos, parent.end)?;
        if unknown {
            return Err("Unexpected unknown-size Matroska child".into());
        }
        visit(file, id, body)?;
        pos = body.end;
    }
    Ok(())
}

fn ebml_integer(file: &mut File, span: MediaSpan) -> Result<u64, String> {
    let mut bytes = [0; 8];
    let dst = bytes.get_mut(..span.len()?).ok_or("Matroska integer too large")?;
    span.reader(file)?.read_exact(dst).map_err(|e| e.to_string())?;
    ebml_uint(dst)
}

struct MatroskaHeader {
    segment: MediaSpan,
    tracks: Vec<MkvTrack>,
    scale: u64,
    duration_ticks: Option<f64>,
}

fn scan_matroska_header_and_clusters(
    file: &mut File, budget: &mut ParseBudget,
) -> Result<MatroskaHeader, String> {
    matroska_header(file, budget, None)
}

pub(crate) fn matroska_tracks(path: &Path) -> Result<Vec<MkvTrack>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    Ok(scan_matroska_header_and_clusters(&mut file, &mut ParseBudget::system())?.tracks)
}

fn matroska_header(
    file: &mut File,
    budget: &mut ParseBudget,
    mut streaming_lease: Option<(&mut disc_library::memory_budget::BudgetLease, bool)>,
) -> Result<MatroskaHeader, String> {
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut header = MatroskaHeader {
        segment: MediaSpan { start: 0, end: 0 },
        tracks: Vec::new(), scale: 1_000_000, duration_ticks: None,
    };
    let mut top = 0;
    while top < file_len {
        let (id, segment, streaming) = ebml_field(file, top, file_len)?;
        top = segment.end;
        if id != 0x1853_8067 {
            continue;
        }
        header.segment = segment;
        let mut pos = segment.start;
        while pos < segment.end {
            let (id, mut body, unknown) = ebml_field(file, pos, segment.end)?;
            if streaming && id == 0x1A45_DFA3 {
                header.segment.end = pos;
                break;
            }
            match id {
                0x1549_A966 => ebml_fields(file, body, |file, key, field| {
                    match key {
                        0x2AD7_B1 => header.scale = ebml_integer(file, field)?,
                        0x4489 => {
                            let ticks = match field.len()? {
                                4 => f64::from(f32::from_be_bytes(field.prefix(file)?)),
                                8 => f64::from_be_bytes(field.prefix(file)?),
                                _ => return Err("Invalid Matroska duration".into()),
                            };
                            if !ticks.is_finite() || ticks < 0.0 {
                                return Err("Invalid Matroska duration".into());
                            }
                            header.duration_ticks = Some(ticks);
                        }
                        _ => {}
                    }
                    Ok(())
                })?,
                0x1654_AE6B => ebml_fields(file, body, |file, key, entry| {
                    if key == 0xAE {
                        if let Some((lease, yolo)) = &mut streaming_lease {
                            // Track fields may be live alongside their decoded strings.
                            // Include geometric Vec growth, but never charge media spans.
                            let bytes = (entry.len()? as u64).checked_mul(2)
                                .and_then(|n| n.checked_add(2 * size_of::<MkvTrack>() as u64))
                                .and_then(|n| n.checked_add(lease.reserved_bytes()))
                                .ok_or("Matroska track storage overflow")?;
                            lease.resize("video_stabilizer:mkv_tracks", bytes, *yolo)?;
                        }
                        let track = read_mkv_track(file, entry, budget)?;
                        if track.number == 0 || header.tracks.iter().any(|t| t.number == track.number) {
                            return Err("Invalid or duplicate Matroska track number".into());
                        }
                        budget.push(&mut header.tracks, track)?;
                    }
                    Ok(())
                })?,
                0x1F43_B675 => {
                    if unknown {
                        body = cluster_extent(file, body)?;
                    }
                }
                _ => {}
            }
            pos = body.end;
        }
        if header.scale == 0 {
            return Err("Invalid Matroska timestamp scale".into());
        }
        return Ok(header);
    }
    Err("Matroska has no Segment".into())
}

fn cluster_extent(file: &mut File, mut body: MediaSpan) -> Result<MediaSpan, String> {
    // Unknown-sized clusters end at a sibling, never at a
    // byte pattern inside the compressed payload.
    let mut cursor = body.start;
    while cursor < body.end {
        let (key, child, _) = ebml_field(file, cursor, body.end)?;
        if matches!(key, 0x1A45_DFA3 | 0x1853_8067 | 0x114D_9B74 | 0x1549_A966
            | 0x1654_AE6B | 0x1F43_B675 | 0x1C53_BB6B | 0x1941_A469
            | 0x1043_A770 | 0x1254_C367) {
            body.end = cursor;
            break;
        }
        cursor = child.end;
    }
    Ok(body)
}

// Lacing has a one-byte count minus one. Read only its length table, even
// for a multi-gigabyte block. All payload ranges remain relative to the file.
struct BlockLayout {
    track: u64,
    relative: i16,
    flags: u8,
    lengths: [usize; 256],
    count: usize,
}

fn block_layout<R: Read>(reader: &mut BoundedReader<R>) -> Result<BlockLayout, String> {
    let (track, _) = vint(reader, false)?;
    if track == 0 {
        return Err("Invalid Matroska block track".into());
    }
    let mut header = [0u8; 3];
    reader.read_exact(&mut header).map_err(|_| "Truncated Matroska block")?;
    let flags = header[2];
    let mode = flags & 6;
    let mut lengths = [0usize; 256];
    let count = if mode == 0 {
        1
    } else {
        let mut byte = [0u8; 1];
        reader.read_exact(&mut byte).map_err(|_| "Truncated Matroska lace count")?;
        if byte[0] == 0 {
            return Err("Invalid single-frame Matroska lace".into());
        }
        usize::from(byte[0]) + 1
    };
    match mode {
        2 => {
            for len in &mut lengths[..count - 1] {
                let mut byte = [0u8; 1];
                loop {
                    reader.read_exact(&mut byte).map_err(|_| "Truncated Xiph lace size")?;
                    *len = len.checked_add(usize::from(byte[0])).ok_or("Xiph lace size overflow")?;
                    if *len > reader.remaining() {
                        return Err("Xiph lace exceeds block".into());
                    }
                    if byte[0] != 255 {
                        break;
                    }
                }
            }
        }
        4 => {
            if reader.remaining() % count != 0 {
                return Err("Fixed lace has unequal frame sizes".into());
            }
            lengths[..count - 1].fill(reader.remaining() / count);
        }
        6 => {
            let (first, _) = vint(reader, false)?;
            lengths[0] = usize::try_from(first).map_err(|_| "Invalid first EBML lace size")?;
            for index in 1..count - 1 {
                let (encoded, width) = vint(reader, false)?;
                let delta = i128::from(encoded) - ((1i128 << (width * 7 - 1)) - 1);
                lengths[index] = usize::try_from(lengths[index - 1] as i128 + delta)
                    .map_err(|_| "Invalid EBML lace size")?;
            }
        }
        _ => {}
    }
    lengths[count - 1] = lengths[..count - 1].iter()
        .try_fold(reader.remaining(), |left, len| left.checked_sub(*len))
        .ok_or("Matroska lace exceeds block")?;
    if lengths[..count].contains(&0) {
        return Err("Empty Matroska packet".into());
    }
    Ok(BlockLayout {
        track, relative: i16::from_be_bytes([header[0], header[1]]), flags, lengths, count,
    })
}

pub(crate) fn block_frames(p: &[u8]) -> Result<(u64, i16, Vec<&[u8]>), String> {
    let mut reader = BoundedReader::new(p, p.len());
    let layout = block_layout(&mut reader)?;
    let mut start = p.len() - reader.remaining();
    let mut frames = Vec::new();
    for &len in &layout.lengths[..layout.count] {
        frames.push(&p[start..start + len]);
        start += len;
    }
    Ok((layout.track, layout.relative, frames))
}

#[derive(Clone, Copy)]
struct MkvPacket {
    track: u64,
    span: MediaSpan,
    keyframe: bool,
    block_start_ns: i128,
    block_duration_ns: Option<u64>,
    lace: usize,
    count: usize,
}

impl MkvPacket {
    fn times(self, default_ns: u64) -> Result<(i128, Option<u64>), String> {
        let (offset, duration) = if let Some(ns) = self.block_duration_ns {
            // Split boundaries, not rounded durations. The last lace ends
            // exactly at BlockDuration, including any nanosecond remainder.
            let boundary = |i: usize| (u128::from(ns) * i as u128 / self.count as u128) as u64;
            let offset = boundary(self.lace);
            (offset, Some(boundary(self.lace + 1) - offset))
        } else if default_ns > 0 {
            (default_ns.checked_mul(self.lace as u64).ok_or("Matroska lace duration overflow")?, Some(default_ns))
        } else if self.count > 1 {
            return Err("Laced video block has no frame duration".into());
        } else {
            (0, None)
        };
        let start = self.block_start_ns.checked_add(i128::from(offset)).ok_or("Matroska timestamp overflow")?;
        Ok((start, duration))
    }
}

fn matroska_packets(
    file: &mut File, header: &MatroskaHeader,
    mut visit: impl FnMut(&mut File, MkvPacket) -> Result<(), String>,
) -> Result<(), String> {
    let mut cursor = matroska_stream::PacketCursor::new(header);
    while let Some(packet) = cursor.advance(file, header)? {
        visit(file, packet)?;
    }
    Ok(())
}

// One block's fixed-size lace table is enough to resume between packets.
struct BlockPackets {
    layout: BlockLayout,
    pos: u64,
    start: i128,
    duration: Option<u64>,
    keyframe: bool,
    lace: usize,
}

impl Iterator for BlockPackets {
    type Item = MkvPacket;

    fn next(&mut self) -> Option<MkvPacket> {
        let lace = self.lace;
        if lace == self.layout.count {
            return None;
        }
        // block_layout has verified that the sum is exactly the remaining span.
        let end = self.pos + self.layout.lengths[lace] as u64;
        let packet = MkvPacket {
            track: self.layout.track,
            span: MediaSpan { start: self.pos, end },
            keyframe: self.keyframe && lace == 0,
            block_start_ns: self.start,
            block_duration_ns: self.duration,
            lace,
            count: self.layout.count,
        };
        self.lace += 1;
        self.pos = end;
        Some(packet)
    }
}

fn matroska_block(
    file: &mut File, id: u64, body: MediaSpan, base: u64, scale: u64,
) -> Result<Option<BlockPackets>, String> {
    let mut duration = None;
    let mut referenced = false;
    let block = match id {
        0xA3 => body,
        0xA0 => {
            let mut found = None;
            ebml_fields(file, body, |file, key, value| {
                match key {
                    0xA1 => {
                        if found.replace(value).is_some() {
                            return Err("BlockGroup contains multiple Blocks".into());
                        }
                    }
                    0x9B => {
                        let ticks = ebml_integer(file, value)?;
                        let ns = ticks.checked_mul(scale).ok_or("Matroska duration overflow")?;
                        if duration.replace(ns).is_some() {
                            return Err("BlockGroup contains multiple durations".into());
                        }
                    }
                    0xFB => referenced = true,
                    _ => {}
                }
                Ok(())
            })?;
            found.ok_or("BlockGroup has no Block")?
        }
        _ => return Ok(None),
    };
    let mut reader = block.reader(file)?;
    let layout = block_layout(&mut reader)?;
    let pos = block.end - reader.remaining() as u64;
    let start = (i128::from(base) + i128::from(layout.relative))
        .checked_mul(i128::from(scale)).ok_or("Matroska timestamp overflow")?;
    let keyframe = if id == 0xA3 { layout.flags & 0x80 != 0 } else { !referenced };
    Ok(Some(BlockPackets { layout, pos, start, duration, keyframe, lace: 0 }))
}

#[derive(Default)]
pub(crate) struct MkvTrack {
    pub(crate) number: u64,
    pub(crate) kind: u64,
    pub(crate) codec: String,
    pub(crate) private: Vec<u8>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) channels: usize,
    pub(crate) rate: u32,
    output_rate: u32,
    depth: u64,
    pub(crate) default_duration: u64,
    codec_delay: u64,
    pub(crate) language: [u8; 3],
    pub(crate) name: String,
    pub(crate) default_track: bool,
    uncompressed_fourcc: [u8; 4],
    pub(crate) color: Option<disc_library::time_remap::ColorMetadata>,
    video_bits_per_channel: u8,
    pub(crate) color_primaries: Option<u8>,
    pub(crate) transfer_characteristics: Option<u8>,
    pub(crate) matrix_coefficients: Option<u8>,
    pub(crate) color_range: Option<u8>,
    pub(crate) bits_per_channel: Option<u8>,
    pub(crate) colour: MatroskaColour,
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
impl MkvTrack {
    fn initial() -> Self {
        Self { language: *b"eng", default_track: true, ..Self::default() }
    }
    fn field(&mut self, id: u64, p: &[u8], has_bcp47: &mut bool) -> Result<(), String> {
        match id {
            0xD7 => self.number = ebml_uint(p)?,
            0x83 => self.kind = ebml_uint(p)?,
            0x88 => self.default_track = ebml_uint(p)? != 0,
            0x86 => {
                self.codec = std::str::from_utf8(p)
                    .map_err(|_| "Invalid Matroska codec name")?
                    .trim_end_matches('\0')
                    .to_string()
            }
            0x63A2 => self.private = p.to_vec(),
            0x23E383 => self.default_duration = ebml_uint(p)?,
            0x56AA => self.codec_delay = ebml_uint(p)?,
            0x22B59C => {
                if !*has_bcp47 {
                    if let Ok(s) = std::str::from_utf8(p) {
                        let trimmed = s.trim_end_matches('\0').trim();
                        if !trimmed.is_empty() {
                            self.language =
                                disc_library::audio_codecs::normalize_language_code(trimmed);
                        }
                    }
                }
            }
            0x22B59D => {
                if let Ok(s) = std::str::from_utf8(p) {
                    let trimmed = s.trim_end_matches('\0').trim();
                    if !trimmed.is_empty() {
                        self.language = disc_library::audio_codecs::normalize_language_code(trimmed);
                        *has_bcp47 = true;
                    }
                }
            }
            0x536E => {
                self.name = std::str::from_utf8(p)
                    .map_err(|_| "Invalid Matroska track name")?
                    .trim_end_matches('\0')
                    .to_owned()
            }
            0xE0 => elements(p, 0, p.len(), |id, value| {
                match id {
                    0xB0 => self.width = ebml_uint(value)? as usize,
                    0xBA => self.height = ebml_uint(value)? as usize,
                    0x2EB524 if value.len() >= 4 => {
                        self.uncompressed_fourcc.copy_from_slice(&value[..4]);
                    }
                    0x55B0 => {
                        let mut col = disc_library::time_remap::ColorMetadata::bt709();
                        let mut seen = false;
                        elements(value, 0, value.len(), |cid, cval| {
                            match cid {
                                0x55B1 => {
                                    let n = ebml_uint(cval)?;
                                    self.colour.matrix = Some(n);
                                    if let Ok(v) = u8::try_from(n) {
                                        self.matrix_coefficients = Some(v);
                                    }
                                    col.matrix_coefficients = u16::try_from(n).map_err(|_| "Invalid matrix")?;
                                    seen = true;
                                }
                                0x55B2 => {
                                    let n = ebml_uint(cval)?;
                                    self.colour.bits_per_channel = Some(n);
                                    let v = u8::try_from(n).map_err(|_| "Invalid bit depth")?;
                                    self.bits_per_channel = Some(v);
                                    self.video_bits_per_channel = v;
                                }
                                0x55B9 => {
                                    let n = ebml_uint(cval)?;
                                    self.colour.range = Some(n);
                                    if let Ok(v) = u8::try_from(n) {
                                        self.color_range = Some(v);
                                    }
                                    col.full_range = n == 2;
                                    seen = true;
                                }
                                0x55BA => {
                                    let n = ebml_uint(cval)?;
                                    self.colour.transfer = Some(n);
                                    if let Ok(v) = u8::try_from(n) {
                                        self.transfer_characteristics = Some(v);
                                    }
                                    col.transfer_characteristics = u16::try_from(n).map_err(|_| "Invalid transfer")?;
                                    seen = true;
                                }
                                0x55BB => {
                                    let n = ebml_uint(cval)?;
                                    self.colour.primaries = Some(n);
                                    if let Ok(v) = u8::try_from(n) {
                                        self.color_primaries = Some(v);
                                    }
                                    col.primaries = u16::try_from(n).map_err(|_| "Invalid primaries")?;
                                    seen = true;
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                        if seen {
                            self.color = Some(col);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?,
            0xE1 => elements(p, 0, p.len(), |id, value| {
                match id {
                    0x9F => self.channels = ebml_uint(value)? as usize,
                    0x6264 => self.depth = ebml_uint(value)?,
                    0xB5 => {
                        self.rate = match value.len() {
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
                        self.output_rate = match value.len() {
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
    }

    fn with_defaults(mut self) -> Self {
        if self.kind == 2 {
            self.channels = self.channels.max(1);
            if self.rate == 0 { self.rate = 8_000; }
        }
        self
    }
}

pub(crate) fn mkv_track(data: &[u8]) -> Result<MkvTrack, String> {
    let mut track = MkvTrack::initial();
    let mut has_bcp47 = false;
    elements(data, 0, data.len(), |id, p| track.field(id, p, &mut has_bcp47))?;
    Ok(track.with_defaults())
}

fn read_mkv_track(file: &mut File, entry: MediaSpan, budget: &mut ParseBudget) -> Result<MkvTrack, String> {
    let mut track = MkvTrack::initial();
    let mut has_bcp47 = false;
    ebml_fields(file, entry, |file, id, span| {
        match id {
            0x63A2 => {
                track.private = span.read(file, budget)?;
                budget.claim(track.private.capacity())?;
            }
            0xD7 | 0x83 | 0x88 | 0x23E383 | 0x56AA => {
                let mut bytes = [0u8; 8];
                let data = bytes.get_mut(..span.len()?).ok_or("Matroska integer too large")?;
                span.reader(file)?.read_exact(data).map_err(|e| e.to_string())?;
                track.field(id, data, &mut has_bcp47)?;
            }
            0x86 | 0x22B59C | 0x22B59D | 0x536E | 0xE0 | 0xE1 => {
                if matches!(id, 0x86 | 0x536E) {
                    budget.claim(span.len()?)?;
                }
                let field = span.read(file, budget)?;
                track.field(id, &field, &mut has_bcp47)?;
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(track.with_defaults())
}

/// A rational nominal rate is metadata. Never quantize the nanosecond
/// timeline to make it fit the numerator and denominator fields.
fn matroska_rate(frames: usize, duration_ns: u64) -> Result<(u32, u32), String> {
    if duration_ns == 0 || frames == 0 {
        return Err("Invalid Matroska picture duration".into());
    }
    let numerator = frames as u128 * 1_000_000_000;
    let denominator = u128::from(duration_ns);
    let (mut a, mut b) = (numerator, denominator);
    let (mut p0, mut p1, mut q0, mut q1) = (0u128, 1u128, 1u128, 0u128);
    while b != 0 {
        let factor = a / b;
        let p = p0 + p1 * factor;
        let q = q0 + q1 * factor;
        if p > u128::from(u32::MAX) || q > u128::from(u32::MAX) {
            break;
        }
        (p0, p1, q0, q1) = (p1, p, q1, q);
        if p > 0 && (denominator * p).abs_diff(numerator * q) <= p {
            break; // The reconstructed endpoint agrees within one nanosecond.
        }
        (a, b) = (b, a % b);
    }
    if p1 == 0 || q1 == 0 {
        return Err("Matroska nominal rate outside supported range".into());
    }
    Ok((p1 as u32, q1 as u32))
}

struct MatroskaTimeline {
    frames: Vec<(u64, usize, bool)>,
    order: Vec<usize>,
    times: Vec<u64>,
    fps: (u32, u32),
}

fn matroska_timeline(
    file: &mut File, header: &MatroskaHeader, video: &MkvTrack, budget: &mut ParseBudget,
    mut other: impl FnMut(MkvPacket) -> Result<(), String>,
) -> Result<MatroskaTimeline, String> {
    let mut frames = Vec::new();
    let mut timing = Vec::new();
    let expected = if video.codec == "V_UNCOMPRESSED" {
        raw_picture_size(&video.fourcc(), video.width, video.height)?
    } else { None };
    matroska_packets(file, header, |_, packet| {
        if packet.track != video.number {
            return other(packet);
        }
        let span = picture_span(packet.span, expected, budget)?;
        budget.push(&mut frames, (span.start, span.len()?, packet.keyframe))?;
        budget.push(&mut timing, packet.times(video.default_duration)?)?;
        Ok(())
    })?;
    if frames.is_empty() {
        return Err("Matroska contains no video frames".into());
    }
    let mut order = Vec::new();
    budget.reserve(&mut order, frames.len())?;
    order.extend(0..frames.len());
    order.sort_unstable_by_key(|&index| (timing[index].0, index));
    let first = timing[order[0]].0;
    let last = timing[order[order.len() - 1]];
    let mut times = Vec::new();
    budget.reserve(&mut times, frames.len() + 1)?;
    for &index in &order {
        let relative = timing[index].0.checked_sub(first).ok_or("Matroska timestamp overflow")?;
        times.push(u64::try_from(relative).map_err(|_| "Matroska timestamp overflow")?);
    }
    let last_start = times[times.len() - 1];
    let end = if let Some(duration) = last.1.filter(|&ns| ns > 0) {
        last_start.checked_add(duration).ok_or("Matroska duration overflow")?
    } else {
        let segment_end = header.duration_ticks.and_then(|ticks| {
            let end = ticks * header.scale as f64;
            (end.is_finite() && end > 0.0).then(|| end.round() as i128)
        }).and_then(|end| end.checked_sub(first)).and_then(|ns| u64::try_from(ns).ok())
            .filter(|&ns| ns > last_start);
        let delta = times.len().checked_sub(2).map(|i| last_start - times[i])
            .filter(|&ns| ns != 0).unwrap_or(40_000_000);
        segment_end.or_else(|| last_start.checked_add(delta)).ok_or("Matroska duration overflow")?
    };
    times.push(end);
    let fps = matroska_rate(frames.len(), end)?;
    Ok(MatroskaTimeline { frames, order, times, fps })
}

impl MkvTrack {
    pub(crate) fn fourcc(&self) -> [u8; 4] {
        if self.uncompressed_fourcc != [0; 4] {
            self.uncompressed_fourcc
        } else {
            self.private.get(..4).and_then(|v| v.try_into().ok()).unwrap_or_default()
        }
    }
}

pub(crate) fn matroska_video_packets(path: &Path) -> Result<MatroskaVideoPackets, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let track = header.tracks.iter().find(|track| track.kind == 1).ok_or("Matroska has no video track")?;
    if !matches!(
        track.codec.as_str(),
        "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC" | "V_VP8"
    ) {
        return Err(format!("Unsupported Matroska video codec {}", track.codec));
    }
    let timeline = matroska_timeline(&mut file, &header, track, &mut budget, |_| Ok(()))?;
    let packets = matroska_samples(&mut file, &timeline, &mut budget)?;
    budget.claim_items::<i64>(packets.len())?;
    let mut pts_ns = vec![0; packets.len()];
    for (&decode, &time) in timeline.order.iter().zip(&timeline.times) {
        pts_ns[decode] = i64::try_from(time).map_err(|_| "Matroska timestamp overflow")?;
    }
    budget.claim(track.private.len())?;
    budget.claim(track.codec.len())?;
    Ok(MatroskaVideoPackets {
        codec: track.codec.clone(),
        config: track.private.clone(),
        width: track.width,
        height: track.height,
        colour: track.colour,
        packets, pts_ns,
        display_to_decode: timeline.order,
        duration_ns: timeline.times.last().copied(),
    })
}

pub(crate) fn matroska_compressed_audio(
    path: &Path,
) -> Result<Option<Vec<crate::footage::CompressedAudioTrack>>, String> {
    let audio = matroska_timed_audio(path)?;
    if audio.iter().flatten().any(|t| t.audio_delay_ms != 0) {
        return Err("Matroska audio begins after the first picture; its offset cannot be represented".into());
    }
    Ok(audio)
}

/// For muxers that support both a delayed picture and a delayed soundtrack.
pub(crate) fn matroska_timed_audio(
    path: &Path,
) -> Result<Option<Vec<crate::footage::CompressedAudioTrack>>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let tracks = &header.tracks;
    let scale = header.scale;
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
            audio_delay_ms: 0,
        });
    }
    let mut first_time = vec![None; audio.len()];
    let mut first_video_time = None;
    matroska_packets(&mut file, &header, |file, packet| {
        let timestamp_ns = packet.block_start_ns;
        if packet.track == video_number && first_video_time.is_none() {
            if timestamp_ns < 0 {
                return Err("Negative Matroska picture timestamp".into());
            }
            first_video_time = Some(timestamp_ns);
        }
        if let Some(index) = audio.iter().position(|track| track.number == packet.track) {
            if timestamp_ns < 0 {
                return Err("Negative Matroska AAC timestamp".into());
            }
            let first = *first_time[index].get_or_insert(timestamp_ns);
            let sample_count = output[index].samples.len() as i128;
            let expected_ns = first.checked_add(sample_count * 1024 * 1_000_000_000
                / i128::from(output[index].spec.sample_rate)).ok_or("Matroska audio timestamp overflow")?;
            if packet.lace == 0 && timestamp_ns.abs_diff(expected_ns) > u128::from(scale) + 1_000_000 {
                return Err("Matroska AAC timestamps are not continuous".into());
            }
            budget.reserve(&mut output[index].samples, 1)?;
            budget.push(&mut output[index].durations, 1024)?;
            let data = packet.span.read(file, &budget)?;
            budget.claim(data.capacity())?;
            output[index].samples.push(data);
        }
        Ok(())
    })?;
    if output.iter().any(|track| track.samples.is_empty()) {
        return Err("Matroska AAC track contains no access units".into());
    }
    let video_time = first_video_time.ok_or("Matroska has no picture blocks")?;
    for (track, audio_time) in output.iter_mut().zip(first_time) {
        let audio_time = audio_time.ok_or("Matroska AAC track has no timestamp")?;
        let delay = u64::try_from((video_time.abs_diff(audio_time) + 500_000) / 1_000_000)
            .map_err(|_| "Matroska track delay exceeds output precision")?;
        if video_time < audio_time {
            track.audio_delay_ms = delay;
        } else {
            track.video_delay_ms = delay;
        }
    }
    // Match the preferred-first order used for decoded soundtracks and
    // MP4 passthrough. Sort complete tracks only after all per-track timing
    // and payloads have been associated with their original track numbers.
    output.sort_by_key(|track| !track.spec.language_iso639_2.eq_ignore_ascii_case(b"eng"));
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
pub(crate) fn mkv_avc_colour(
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

pub(crate) fn mkv_vp8_colour(colour: MatroskaColour, width: usize, height: usize) -> (u16, bool) {
    let primaries = colour
        .primaries
        .and_then(|code| u16::try_from(code).ok())
        .filter(|&code| code != 2);
    let matrix = colour
        .matrix
        .and_then(|matrix| u16::try_from(matrix).ok())
        .filter(|&matrix| matrix != 2)
        .unwrap_or_else(|| {
            if primaries == Some(9) {
                9
            } else if width >= 1280 || height >= 720 {
                1
            } else {
                6
            }
        });
    let full_range = match colour.range {
        Some(1) => false,
        Some(2) => true,
        _ => false,
    };
    (matrix, full_range)
}
fn read_matroska(path: &Path) -> Result<Clip, String> {
    Ok(read_matroska_inner(path, true, true, false)?.0)
}

pub(crate) fn read_matroska_picture_only(path: &Path) -> Result<Clip, String> {
    Ok(read_matroska_inner(path, true, false, false)?.0)
}

pub(crate) fn read_matroska_audio_only(path: &Path) -> Result<Vec<Soundtrack>, String> {
    read_matroska_audio_tracks(path, &mut ParseBudget::system())
}

/// Read every Matroska audio track in exact physical container order alongside
/// its real `FlagDefault` (`0x88`) value, without English-first re-sorting.
pub(crate) fn read_matroska_audio_tracks_in_order(
    path: &Path,
) -> Result<Vec<(Soundtrack, bool)>, String> {
    let mut budget = ParseBudget::system();
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget.clone())?;
    let count = header.tracks.iter().filter(|t| t.kind == 2).count();
    drop(header);
    let mut out = Vec::new();
    budget.reserve(&mut out, count)?;
    for idx in 0..count {
        let (track, is_default, _, _) = read_matroska_audio_track_inner(
            path,
            idx,
            Some(budget.remaining() as u64),
            false,
            None,
            None,
        )?;
        budget.claim_items::<f32>(track.samples.capacity())?;
        out.push((track, is_default));
    }
    Ok(out)
}

pub(crate) fn read_matroska_rgba(
    path: &Path,
    decode_sound: bool,
) -> Result<crate::footage::RgbaClip, String> {
    let (clip, rgba_frames) = read_matroska_inner(path, true, decode_sound, true)?;
    let frames = match rgba_frames {
        Some(frames) => frames,
        None => {
            let mut budget = ParseBudget::system();
            let frame_bytes = picture_bytes(clip.width, clip.height, 4)?;
            budget.claim(
                frame_bytes
                    .checked_mul(clip.frames.len())
                    .ok_or("Matroska RGBA clip size overflow")?,
            )?;
            let mut out = Vec::new();
            budget.reserve(&mut out, clip.frames.len())?;
            for rgb in clip.frames {
                let mut rgba = Vec::new();
                rgba.try_reserve_exact(frame_bytes)
                    .map_err(|_| "Matroska RGBA frame allocation failed")?;
                for p in rgb.chunks_exact(3) {
                    rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
                }
                out.push(rgba);
            }
            out
        }
    };
    Ok(crate::footage::RgbaClip {
        width: clip.width,
        height: clip.height,
        fps: clip.fps,
        frames,
        audio: clip.audio,
    })
}

fn ffv1_planes_to_rgb_and_rgba(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
    cfg: &crate::media_pipeline::ffv1::Ffv1Config,
    colour: MatroskaColour,
    keep_rgba: bool,
) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
    let count = width
        .checked_mul(height)
        .ok_or("Matroska FFV1 dimensions overflow")?;
    if cfg.log2_h_chroma_subsample == 0 && cfg.log2_v_chroma_subsample == 0 {
        let mut rgb = Vec::new();
        if !keep_rgba {
            rgb.try_reserve_exact(count.checked_mul(3).ok_or("Matroska FFV1 RGB size overflow")?)
                .map_err(|_| "Matroska FFV1 RGB allocation failed")?;
        }
        let mut rgba = if keep_rgba {
            let mut buf = Vec::new();
            buf.try_reserve_exact(count.checked_mul(4).ok_or("Matroska FFV1 RGBA size overflow")?)
                .map_err(|_| "Matroska FFV1 RGBA allocation failed")?;
            Some(buf)
        } else {
            None
        };
        let studio_range = colour.range == Some(1);
        for i in 0..count {
            let (yv, cb, cr) = if studio_range {
                (
                    (f64::from(y[i]) - 16.0) / 219.0,
                    (f64::from(u[i]) - 128.0) / 224.0,
                    (f64::from(v[i]) - 128.0) / 224.0,
                )
            } else {
                (
                    f64::from(y[i]) / 255.0,
                    f64::from(u[i]) / 255.0 - 0.5,
                    f64::from(v[i]) / 255.0 - 0.5,
                )
            };
            let r = (yv + 1.5748 * cr).clamp(0.0, 1.0);
            let b = (yv + 1.8556 * cb).clamp(0.0, 1.0);
            let g = ((yv - 0.2126 * r - 0.0722 * b) / 0.7152).clamp(0.0, 1.0);
            let rb = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            let gb = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            let bb = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            if let Some(ref mut out) = rgba {
                let ab = alpha.map_or(255, |plane| plane[i]);
                out.extend_from_slice(&[rb, gb, bb, ab]);
            } else {
                rgb.extend_from_slice(&[rb, gb, bb]);
            }
        }
        Ok((rgb, rgba))
    } else if cfg.log2_h_chroma_subsample == 1 && cfg.log2_v_chroma_subsample == 1 {
        let matrix = colour
            .matrix
            .and_then(|m| u16::try_from(m).ok())
            .filter(|&m| m != 2)
            .unwrap_or(1);
        let full_range = colour.range == Some(2);
        let rgb = crate::media_pipeline::color::yuv420p_matrix_to_rgb24(
            y, u, v, width, height, matrix, full_range,
        )?;
        let rgba = if keep_rgba {
            let mut out = Vec::new();
            out.try_reserve_exact(count.checked_mul(4).ok_or("Matroska FFV1 RGBA size overflow")?)
                .map_err(|_| "Matroska FFV1 RGBA allocation failed")?;
            for (i, px) in rgb.chunks_exact(3).enumerate() {
                let ab = alpha.map_or(255, |plane| plane[i]);
                out.extend_from_slice(&[px[0], px[1], px[2], ab]);
            }
            Some(out)
        } else {
            None
        };
        Ok((if keep_rgba { Vec::new() } else { rgb }, rgba))
    } else {
        Err(format!(
            "Unsupported Matroska FFV1 chroma subsampling {}x{}",
            cfg.log2_h_chroma_subsample, cfg.log2_v_chroma_subsample
        ))
    }
}

fn read_matroska_audio_tracks(path: &Path, budget: &mut ParseBudget) -> Result<Vec<Soundtrack>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget.clone())?;
    let count = header.tracks.iter().filter(|t| t.kind == 2).count();
    drop(header);
    let mut out = Vec::new();
    budget.reserve(&mut out, count)?;
    for idx in 0..count {
        let (track, _, _) = read_matroska_audio_track(path, idx, Some(budget.remaining() as u64))?;
        budget.claim_items::<f32>(track.samples.capacity())?;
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
    if track.codec.starts_with("A_PCM/INT/") { sound.source_pcm_bits = u16::try_from(track.depth).ok(); }
    if !track.name.is_empty() {
        sound.name = track.name.clone();
    }
    Ok(sound)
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
            append_pcm(packet, 1, track.depth as u16, pcm)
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
    let (sound, _, bytes_read, decode_peak_bytes) =
        read_matroska_audio_track_inner(path, track_index, budget_bytes, true, None, None)?;
    Ok((sound, bytes_read, decode_peak_bytes))
}

/// Decode in file order, recording the first interleaved sample of each
/// block for codecs decoded packet by packet. Laces share a timestamp.
pub(crate) fn matroska_soundtrack_blocks(
    path: &Path,
    track_index: usize,
) -> Result<(Soundtrack, Vec<usize>), String> {
    let mut starts = Vec::new();
    let (sound, _, _, _) = read_matroska_audio_track_inner(
        path,
        track_index,
        None,
        false,
        None,
        Some(&mut starts),
    )?;
    Ok((sound, starts))
}

pub(crate) fn read_matroska_audio_track_with_peak(
    path: &Path,
    track_index: usize,
    budget_bytes: Option<u64>,
    sort_english_first: bool,
) -> Result<(Soundtrack, bool, u64, u64), String> {
    read_matroska_audio_track_inner(
        path,
        track_index,
        budget_bytes,
        sort_english_first,
        None,
        None,
    )
}

pub(crate) fn read_matroska_audio_track_inner(
    path: &Path,
    track_index: usize,
    budget_bytes: Option<u64>,
    sort_english_first: bool,
    mut timeline: Option<&mut matroska_audio::Timeline<'_>>,
    mut block_starts: Option<&mut Vec<usize>>,
) -> Result<(Soundtrack, bool, u64, u64), String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system().limited_to(budget_bytes);
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let mut audio_tracks: Vec<_> = header.tracks.iter().filter(|t| t.kind == 2).collect();
    let limit = budget.remaining();
    let budget_bytes = Some(limit as u64);
    if sort_english_first {
        audio_tracks.sort_by_key(|track| {
            let english = track.language.eq_ignore_ascii_case(b"eng");
            match (english, track.default_track) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }
        });
    }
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

    matroska_packets(&mut file, &header, |file, packet| {
        if packet.track != track.number {
            return Ok(());
        }
        let span = packet.span;
        let len = span.len()?;
        if let Some(clock) = timeline.as_deref_mut() {
            let decoded = match &sink {
                MkvStreamDecode::Aac { pcm, .. } | MkvStreamDecode::Alac { pcm, .. }
                | MkvStreamDecode::Pcm { pcm } => Some(pcm.len() / track.channels),
                _ => None,
            };
            clock.packet(file, track, packet, decoded)?;
        }
        bytes_read = bytes_read.checked_add(len as u64).ok_or("Matroska audio size overflow")?;
        if packet.lace == 0 {
            if let Some(starts) = block_starts.as_deref_mut() {
                match &sink {
                    MkvStreamDecode::Aac { pcm, .. }
                    | MkvStreamDecode::Alac { pcm, .. }
                    | MkvStreamDecode::Pcm { pcm } => {
                        budget.reserve(starts, 1)?;
                        starts.push(pcm.len());
                    }
                    _ => {}
                }
            }
        }
        let live = match &mut sink {
            MkvStreamDecode::Aac { dec, pcm } => {
                let mut packet_budget = ParseBudget::new(limit);
                packet_budget.claim(dec.state_bytes() as usize)?;
                let count = 1024 * track.channels;
                let end = pcm.len().checked_add(count).ok_or("Matroska AAC length overflow")?;
                packet_budget.claim_items::<f32>(end.max(pcm.capacity()))?;
                let data = span.read(file, &packet_budget)?;
                pcm.try_reserve_exact(count).map_err(|_| "Matroska AAC allocation failed")?;
                dec.decode_frame(&data, pcm)?;
                (limit - packet_budget.remaining() + len) as u64
            }
            MkvStreamDecode::Alac { dec, pcm } => {
                dec.check_packet_length(len)?;
                let mut packet_budget = ParseBudget::new(limit);
                packet_budget.claim_items::<f32>(pcm.capacity())?;
                let data = span.read(file, &packet_budget)?;
                dec.decode_packet_with_limit(&data, pcm, budget_bytes)? as u64
            }
            MkvStreamDecode::Pcm { pcm } => {
                pcm_span(file, span, track.depth, pcm, limit, |chunk, output| {
                    append_mkv_pcm_packet(track, chunk, output)
                })?
            }
            MkvStreamDecode::FlatBytes(bytes) => {
                budget.reserve(bytes, len)?;
                let start = bytes.len();
                bytes.resize(start + len, 0);
                span.reader(file)?.read_exact(&mut bytes[start..]).map_err(|e| e.to_string())?;
                buffered_bytes = bytes.capacity() as u64;
                buffered_bytes
            }
            MkvStreamDecode::Packets(packets) => {
                budget.reserve(packets, 1)?;
                let data = span.read(file, &budget)?;
                budget.claim(data.capacity())?;
                packets.push(data);
                buffered_bytes = (limit - budget.remaining()) as u64;
                buffered_bytes
            }
        };
        decode_peak_bytes = decode_peak_bytes.max(live);
        Ok(())
    })?;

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
    if track.codec.starts_with("A_PCM/INT/") { sound.source_pcm_bits = u16::try_from(track.depth).ok(); }
    sound.language = track.language;
    sound.name = track.name.clone();
    if let Some(limit) = budget_bytes {
        if decode_peak_bytes > limit {
            return Err(format!(
                "Decoded Matroska audio track peak exceeds the current memory budget ({decode_peak_bytes} bytes, ceiling {limit} bytes)"
            ));
        }
    }
    Ok((sound, track.default_track, bytes_read, decode_peak_bytes))
}

fn read_matroska_inner(
    path: &Path,
    decode_video: bool,
    decode_sound: bool,
    keep_rgba: bool,
) -> Result<(Clip, Option<Vec<Vec<u8>>>), String> {
    let mut budget = ParseBudget::system();
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let mut frames = Vec::new();
    let mut rgba_frames: Option<Vec<Vec<u8>>> = None;
    let (width, height, fps) = if let Some(video) = header.tracks.iter().find(|t| decode_video && t.kind == 1) {
        let timeline = matroska_timeline(&mut file, &header, video, &mut budget, |_| Ok(()))?;
        let channels = if keep_rgba && video.codec == "V_FFV1" { 4 } else { 3 };
        let bytes = picture_bytes(video.width, video.height, channels)?;
        budget.claim(bytes.checked_mul(timeline.frames.len()).ok_or("Matroska clip size overflow")?)?;
        if !(keep_rgba && video.codec == "V_FFV1") {
            budget.reserve(&mut frames, timeline.frames.len())?;
        }
        let mut shape = None;
        match video.codec.as_str() {
            "V_MPEG4/ISO/AVC" => {
                let mut dec = crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.private)?;
                for &(off, len, _) in &timeline.frames {
                    let packet = MediaSpan { start: off, end: off + len as u64 }.read(&mut file, &budget)?;
                    let frame = dec.decode_avcc_sample(&packet)?;
                    let dims = (frame.width, frame.height);
                    if shape.replace(dims).is_some_and(|prev| prev != dims) {
                        return Err("Matroska picture dimensions change".into());
                    }
                    let (matrix, full_range) = mkv_avc_colour(&dec, video.colour, frame.width, frame.height);
                    frames.push(crate::media_pipeline::color::yuv420p_matrix_to_rgb24(
                        &frame.y, &frame.u, &frame.v, frame.width, frame.height, matrix, full_range,
                    )?);
                }
            }
            "V_MPEGH/ISO/HEVC" => {
                let samples = matroska_samples(&mut file, &timeline, &mut budget.clone())?;
                let (width, height, decoded) = hevc::decode_hvcc_samples(&video.private, &samples)?;
                shape = Some((width, height));
                frames = decoded;
            }
            "V_VP8" => {
                for &(off, len, _) in &timeline.frames {
                    let packet = MediaSpan { start: off, end: off + len as u64 }.read(&mut file, &budget)?;
                    let (fw, fh, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(&packet)?;
                    let dims = (fw, fh);
                    if shape.replace(dims).is_some_and(|prev| prev != dims) {
                        return Err("Matroska picture dimensions change".into());
                    }
                    let (matrix, full_range) = mkv_vp8_colour(video.colour, fw, fh);
                    frames.push(crate::media_pipeline::color::yuv420p_matrix_to_rgb24(
                        &y, &u, &v, fw, fh, matrix, full_range,
                    )?);
                }
            }
            "V_MS/VFW/FOURCC" => {
                let header = &video.private;
                let depth = u16le(header, 14)?;
                let w = u32le(header, 4)? as usize;
                let h = u32le(header, 8)? as i32;
                if !matches!(depth, 24 | 32)
                    || u32le(header, 16)? != 0
                    || w == 0
                    || h == 0
                    || (w, h.unsigned_abs() as usize) != (video.width, video.height)
                {
                    return Err("Unsupported Matroska bitmap format".into());
                }
                shape = Some((video.width, video.height));
                for &(off, len, _) in &timeline.frames {
                    let data = MediaSpan {
                        start: off,
                        end: off + len as u64,
                    }
                    .read(&mut file, &budget)?;
                    frames.push(frame_rgb::<3>(&data, video.width, video.height, depth, h < 0)?);
                }
            }
            "V_FFV1" => {
                let w = video.width;
                let h = video.height;
                if w == 0 || h == 0 {
                    return Err("Matroska FFV1 track has no picture geometry".into());
                }
                shape = Some((w, h));
                let mut decoded_rgba = if keep_rgba {
                    let mut out = Vec::new();
                    budget.reserve(&mut out, timeline.frames.len())?;
                    Some(out)
                } else {
                    None
                };
                for &(off, len, _) in &timeline.frames {
                    let packet = MediaSpan { start: off, end: off + len as u64 }.read(&mut file, &budget)?;
                    let (y, u, v, alpha_opt, cfg) =
                        crate::media_pipeline::ffv1::decode_ffv1_frame_with_alpha(
                            &video.private,
                            &packet,
                            w,
                            h,
                        )?;
                    let (rgb, rgba) = ffv1_planes_to_rgb_and_rgba(
                        &y,
                        &u,
                        &v,
                        alpha_opt.as_deref(),
                        w,
                        h,
                        &cfg,
                        video.colour,
                        keep_rgba,
                    )?;
                    if let (Some(ref mut out), Some(rgba)) = (&mut decoded_rgba, rgba) {
                        out.push(rgba);
                    } else {
                        frames.push(rgb);
                    }
                }
                rgba_frames = decoded_rgba;
            }
            "V_UNCOMPRESSED" => {
                let color = video.color.unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
                shape = Some((video.width, video.height));
                for &(off, len, _) in &timeline.frames {
                    let packet = MediaSpan { start: off, end: off + len as u64 }.read(&mut file, &budget)?;
                    let rgb = match &video.fourcc() {
                        b"b64a" => crate::footage::unpack_b64a(&packet, video.width, video.height)?.to_rgb24(),
                        b"v210" => crate::footage::unpack_v210(&packet, video.width, video.height, color)?.to_rgb24(),
                        other => {
                            let chroma = crate::footage::yuv16_chroma_for_fourcc(other)
                                .ok_or("Unsupported Matroska uncompressed FourCC")?;
                            crate::footage::unpack_yuv16(&packet, video.width, video.height, chroma, color)?.to_rgb24()
                        }
                    };
                    frames.push(rgb);
                }
            }
            other => return Err(format!("Unsupported Matroska video codec {other}")),
        }
        let (w, h) = shape.ok_or("Matroska has no picture geometry")?;
        if let Some(ref mut rgba) = rgba_frames {
            display_order(rgba, &timeline.order, &mut budget.clone())?;
        } else {
            display_order(&mut frames, &timeline.order, &mut budget.clone())?;
        }
        (w, h, timeline.fps)
    } else if decode_sound && header.tracks.iter().any(|t| t.kind == 2) {
        (0, 0, (0, 1))
    } else {
        return Err("Matroska has no video track".into());
    };
    let audio = if decode_sound {
        read_matroska_audio_tracks(path, &mut budget)?
    } else { Vec::new() };
    Ok((Clip { width, height, fps, frames, audio }, rgba_frames))
}

fn display_order<T>(frames: &mut [T], order: &[usize], budget: &mut ParseBudget) -> Result<(), String> {
    if frames.len() != order.len() {
        return Err("Matroska decoded picture count differs from its index".into());
    }
    if order.iter().copied().eq(0..frames.len()) {
        return Ok(());
    }
    let mut destinations = Vec::new();
    budget.reserve(&mut destinations, frames.len())?;
    destinations.resize(frames.len(), 0);
    for (display, &decode) in order.iter().enumerate() {
        destinations[decode] = display;
    }
    for i in 0..frames.len() {
        while destinations[i] != i {
            let j = destinations[i];
            frames.swap(i, j);
            destinations.swap(i, j);
        }
    }
    Ok(())
}

fn matroska_samples(file: &mut File, timeline: &MatroskaTimeline, budget: &mut ParseBudget) -> Result<Vec<Vec<u8>>, String> {
    let mut packets = Vec::new();
    budget.reserve(&mut packets, timeline.frames.len())?;
    for &(start, len, _) in &timeline.frames {
        let packet = MediaSpan { start, end: start + len as u64 }.read(file, budget)?;
        budget.claim(packet.capacity())?;
        packets.push(packet);
    }
    Ok(packets)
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
    read_avi_audio_tracks(path, &mut ParseBudget::system())
}

fn read_avi_audio_tracks(path: &Path, budget: &mut ParseBudget) -> Result<Vec<Soundtrack>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let (streams, _) = scan_avi_headers_streaming(&mut file, budget)?;
    let audio_count = streams.iter().filter(|s| s.kind == *b"auds").count();
    let mut audio = Vec::new();
    budget.reserve(&mut audio, audio_count)?;
    for idx in 0..audio_count {
        if let Some((sound, _, _)) = read_avi_audio_track_inner(path, idx, Some(budget.remaining() as u64))? {
            budget.claim_items::<f32>(sound.samples.capacity())?;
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
    file: &mut File, budget: &mut ParseBudget,
) -> Result<(Vec<Stream>, Option<MediaSpan>), String> {
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let header = MediaSpan { start: 0, end: file_len }.prefix::<12>(file)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"AVI " {
        return Err("Not an AVI file".into());
    }
    let end = 8 + u64::from(u32le(&header, 4)?);
    if !(12..=file_len).contains(&end) {
        return Err("Truncated AVI RIFF".into());
    }
    let mut streams = Vec::new();
    let mut movie = None;
    avi_chunks(file, MediaSpan { start: 12, end }, |file, tag, span| {
        if tag == b"LIST" {
            let (kind, body) = avi_list(file, span)?;
            match &kind {
                b"hdrl" => avi_chunks(file, body, |file, child, part| {
                    if child == b"LIST" {
                        let (kind, contents) = avi_list(file, part)?;
                        if &kind == b"strl" {
                            let track = avi_stream(file, contents, budget)?;
                            budget.push(&mut streams, track)?;
                        }
                    }
                    Ok(())
                })?,
                b"movi" => movie = Some(body),
                _ => {}
            }
        }
        Ok(())
    })?;
    Ok((streams, movie))
}

/// Physical PCM packet locations for edits that keep all AVI indexes intact.
pub(crate) fn avi_audio_spans(
    file: &mut File,
    index: usize,
) -> Result<(Vec<u8>, usize, bool, Vec<(u64, usize)>), String> {
    let mut budget = ParseBudget::system();
    let (streams, movie) = scan_avi_headers_streaming(file, &mut budget)?;
    let audio = streams.iter().enumerate().filter(|(_, s)| s.kind == *b"auds");
    let count = audio.clone().count();
    let (id, track) = audio.into_iter().nth(index)
        .ok_or_else(|| format!("AVI audio track {index} does not exist"))?;
    let mut spans = Vec::new();
    movie.ok_or("Missing AVI movie")?;
    // OpenDML recordings may continue in any number of RIFF/AVIX
    // segments. Keep the original packet offsets and index entries.
    let end = file.metadata().map_err(|e| e.to_string())?.len();
    avi_chunks(file, MediaSpan { start: 0, end }, |file, tag, part| {
        if tag != b"RIFF" {
            return Ok(());
        }
        let (kind, body) = avi_list(file, part)?;
        if !matches!(&kind, b"AVI " | b"AVIX") {
            return Ok(());
        }
        avi_chunks(file, body, |file, tag, span| {
            if tag == b"LIST" {
                let (kind, movie) = avi_list(file, span)?;
                if &kind == b"movi" {
                    avi_movie(file, movie, |_, tag, packet| {
                        if &tag[2..] == b"wb" && std::str::from_utf8(&tag[..2]).ok()
                            .and_then(|n| n.parse::<usize>().ok()) == Some(id)
                        {
                            budget.push(&mut spans, (packet.start, packet.len()?))?;
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })
    })?;
    Ok((track.format.clone(), count, streams.iter().any(|s| s.kind == *b"vids"), spans))
}

fn read_avi_audio_track_inner(
    path: &Path,
    audio_track_index: usize,
    budget_bytes: Option<u64>,
) -> Result<Option<(Soundtrack, u64, u64)>, String> {
    let mut budget = ParseBudget::system().limited_to(budget_bytes);
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (streams, movi_span) = scan_avi_headers_streaming(&mut file, &mut budget)?;
    let limit = budget.remaining();
    let budget_bytes = Some(limit as u64);
    let Some((target_stream_idx, s)) = streams
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == *b"auds")
        .nth(audio_track_index)
    else {
        return Err(format!("AVI audio track {audio_track_index} does not exist"));
    };
    let Some(movie) = movi_span else {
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
    avi_movie(&mut file, movie, |file, tag, span| {
        let index = std::str::from_utf8(&tag[..2]).ok().and_then(|n| n.parse::<usize>().ok());
        if index != Some(target_stream_idx) || &tag[2..] != b"wb" {
            return Ok(());
        }
        let len = span.len()?;
        bytes_read = bytes_read.checked_add(len as u64).ok_or("AVI audio length overflow")?;
        let live = if is_raw_pcm {
            pcm_span(file, span, bits.into(), &mut pcm_stream, limit, |chunk, output| {
                append_pcm(chunk, codec, bits, output)
            })?
        } else if let Some(dec) = aac_dec.as_mut() {
            let mut packet_budget = ParseBudget::new(limit);
            packet_budget.claim(dec.state_bytes() as usize)?;
            let count = 1024 * channels;
            let end = pcm_stream.len().checked_add(count).ok_or("AVI AAC length overflow")?;
            packet_budget.claim_items::<f32>(end.max(pcm_stream.capacity()))?;
            let packet = span.read(file, &packet_budget)?;
            pcm_stream.try_reserve_exact(count).map_err(|_| "AVI AAC allocation failed")?;
            dec.decode_frame(&packet, &mut pcm_stream)?;
            (limit - packet_budget.remaining() + len) as u64
        } else {
            budget.reserve(&mut audio_bytes, len)?;
            let start = audio_bytes.len();
            audio_bytes.resize(start + len, 0);
            span.reader(file)?.read_exact(&mut audio_bytes[start..]).map_err(|e| e.to_string())?;
            audio_bytes.capacity() as u64
        };
        decode_peak_bytes = decode_peak_bytes.max(live);
        Ok(())
    })?;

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
        decode_peak_bytes = decode_peak_bytes.max((audio_bytes.capacity() as u64).saturating_add(pcm_bytes));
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
    if matches!(codec, 1 | 3) { sound.source_pcm_bits = Some(bits); }
    if codec == 3 { sound.source_pcm_float = true; }
    sound.name = format!("Sound {}", audio_track_index + 1);
    sound.language = *b"und";
    Ok(Some((sound, bytes_read, decode_peak_bytes)))
}

/// Precision reader for RIFF AVI preserving 10-bit 4:2:2 `v210`, 32-bit BGRA alpha,
/// and planar H.264 YUV without unnecessary RGB24 truncation.
pub(crate) fn read_avi_precision(path: &Path) -> Result<crate::footage::PrecisionClip, String> {
    read_avi_precision_budgeted(path, &mut |_| Ok(()))
}

/// Budget-guarded precision reader for RIFF AVI that invokes `admit` before
/// allocating each decoded picture or retained RGB16 output frame.
pub(crate) fn read_avi_precision_budgeted(
    path: &Path,
    admit: &mut dyn FnMut(crate::footage::DecodeBudgetProgress) -> Result<(), String>,
) -> Result<crate::footage::PrecisionClip, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let (streams, movie) = scan_avi_headers_streaming(&mut file, &mut budget)?;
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
        let expected = avi_picture_size(video, width, height)?;
        let frame_bytes = picture_bytes(width, height, 8)?;
        let native_yuv = v210 || yuv16_chroma.is_some();
        if video.scale == 0 || video.rate == 0 {
            return Err("Invalid AVI frame rate".into());
        }
        avi_movie(&mut file, movi, |file, tag, span| {
            let index = std::str::from_utf8(&tag[..2])
                .ok()
                .and_then(|s| s.parse::<usize>().ok());
            if index == Some(video_index) && (&tag[2..] == b"db" || &tag[2..] == b"dc") {
                let next_count = frames.len().checked_add(1).ok_or("AVI frame count overflow")?;
                let live_bytes = u64::try_from(frame_bytes)
                    .ok()
                    .and_then(|b| b.checked_mul(u64::try_from(next_count).ok()?))
                    .ok_or("AVI frame memory footprint overflow")?;
                admit(crate::footage::DecodeBudgetProgress {
                    width,
                    height,
                    frame_count: next_count,
                    is_native_yuv: native_yuv,
                    audio_bytes: 0,
                    live_bytes,
                })?;
                budget.claim(frame_bytes)?;
                budget.reserve(&mut frames, 1)?;
                let packet = picture_span(span, expected, &budget)?.read(file, &budget)?;
                let payload = packet.as_slice();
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
        let audio = read_avi_audio_tracks(path, &mut budget)?;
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
            audio,
        });
    }
    let standard = read_avi_budgeted(path, &mut |w, h, count, audio_bytes, live_bytes| {
        admit(crate::footage::DecodeBudgetProgress {
            width: w,
            height: h,
            frame_count: count,
            is_native_yuv: false,
            audio_bytes,
            live_bytes,
        })
    })?;
    let bytes = picture_bytes(standard.width, standard.height, 9)?;
    let total_rgb24 = u64::try_from(picture_bytes(standard.width, standard.height, 3)?)
        .ok()
        .and_then(|b| b.checked_mul(u64::try_from(standard.frames.len()).ok()?))
        .ok_or("AVI clip RGB24 size overflow")?;
    let rgb16_frame = u64::try_from(picture_bytes(standard.width, standard.height, 6)?)
        .map_err(|_| "AVI clip RGB16 frame size overflow")?;
    let mut audio_bytes = 0u64;
    for sound in &standard.audio {
        let track = u64::try_from(sound.samples.len())
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or("AVI audio size overflow")?;
        audio_bytes = audio_bytes.checked_add(track).ok_or("AVI audio size overflow")?;
    }
    budget.claim(bytes.checked_mul(standard.frames.len()).ok_or("AVI clip size overflow")?)?;
    let mut frames = Vec::new();
    budget.reserve(&mut frames, standard.frames.len())?;
    for (idx, rgb) in standard.frames.iter().enumerate() {
        let live_rgb16 = rgb16_frame
            .checked_mul(u64::try_from(idx + 1).map_err(|_| "AVI frame index overflow")?)
            .ok_or("AVI RGB16 size overflow")?;
        let live_bytes = total_rgb24
            .checked_add(live_rgb16)
            .and_then(|b| b.checked_add(audio_bytes))
            .ok_or("AVI conversion working set overflow")?;
        admit(crate::footage::DecodeBudgetProgress {
            width: standard.width,
            height: standard.height,
            frame_count: standard.frames.len(),
            is_native_yuv: false,
            audio_bytes,
            live_bytes,
        })?;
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
    let mut budget = ParseBudget::system();
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let audio = read_matroska_audio_tracks(path, &mut budget)?;
    let Some(video) = header.tracks.iter().find(|t| t.kind == 1) else {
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
    let timeline = matroska_timeline(&mut file, &header, video, &mut budget, |_| Ok(()))?;
    let bytes = picture_bytes(video.width, video.height, 8)?;
    budget.claim(bytes.checked_mul(timeline.frames.len()).ok_or("Matroska clip size overflow")?)?;
    budget.claim_items::<crate::footage::PrecisionFrame>(timeline.frames.len())?;

    let container_color = video.color;
    let fallback_color = container_color.unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    let (width, height, bit_depth, chroma, has_alpha, color, mut frames) = match video.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let video_samples = matroska_samples(&mut file, &timeline, &mut budget.clone())?;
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
            let mut out = Vec::with_capacity(timeline.frames.len());
            let mut dims = None;
            for &(start, len, _) in &timeline.frames {
                let packet = MediaSpan { start, end: start + len as u64 }.read(&mut file, &budget)?;
                let f = dec.decode_avcc_sample(&packet)?;
                if dims.is_some_and(|prev| prev != (f.width, f.height)) {
                    return Err("Matroska picture dimensions change".into());
                }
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
        "V_VP8" => {
            let mut out = Vec::with_capacity(timeline.frames.len());
            let mut dims = None;
            for &(start, len, _) in &timeline.frames {
                let packet = MediaSpan { start, end: start + len as u64 }.read(&mut file, &budget)?;
                let (fw, fh, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(&packet)?;
                if dims.is_some_and(|prev| prev != (fw, fh)) {
                    return Err("Matroska picture dimensions change".into());
                }
                dims = Some((fw, fh));
                out.push(crate::footage::PrecisionFrame::Yuv(
                    disc_library::time_remap::YuvPicture::from_yuv420p8(
                        fw,
                        fh,
                        fallback_color,
                        &y,
                        &u,
                        &v,
                    )
                    .map_err(|e| e.to_string())?,
                ));
            }
            let (w, h) = dims.ok_or("Matroska VP8 contains no pictures")?;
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
            use disc_library::time_remap::ChromaSubsampling;
            use crate::footage::PrecisionFrame;
            let fourcc = video.fourcc();
            let (bits, chroma, alpha) = match &fourcc {
                b"b64a" => (16, ChromaSubsampling::Yuv444, true),
                b"v210" => (10, ChromaSubsampling::Yuv422, false),
                other => (16, crate::footage::yuv16_chroma_for_fourcc(other)
                    .ok_or("Unsupported Matroska uncompressed FourCC")?, false),
            };
            let mut out = Vec::with_capacity(timeline.frames.len());
            for &(start, len, _) in &timeline.frames {
                let packet = MediaSpan { start, end: start + len as u64 }.read(&mut file, &budget)?;
                out.push(match &fourcc {
                    b"b64a" => PrecisionFrame::Rgb16(crate::footage::unpack_b64a(&packet, video.width, video.height)?),
                    b"v210" => PrecisionFrame::Yuv(crate::footage::unpack_v210(&packet, video.width, video.height, fallback_color)?),
                    _ => PrecisionFrame::Yuv(crate::footage::unpack_yuv16(&packet, video.width, video.height, chroma, fallback_color)?),
                });
            }
            (video.width, video.height, bits, chroma, alpha, fallback_color, out)
        }
        other => return Err(format!("Unsupported Matroska video codec {other}")),
    };
    if frames.is_empty() {
        return Err("Matroska contains no decodable pictures".into());
    }
    let fps = timeline.fps;
    display_order(&mut frames, &timeline.order, &mut budget)?;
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
    pub(crate) color_explicit: bool,
    pub(crate) codec: String,
    pub(crate) private: Vec<u8>,
    pub(crate) fourcc: [u8; 4],
    /// Decode-ordered `(file_offset, byte_len, is_keyframe)` entries.
    pub(crate) frames: Vec<(u64, usize, bool)>,
    pub(crate) video_display_to_decode: Vec<usize>,
    /// Presentation starts followed by the final end, relative to the first picture.
    pub(crate) video_presentation_ns: Vec<u64>,
    pub(crate) audio_tracks: usize,
    pub(crate) audio_track_estimated_bytes: Vec<u64>,
    pub(crate) audio_track_compressed_bytes: Vec<u64>,
    pub(crate) audio_track_decode_peak_bytes: Vec<u64>,
    pub(crate) estimated_audio_bytes: u64,
}

/// Header-only Matroska indexer: reads only EBML `Info`, `Tracks`, and block
/// headers via `File` seeking without decoding pixels or buffering compressed
/// video frames in RAM.
pub(crate) fn probe_matroska_precision_index(path: &Path) -> Result<MkvPrecisionIndex, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let header = scan_matroska_header_and_clusters(&mut file, &mut budget)?;
    let tracks = &header.tracks;
    let video = tracks.iter().find(|t| t.kind == 1).ok_or("Matroska has no video track")?;
    budget.check(picture_bytes(video.width, video.height, 8)?)?;
    budget.claim_items::<[u64; 6]>(tracks.len())?;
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

    let timeline = matroska_timeline(&mut file, &header, video, &mut budget, |packet| {
        if let Some(ai) = audio_tracks_meta.iter().position(|track| track.number == packet.track) {
            let bytes = packet.span.len()? as u64;
            audio_compressed_bytes[ai] = audio_compressed_bytes[ai].checked_add(bytes)
                .ok_or("Matroska audio size overflow")?;
            audio_max_block_bytes[ai] = audio_max_block_bytes[ai].max(bytes);
        }
        Ok(())
    })?;
    let fps = timeline.fps;
    let video_presentation_ns = timeline.times;
    let video_display_to_decode = timeline.order;
    let fallback_color = video
        .color
        .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    let fourcc = video.fourcc();
    let (bit_depth, chroma, has_alpha, color, color_explicit) = match video.codec.as_str() {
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
                video.color.is_some() || sps_col.is_some(),
            )
        }
        "V_MPEG4/ISO/AVC" | "V_VP8" => (
            8u8,
            disc_library::time_remap::ChromaSubsampling::Yuv420,
            false,
            fallback_color,
            video.color.is_some(),
        ),
        "V_QUICKTIME" => {
            // The QuickTime ImageDescription carries the ProRes fourcc behind
            // the atom size and type.
            let code = video
                .private
                .get(4..8)
                .and_then(|v| <[u8; 4]>::try_from(v).ok())
                .unwrap_or(fourcc);
            match disc_library::mezzanine_codecs::ProResProfile::from_fourcc(&code) {
                Some(profile) => (
                    profile.bit_depth(),
                    if profile.is_444() {
                        disc_library::time_remap::ChromaSubsampling::Yuv444
                    } else {
                        disc_library::time_remap::ChromaSubsampling::Yuv422
                    },
                    profile.is_444(),
                    fallback_color,
                    video.color.is_some(),
                ),
                None => {
                    return Err(format!(
                        "Unsupported Matroska ProRes FourCC {}",
                        String::from_utf8_lossy(&code)
                    ));
                }
            }
        }
        "V_UNCOMPRESSED" => match &fourcc {
            b"b64a" => (
                16u8,
                disc_library::time_remap::ChromaSubsampling::Yuv444,
                true,
                fallback_color,
                video.color.is_some(),
            ),
            b"v210" => (
                10u8,
                disc_library::time_remap::ChromaSubsampling::Yuv422,
                false,
                fallback_color,
                video.color.is_some(),
            ),
            other if crate::footage::yuv16_chroma_for_fourcc(other).is_some() => (
                16u8,
                crate::footage::yuv16_chroma_for_fourcc(other).unwrap(),
                false,
                fallback_color,
                video.color.is_some(),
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

    let duration_secs = video_presentation_ns.last().copied().unwrap_or(0) as f64 / 1_000_000_000.0;
    let mut audio_track_estimated_bytes = Vec::with_capacity(audio_tracks_meta.len());
    let mut audio_track_decode_peak_bytes = Vec::with_capacity(audio_tracks_meta.len());
    for (ai, t) in audio_tracks_meta.iter().enumerate() {
        let sr = u64::from(t.rate.max(48_000));
        let ch = t.channels.max(1) as u64;
        let est_pcm = ((duration_secs * sr as f64).ceil() as u64).saturating_mul(ch).saturating_mul(4);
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
    let estimated_audio_bytes: u64 = audio_track_estimated_bytes.iter().copied().fold(0, u64::saturating_add);

    budget.claim(video.private.len())?;
    budget.claim(video.codec.len())?;
    Ok(MkvPrecisionIndex {
        width: video.width,
        height: video.height,
        fps,
        bit_depth,
        chroma,
        has_alpha,
        color,
        color_explicit,
        codec: video.codec.clone(),
        private: video.private.clone(),
        fourcc,
        frames: timeline.frames,
        video_display_to_decode,
        video_presentation_ns,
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
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut budget = ParseBudget::system();
    let (streams, movie) = scan_avi_headers_streaming(&mut file, &mut budget)?;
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
    let expected = avi_picture_size(video, width, height)?;
    budget.check(picture_bytes(width, height, 8)?)?;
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
            budget.claim(config.len())?;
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

    let movie = movie.ok_or("AVI has no movie data")?;
    let mut frames = Vec::new();
    budget.claim_items::<[u64; 5]>(streams.len())?;
    let mut audio_stream_bytes = vec![0u64; streams.len()];
    let mut audio_stream_max_chunk = vec![0u64; streams.len()];
    avi_movie(&mut file, movie, |_, tag, span| {
        let size = span.len()? as u64;
        let idx_opt = std::str::from_utf8(&tag[..2])
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if idx_opt == Some(video_index) && (&tag[2..] == b"db" || &tag[2..] == b"dc") {
            let picture = picture_span(span, expected, &budget)?;
            budget.push(&mut frames, (picture.start, picture.len()?))?;
        } else if &tag[2..] == b"wb" {
            if let Some(si) = idx_opt {
                if si < audio_stream_bytes.len() {
                    audio_stream_bytes[si] = audio_stream_bytes[si].saturating_add(size);
                    audio_stream_max_chunk[si] = audio_stream_max_chunk[si].max(size);
                }
            }
        }
        Ok(())
    })?;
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
    let estimated_audio_bytes: u64 = audio_track_estimated_bytes.iter().copied().fold(0, u64::saturating_add);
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
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let le = v.to_le_bytes();
                    buf.extend_from_slice(&le[..3]);
                }
            } else {
                for &s in chunk {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16;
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
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let le = v.to_le_bytes();
                    buf.extend_from_slice(&le[..3]);
                }
            } else {
                for &s in &chunk_f32 {
                    let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16;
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

    fn media_path(name: &str) -> std::path::PathBuf {
        let root = Path::new("bloat/tmp");
        std::fs::create_dir_all(root).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        root.join(format!("{}-{stamp}-{name}", std::process::id()))
    }

    fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
        assert!(body.len() < 0x3fff);
        let size = (0x4000 | body.len() as u16).to_be_bytes();
        [id, &size, body].concat()
    }

    fn raw_matroska(clusters: &[u8]) -> Vec<u8> {
        let geometry = [
            element(&[0xB0], &[1]),
            element(&[0xBA], &[1]),
            element(&[0x2E, 0xB5, 0x24], b"b64a"),
        ].concat();
        let track = [
            element(&[0xD7], &[1]),
            element(&[0x83], &[1]),
            element(&[0x86], b"V_UNCOMPRESSED"),
            element(&[0x23, 0xE3, 0x83], &41_666_666u32.to_be_bytes()),
            element(&[0xE0], &geometry),
        ].concat();
        let mut data = vec![0x18, 0x53, 0x80, 0x67, 0xff];
        data.extend(element(&[0x15, 0x49, 0xA9, 0x66], &element(&[0x2A, 0xD7, 0xB1], &[1])));
        data.extend(element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track)));
        data.extend_from_slice(clusters);
        data
    }

    #[test]
    fn matroska_stream_skips_payloads_and_rewinds_when_tracks_follow_clusters() {
        // More cluster descriptors than the whole header budget could hold.
        let mut data = vec![0x18, 0x53, 0x80, 0x67, 0xff];
        for i in 0..512u64 {
            let mut body = element(&[0xe7], &(i * 41_666_666).to_be_bytes());
            let mut block = vec![0x81, 0, 0, 0x80];
            block.extend([i as u8; 8]);
            body.extend(element(&[0xa3], &block));
            data.extend(element(&[0x1f, 0x43, 0xb6, 0x75], &body));
        }
        data.extend_from_slice(&raw_matroska(&[])[5..]);
        let path = media_path("late-tracks.mkv");
        std::fs::write(&path, data).unwrap();
        let mut file = File::open(&path).unwrap();
        let mut budget = ParseBudget::new(2048);
        let header = scan_matroska_header_and_clusters(&mut file, &mut budget).unwrap();
        let mut count = 0;
        matroska_packets(&mut file, &header, |_, _| {
            count += 1;
            Ok(())
        }).unwrap();
        assert_eq!(count, 512);

        let mut stream = matroska_stream::Stream::open(&path, false).unwrap();
        let timing = stream.timing(true).unwrap();
        assert_eq!((timing.pictures, timing.largest), (512, 8));
        for i in 0..512 {
            let packet = stream.next_video().unwrap().unwrap();
            assert_eq!(stream.read(packet).unwrap(), &[i as u8; 8]);
        }
        assert!(stream.next_video().unwrap().is_none());
    }

    #[test]
    fn matroska_preserves_decode_order_references_and_exact_lace_end() {
        // Unknown-length clusters, a dependent picture and an odd duration.
        // The final displayed picture is the second packet in decode order.
        let mut clusters = Vec::new();
        for (pts, duration, values, reference) in [
            (50_000_000u32, 75_000_001u32, &[100u8, 200][..], false),
            (0, 50_000_000, &[30][..], true),
        ] {
            let mut block = if values.len() > 1 {
                vec![0x81, 0, 0, 4, 1]
            } else {
                vec![0x81, 0, 0, 0]
            };
            for &v in values {
                block.extend([255, 255, v, v, 0, 0, 0, 0]);
            }
            let mut group = element(&[0xA1], &block);
            group.extend(element(&[0x9B], &duration.to_be_bytes()));
            if reference {
                group.extend(element(&[0xFB], &50_000_000i32.to_be_bytes()));
            }
            clusters.extend([0x1f, 0x43, 0xb6, 0x75, 0xff]);
            clusters.extend(element(&[0xE7], &pts.to_be_bytes()));
            clusters.extend(element(&[0xA0], &group));
        }
        let path = media_path("lace.mkv");
        std::fs::write(&path, raw_matroska(&clusters)).unwrap();
        let index = probe_matroska_precision_index(&path).unwrap();
        assert_eq!(index.video_display_to_decode, [2, 0, 1]);
        assert_eq!(index.video_presentation_ns, [0, 50_000_000, 87_500_000, 125_000_001]);
        assert_eq!(index.fps, (24, 1));
        assert_eq!(index.frames.iter().map(|entry| entry.2).collect::<Vec<_>>(), [true, false, false]);
        let mut file = File::open(&path).unwrap();
        for (&(start, len, _), level) in index.frames.iter().zip([100u8, 200, 30]) {
            assert_eq!(len, 8);
            let span = MediaSpan { start, end: start + len as u64 };
            assert_eq!(span.prefix::<8>(&mut file).unwrap()[2], level);
        }
        let clip = read_matroska(&path).unwrap();
        assert_eq!(clip.fps, (24, 1));
        assert_eq!(clip.frames.iter().map(|v| v[0]).collect::<Vec<_>>(), [30, 100, 200]);
        let exact = read_matroska_precision(&path).unwrap();
        assert_eq!(exact.fps, clip.fps);
        assert_eq!(exact.frames.len(), clip.frames.len());
    }

    #[test]
    fn matroska_rejects_truncated_and_out_of_parent_elements_without_allocating_payloads() {
        for bad in [
            vec![0xA3, 0x81, 0x40], // track VINT crosses the block boundary
            vec![0xA3, 0x01, 255, 255, 255, 255, 255, 255, 254],
            vec![0xA3, 0xFF], // a leaf cannot have unknown size
            vec![0xA0, 0x82, 0xA1, 0xFE],
            vec![0xA3, 0x86, 0x81, 0, 0, 2, 1, 255],
            vec![0xA3, 0x86, 0x81, 0, 0, 6, 1, 0xFE],
        ] {
            let path = media_path("malformed.mkv");
            let cluster = element(&[0x1F, 0x43, 0xB6, 0x75], &bad);
            std::fs::write(&path, raw_matroska(&cluster)).unwrap();
            assert!(probe_matroska_precision_index(&path).is_err());
            assert!(read_matroska_picture_only(&path).is_err());
            assert!(read_matroska_precision(&path).is_err());
        }
        assert_eq!(matroska_rate(48, 2_000_000_000).unwrap(), (24, 1));
        assert_eq!(matroska_rate(12, 500_000_000).unwrap(), (24, 1));
        assert_eq!(matroska_rate(300, 10_010_000_000).unwrap(), (30_000, 1001));
    }

    #[test]
    fn matroska_alac_obeys_packet_and_resident_budgets() {
        use disc_library::audio_codecs::alac::AlacStreamEncoder;
        let mut encoder = AlacStreamEncoder::new(48_000, 1).unwrap();
        let samples = vec![0.75; 1024];
        encoder.push_f32(&samples).unwrap();
        let (packet, _) = encoder.finish().unwrap().unwrap();
        let write_track = |cookie: &[u8]| {
            let track = [
                element(&[0xD7], &[2]), element(&[0x83], &[2]),
                element(&[0x86], b"A_ALAC"), element(&[0x63, 0xA2], cookie),
            ].concat();
            let mut bytes = vec![0x18, 0x53, 0x80, 0x67, 0xff];
            bytes.extend(element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track)));
            let block = [&[0x82, 0, 0, 0][..], &packet].concat();
            bytes.extend(element(&[0x1F, 0x43, 0xB6, 0x75], &element(&[0xA3], &block)));
            let path = media_path("lossless.mkv");
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let mut cookie = encoder.magic_cookie();
        let path = write_track(&cookie);
        let tight = read_matroska_audio_track(&path, 0, Some(4096)).unwrap_err();
        assert!(tight.contains("memory budget"), "{tight}");
        let (decoded, bytes, peak) = read_matroska_audio_track(&path, 0, None).unwrap();
        assert_eq!(decoded.samples, samples);
        assert_eq!(bytes, packet.len() as u64);
        assert!(peak >= bytes + 2 * samples.len() as u64 * 4);
        cookie[12..16].copy_from_slice(&1u32.to_be_bytes());
        let malformed = write_track(&cookie);
        let error = read_matroska_audio_track(&malformed, 0, None).unwrap_err();
        assert!(error.contains("maximum frame size"), "{error}");
    }

    #[test]
    fn avi_bounds_each_record_and_roundtrips_signed_pcm() {
        let path = media_path("pcm.avi");
        let samples = vec![-1.0, -0.75, 0.0, 0.75, 8_388_607.0 / 8_388_608.0];
        let sound = Soundtrack::new(48_000, 1, samples.clone());
        write_avi(&path, 1, 1, (24, 1), AviVideoCodec::Rgb24,
            &[vec![1, 2, 3, 0]], &[(&sound, 24)]).unwrap();
        let clip = read_avi(&path).unwrap();
        assert_eq!(clip.audio[0].samples, samples);
        assert_eq!(clip.audio[0].source_pcm_bits, Some(24));
        let index = probe_avi_precision_index(&path).unwrap().unwrap();
        let mut data = std::fs::read(&path).unwrap();
        let start = index.frames[0].0 as usize;
        data[start-4..start].copy_from_slice(&u32::MAX.to_le_bytes());
        let malformed = media_path("overrun.avi");
        std::fs::write(&malformed, data).unwrap();
        assert!(probe_avi_precision_index(&malformed).is_err());
        assert!(read_avi(&malformed).is_err());
        assert!(read_avi_audio_track(&malformed, 0, None).is_err());
        assert_eq!(read_avi_audio_track(&path, 0, None).unwrap().0.samples, samples);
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
    fn decodes_streaming_avi_bgra_alpha_video_and_rejects_overruns() {
        let mut vh = vec![0; 56];
        vh[..4].copy_from_slice(b"vids");
        vh[4..8].copy_from_slice(b"DIB ");
        vh[20..24].copy_from_slice(&1u32.to_le_bytes());
        vh[24..28].copy_from_slice(&30u32.to_le_bytes());
        let mut bitmap = vec![0; 40];
        bitmap[..4].copy_from_slice(&40u32.to_le_bytes());
        bitmap[4..8].copy_from_slice(&2u32.to_le_bytes());
        bitmap[8..12].copy_from_slice(&2u32.to_le_bytes()); // bottom-up 2x2
        bitmap[12..14].copy_from_slice(&1u16.to_le_bytes());
        bitmap[14..16].copy_from_slice(&32u16.to_le_bytes());
        let headers = list(
            b"strl",
            &[chunk(b"strh", &vh), chunk(b"strf", &bitmap)].concat(),
        );
        let mut body = list(b"hdrl", &headers);
        // Bottom row first (y=1): (B=10, G=20, R=30, A=64), (B=40, G=50, R=60, A=128)
        // Top row second (y=0):   (B=70, G=80, R=90, A=192), (B=100, G=110, R=120, A=255)
        let frame0: [u8; 16] = [
            10, 20, 30, 64, 40, 50, 60, 128,
            70, 80, 90, 192, 100, 110, 120, 255,
        ];
        // Second frame includes trailing container padding bytes that must be ignored.
        let mut frame1 = vec![
            1, 2, 3, 0, 4, 5, 6, 99,
            7, 8, 9, 200, 10, 11, 12, 250,
        ];
        frame1.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let movi_payload = [
            list(b"rec ", &chunk(b"00db", &frame0)),
            chunk(b"00dc", &frame1),
        ]
        .concat();
        body.extend(list(b"movi", &movi_payload));
        let mut file = b"RIFF".to_vec();
        file.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        file.extend_from_slice(b"AVI ");
        file.extend(body);

        let path = media_path("stinger-alpha.avi");
        std::fs::write(&path, &file).expect("write bgra fixture");

        let alpha = alpha_video(&path).expect("decode straight-alpha BGRA AVI");
        assert_eq!((alpha.width, alpha.height, alpha.fps), (2, 2, (30, 1)));
        assert_eq!(alpha.frames.len(), 2);
        // Top row (y=0) then bottom row (y=1), converted from BGRA to RGBA.
        assert_eq!(
            alpha.frames[0],
            vec![
                90, 80, 70, 192, 120, 110, 100, 255,
                30, 20, 10, 64, 60, 50, 40, 128,
            ]
        );
        assert_eq!(
            alpha.frames[1],
            vec![
                9, 8, 7, 200, 12, 11, 10, 250,
                3, 2, 1, 0, 6, 5, 4, 99,
            ]
        );

        // Ordinary RGB footage import still reads the same 32-bit AVI cleanly.
        let rgb_clip = read_avi(&path).expect("read_avi on 32-bit BGRA");
        assert_eq!(rgb_clip.frames.len(), 2);
        assert_eq!(rgb_clip.frames[0][..6], [90, 80, 70, 120, 110, 100]);

        // Overrunning chunk header is rejected without allocating the claimed size.
        let mut bad = file.clone();
        let pos = bad.windows(4).position(|w| w == b"00dc").expect("00dc chunk");
        bad[pos + 4..pos + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        let bad_path = media_path("stinger-overrun.avi");
        std::fs::write(&bad_path, &bad).expect("write overrun fixture");
        assert!(alpha_video(&bad_path).is_err());

        // 24-bit RGB AVI is rejected by alpha_video.
        let rgb24_path = media_path("stinger-rgb24.avi");
        write_avi(
            &rgb24_path,
            2,
            2,
            (24, 1),
            AviVideoCodec::Rgb24,
            &[vec![0; 16]],
            &[],
        )
        .expect("write rgb24 avi");
        assert!(alpha_video(&rgb24_path).is_err());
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

    #[test]
    fn matroska_precision_index_preserves_explicit_bt709_colour_flag() {
        let build_mkv = |colour_children: Option<&[u8]>| -> Vec<u8> {
            let mut geometry = [
                element(&[0xB0], &[1]),
                element(&[0xBA], &[1]),
                element(&[0x2E, 0xB5, 0x24], b"b64a"),
            ]
            .concat();
            if let Some(children) = colour_children {
                geometry.extend(element(&[0x55, 0xB0], children));
            }
            let track = [
                element(&[0xD7], &[1]),
                element(&[0x83], &[1]),
                element(&[0x86], b"V_UNCOMPRESSED"),
                element(&[0x23, 0xE3, 0x83], &41_666_666u32.to_be_bytes()),
                element(&[0xE0], &geometry),
            ]
            .concat();
            let block = [
                0x81, 0x00, 0x00, 0x80,
                0xFF, 0xFF, 0x40, 0x00, 0x80, 0x00, 0xC0, 0x00,
            ];
            let cluster_body = [element(&[0xE7], &[0]), element(&[0xA3], &block)].concat();
            let mut data = element(&[0x1A, 0x45, 0xDF, 0xA3], &element(&[0x42, 0x82], b"matroska"));
            let segment_body = [
                element(&[0x15, 0x49, 0xA9, 0x66], &element(&[0x2A, 0xD7, 0xB1], &[1])),
                element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track)),
                element(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body),
            ]
            .concat();
            data.extend(element(&[0x18, 0x53, 0x80, 0x67], &segment_body));
            data
        };

        // 1. Explicit BT.709 Matroska Colour tags must set color_explicit = true.
        let bt709_colour = [
            element(&[0x55, 0xB1], &[1]), // MatrixCoefficients = BT.709
            element(&[0x55, 0xB2], &[16]),
            element(&[0x55, 0xB9], &[1]), // Range = broadcast/limited
            element(&[0x55, 0xBA], &[1]), // TransferCharacteristics = BT.709
            element(&[0x55, 0xBB], &[1]), // Primaries = BT.709
        ]
        .concat();
        let explicit_path = media_path("explicit-bt709.mkv");
        std::fs::write(&explicit_path, build_mkv(Some(&bt709_colour))).unwrap();
        let explicit_idx = probe_matroska_precision_index(&explicit_path).unwrap();
        assert_eq!(explicit_idx.color, disc_library::time_remap::ColorMetadata::bt709());
        assert!(explicit_idx.color_explicit, "explicit BT.709 Matroska tags must be preserved");
        let explicit_header = crate::footage::probe_precision_header(&explicit_path).unwrap();
        assert_eq!(explicit_header.color, disc_library::time_remap::ColorMetadata::bt709());
        assert!(explicit_header.color_explicit, "probe_precision_header must preserve explicit BT.709");
        let explicit_reader = crate::footage::PrecisionVideoReader::open(&explicit_path, 2).unwrap();
        assert!(explicit_reader.header().color_explicit, "PrecisionVideoReader must preserve explicit BT.709");

        // 2. Absent Colour element must keep color_explicit = false.
        let untagged_path = media_path("untagged.mkv");
        std::fs::write(&untagged_path, build_mkv(None)).unwrap();
        let untagged_idx = probe_matroska_precision_index(&untagged_path).unwrap();
        assert_eq!(untagged_idx.color, disc_library::time_remap::ColorMetadata::bt709());
        assert!(!untagged_idx.color_explicit, "untagged Matroska must keep color_explicit = false");
        let untagged_header = crate::footage::probe_precision_header(&untagged_path).unwrap();
        assert!(!untagged_header.color_explicit);
        let untagged_reader = crate::footage::PrecisionVideoReader::open(&untagged_path, 2).unwrap();
        assert!(!untagged_reader.header().color_explicit);

        // 3. Colour element carrying only BitsPerChannel (no primaries/transfer/matrix/range)
        //    must still treat colourimetry as absent (color_explicit = false).
        let bits_only_colour = element(&[0x55, 0xB2], &[16]);
        let bits_only_path = media_path("bits-only.mkv");
        std::fs::write(&bits_only_path, build_mkv(Some(&bits_only_colour))).unwrap();
        let bits_only_idx = probe_matroska_precision_index(&bits_only_path).unwrap();
        assert!(!bits_only_idx.color_explicit, "BitsPerChannel alone is not an explicit colour tag");
    }
}
