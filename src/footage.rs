//! Shared decoded picture and sound boundary for studio media operations.
use crate::audio_mastering::{Soundtrack, WaveFormat};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3, color,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    mpeg2::Mpeg2Reader,
    ps::{EsKind, PsDemuxer},
    source::{self, SourceKind},
    types::MediaTags,
};
use std::path::Path;
use crate::media_pipeline::transport;

fn active_topology() -> ComputeTopology {
    crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled())
}

#[derive(Debug, Clone)]
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
    pub audio: Vec<Soundtrack>,
}

/// Decoded video clip carrying straight-alpha RGBA8 frames (`width * height * 4`
/// bytes per frame) alongside its soundtrack tracks.
#[derive(Debug, Clone)]
pub(crate) struct RgbaClip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
    pub audio: Vec<Soundtrack>,
}

/// Decoded high-precision picture preserved across container I/O without 8-bit
/// RGB24 truncation.
#[derive(Debug, Clone)]
pub enum PrecisionFrame {
    Yuv(disc_library::time_remap::YuvPicture),
    Rgb16(disc_library::time_remap::Picture),
}

/// Decoded studio clip preserving bit depth (8/10/12/16-bit), chroma subsampling
/// (4:2:0 / 4:2:2 / 4:4:4), alpha, and colourimetry alongside all audio tracks.
#[derive(Debug, Clone)]
pub struct PrecisionClip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub bit_depth: u8,
    pub chroma: disc_library::time_remap::ChromaSubsampling,
    pub has_alpha: bool,
    pub color: disc_library::time_remap::ColorMetadata,
    pub frames: Vec<PrecisionFrame>,
    pub audio: Vec<Soundtrack>,
}

/// Pack a 10-bit 4:2:2 planar YCbCr picture into QuickTime `v210`
/// (6 pixels per four 32-bit little-endian words, 128-byte row stride).
pub fn pack_v210(frame: &disc_library::time_remap::YuvPicture) -> Result<Vec<u8>, String> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    if w == 0 || h == 0 || w % 2 != 0 {
        return Err("v210 requires nonzero even width and nonzero height".into());
    }
    let converted;
    let src = if frame.bit_depth() == 10
        && frame.chroma() == disc_library::time_remap::ChromaSubsampling::Yuv422
    {
        frame
    } else {
        converted = frame.convert(10, disc_library::time_remap::ChromaSubsampling::Yuv422);
        &converted
    };
    let cw = w / 2;
    let row_bytes = w.div_ceil(48) * 128;
    let groups = w.div_ceil(6);
    let mut out = vec![0u8; row_bytes * h];
    let y_all = src.y();
    let cb_all = src.cb();
    let cr_all = src.cr();
    for row in 0..h {
        let y_row = &y_all[row * w..(row + 1) * w];
        let cb_row = &cb_all[row * cw..(row + 1) * cw];
        let cr_row = &cr_all[row * cw..(row + 1) * cw];
        let dst = &mut out[row * row_bytes..(row + 1) * row_bytes];
        for g in 0..groups {
            let x = g * 6;
            let cx = g * 3;
            let y_at = |i: usize| u32::from(y_row[i.min(w - 1)] & 0x3FF);
            let cb_at = |i: usize| u32::from(cb_row[i.min(cw - 1)] & 0x3FF);
            let cr_at = |i: usize| u32::from(cr_row[i.min(cw - 1)] & 0x3FF);
            let w0 = cb_at(cx) | (y_at(x) << 10) | (cr_at(cx) << 20);
            let w1 = y_at(x + 1) | (cb_at(cx + 1) << 10) | (y_at(x + 2) << 20);
            let w2 = cr_at(cx + 1) | (y_at(x + 3) << 10) | (cb_at(cx + 2) << 20);
            let w3 = y_at(x + 4) | (cr_at(cx + 2) << 10) | (y_at(x + 5) << 20);
            let off = g * 16;
            dst[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            dst[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            dst[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            dst[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());
        }
    }
    Ok(out)
}

/// Unpack a `v210` 10-bit 4:2:2 picture frame into a 10-bit planar `YuvPicture`.
pub fn unpack_v210(
    data: &[u8],
    width: usize,
    height: usize,
    color: disc_library::time_remap::ColorMetadata,
) -> Result<disc_library::time_remap::YuvPicture, String> {
    if width == 0 || height == 0 || width % 2 != 0 {
        return Err("v210 requires nonzero even width and nonzero height".into());
    }
    let row_bytes = width.div_ceil(48) * 128;
    let needed = row_bytes
        .checked_mul(height)
        .ok_or("v210 frame size overflow")?;
    if data.len() < needed {
        return Err(format!(
            "Truncated v210 frame ({} bytes, expected at least {needed})",
            data.len()
        ));
    }
    let cw = width / 2;
    let mut y = vec![0u16; width * height];
    let mut cb = vec![512u16; cw * height];
    let mut cr = vec![512u16; cw * height];
    let groups = width.div_ceil(6);
    for row in 0..height {
        let src = &data[row * row_bytes..(row + 1) * row_bytes];
        let y_row = &mut y[row * width..(row + 1) * width];
        let cb_row = &mut cb[row * cw..(row + 1) * cw];
        let cr_row = &mut cr[row * cw..(row + 1) * cw];
        for g in 0..groups {
            let off = g * 16;
            let w0 = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            let w1 = u32::from_le_bytes([src[off + 4], src[off + 5], src[off + 6], src[off + 7]]);
            let w2 = u32::from_le_bytes([src[off + 8], src[off + 9], src[off + 10], src[off + 11]]);
            let w3 = u32::from_le_bytes([src[off + 12], src[off + 13], src[off + 14], src[off + 15]]);
            let x = g * 6;
            let cx = g * 3;
            if x < width {
                y_row[x] = ((w0 >> 10) & 0x3FF) as u16;
            }
            if x + 1 < width {
                y_row[x + 1] = (w1 & 0x3FF) as u16;
            }
            if x + 2 < width {
                y_row[x + 2] = ((w1 >> 20) & 0x3FF) as u16;
            }
            if x + 3 < width {
                y_row[x + 3] = ((w2 >> 10) & 0x3FF) as u16;
            }
            if x + 4 < width {
                y_row[x + 4] = (w3 & 0x3FF) as u16;
            }
            if x + 5 < width {
                y_row[x + 5] = ((w3 >> 20) & 0x3FF) as u16;
            }
            if cx < cw {
                cb_row[cx] = (w0 & 0x3FF) as u16;
                cr_row[cx] = ((w0 >> 20) & 0x3FF) as u16;
            }
            if cx + 1 < cw {
                cb_row[cx + 1] = ((w1 >> 10) & 0x3FF) as u16;
                cr_row[cx + 1] = (w2 & 0x3FF) as u16;
            }
            if cx + 2 < cw {
                cb_row[cx + 2] = ((w2 >> 20) & 0x3FF) as u16;
                cr_row[cx + 2] = ((w3 >> 10) & 0x3FF) as u16;
            }
        }
    }
    disc_library::time_remap::YuvPicture::new(
        width as u32,
        height as u32,
        10,
        disc_library::time_remap::ChromaSubsampling::Yuv422,
        color,
        y,
        cb,
        cr,
        None,
    )
    .map_err(|e| e.to_string())
}

/// Pack a 16-bit RGB(+Alpha) picture into QuickTime `b64a` (16-bit big-endian ARGB).
pub fn pack_b64a(picture: &disc_library::time_remap::Picture) -> Vec<u8> {
    let w = picture.width() as usize;
    let h = picture.height() as usize;
    let mut out = Vec::with_capacity(w * h * 8);
    for y in 0..h {
        for x in 0..w {
            let a = picture.alpha_at(x as u32, y as u32).unwrap_or(65535);
            let rgb = picture.rgb_at(x, y);
            out.extend_from_slice(&a.to_be_bytes());
            out.extend_from_slice(&rgb[0].to_be_bytes());
            out.extend_from_slice(&rgb[1].to_be_bytes());
            out.extend_from_slice(&rgb[2].to_be_bytes());
        }
    }
    out
}

/// Unpack a QuickTime `b64a` (16-bit big-endian ARGB) frame into a 16-bit `Picture` with alpha.
pub fn unpack_b64a(
    data: &[u8],
    width: usize,
    height: usize,
) -> Result<disc_library::time_remap::Picture, String> {
    let pixels_count = width
        .checked_mul(height)
        .ok_or("b64a frame dimensions overflow")?;
    let expected = pixels_count
        .checked_mul(8)
        .ok_or("b64a frame byte size overflow")?;
    if data.len() < expected {
        return Err(format!(
            "Truncated b64a frame ({} bytes, expected {expected})",
            data.len()
        ));
    }
    let mut rgb = Vec::with_capacity(pixels_count);
    let mut alpha = Vec::with_capacity(pixels_count);
    for px in data[..expected].chunks_exact(8) {
        alpha.push(u16::from_be_bytes([px[0], px[1]]));
        rgb.push(disc_library::time_remap::Colour::new(
            u16::from_be_bytes([px[2], px[3]]),
            u16::from_be_bytes([px[4], px[5]]),
            u16::from_be_bytes([px[6], px[7]]),
        ));
    }
    disc_library::time_remap::Picture::with_alpha(width as u32, height as u32, rgb, Some(alpha))
        .map_err(|e| e.to_string())
}

/// The four-character code of a codec name, when it names one.
fn codec_fourcc(codec: &str) -> Option<[u8; 4]> {
    let bytes = codec.as_bytes();
    if bytes.len() != 4 {
        return None;
    }
    Some([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Decode a ProRes frame into a 16-bit `Picture`. A profile that carries an
/// alpha plane keeps it; a profile without one stays opaque.
fn decode_prores_rgba16(
    data: &[u8],
    width: usize,
    height: usize,
    color: Option<&mut disc_library::time_remap::ColorMetadata>,
) -> Result<disc_library::time_remap::Picture, String> {
    let decoded = disc_library::mezzanine_codecs::decode_prores_frame_within_budget(
        data,
        data.len(),
    )?;
    if let Some(color) = color {
        color.primaries = u16::from(decoded.primaries);
        color.transfer_characteristics = u16::from(decoded.transfer);
        color.matrix_coefficients = u16::from(decoded.matrix);
        color.full_range = decoded.full_range;
    }
    if decoded.width as usize != width || decoded.height as usize != height {
        return Err(format!(
            "ProRes frame is {}x{} but the track is {width}x{height}",
            decoded.width, decoded.height
        ));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("ProRes frame size overflow")?;
    if decoded.rgba16.len() < pixels.saturating_mul(4) {
        return Err("Truncated ProRes frame".into());
    }
    let mut rgb = Vec::with_capacity(pixels);
    let mut alpha = Vec::with_capacity(pixels);
    for index in 0..pixels {
        let base = index * 4;
        rgb.push(disc_library::time_remap::Colour::new(
            decoded.rgba16[base],
            decoded.rgba16[base + 1],
            decoded.rgba16[base + 2],
        ));
        alpha.push(decoded.rgba16[base + 3]);
    }
    let plane = if decoded.has_alpha { Some(alpha) } else { None };
    disc_library::time_remap::Picture::with_alpha(width as u32, height as u32, rgb, plane)
        .map_err(|e| e.to_string())
}

pub use disc_library::planar_video::{pack_yuv16, unpack_yuv16, yuv16_chroma_for_fourcc, yuv16_fourcc};

pub(crate) fn pcm_from_ac3(bytes: &[u8]) -> Result<Soundtrack, String> {
    let pcm = ac3::decode_pcm(bytes)?.into_wave();
    let frames = pcm.planes.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(frames * pcm.channels);
    for index in 0..frames {
        for plane in &pcm.planes {
            samples.push(f32::from(plane[index]) / 32768.0);
        }
    }
    Ok(Soundtrack::new(pcm.sample_rate, pcm.channels, samples))
}

pub(crate) fn pcm_from_mp2(bytes: &[u8]) -> Result<Soundtrack, String> {
    let offset = skip_id3v2_prefix(bytes);
    if let Ok(pcm) = crate::media_pipeline::mp2::decode_pcm(&bytes[offset..]) {
        return Ok(Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples));
    }
    let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(bytes)?;
    Ok(Soundtrack::new(tr.sample_rate, tr.channels, tr.samples))
}

pub(crate) fn read_mp4_track_contiguous(
    file: &mut std::fs::File,
    track: &mp4::Mp4Track,
) -> Result<Vec<u8>, String> {
    mp4::read_sample_range(file, track, 0..track.sizes.len())
}

fn read_mpeg(path: &Path, program: bool) -> Result<Clip, String> {
    let info = source::probe(path)?;
    let (video, mut soundtracks) = mpeg_streams(path, program)?;
    soundtracks.sort_by_key(|track| if track.language == *b"eng" { 0 } else { 1 });
    decode_mpeg_video(&video, info.fps, soundtracks)
}

pub(crate) fn program_tracks(
    path: &Path,
    mut video: Option<&mut Vec<u8>>,
) -> Result<Vec<Soundtrack>, String> {
    let audio = {
        let mut demux = PsDemuxer::open(path)?.all_audio();
        let mut audio = Vec::<(u8, Vec<u8>)>::new();
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                EsKind::Video => {
                    if let Some(data) = &mut video {
                        data.extend_from_slice(&chunk.data);
                    }
                }
                EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    if let Some((_, bytes)) = audio.iter_mut().find(|(track, _)| *track == id) {
                        bytes.extend_from_slice(&chunk.data);
                    } else {
                        audio.push((id, chunk.data));
                    }
                }
            }
        }
        audio
    };
    let mut soundtracks = audio
        .into_iter()
        .map(|(id, bytes)| {
            let (mut track, number) = if (0xC0..=0xDF).contains(&id) {
                (pcm_from_mp2(&bytes)?, id - 0xC0 + 1)
            } else {
                (pcm_from_ac3(&bytes)?, id - 0x80 + 1)
            };
            track.name = format!("Sound {number}");
            track.language = dvd_language(path, id).unwrap_or(*b"und");
            Ok(track)
        })
        .collect::<Result<Vec<_>, String>>()?;
    soundtracks.sort_by_key(|track| if track.language == *b"eng" { 0 } else { 1 });
    Ok(soundtracks)
}

pub(crate) fn mpeg_streams(path: &Path, program: bool) -> Result<(Vec<u8>, Vec<Soundtrack>), String> {
    let (video, audio) = if program {
        let mut demux = PsDemuxer::open(path)?.all_audio();
        let (mut video, mut audio) = (Vec::new(), Vec::<(u8, Vec<u8>)>::new());
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                EsKind::Video => video.extend_from_slice(&chunk.data),
                EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    if let Some((_, bytes)) = audio.iter_mut().find(|(track, _)| *track == id) {
                        bytes.extend_from_slice(&chunk.data);
                    } else {
                        audio.push((id, chunk.data));
                    }
                }
            }
        }
        (video, audio)
    } else {
        (std::fs::read(path).map_err(|e| e.to_string())?, Vec::new())
    };
    let soundtracks = audio.into_iter().map(|(id, bytes)| {
        let (mut track, number) = if (0xC0..=0xDF).contains(&id) {
            (pcm_from_mp2(&bytes)?, id - 0xC0 + 1)
        } else {
            (pcm_from_ac3(&bytes)?, id - 0x80 + 1)
        };
        track.name = format!("Sound {number}");
        track.language = dvd_language(path, id).unwrap_or(*b"und");
        Ok(track)
    }).collect::<Result<Vec<_>, String>>()?;
    Ok((video, soundtracks))
}

fn decode_mpeg_video(video: &[u8], fps: (u32, u32), soundtracks: Vec<Soundtrack>) -> Result<Clip, String> {
    if video.is_empty() && !soundtracks.is_empty() {
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: soundtracks,
        });
    }
    let mut decoder = Mpeg2Reader::new();
    decoder.push(video);
    decoder.finish();
    let mut frames = Vec::new();
    let (mut width, mut height) = (0, 0);
    loop {
        let pictures = decoder.next_pictures()?;
        if pictures.is_empty() {
            break;
        }
        for picture in pictures {
            if width != 0 && (picture.width, picture.height) != (width, height) {
                return Err("Picture dimensions change within the source".into());
            }
            width = picture.width;
            height = picture.height;
            frames.push(color::yuv420p_to_rgb24(
                &picture.y,
                &picture.cb,
                &picture.cr,
                width,
                height,
            )?);
        }
    }
    if frames.is_empty() {
        return Err("The source contains no decodable pictures".into());
    }
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio: soundtracks,
    })
}

fn read_mp4(path: &Path) -> Result<Clip, String> {
    read_mp4_with_sound(path, true)
}

fn read_mp4_with_sound(path: &Path, decode_sound: bool) -> Result<Clip, String> {
    let (clip, _) = read_mp4_inner(path, decode_sound, false)?;
    Ok(clip)
}

fn expand_rgb_frames_to_rgba(
    width: usize,
    height: usize,
    rgb_frames: Vec<Vec<u8>>,
) -> Result<Vec<Vec<u8>>, String> {
    let pixel_count = width
        .checked_mul(height)
        .ok_or("RGBA clip dimensions overflow")?;
    let frame_bytes = pixel_count
        .checked_mul(4)
        .ok_or("RGBA frame byte length overflows")?;
    let total_bytes = u64::try_from(
        frame_bytes
            .checked_mul(rgb_frames.len())
            .ok_or("RGBA clip byte length overflows")?,
    )
    .map_err(|_| "RGBA clip byte length overflows")?;
    let policy = disc_library::memory_budget::shared_system_policy();
    let _lease = disc_library::memory_budget::reserve_dispatch(&policy, total_bytes, None)
        .map_err(|err| {
            format!(
                "RGBA video conversion requires {total_bytes} bytes under the {} memory policy: {err}",
                policy.mode.label()
            )
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(rgb_frames.len())
        .map_err(|e| format!("Could not allocate RGBA frame list: {e}"))?;
    for rgb in rgb_frames {
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(frame_bytes)
            .map_err(|e| format!("Could not allocate RGBA video frame: {e}"))?;
        for p in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        out.push(rgba);
    }
    Ok(out)
}

pub(crate) fn read_rgba(path: &Path, decode_sound: bool) -> Result<RgbaClip, String> {
    if path.extension().is_some_and(|ext| {
        ["mov", "m4v", "mp4", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::read_tracks(path).is_ok()
    {
        let (clip, rgba_frames) = read_mp4_inner(path, decode_sound, true)?;
        let frames = match rgba_frames {
            Some(frames) => frames,
            None => expand_rgb_frames_to_rgba(clip.width, clip.height, clip.frames)?,
        };
        return Ok(RgbaClip {
            width: clip.width,
            height: clip.height,
            fps: clip.fps,
            frames,
            audio: clip.audio,
        });
    }
    match source::detect(path) {
        Ok(SourceKind::Mp4) => {
            let (clip, rgba_frames) = read_mp4_inner(path, decode_sound, true)?;
            let frames = match rgba_frames {
                Some(frames) => frames,
                None => expand_rgb_frames_to_rgba(clip.width, clip.height, clip.frames)?,
            };
            Ok(RgbaClip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio: clip.audio,
            })
        }
        Ok(SourceKind::Matroska) => crate::legacy_footage::read_matroska_rgba(path, decode_sound),
        _ => {
            let clip = if decode_sound {
                read(path)?
            } else {
                read_picture_only(path)?
            };
            let frames = expand_rgb_frames_to_rgba(clip.width, clip.height, clip.frames)?;
            Ok(RgbaClip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio: clip.audio,
            })
        }
    }
}

fn read_mp4_inner(
    path: &Path,
    decode_sound: bool,
    keep_rgba: bool,
) -> Result<(Clip, Option<Vec<Vec<u8>>>), String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks.iter().find(|t| t.is_video());
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (width, height, fps, frames, rgba_frames) = if let Some(video) = video {
        if !matches!(
            video.codec.as_str(),
            "avc1" | "avc3" | "hvc1" | "hev1" | "vp08" | "png " | "v210" | "b64a" | "P016" | "Y216" | "Y416" | "AVdh" | "AVdn" | "apco" | "apcs" | "apcn" | "apch" | "FFV1"
        ) {
            return Err(format!("Video codec {} is not decodable", video.codec));
        }
        if video.timescale == 0
            || video.sample_durations.len() != video.sizes.len()
            || video.sample_durations.iter().any(|duration| *duration == 0)
        {
            return Err("The movie has an invalid picture clock".into());
        }
        let channels: usize = if keep_rgba && matches!(video.codec.as_str(), "png " | "AVdn" | "AVdh") { 4 } else { 3 };
        let clip_frame_bytes = u64::try_from(
            (video.width as usize)
                .checked_mul(video.height as usize)
                .and_then(|n| n.checked_mul(channels))
                .and_then(|n| n.checked_mul(video.sizes.len()))
                .ok_or("MP4 decoded clip size overflows")?,
        )
        .map_err(|_| "MP4 decoded clip size overflows")?;
        let policy = disc_library::memory_budget::shared_system_policy();
        let _decode_lease = disc_library::memory_budget::reserve_dispatch(
            &policy,
            clip_frame_bytes,
            None,
        )
        .map_err(|err| {
            format!(
                "MP4 video decode requires {clip_frame_bytes} bytes under the {} memory policy: {err}",
                policy.mode.label()
            )
        })?;
        let mut decode_tick = 0i128;
        let color_meta = video
            .color_nclx
            .map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
                primaries: p,
                transfer_characteristics: t,
                matrix_coefficients: m,
                full_range: f,
            })
            .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
        let (pictures, alpha_pictures): (Vec<Vec<u8>>, Option<Vec<Vec<u8>>>) =
            if video.codec == "png " {
                let mut rgb_out = Vec::with_capacity(video.sizes.len());
                let mut rgba_out = if keep_rgba {
                    Some(Vec::with_capacity(video.sizes.len()))
                } else {
                    None
                };
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let (decoded, _) =
                        crate::color_scopes::decode_still_picture(path, &sample, true)?;
                    if decoded.width != video.width as usize
                        || decoded.height != video.height as usize
                    {
                        return Err("PNG picture dimensions differ from the track".into());
                    }
                    let count = decoded.width * decoded.height;
                    let mut rgb = if keep_rgba {
                        Vec::new()
                    } else {
                        let mut buf = Vec::new();
                        buf.try_reserve_exact(count * 3)
                            .map_err(|e| format!("Could not allocate PNG RGB frame: {e}"))?;
                        buf
                    };
                    let mut rgba = if keep_rgba {
                        let mut buf = Vec::new();
                        buf.try_reserve_exact(count * 4)
                            .map_err(|e| format!("Could not allocate PNG RGBA frame: {e}"))?;
                        buf
                    } else {
                        Vec::new()
                    };
                    for i in 0..count {
                        let r = ((u32::from(decoded.red[i]) + 128) / 257) as u8;
                        let g = ((u32::from(decoded.green[i]) + 128) / 257) as u8;
                        let b = ((u32::from(decoded.blue[i]) + 128) / 257) as u8;
                        if keep_rgba {
                            let a = decoded
                                .alpha
                                .as_ref()
                                .map_or(255, |plane| ((u32::from(plane[i]) + 128) / 257) as u8);
                            rgba.extend_from_slice(&[r, g, b, a]);
                        } else {
                            rgb.extend_from_slice(&[r, g, b]);
                        }
                    }
                    rgb_out.push(rgb);
                    if let Some(ref mut out) = rgba_out {
                        out.push(rgba);
                    }
                }
                (rgb_out, rgba_out)
            } else if video.codec == "v210" {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let yuv = unpack_v210(
                        &sample,
                        video.width as usize,
                        video.height as usize,
                        color_meta,
                    )?;
                    pictures.push(yuv.to_rgb24());
                }
                (pictures, None)
            } else if let Some(chroma) = yuv16_chroma_for_fourcc(video.codec.as_bytes()) {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let yuv = unpack_yuv16(
                        &sample,
                        video.width as usize,
                        video.height as usize,
                        chroma,
                        color_meta,
                    )?;
                    pictures.push(yuv.to_rgb24());
                }
                (pictures, None)
            } else if video.codec == "b64a" {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let pic = unpack_b64a(&sample, video.width as usize, video.height as usize)?;
                    pictures.push(pic.to_rgb24());
                }
                (pictures, None)
            } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                let mut samples = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    samples.push(mp4::read_sample(&mut file, video, index)?);
                }
                let (width, height, pictures) =
                    crate::legacy_footage::hevc::decode_hvcc_samples(&video.avcc_record, &samples)?;
                if width != video.width as usize || height != video.height as usize {
                    return Err("HEVC picture dimensions differ from the track".into());
                }
                (pictures, None)
            } else if matches!(video.codec.as_str(), "AVdh" | "AVdn") {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                let mut rgba = keep_rgba.then(|| Vec::with_capacity(video.sizes.len()));
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let resolved = disc_library::media_pipeline::vc3_mezzanine::probe_vc3_frame(&sample)
                        .map(|info| {
                            let (p, t, m, f) = info.resolved_color_tags(video.color_nclx);
                            disc_library::time_remap::ColorMetadata {
                                primaries: p,
                                transfer_characteristics: t,
                                matrix_coefficients: m,
                                full_range: f,
                            }
                        })
                        .unwrap_or(color_meta);
                    let rgb = disc_library::mezzanine_codecs::decode_vc3_planes(
                        &sample, video.width as usize, video.height as usize, resolved,
                    )?.into_rgb();
                    if let Some(out) = &mut rgba {
                        let mut frame = Vec::with_capacity(rgb.pixels().len() * 4);
                        let byte = |s| ((u32::from(s) + 128) / 257) as u8;
                        for (i, px) in rgb.pixels().iter().enumerate() {
                            let a = rgb.alpha().map_or(255, |p| byte(p[i]));
                            frame.extend_from_slice(&[byte(px.r), byte(px.g), byte(px.b), a]);
                        }
                        out.push(frame);
                        pictures.push(Vec::new());
                    } else {
                        pictures.push(rgb.to_rgb24());
                    }
                }
                (pictures, rgba)
            } else if matches!(
                video.codec.as_str(),
                "apco" | "apcs" | "apcn" | "apch" | "ap4h" | "ap4x"
            ) {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let frame = crate::media_pipeline::rdd36::decode_rdd36_frame(&sample)?;
                    if frame.width != video.width as usize || frame.height != video.height as usize {
                        return Err("SMPTE RDD 36 picture dimensions differ from the track".into());
                    }
                    let (y, u, v) = frame.to_yuv420p_8bit();
                    pictures.push(color::yuv420p_to_rgb24(&y, &u, &v, frame.width, frame.height)?);
                }
                (pictures, None)
            } else if video.codec == "FFV1" {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let (y, u, v) = crate::media_pipeline::ffv1::decode_ffv1_frame(
                        &video.avcc_record,
                        &sample,
                        video.width as usize,
                        video.height as usize,
                    )?;
                    pictures.push(color::yuv420p_to_rgb24(
                        &y,
                        &u,
                        &v,
                        video.width as usize,
                        video.height as usize,
                    )?);
                }
                (pictures, None)
            } else if video.codec == "vp08" {
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let (fw, fh, y, u, v) =
                        crate::media_pipeline::vp8::decode_vp8_keyframe(&sample)?;
                    if (fw, fh) != (video.width as usize, video.height as usize) {
                        return Err("VP8 picture dimensions differ from the track".into());
                    }
                    pictures.push(color::yuv420p_to_rgb24(&y, &u, &v, fw, fh)?);
                }
                (pictures, None)
            } else {
                let mut decoder =
                    crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let frame = decoder.decode_avcc_sample(&sample)?;
                    pictures.push(color::yuv420p_to_rgb24(
                        &frame.y,
                        &frame.u,
                        &frame.v,
                        frame.width,
                        frame.height,
                    )?);
                }
                (pictures, None)
            };
        if pictures.len() != video.sizes.len() {
            return Err("Video decoder returned an incomplete picture sequence".into());
        }
        let mut timed = Vec::with_capacity(video.sizes.len());
        let mut alpha_iter = alpha_pictures.map(Vec::into_iter);
        for (index, picture) in pictures.into_iter().enumerate() {
            let display_tick = decode_tick
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            let rgba = alpha_iter.as_mut().and_then(Iterator::next);
            timed.push((display_tick, index, picture, rgba));
            decode_tick += i128::from(video.sample_durations[index]);
        }
        if timed.is_empty() {
            return Err("The movie contains no decodable pictures".into());
        }
        timed.sort_by_key(|(tick, index, _, _)| (*tick, *index));
        let has_rgba = timed.first().is_some_and(|(_, _, _, rgba)| rgba.is_some());
        let mut frames = Vec::with_capacity(timed.len());
        let mut rgba_frames = if has_rgba {
            Some(Vec::with_capacity(timed.len()))
        } else {
            None
        };
        for (_, _, picture, rgba) in timed {
            frames.push(picture);
            if let (Some(ref mut out), Some(rgba)) = (&mut rgba_frames, rgba) {
                out.push(rgba);
            }
        }
        let uniform = video
            .sample_durations
            .iter()
            .all(|duration| *duration == video.sample_delta);
        let fps = if uniform {
            (video.timescale, video.sample_delta)
        } else {
            let mut numerator = u128::from(video.timescale) * video.sizes.len() as u128;
            let mut denominator = u128::from(video.duration_ticks);
            if denominator == 0 {
                return Err("The movie has an invalid picture duration".into());
            }
            let (mut left, mut right) = (numerator, denominator);
            while right != 0 {
                (left, right) = (right, left % right);
            }
            numerator /= left;
            denominator /= left;
            (
                u32::try_from(numerator).map_err(|_| "Picture rate exceeds clip precision")?,
                u32::try_from(denominator)
                    .map_err(|_| "Picture duration exceeds clip precision")?,
            )
        };
        (
            video.width as usize,
            video.height as usize,
            fps,
            frames,
            rgba_frames,
        )
    } else {
        (0, 0, (0, 1), Vec::new(), None)
    };
    let mut audio = Vec::new();
    if decode_sound {
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    for track in sound_tracks {
        // A recovered movie can declare sound before the first packet was
        // written. Keep that declaration in the source, but do not ask a
        // codec to decode an empty sample table or invent silence. Packets
        // that are present still go through the normal decoder checks.
        if !frames.is_empty() && track.sizes.is_empty() && track.sample_durations.is_empty() {
            continue;
        }
        audio.push(mp4_sound(&mut file, track)?);
    }
    }
    if frames.is_empty() && audio.is_empty() {
        return Err("The file has no decodable picture or sound track".into());
    }
    Ok((
        Clip {
            width,
            height,
            fps,
            frames,
            audio,
        },
        rgba_frames,
    ))
}

pub(crate) fn mp4_sound(mut file: &mut std::fs::File, track: &mp4::Mp4Track) -> Result<Soundtrack, String> {
        let mut sound = if track.is_ac3 {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(&mut file, track, index)?);
            }
            pcm_from_ac3(&bytes)?
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(&mut file, track, index)?);
            }
            pcm_from_mp2(&bytes)?
        } else if track.codec == "mp4a" {
            let (rate, channels) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let pcm = if rate == 48_000 {
                crate::media_pipeline::aac_lc::decode_audio(&samples, usize::from(channels))?
            } else {
                crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &samples,
                    usize::from(channels),
                    rate,
                )?
            };
            Soundtrack::new(
                rate,
                usize::from(channels),
                pcm,
            )
        } else if track.codec == "alac" {
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let decoded = disc_library::audio_codecs::alac::decode_alac_packets(
                &track.alac_cookie,
                &samples,
            )?;
            let mut sound = Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples);
            sound.source_pcm_bits = track.alac_cookie.get(if track.alac_cookie.len() >= 28 { 9 } else { 5 }).copied().map(u16::from);
            sound
        } else if matches!(
            track.codec.as_str(),
            "sowt" | "twos" | "fl32" | "fl64" | "in24" | "in32" | "lpcm"
        ) {
            let raw = read_mp4_track_contiguous(&mut file, track)?;
            let ch = usize::from(track.channels.max(1));
            let rate = track.sample_rate.max(1);
            let mut f64_samples: Option<Vec<f64>> = None;
            let pcm: Vec<f32> = match track.codec.as_str() {
                "sowt" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "twos" | "lpcm" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "in24" => raw
                    .chunks_exact(3)
                    .map(|c| {
                        let v = ((i32::from(c[0]) << 24)
                            | (i32::from(c[1]) << 16)
                            | (i32::from(c[2]) << 8))
                            >> 8;
                        (f64::from(v) / 8_388_608.0) as f32
                    })
                    .collect(),
                "in32" => raw
                    .chunks_exact(4)
                    .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
                    .collect(),
                "fl64" => {
                    let exact: Vec<f64> = raw
                        .chunks_exact(8)
                        .map(|c| {
                            let arr = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                            if track.pcm_little_endian {
                                f64::from_le_bytes(arr)
                            } else {
                                f64::from_be_bytes(arr)
                            }
                        })
                        .collect();
                    let narrowed = exact.iter().map(|&v| v as f32).collect();
                    f64_samples = Some(exact);
                    narrowed
                }
                _ => raw
                    .chunks_exact(4)
                    .map(|c| {
                        if track.pcm_little_endian {
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        }
                    })
                    .collect(),
            };
            let mut sound = Soundtrack::new(rate, ch, pcm);
            sound.source_pcm_bits = Some(match track.codec.as_str() {
                "in24" => 24, "in32" | "fl32" => 32, "fl64" => 64, _ => 16,
            });
            sound.source_pcm_float = matches!(track.codec.as_str(), "fl32" | "fl64");
            sound.source_f64_samples = f64_samples;
            sound
        } else {
            return Err(format!(
                "Audio codec {} is not decodable; sound cannot be preserved",
                track.codec
            ));
        };
        sound.language = track.language;
        sound.name = track.name.clone();
        Ok(sound)
}

pub(crate) fn read_picture_only(path: &Path) -> Result<Clip, String> {
    match source::detect(path) {
        Ok(SourceKind::Mp4) => read_mp4_with_sound(path, false),
        Ok(SourceKind::Matroska) => crate::legacy_footage::read_matroska_picture_only(path),
        _ => read(path),
    }
}

/// Decode one PNG video sample into a 16-bit `Picture`, preserving full
/// 16-bit colour and straight alpha when carried by the PNG frame.
fn decode_png_sample_rgb16(
    path: &Path,
    sample: &[u8],
    width: usize,
    height: usize,
    color: Option<&mut disc_library::time_remap::ColorMetadata>,
) -> Result<disc_library::time_remap::Picture, String> {
    let (decoded, _) = crate::color_scopes::decode_still_picture(path, sample, true)?;
    if let Some(color) = color {
        color.primaries = decoded.primaries.unwrap_or(color.primaries);
        color.transfer_characteristics = decoded.transfer.unwrap_or(color.transfer_characteristics);
        color.matrix_coefficients = decoded.matrix.unwrap_or(color.matrix_coefficients);
    }
    if decoded.width != width || decoded.height != height {
        return Err("PNG picture dimensions differ from the track".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("PNG frame dimensions overflow")?;
    let mut rgb = Vec::with_capacity(count);
    for i in 0..count {
        rgb.push(disc_library::time_remap::Colour::new(
            decoded.red[i],
            decoded.green[i],
            decoded.blue[i],
        ));
    }
    disc_library::time_remap::Picture::with_alpha(width as u32, height as u32, rgb, decoded.alpha)
        .map_err(|e| e.to_string())
}

/// A PNG movie can carry its transfer and primaries in the sample alone.
/// Read the ancillary chunks before IDAT without inflating the image.
fn probe_mp4_png(
    path: &Path,
    video: &mp4::Mp4Track,
) -> (u8, bool, Option<disc_library::time_remap::ColorMetadata>) {
    use std::io::{Read, Seek, SeekFrom};
    let (Some(&offset), Some(&size)) = (video.offsets.first(), video.sizes.first()) else {
        return (8, true, None);
    };
    let Ok(mut file) = std::fs::File::open(path) else {
        return (8, true, None);
    };
    // Read the sample header window in place instead of inflating the whole
    // sample: a pixel body larger than the conversion memory budget must
    // still report its true bit depth and alpha, and the ancillary chunks
    // that carry embedded colour live right behind IHDR.
    const PNG_HEADER_PROBE_WINDOW: u32 = 1 << 20;
    let window = size.min(PNG_HEADER_PROBE_WINDOW) as usize;
    let mut sample = vec![0u8; window];
    let header_read = file.seek(SeekFrom::Start(offset)).is_ok()
        && file.read_exact(&mut sample).is_ok();
    if !header_read || sample.len() < 33 || !sample.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") {
        return (8, true, None);
    }
    let depth = if sample[24] > 8 { 16 } else { 8 };
    let mut has_alpha = matches!(sample[25], 4 | 6);
    let mut color = None;
    let mut rest = &sample[33..];
    while rest.len() >= 12 {
        let len = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        if len > rest.len() - 12 {
            break;
        }
        match &rest[4..8] {
            b"IDAT" | b"IEND" => break,
            b"tRNS" => has_alpha = true,
            b"cICP" if len == 4 && rest[10..12] == [0, 1] => {
                color = Some(disc_library::time_remap::ColorMetadata {
                    primaries: u16::from(rest[8]),
                    transfer_characteristics: u16::from(rest[9]),
                    matrix_coefficients: 0,
                    full_range: true,
                });
            }
            _ => {}
        }
        rest = &rest[len + 12..];
    }
    (depth, has_alpha, color)
}

fn vc3_format(sample: &[u8]) -> Result<(u8, disc_library::time_remap::ChromaSubsampling, bool, bool), String> {
    use disc_library::media_pipeline::vc3_mezzanine::{probe_vc3_frame, Vc3Chroma};
    use disc_library::time_remap::ChromaSubsampling;
    let info = probe_vc3_frame(sample)?;
    let chroma = match info.chroma {
        Vc3Chroma::Yuv420 => ChromaSubsampling::Yuv420,
        Vc3Chroma::Yuv422 => ChromaSubsampling::Yuv422,
        Vc3Chroma::Yuv444 | Vc3Chroma::Rgb => ChromaSubsampling::Yuv444,
    };
    Ok((info.bit_depth, chroma, info.alpha, info.chroma != Vc3Chroma::Rgb))
}

fn vc3_precision(
    sample: &[u8], width: usize, height: usize, color: disc_library::time_remap::ColorMetadata,
) -> Result<PrecisionFrame, String> {
    use disc_library::mezzanine_codecs::{decode_vc3_planes, Vc3Planes};
    Ok(match decode_vc3_planes(sample, width, height, color)? {
        Vc3Planes::Yuv(yuv) => PrecisionFrame::Yuv(yuv),
        Vc3Planes::Rgb(rgb) => PrecisionFrame::Rgb16(rgb),
    })
}

fn read_mp4_precision(path: &Path) -> Result<PrecisionClip, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks.iter().find(|t| t.is_video());
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (width, height, fps, bit_depth, chroma, has_alpha, color, frames) = if let Some(video) = video {
        if !matches!(
            video.codec.as_str(),
            "avc1"
                | "avc3"
                | "hvc1"
                | "hev1"
                | "vp08"
                | "png "
                | "AVdh" | "AVdn"
                | "v210"
                | "b64a"
                | "apco"
                | "apcs"
                | "apcn"
                | "apch"
                | "ap4h"
                | "ap4x"
                | "P016"
                | "Y216"
                | "Y416"
        ) {
            return Err(format!("Video codec {} is not decodable", video.codec));
        }
        if video.timescale == 0
            || video.sample_durations.len() != video.sizes.len()
            || video.sample_durations.iter().any(|duration| *duration == 0)
        {
            return Err("The movie has an invalid picture clock".into());
        }
        let container_color = video.color_nclx.map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: f,
        });
        let fallback_color = container_color.unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
        let (bit_depth, chroma, has_alpha, final_color, raw_frames) = if matches!(video.codec.as_str(), "AVdh" | "AVdn") {
            let mut out = Vec::with_capacity(video.sizes.len());
            let mut format = None;
            let mut resolved_color = fallback_color;
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let current = vc3_format(&sample)?;
                if format.replace(current).is_some_and(|old| old != current) {
                    return Err("VC-3 track changes picture format".into());
                }
                let frame_color = disc_library::media_pipeline::vc3_mezzanine::probe_vc3_frame(&sample)
                    .map(|info| {
                        let (p, t, m, f) = info.resolved_color_tags(video.color_nclx);
                        disc_library::time_remap::ColorMetadata {
                            primaries: p,
                            transfer_characteristics: t,
                            matrix_coefficients: m,
                            full_range: f,
                        }
                    })
                    .unwrap_or(fallback_color);
                if index == 0 {
                    resolved_color = frame_color;
                }
                out.push(vc3_precision(&sample, video.width as usize, video.height as usize, frame_color)?);
            }
            let (depth, chroma, alpha, _) = format.ok_or("Empty VC-3 track")?;
            (depth, chroma, alpha, resolved_color, out)
        } else if video.codec == "v210" {
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                out.push(PrecisionFrame::Yuv(unpack_v210(
                    &sample,
                    video.width as usize,
                    video.height as usize,
                    fallback_color,
                )?));
            }
            (
                10u8,
                disc_library::time_remap::ChromaSubsampling::Yuv422,
                false,
                fallback_color,
                out,
            )
        } else if let Some(chroma) = yuv16_chroma_for_fourcc(video.codec.as_bytes()) {
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                out.push(PrecisionFrame::Yuv(unpack_yuv16(
                    &sample,
                    video.width as usize,
                    video.height as usize,
                    chroma,
                    fallback_color,
                )?));
            }
            (16u8, chroma, false, fallback_color, out)
        } else if video.codec == "png " {
            let (bd, alpha, embedded) = probe_mp4_png(path, video);
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                out.push(PrecisionFrame::Rgb16(decode_png_sample_rgb16(
                    path,
                    &sample,
                    video.width as usize,
                    video.height as usize,
                    None,
                )?));
            }
            (
                bd,
                disc_library::time_remap::ChromaSubsampling::Yuv444,
                alpha,
                container_color.or(embedded).unwrap_or(fallback_color),
                out,
            )
        } else if let Some(profile) = codec_fourcc(&video.codec)
            .and_then(|code| disc_library::mezzanine_codecs::ProResProfile::from_fourcc(&code))
        {
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                out.push(PrecisionFrame::Rgb16(decode_prores_rgba16(
                    &sample,
                    video.width as usize,
                    video.height as usize,
                    None,
                )?));
            }
            (
                profile.bit_depth(),
                if profile.is_444() {
                    disc_library::time_remap::ChromaSubsampling::Yuv444
                } else {
                    disc_library::time_remap::ChromaSubsampling::Yuv422
                },
                profile.is_444(),
                fallback_color,
                out,
            )
        } else if video.codec == "b64a" {
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                out.push(PrecisionFrame::Rgb16(unpack_b64a(
                    &sample,
                    video.width as usize,
                    video.height as usize,
                )?));
            }
            (
                16u8,
                disc_library::time_remap::ChromaSubsampling::Yuv444,
                true,
                fallback_color,
                out,
            )
        } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
            let mut samples = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                samples.push(mp4::read_sample(&mut file, video, index)?);
            }
            let (w, h, decoded) =
                crate::legacy_footage::hevc::decode_hvcc_precision(&video.avcc_record, &samples)?;
            if w != video.width as usize || h != video.height as usize {
                return Err("HEVC picture dimensions differ from the track".into());
            }
            let first = decoded.first().ok_or("HEVC stream contains no pictures")?;
            let bd = first.bit_depth;
            let ch = first.chroma;
            let col = container_color.unwrap_or(first.color);
            let mut out = Vec::with_capacity(decoded.len());
            for f in decoded {
                out.push(PrecisionFrame::Yuv(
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
            (bd, ch, false, col, out)
        } else if video.codec == "vp08" {
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let (fw, fh, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(&sample)?;
                if (fw, fh) != (video.width as usize, video.height as usize) {
                    return Err("VP8 picture dimensions differ from the track".into());
                }
                out.push(PrecisionFrame::Yuv(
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
            (
                8u8,
                disc_library::time_remap::ChromaSubsampling::Yuv420,
                false,
                fallback_color,
                out,
            )
        } else {
            let mut decoder =
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
            let mut out = Vec::with_capacity(video.sizes.len());
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let frame = decoder.decode_avcc_sample(&sample)?;
                out.push(PrecisionFrame::Yuv(
                    disc_library::time_remap::YuvPicture::from_yuv420p8(
                        frame.width,
                        frame.height,
                        fallback_color,
                        &frame.y,
                        &frame.u,
                        &frame.v,
                    )
                    .map_err(|e| e.to_string())?,
                ));
            }
            (
                8u8,
                disc_library::time_remap::ChromaSubsampling::Yuv420,
                false,
                fallback_color,
                out,
            )
        };
        if raw_frames.len() != video.sizes.len() {
            return Err("Video decoder returned an incomplete picture sequence".into());
        }
        let mut timed = Vec::with_capacity(raw_frames.len());
        let mut decode_tick = 0i128;
        for (index, picture) in raw_frames.into_iter().enumerate() {
            let display_tick = decode_tick
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            timed.push((display_tick, index, picture));
            decode_tick += i128::from(video.sample_durations[index]);
        }
        if timed.is_empty() {
            return Err("The movie contains no decodable pictures".into());
        }
        timed.sort_by_key(|(tick, index, _)| (*tick, *index));
        let frames = timed.into_iter().map(|(_, _, picture)| picture).collect();
        let uniform = video
            .sample_durations
            .iter()
            .all(|duration| *duration == video.sample_delta);
        let fps = if uniform {
            (video.timescale, video.sample_delta)
        } else {
            let mut numerator = u128::from(video.timescale) * video.sizes.len() as u128;
            let mut denominator = u128::from(video.duration_ticks);
            if denominator == 0 {
                return Err("The movie has an invalid picture duration".into());
            }
            let (mut left, mut right) = (numerator, denominator);
            while right != 0 {
                (left, right) = (right, left % right);
            }
            numerator /= left;
            denominator /= left;
            (
                u32::try_from(numerator).map_err(|_| "Picture rate exceeds clip precision")?,
                u32::try_from(denominator)
                    .map_err(|_| "Picture duration exceeds clip precision")?,
            )
        };
        (
            video.width as usize,
            video.height as usize,
            fps,
            bit_depth,
            chroma,
            has_alpha,
            final_color,
            frames,
        )
    } else {
        (
            0,
            0,
            (0, 1),
            8,
            disc_library::time_remap::ChromaSubsampling::Yuv420,
            false,
            disc_library::time_remap::ColorMetadata::bt709(),
            Vec::new(),
        )
    };
    let audio = read_mp4_audio_only(path)?;
    if frames.is_empty() && audio.is_empty() {
        return Err("The file has no decodable picture or sound track".into());
    }
    Ok(PrecisionClip {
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

/// Stream a logical byte subrange `[want_start_byte, want_end_byte)` of an
/// MP4/MOV track in bounded chunks (at most `max_chunk_bytes`, rounded down to
/// a multiple of `align`), skipping all disk spans outside the requested range
/// without seeking or reading them.
fn stream_mp4_track_byte_range<F>(
    file: &mut std::fs::File,
    track: &mp4::Mp4Track,
    want_start_byte: u64,
    want_end_byte: u64,
    max_chunk_bytes: usize,
    align: usize,
    mut on_chunk: F,
) -> Result<u64, String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    use std::io::{Read, Seek, SeekFrom};
    if want_start_byte >= want_end_byte {
        return Ok(0);
    }
    let align = align.max(1);
    let cap = (max_chunk_bytes / align).max(1) * align;
    let mut buf = vec![0u8; cap];
    let mut carry = Vec::with_capacity(align);
    let mut bytes_read = 0u64;
    let mut logical_pos = 0u64;
    let mut i = 0usize;
    let n = track.sizes.len().min(track.offsets.len());
    while i < n && logical_pos < want_end_byte {
        let start_off = track.offsets[i];
        let mut span_len = u64::from(track.sizes[i]);
        let mut j = i + 1;
        while j < n && track.offsets[j] == start_off.saturating_add(span_len) {
            span_len = span_len.saturating_add(u64::from(track.sizes[j]));
            j += 1;
        }
        let logical_end = logical_pos.saturating_add(span_len);
        if logical_end > want_start_byte {
            let ov_start = logical_pos.max(want_start_byte);
            let ov_end = logical_end.min(want_end_byte);
            let disk_start = start_off.saturating_add(ov_start - logical_pos);
            file.seek(SeekFrom::Start(disk_start))
                .map_err(|e| format!("Cannot seek media track: {e}"))?;
            let mut rem = (ov_end - ov_start) as usize;
            while rem > 0 {
                let take = rem.min(cap - carry.len());
                if !carry.is_empty() {
                    buf[..carry.len()].copy_from_slice(&carry);
                }
                let carry_len = carry.len();
                file.read_exact(&mut buf[carry_len..carry_len + take])
                    .map_err(|e| format!("Cannot read media track: {e}"))?;
                bytes_read = bytes_read.saturating_add(take as u64);
                let total_avail = carry_len + take;
                let usable = (total_avail / align) * align;
                if usable > 0 {
                    on_chunk(&buf[..usable])?;
                }
                carry.clear();
                if usable < total_avail {
                    carry.extend_from_slice(&buf[usable..total_avail]);
                }
                rem -= take;
            }
        }
        logical_pos = logical_end;
        i = j;
    }
    Ok(bytes_read)
}

fn sorted_mp4_sound_tracks(tracks: &[mp4::Mp4Track]) -> Vec<&mp4::Mp4Track> {
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    sound_tracks
}

fn active_mp4_audio_budget() -> Option<u64> {
    let status = disc_library::memory_budget::shared_status();
    if status.mode.is_yolo()
        || status.system_ceiling == disc_library::memory_budget::UNBOUNDED_CEILING
    {
        None
    } else {
        Some(status.headroom_system)
    }
}

fn soundtrack_resident_bytes(sound: &Soundtrack) -> u64 {
    let f32_bytes = (sound.samples.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
    let f64_bytes = sound
        .source_f64_samples
        .as_ref()
        .map_or(0u64, |v| (v.len() as u64).saturating_mul(std::mem::size_of::<f64>() as u64));
    f32_bytes.saturating_add(f64_bytes)
}

fn resolve_mp4_audio_span_frames(
    start_ms: u64,
    end_ms: u64,
    rate: u32,
    total_frames: usize,
    allow_short_end: bool,
) -> Result<(usize, usize), String> {
    let first = disc_library::playback_loops::frame_at(start_ms, rate);
    let requested_end = disc_library::playback_loops::frame_at(end_ms, rate);
    if !allow_short_end && requested_end > total_frames {
        return Err("The loop end sits past the end of the audio track".into());
    }
    let last = requested_end.min(total_frames);
    if first >= last {
        return Err("The loop span holds no samples on a sound track".into());
    }
    Ok((first, last))
}

fn read_mp4_audio_track_inner(
    path: &Path,
    track: &mp4::Mp4Track,
    span: Option<(u64, u64, bool)>,
    budget_bytes: Option<u64>,
) -> Result<(Soundtrack, u64, u64), String> {
    let total_compressed_bytes: u64 = track.sizes.iter().map(|&s| u64::from(s)).sum();
    let max_sample_bytes: u64 = track.sizes.iter().map(|&s| u64::from(s)).max().unwrap_or(0);
    if span.is_none() {
        let est_ticks: u64 = if !track.sample_durations.is_empty() {
            track.sample_durations.iter().map(|&d| u64::from(d)).sum()
        } else {
            track.duration_ticks
        };
        let sample_mem_bytes = if track.codec == "fl64" { 12u64 } else { 4u64 };
        let est_pcm_bytes = est_ticks
            .saturating_mul(u64::from(track.channels.max(1)))
            .saturating_mul(sample_mem_bytes);
        let needs_whole_buffer = track.is_ac3 || matches!(track.codec.as_str(), ".mp2" | ".mp3");
        let preflight_peak = if needs_whole_buffer {
            est_pcm_bytes.saturating_add(total_compressed_bytes)
        } else {
            est_pcm_bytes.saturating_add(max_sample_bytes.max(64 * 1024))
        };
        if let Some(limit) = budget_bytes {
            if preflight_peak > limit {
                return Err(format!(
                    "MP4 audio track exceeds the current memory budget ({preflight_peak} bytes estimated decode peak, ceiling {limit} bytes)"
                ));
            }
        }
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;
    let mut decode_peak_bytes = 0u64;
    let mut sound = if track.is_ac3 {
        let (pkt_range, trim_frames) = if let Some((start_ms, end_ms, allow_short_end)) = span {
            if track.sample_rate > 0
                && track.timescale == track.sample_rate
                && track.sample_durations.len() == track.sizes.len()
                && !track.sample_durations.is_empty()
                && track.sample_durations.iter().all(|&d| d == 1536)
            {
                let total_frames = track
                    .sizes
                    .len()
                    .checked_mul(1536)
                    .ok_or("AC-3 length overflow")?;
                let (first_frame, last_frame) = resolve_mp4_audio_span_frames(
                    start_ms,
                    end_ms,
                    track.sample_rate,
                    total_frames,
                    allow_short_end,
                )?;
                let first_pkt = first_frame / 1536;
                let prime_pkt = first_pkt.saturating_sub(1);
                let end_pkt = last_frame.div_ceil(1536).min(track.sizes.len());
                let prime_start = prime_pkt * 1536;
                (
                    prime_pkt..end_pkt,
                    Some((first_frame - prime_start, last_frame - prime_start, allow_short_end)),
                )
            } else {
                (0..track.sizes.len(), None)
            }
        } else {
            (0..track.sizes.len(), None)
        };
        let span_compressed_bytes: u64 = track.sizes[pkt_range.clone()]
            .iter()
            .map(|&s| u64::from(s))
            .sum();
        let est_decoded_frames: u64 = if track.sample_durations.len() == track.sizes.len() {
            track.sample_durations[pkt_range.clone()]
                .iter()
                .map(|&d| u64::from(d))
                .sum()
        } else {
            (pkt_range.len() as u64).saturating_mul(1536)
        };
        let est_pcm_bytes = est_decoded_frames
            .saturating_mul(u64::from(track.channels.max(1)))
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let preflight_peak = span_compressed_bytes.saturating_add(est_pcm_bytes);
        if let Some(limit) = budget_bytes {
            if preflight_peak > limit {
                return Err(format!(
                    "MP4 AC-3 audio track exceeds the current memory budget ({preflight_peak} bytes estimated decode peak, ceiling {limit} bytes)"
                ));
            }
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(
                usize::try_from(span_compressed_bytes).map_err(|_| "AC-3 length overflow")?,
            )
            .map_err(|_| "Unable to allocate AC-3 packet buffer")?;
        for index in pkt_range {
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            bytes.extend(s);
        }
        let mut sound = pcm_from_ac3(&bytes)?;
        let pcm_bytes = (sound.samples.len() * std::mem::size_of::<f32>()) as u64;
        decode_peak_bytes = bytes_read.saturating_add(pcm_bytes);
        if let Some(limit) = budget_bytes {
            if decode_peak_bytes > limit {
                return Err(format!(
                    "MP4 AC-3 audio track decode peak exceeds the current memory budget ({decode_peak_bytes} bytes, ceiling {limit} bytes)"
                ));
            }
        }
        if let Some((trim_start, trim_end, allow_short_end)) = trim_frames {
            if !allow_short_end && trim_end > sound.frames() {
                return Err("The loop end sits past the end of the audio track".into());
            }
            let clamped_end = trim_end.min(sound.frames());
            if trim_start >= clamped_end {
                return Err("The loop span holds no samples on a sound track".into());
            }
            sound.samples.truncate(clamped_end * sound.channels);
            sound.samples.drain(..trim_start * sound.channels);
        } else if let Some((start_ms, end_ms, allow_short_end)) = span {
            let (first_frame, last_frame) = resolve_mp4_audio_span_frames(
                start_ms,
                end_ms,
                sound.sample_rate,
                sound.frames(),
                allow_short_end,
            )?;
            sound.samples.truncate(last_frame * sound.channels);
            sound.samples.drain(..first_frame * sound.channels);
        }
        sound
    } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
        let (pkt_range, trim_frames) = if let Some((start_ms, end_ms, allow_short_end)) = span {
            if track.sample_rate > 0
                && track.timescale == track.sample_rate
                && track.sample_durations.len() == track.sizes.len()
                && !track.sample_durations.is_empty()
                && !track.sample_durations.contains(&0)
            {
                let total_frames = track
                    .sample_durations
                    .iter()
                    .try_fold(0usize, |acc, &d| acc.checked_add(d as usize))
                    .ok_or("MPEG audio length overflow")?;
                let (first_frame, last_frame) = resolve_mp4_audio_span_frames(
                    start_ms,
                    end_ms,
                    track.sample_rate,
                    total_frames,
                    allow_short_end,
                )?;
                let mut cur = 0usize;
                let mut first_pkt = None;
                let mut end_pkt = 0usize;
                for (i, &dur) in track.sample_durations.iter().enumerate() {
                    let next = cur + dur as usize;
                    if next > first_frame && cur < last_frame {
                        first_pkt.get_or_insert(i);
                        end_pkt = i + 1;
                    }
                    cur = next;
                    if cur >= last_frame {
                        break;
                    }
                }
                let first_pkt = first_pkt.ok_or("The loop span holds no samples on a sound track")?;
                let prime_count = if track.codec == ".mp3" { 9 } else { 2 };
                let prime_pkt = first_pkt.saturating_sub(prime_count);
                let prime_start: usize = track.sample_durations[..prime_pkt]
                    .iter()
                    .map(|&d| d as usize)
                    .sum();
                (
                    prime_pkt..end_pkt,
                    Some((first_frame - prime_start, last_frame - prime_start, allow_short_end)),
                )
            } else {
                (0..track.sizes.len(), None)
            }
        } else {
            (0..track.sizes.len(), None)
        };
        let span_compressed_bytes: u64 = track.sizes[pkt_range.clone()]
            .iter()
            .map(|&s| u64::from(s))
            .sum();
        let est_decoded_frames: u64 = if track.sample_durations.len() == track.sizes.len() {
            track.sample_durations[pkt_range.clone()]
                .iter()
                .map(|&d| u64::from(d))
                .sum()
        } else {
            track.duration_ticks
        };
        let est_pcm_bytes = est_decoded_frames
            .saturating_mul(u64::from(track.channels.max(1)))
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let preflight_peak = span_compressed_bytes.saturating_add(est_pcm_bytes);
        if let Some(limit) = budget_bytes {
            if preflight_peak > limit {
                return Err(format!(
                    "MP4 MPEG audio track exceeds the current memory budget ({preflight_peak} bytes estimated decode peak, ceiling {limit} bytes)"
                ));
            }
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(
                usize::try_from(span_compressed_bytes).map_err(|_| "MPEG audio length overflow")?,
            )
            .map_err(|_| "Unable to allocate MPEG audio packet buffer")?;
        for index in pkt_range {
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            bytes.extend(s);
        }
        let mut sound = pcm_from_mp2(&bytes)?;
        let pcm_bytes = (sound.samples.len() * std::mem::size_of::<f32>()) as u64;
        decode_peak_bytes = bytes_read.saturating_add(pcm_bytes);
        if let Some(limit) = budget_bytes {
            if decode_peak_bytes > limit {
                return Err(format!(
                    "MP4 MPEG audio track decode peak exceeds the current memory budget ({decode_peak_bytes} bytes, ceiling {limit} bytes)"
                ));
            }
        }
        if let Some((trim_start, trim_end, allow_short_end)) = trim_frames {
            if !allow_short_end && trim_end > sound.frames() {
                return Err("The loop end sits past the end of the audio track".into());
            }
            let clamped_end = trim_end.min(sound.frames());
            if trim_start >= clamped_end {
                return Err("The loop span holds no samples on a sound track".into());
            }
            sound.samples.truncate(clamped_end * sound.channels);
            sound.samples.drain(..trim_start * sound.channels);
        } else if let Some((start_ms, end_ms, allow_short_end)) = span {
            let (first_frame, last_frame) = resolve_mp4_audio_span_frames(
                start_ms,
                end_ms,
                sound.sample_rate,
                sound.frames(),
                allow_short_end,
            )?;
            sound.samples.truncate(last_frame * sound.channels);
            sound.samples.drain(..first_frame * sound.channels);
        }
        sound
    } else if track.codec == "mp4a" {
        let (rate, channels) =
            crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
        if track.sizes.is_empty() {
            return Err("Empty AAC track".into());
        }
        let ch = usize::from(channels);
        let total_frames = track
            .sizes
            .len()
            .checked_mul(1024)
            .ok_or("AAC length overflow")?;
        let (first_frame, last_frame) = match span {
            Some((start_ms, end_ms, allow_short_end)) => {
                resolve_mp4_audio_span_frames(start_ms, end_ms, rate, total_frames, allow_short_end)?
            }
            None => (0, total_frames),
        };
        let first_pkt = first_frame / 1024;
        // One preceding access unit primes the 1024-sample IMDCT overlap-add history.
        let prime_pkt = first_pkt.saturating_sub(1);
        let end_pkt = last_frame.div_ceil(1024).min(track.sizes.len());
        let mut decoder = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(ch, rate)?;
        let state_b = decoder.state_bytes();
        let reserve_samples = (last_frame - first_frame)
            .checked_mul(ch)
            .ok_or("AAC length overflow")?;
        let span_max_pkt_bytes = track.sizes[prime_pkt..end_pkt]
            .iter()
            .map(|&s| u64::from(s))
            .max()
            .unwrap_or(0);
        let pkt_buf_samples = if span.is_some() { 1024 * ch } else { 0 };
        if let Some(limit) = budget_bytes {
            let reserve_bytes = (reserve_samples as u64)
                .saturating_add(pkt_buf_samples as u64)
                .saturating_mul(std::mem::size_of::<f32>() as u64)
                .saturating_add(span_max_pkt_bytes)
                .saturating_add(state_b);
            if reserve_bytes > limit {
                return Err(format!(
                    "MP4 AAC audio track exceeds the current memory budget ({reserve_bytes} bytes decode peak, ceiling {limit} bytes)"
                ));
            }
        }
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(reserve_samples)
            .map_err(|_| "Unable to allocate AAC samples")?;
        let mut pkt_pcm = Vec::new();
        if pkt_buf_samples > 0 {
            pkt_pcm
                .try_reserve_exact(pkt_buf_samples)
                .map_err(|_| "Unable to allocate AAC frame scratch")?;
        }
        for index in prime_pkt..end_pkt {
            let s = mp4::read_sample(&mut file, track, index)?;
            let pkt_len = s.len() as u64;
            bytes_read = bytes_read.saturating_add(pkt_len);
            let live = if span.is_some() {
                pkt_pcm.clear();
                decoder.decode_frame(&s, &mut pkt_pcm)?;
                if index >= first_pkt {
                    let pkt_start = index * 1024;
                    let keep_from = first_frame.saturating_sub(pkt_start);
                    let keep_to = (last_frame - pkt_start).min(1024);
                    pcm.extend_from_slice(&pkt_pcm[keep_from * ch..keep_to * ch]);
                }
                (pcm.len() as u64)
                    .saturating_add(pkt_pcm.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(pkt_len)
                    .saturating_add(state_b)
            } else {
                decoder.decode_frame(&s, &mut pcm)?;
                (pcm.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(pkt_len)
                    .saturating_add(state_b)
            };
            decode_peak_bytes = decode_peak_bytes.max(live);
            if let Some(limit) = budget_bytes {
                if live > limit {
                    return Err(format!(
                        "MP4 AAC audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                    ));
                }
            }
        }
        Soundtrack::new(rate, ch, pcm)
    } else if track.codec == "alac" {
        let decoder = disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)?;
        let rate = decoder.sample_rate();
        let ch = decoder.channels();
        let mut pcm = Vec::new();
        if let Some((start_ms, end_ms, allow_short_end)) = span {
            let exact_stts = track.timescale == rate
                && track.sample_durations.len() == track.sizes.len()
                && !track.sample_durations.is_empty()
                && !track.sample_durations.contains(&0);
            if exact_stts {
                let total_frames = track
                    .sample_durations
                    .iter()
                    .try_fold(0usize, |acc, &d| acc.checked_add(d as usize))
                    .ok_or("ALAC length overflow")?;
                let (first_frame, last_frame) = resolve_mp4_audio_span_frames(
                    start_ms,
                    end_ms,
                    rate,
                    total_frames,
                    allow_short_end,
                )?;
                let mut cur = 0usize;
                let mut first_pkt = None;
                let mut pkt_start_frame = 0usize;
                let mut end_pkt = 0usize;
                for (i, &dur) in track.sample_durations.iter().enumerate() {
                    let next = cur + dur as usize;
                    if next > first_frame && cur < last_frame {
                        if first_pkt.is_none() {
                            first_pkt = Some(i);
                            pkt_start_frame = cur;
                        }
                        end_pkt = i + 1;
                    }
                    cur = next;
                    if cur >= last_frame {
                        break;
                    }
                }
                let first_pkt = first_pkt.ok_or("The loop span holds no samples on a sound track")?;
                let span_samples = (last_frame - first_frame)
                    .checked_mul(ch)
                    .ok_or("ALAC length overflow")?;
                let max_pkt_frames = track.sample_durations[first_pkt..end_pkt]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0) as usize;
                let max_pkt_pcm_bytes = (max_pkt_frames.saturating_mul(ch) as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64);
                let max_pkt_bytes = track.sizes[first_pkt..end_pkt]
                    .iter()
                    .map(|&s| u64::from(s))
                    .max()
                    .unwrap_or(0);
                let preflight_peak = (span_samples as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(max_pkt_pcm_bytes)
                    .saturating_add(max_pkt_bytes);
                if let Some(limit) = budget_bytes {
                    if preflight_peak > limit {
                        return Err(format!(
                            "MP4 ALAC audio track exceeds the current memory budget ({preflight_peak} bytes decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
                pcm.try_reserve_exact(span_samples)
                    .map_err(|_| "Unable to allocate ALAC samples")?;
                let mut pkt_pcm = Vec::new();
                let mut cur_frame = pkt_start_frame;
                for index in first_pkt..end_pkt {
                    let retained_bytes = (pcm.capacity() as u64)
                        .saturating_mul(std::mem::size_of::<f32>() as u64);
                    let pkt_limit = budget_bytes.map(|limit| limit.saturating_sub(retained_bytes));
                    disc_library::parse_budget::ParseBudget::system()
                        .limited_to(pkt_limit)
                        .check(track.sizes[index] as usize)?;
                    let s = mp4::read_sample(&mut file, track, index)?;
                    let pkt_len = s.len() as u64;
                    bytes_read = bytes_read.saturating_add(pkt_len);
                    pkt_pcm.clear();
                    let pkt_live = decoder.decode_packet_with_limit(&s, &mut pkt_pcm, pkt_limit)? as u64;
                    let pkt_frames = pkt_pcm.len() / ch;
                    if cur_frame + pkt_frames > first_frame && cur_frame < last_frame {
                        let keep_from = first_frame.saturating_sub(cur_frame);
                        let keep_to = (last_frame - cur_frame).min(pkt_frames);
                        pcm.extend_from_slice(&pkt_pcm[keep_from * ch..keep_to * ch]);
                    }
                    cur_frame += pkt_frames;
                    let live = (pcm.len() as u64)
                        .saturating_mul(std::mem::size_of::<f32>() as u64)
                        .saturating_add(pkt_live);
                    decode_peak_bytes = decode_peak_bytes.max(live);
                    if let Some(limit) = budget_bytes {
                        if live > limit {
                            return Err(format!(
                                "MP4 ALAC audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                            ));
                        }
                    }
                }
            } else {
                let first_frame = disc_library::playback_loops::frame_at(start_ms, rate);
                let requested_end = disc_library::playback_loops::frame_at(end_ms, rate);
                if first_frame >= requested_end {
                    return Err("The loop span holds no samples on a sound track".into());
                }
                if !allow_short_end {
                    let span_samples = (requested_end - first_frame)
                        .checked_mul(ch)
                        .ok_or("ALAC length overflow")?;
                    let span_bytes = (span_samples as u64)
                        .saturating_mul(std::mem::size_of::<f32>() as u64);
                    if let Some(limit) = budget_bytes {
                        if span_bytes > limit {
                            return Err(format!(
                                "MP4 ALAC audio track exceeds the current memory budget ({span_bytes} bytes decode peak, ceiling {limit} bytes)"
                            ));
                        }
                    }
                }
                let mut pkt_pcm = Vec::new();
                let mut cur_frame = 0usize;
                for index in 0..track.sizes.len() {
                    if cur_frame >= requested_end {
                        break;
                    }
                    let retained_bytes = (pcm.capacity() as u64)
                        .saturating_mul(std::mem::size_of::<f32>() as u64);
                    let pkt_limit = budget_bytes.map(|limit| limit.saturating_sub(retained_bytes));
                    disc_library::parse_budget::ParseBudget::system()
                        .limited_to(pkt_limit)
                        .check(track.sizes[index] as usize)?;
                    let s = mp4::read_sample(&mut file, track, index)?;
                    let pkt_len = s.len() as u64;
                    bytes_read = bytes_read.saturating_add(pkt_len);
                    pkt_pcm.clear();
                    let pkt_live = decoder.decode_packet_with_limit(&s, &mut pkt_pcm, pkt_limit)? as u64;
                    let pkt_frames = pkt_pcm.len() / ch;
                    if cur_frame + pkt_frames > first_frame && cur_frame < requested_end {
                        let keep_from = first_frame.saturating_sub(cur_frame);
                        let keep_to = (requested_end - cur_frame).min(pkt_frames);
                        let slice = &pkt_pcm[keep_from * ch..keep_to * ch];
                        let next_bytes = ((pcm.len() + slice.len()) as u64)
                            .saturating_mul(std::mem::size_of::<f32>() as u64)
                            .saturating_add(pkt_live);
                        if let Some(limit) = budget_bytes {
                            if next_bytes > limit {
                                return Err(format!(
                                    "MP4 ALAC audio track exceeds the current memory budget ({next_bytes} bytes live decode peak, ceiling {limit} bytes)"
                                ));
                            }
                        }
                        pcm.extend_from_slice(slice);
                        decode_peak_bytes = decode_peak_bytes.max(next_bytes);
                    } else {
                        let live = (pcm.len() as u64)
                            .saturating_mul(std::mem::size_of::<f32>() as u64)
                            .saturating_add(pkt_live);
                        decode_peak_bytes = decode_peak_bytes.max(live);
                    }
                    cur_frame += pkt_frames;
                }
                if !allow_short_end && requested_end > cur_frame {
                    return Err("The loop end sits past the end of the audio track".into());
                }
                if pcm.is_empty() {
                    return Err("The loop span holds no samples on a sound track".into());
                }
            }
        } else {
            for index in 0..track.sizes.len() {
                disc_library::parse_budget::ParseBudget::system()
                    .limited_to(budget_bytes)
                    .check(track.sizes[index] as usize)?;
                let s = mp4::read_sample(&mut file, track, index)?;
                let pkt_len = s.len() as u64;
                bytes_read = bytes_read.saturating_add(pkt_len);
                let live = decoder.decode_packet_with_limit(&s, &mut pcm, budget_bytes)?;
                decode_peak_bytes = decode_peak_bytes.max(live as u64);
            }
            if pcm.is_empty() {
                return Err("ALAC track decoded zero frames".into());
            }
        }
        let mut sound = Soundtrack::new(rate, ch, pcm);
        sound.source_pcm_bits = track
            .alac_cookie
            .get(if track.alac_cookie.len() >= 28 { 9 } else { 5 })
            .copied()
            .map(u16::from);
        sound
    } else if matches!(
        track.codec.as_str(),
        "sowt" | "twos" | "fl32" | "fl64" | "in24" | "in32" | "lpcm"
    ) {
        let ch = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let sample_width = match track.codec.as_str() {
            "sowt" | "twos" | "lpcm" => 2usize,
            "in24" => 3usize,
            "fl64" => 8usize,
            _ => 4usize,
        };
        let frame_bytes = ch.checked_mul(sample_width).ok_or("PCM frame size overflow")?;
        let total_frames = usize::try_from(total_compressed_bytes / frame_bytes as u64)
            .map_err(|_| "PCM length overflow")?;
        let (first_frame, last_frame) = match span {
            Some((start_ms, end_ms, allow_short_end)) => {
                resolve_mp4_audio_span_frames(start_ms, end_ms, rate, total_frames, allow_short_end)?
            }
            None => (0, total_frames),
        };
        let want_start_byte = (first_frame as u64)
            .checked_mul(frame_bytes as u64)
            .ok_or("PCM byte offset overflow")?;
        let want_end_byte = if span.is_some() {
            (last_frame as u64)
                .checked_mul(frame_bytes as u64)
                .ok_or("PCM byte offset overflow")?
        } else {
            total_compressed_bytes
        };
        let span_samples = (last_frame - first_frame)
            .checked_mul(ch)
            .ok_or("PCM length overflow")?;
        let per_sample_mem = if track.codec == "fl64" { 12u64 } else { 4u64 };
        let span_mem_bytes = (span_samples as u64).saturating_mul(per_sample_mem);
        let span_raw_bytes = want_end_byte.saturating_sub(want_start_byte);
        let max_chunk = match budget_bytes {
            Some(limit) => limit.saturating_sub(span_mem_bytes).min(64 * 1024) as usize,
            None => 64 * 1024,
        }
        .max(frame_bytes);
        let est_chunk = (max_chunk as u64).min(span_raw_bytes);
        let preflight_peak = span_mem_bytes.saturating_add(est_chunk);
        if let Some(limit) = budget_bytes {
            if preflight_peak > limit {
                return Err(format!(
                    "MP4 PCM audio track exceeds the current memory budget ({preflight_peak} bytes decode peak, ceiling {limit} bytes)"
                ));
            }
        }
        let mut pcm: Vec<f32> = Vec::new();
        pcm.try_reserve_exact(span_samples)
            .map_err(|_| "Unable to allocate PCM samples")?;
        let mut f64_samples: Option<Vec<f64>> = if track.codec == "fl64" {
            let mut buf = Vec::new();
            buf.try_reserve_exact(span_samples)
                .map_err(|_| "Unable to allocate PCM float64 samples")?;
            Some(buf)
        } else {
            None
        };
        let codec_name = track.codec.as_str();
        let little_endian = track.pcm_little_endian;
        let read_b = stream_mp4_track_byte_range(
            &mut file,
            track,
            want_start_byte,
            want_end_byte,
            max_chunk,
            sample_width,
            |raw| {
                match codec_name {
                    "sowt" => {
                        for c in raw.chunks_exact(2) {
                            pcm.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
                        }
                    }
                    "twos" | "lpcm" => {
                        for c in raw.chunks_exact(2) {
                            pcm.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
                        }
                    }
                    "in24" => {
                        for c in raw.chunks_exact(3) {
                            let v = ((i32::from(c[0]) << 24)
                                | (i32::from(c[1]) << 16)
                                | (i32::from(c[2]) << 8))
                                >> 8;
                            pcm.push((f64::from(v) / 8_388_608.0) as f32);
                        }
                    }
                    "in32" => {
                        for c in raw.chunks_exact(4) {
                            pcm.push(
                                i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32
                                    / 2_147_483_648.0,
                            );
                        }
                    }
                    "fl64" => {
                        if let Some(buf) = f64_samples.as_mut() {
                            for c in raw.chunks_exact(8) {
                                let arr = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                                let v = if little_endian {
                                    f64::from_le_bytes(arr)
                                } else {
                                    f64::from_be_bytes(arr)
                                };
                                buf.push(v);
                                pcm.push(v as f32);
                            }
                        }
                    }
                    _ => {
                        for c in raw.chunks_exact(4) {
                            let v = if little_endian {
                                f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                            } else {
                                f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                            };
                            pcm.push(v);
                        }
                    }
                }
                let live = (pcm.len() as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_add(
                        f64_samples
                            .as_ref()
                            .map_or(0, |b| b.len() as u64)
                            .saturating_mul(std::mem::size_of::<f64>() as u64),
                    )
                    .saturating_add(raw.len() as u64);
                decode_peak_bytes = decode_peak_bytes.max(live);
                if let Some(limit) = budget_bytes {
                    if live > limit {
                        return Err(format!(
                            "MP4 PCM audio track exceeds the current memory budget ({live} bytes live decode peak, ceiling {limit} bytes)"
                        ));
                    }
                }
                Ok(())
            },
        )?;
        bytes_read = bytes_read.saturating_add(read_b);
        let mut sound = Soundtrack::new(rate, ch, pcm);
        sound.source_pcm_bits = Some(match track.codec.as_str() {
            "in24" => 24,
            "in32" | "fl32" => 32,
            "fl64" => 64,
            _ => 16,
        });
        sound.source_pcm_float = matches!(track.codec.as_str(), "fl32" | "fl64");
        sound.source_f64_samples = f64_samples;
        sound
    } else {
        return Err(format!(
            "Audio codec {} is not decodable; sound cannot be preserved",
            track.codec
        ));
    };
    sound.language = track.language;
    sound.name = track.name.clone();
    Ok((sound, bytes_read, decode_peak_bytes))
}

/// Decode a single audio track of an MP4/MOV file without decoding video
/// frames. Streaming codecs (`mp4a`, `alac`, PCM) decode packet/chunk-by-chunk
/// without retaining the full compressed track alongside decoded PCM; codecs
/// requiring a contiguous packet buffer (`ac-3`, `mp2`/`mp3`) verify
/// `compressed_bytes + decoded_pcm_bytes <= budget_bytes` before allocation.
/// Returns `(Soundtrack, compressed_bytes_read, peak_decode_resident_bytes)`.
pub(crate) fn read_mp4_audio_track(
    path: &Path,
    track_index: usize,
    budget_bytes: Option<u64>,
) -> Result<(Soundtrack, u64, u64), String> {
    let yolo = disc_library::memory_budget::effective_config().mode.is_yolo();
    let tracks = mp4::read_tracks_budgeted(path, yolo)?;
    let sound_tracks = sorted_mp4_sound_tracks(&tracks);
    let track = sound_tracks
        .get(track_index)
        .copied()
        .ok_or_else(|| format!("MP4 audio track {track_index} does not exist"))?;
    read_mp4_audio_track_inner(path, track, None, budget_bytes)
}

/// Decode only the `[start_ms, end_ms)` audio span of a single MP4/MOV audio
/// track within `budget_bytes`, without decoding or retaining samples outside
/// the requested span.
/// Returns `(Soundtrack, compressed_bytes_read, peak_decode_resident_bytes)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn read_mp4_audio_track_span(
    path: &Path,
    track_index: usize,
    start_ms: u64,
    end_ms: u64,
    allow_short_end: bool,
    budget_bytes: Option<u64>,
) -> Result<(Soundtrack, u64, u64), String> {
    let yolo = disc_library::memory_budget::effective_config().mode.is_yolo();
    let tracks = mp4::read_tracks_budgeted(path, yolo)?;
    let sound_tracks = sorted_mp4_sound_tracks(&tracks);
    let track = sound_tracks
        .get(track_index)
        .copied()
        .ok_or_else(|| format!("MP4 audio track {track_index} does not exist"))?;
    read_mp4_audio_track_inner(
        path,
        track,
        Some((start_ms, end_ms, allow_short_end)),
        budget_bytes,
    )
}

/// Decode only the `[start_ms, end_ms)` span of every sound track in an already
/// parsed MP4/MOV file under the active R16 memory budget, accounting for each
/// retained track against the remaining headroom before decoding the next.
pub(crate) fn read_mp4_audio_span_from_tracks(
    path: &Path,
    tracks: &[mp4::Mp4Track],
    start_ms: u64,
    end_ms: u64,
    allow_short_end: bool,
) -> Result<(Vec<Soundtrack>, Vec<disc_library::memory_budget::HostMemoryLease>), String> {
    let sound_tracks = sorted_mp4_sound_tracks(tracks);
    let mut audio = Vec::with_capacity(sound_tracks.len());
    let mut leases = Vec::with_capacity(sound_tracks.len());
    for track in sound_tracks {
        let budget = active_mp4_audio_budget();
        let (sound, _, _) = read_mp4_audio_track_inner(
            path,
            track,
            Some((start_ms, end_ms, allow_short_end)),
            budget,
        )?;
        let lease = disc_library::memory_budget::reserve_host_memory(
            soundtrack_resident_bytes(&sound),
            0,
        )?;
        leases.push(lease);
        audio.push(sound);
    }
    Ok((audio, leases))
}

/// Decode only the audio tracks of an MP4/MOV file without decoding video frames,
/// enforcing the active R16 memory budget across every decoded sound track.
pub(crate) fn read_mp4_audio_only(path: &Path) -> Result<Vec<Soundtrack>, String> {
    let yolo = disc_library::memory_budget::effective_config().mode.is_yolo();
    let tracks = mp4::read_tracks_budgeted(path, yolo)?;
    let sound_tracks = sorted_mp4_sound_tracks(&tracks);
    let mut audio = Vec::with_capacity(sound_tracks.len());
    let mut leases = Vec::with_capacity(sound_tracks.len());
    for track in sound_tracks {
        let budget = active_mp4_audio_budget();
        let (sound, _, _) = read_mp4_audio_track_inner(path, track, None, budget)?;
        let lease = disc_library::memory_budget::reserve_host_memory(
            soundtrack_resident_bytes(&sound),
            0,
        )?;
        leases.push(lease);
        audio.push(sound);
    }
    Ok(audio)
}

/// Header-only clip metadata probed with zero pixel decoding so R16 memory
/// budgets can be checked and bounded streaming windows sized before decode.
#[derive(Debug, Clone)]
pub struct PrecisionHeader {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frame_count: usize,
    pub bit_depth: u8,
    pub chroma: disc_library::time_remap::ChromaSubsampling,
    pub has_alpha: bool,
    pub color: disc_library::time_remap::ColorMetadata,
    /// True when the source container or bitstream explicitly carried colourimetry
    /// metadata (e.g., MP4 `colr` nclx/nclc or HEVC SPS VUI) rather than a fallback.
    pub color_explicit: bool,
    /// Raw ICC profile bytes carried by the source container (e.g., MP4 `colr` `rICC`/`prof`),
    /// when present.
    pub icc_profile: Option<Vec<u8>>,
    pub is_native_yuv: bool,
    pub audio_tracks: usize,
    pub audio_track_estimated_bytes: Vec<u64>,
    pub audio_track_compressed_bytes: Vec<u64>,
    pub audio_track_decode_peak_bytes: Vec<u64>,
    pub estimated_audio_bytes: u64,
    pub supports_streaming: bool,
    /// Presentation starts and final end in nanoseconds, when the container supplies timing.
    pub presentation_ns: Option<Vec<u64>>,
}

impl PrecisionHeader {
    pub fn presentation_ns(&self) -> Option<&[u64]> {
        self.presentation_ns.as_deref()
    }
}

fn mp4_presentation_ns(video: &mp4::Mp4Track) -> Option<Vec<u64>> {
    if video.timescale == 0 || video.sample_durations.len() != video.sizes.len() {
        return None;
    }
    let mut tick = 0i128;
    let mut times = Vec::with_capacity(video.sizes.len() + 1);
    for (i, &duration) in video.sample_durations.iter().enumerate() {
        times.push((tick + i128::from(video.composition_offsets.get(i).copied().unwrap_or(0)), i));
        tick += i128::from(duration);
    }
    times.sort_by_key(|&(t, i)| (t, i));
    let origin = times.first().map_or(0, |&(t, _)| t);
    let to_ns = |ticks: i128| -> u64 {
        (((ticks - origin).max(0) as u128 * 1_000_000_000
            + u128::from(video.timescale) / 2) / u128::from(video.timescale)) as u64
    };
    let mut result: Vec<u64> = times.iter().map(|&(t, _)| to_ns(t)).collect();
    let end = times.last().map_or(0, |&(t, i)| t + i128::from(video.sample_durations[i]));
    result.push(to_ns(end));
    Some(result)
}

fn avcc_has_idr(sample: &[u8], private: &[u8]) -> bool {
    let n = private.get(4).map_or(4, |b| usize::from((b & 3) + 1));
    let mut pos = 0usize;
    while pos + n <= sample.len() {
        let mut len = 0usize;
        for &byte in &sample[pos..pos + n] { len = (len << 8) | usize::from(byte); }
        pos += n;
        if len == 0 || len > sample.len() - pos { return false; }
        if sample[pos] & 0x1f == 5 { return true; }
        pos += len;
    }
    false
}

fn mp4_track_fps(video: &mp4::Mp4Track) -> Result<(u32, u32), String> {
    if video.timescale == 0
        || video.sample_durations.len() != video.sizes.len()
        || video.sample_durations.iter().any(|duration| *duration == 0)
    {
        return Err("The movie has an invalid picture clock".into());
    }
    let uniform = video
        .sample_durations
        .iter()
        .all(|duration| *duration == video.sample_delta);
    if uniform {
        Ok((video.timescale, video.sample_delta))
    } else {
        let mut numerator = u128::from(video.timescale) * video.sizes.len() as u128;
        let mut denominator = u128::from(video.duration_ticks);
        if denominator == 0 {
            return Err("The movie has an invalid picture duration".into());
        }
        let (mut left, mut right) = (numerator, denominator);
        while right != 0 {
            (left, right) = (right, left % right);
        }
        numerator /= left;
        denominator /= left;
        // The encoder nominal rate is advisory. Keep each presentation timestamp
        // in the original track clock even if its average needs rounding.
        let scale = numerator.max(denominator).div_ceil(u128::from(u32::MAX));
        numerator = ((numerator + scale / 2) / scale).max(1);
        denominator = ((denominator + scale / 2) / scale).max(1);
        Ok((
            u32::try_from(numerator).map_err(|_| "Picture rate exceeds clip precision")?,
            u32::try_from(denominator).map_err(|_| "Picture duration exceeds clip precision")?,
        ))
    }
}

fn is_mp4_like_extension(path: &Path) -> bool {
    path.extension().is_some_and(|ext| {
        ["mp4", "mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    })
}

fn probe_mp4_precision_header(path: &Path) -> Result<PrecisionHeader, String> {
    let tracks = mp4::read_tracks(path)?;
    mp4_precision_header(path, &tracks)
}

pub(crate) fn mp4_precision_header(
    path: &Path,
    tracks: &[mp4::Mp4Track],
) -> Result<PrecisionHeader, String> {
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Time remap requires video")?;
    if !matches!(
        video.codec.as_str(),
        "avc1"
            | "avc3"
            | "av01"
            | "hvc1"
            | "hev1"
            | "vp08"
            | "png "
            | "AVdh" | "AVdn"
            | "v210"
            | "b64a"
            | "apco"
            | "apcs"
            | "apcn"
            | "apch"
            | "ap4h"
            | "ap4x"
            | "P016"
            | "Y216"
            | "Y416"
    ) {
        return Err(format!("Video codec {} is not decodable", video.codec));
    }
    if video.sizes.is_empty() {
        return Err("The movie contains no decodable pictures".into());
    }
    let fps = mp4_track_fps(video)?;
    let container_color = video.color_nclx.map(|(p, t, m, f)| {
        disc_library::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: f,
        }
    });
    let fallback_color =
        container_color.unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    let (bit_depth, chroma, has_alpha, color, color_explicit, is_native_yuv) = if matches!(video.codec.as_str(), "AVdh" | "AVdn") {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let (depth, chroma, alpha, yuv) = vc3_format(&mp4::read_sample(&mut file, video, 0)?)?;
        (depth, chroma, alpha, fallback_color, container_color.is_some(), yuv)
    } else if video.codec == "v210" {
        (
            10u8,
            disc_library::time_remap::ChromaSubsampling::Yuv422,
            false,
            fallback_color,
            container_color.is_some(),
            true,
        )
    } else if let Some(ch) = yuv16_chroma_for_fourcc(video.codec.as_bytes()) {
        (16u8, ch, false, fallback_color, container_color.is_some(), true)
    } else if video.codec == "png " {
        let (bd, alpha, embedded) = probe_mp4_png(path, video);
        let color = container_color.or(embedded);
        (
            bd,
            disc_library::time_remap::ChromaSubsampling::Yuv444,
            alpha,
            color.unwrap_or(fallback_color),
            color.is_some(),
            false,
        )
    } else if video.codec == "b64a" {
        (
            16u8,
            disc_library::time_remap::ChromaSubsampling::Yuv444,
            true,
            fallback_color,
            container_color.is_some(),
            false,
        )
    } else if let Some(profile) = codec_fourcc(&video.codec)
        .and_then(|code| disc_library::mezzanine_codecs::ProResProfile::from_fourcc(&code))
    {
        // ProRes 4444 carries a 16-bit alpha plane beside its 4:4:4 colour; a
        // ProRes 422 profile has neither. The frames decode to 16-bit RGB.
        (
            profile.bit_depth(),
            if profile.is_444() {
                disc_library::time_remap::ChromaSubsampling::Yuv444
            } else {
                disc_library::time_remap::ChromaSubsampling::Yuv422
            },
            profile.is_444(),
            fallback_color,
            container_color.is_some(),
            false,
        )
    } else if video.codec == "av01" {
        use disc_library::time_remap::ChromaSubsampling;
        let cfg = crate::hevc_av1::parse_av1c(&video.avcc_record)?;
        let chroma = match (cfg.chroma_subsampling_x, cfg.chroma_subsampling_y) {
            (true, true) => ChromaSubsampling::Yuv420,
            (true, false) => ChromaSubsampling::Yuv422,
            _ => ChromaSubsampling::Yuv444,
        };
        (
            cfg.bit_depth,
            chroma,
            false,
            fallback_color,
            container_color.is_some(),
            true,
        )
    } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
        let cfg = crate::hevc_av1::parse_hvcc(&video.avcc_record)?;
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
            .find_map(|nal| crate::legacy_footage::hevc::probe_sps_color(nal).ok());
        (
            cfg.bit_depth_luma.max(8),
            ch,
            false,
            container_color.or(sps_col).unwrap_or(fallback_color),
            container_color.is_some() || sps_col.is_some(),
            true,
        )
    } else {
        (
            8u8,
            disc_library::time_remap::ChromaSubsampling::Yuv420,
            false,
            fallback_color,
            container_color.is_some(),
            true,
        )
    };
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let mut audio_track_estimated_bytes = Vec::with_capacity(sound_tracks.len());
    let mut audio_track_compressed_bytes = Vec::with_capacity(sound_tracks.len());
    let mut audio_track_decode_peak_bytes = Vec::with_capacity(sound_tracks.len());
    for t in &sound_tracks {
        let ticks: u64 = if !t.sample_durations.is_empty() {
            t.sample_durations.iter().map(|&d| u64::from(d)).sum()
        } else {
            t.duration_ticks
        };
        let ch = u64::from(t.channels.max(1));
        let est_pcm = ticks.saturating_mul(ch * 4);
        let compressed: u64 = t.sizes.iter().map(|&s| u64::from(s)).sum();
        let max_pkt: u64 = t.sizes.iter().map(|&s| u64::from(s)).max().unwrap_or(0);
        let whole_buf = t.is_ac3 || matches!(t.codec.as_str(), ".mp2" | ".mp3");
        let decode_peak = if whole_buf {
            est_pcm.saturating_add(compressed)
        } else {
            est_pcm.saturating_add(max_pkt.max(64 * 1024))
        };
        audio_track_estimated_bytes.push(est_pcm);
        audio_track_compressed_bytes.push(compressed);
        audio_track_decode_peak_bytes.push(decode_peak);
    }
    let est_audio: u64 = audio_track_estimated_bytes.iter().copied().sum();
    Ok(PrecisionHeader {
        width: video.width as usize,
        height: video.height as usize,
        fps,
        frame_count: video.sizes.len(),
        bit_depth,
        chroma,
        has_alpha,
        color,
        color_explicit,
        icc_profile: video.color_icc.clone(),
        is_native_yuv,
        audio_tracks: sound_tracks.len(),
        audio_track_estimated_bytes,
        audio_track_compressed_bytes,
        audio_track_decode_peak_bytes,
        estimated_audio_bytes: est_audio,
        supports_streaming: true,
        presentation_ns: mp4_presentation_ns(&video),
    })
}

/// Probe clip metadata without decoding any pixel frames so callers can check
/// R16 memory budgets and plan chunk sizes before opening a streaming reader.
pub fn probe_precision_header(path: &Path) -> Result<PrecisionHeader, String> {
    if is_mp4_like_extension(path) && mp4::read_tracks(path).is_ok() {
        return probe_mp4_precision_header(path);
    }
    if let Ok(kind) = source::detect(path) {
        match kind {
            SourceKind::Mp4 => return probe_mp4_precision_header(path),
            SourceKind::Matroska => {
                let idx = crate::legacy_footage::probe_matroska_precision_index(path)?;
                return Ok(PrecisionHeader {
                    width: idx.width,
                    height: idx.height,
                    fps: idx.fps,
                    frame_count: idx.frames.len(),
                    bit_depth: idx.bit_depth,
                    chroma: idx.chroma,
                    has_alpha: idx.has_alpha,
                    color: idx.color,
                    color_explicit: idx.color_explicit,
                    icc_profile: None,
                    is_native_yuv: !idx.has_alpha,
                    audio_tracks: idx.audio_tracks,
                    audio_track_estimated_bytes: idx.audio_track_estimated_bytes,
                    audio_track_compressed_bytes: idx.audio_track_compressed_bytes,
                    audio_track_decode_peak_bytes: idx.audio_track_decode_peak_bytes,
                    estimated_audio_bytes: idx.estimated_audio_bytes,
                    supports_streaming: true,
                    presentation_ns: Some(idx.video_presentation_ns),
                });
            }
            SourceKind::Avi => {
                if let Some(idx) = crate::legacy_footage::probe_avi_precision_index(path)? {
                    let is_native_yuv = matches!(
                        idx.encoding,
                        crate::legacy_footage::AviFrameEncoding::V210
                            | crate::legacy_footage::AviFrameEncoding::Yuv16 { .. }
                            | crate::legacy_footage::AviFrameEncoding::H264Avcc { .. }
                    );
                    return Ok(PrecisionHeader {
                        width: idx.width,
                        height: idx.height,
                        fps: idx.fps,
                        frame_count: idx.frames.len(),
                        bit_depth: idx.bit_depth,
                        chroma: idx.chroma,
                        has_alpha: idx.has_alpha,
                        color: disc_library::time_remap::ColorMetadata::bt709(),
                        color_explicit: false,
                        icc_profile: None,
                        is_native_yuv,
                        audio_tracks: idx.audio_tracks,
                        audio_track_estimated_bytes: idx.audio_track_estimated_bytes,
                        audio_track_compressed_bytes: idx.audio_track_compressed_bytes,
                        audio_track_decode_peak_bytes: idx.audio_track_decode_peak_bytes,
                        estimated_audio_bytes: idx.estimated_audio_bytes,
                        supports_streaming: true,
                        presentation_ns: None,
                    });
                }
            }
            _ => {}
        }
    }
    // read() also accepts raw timed HEVC outside the container detector.
    // Admit the elementary stream and parameter-set scratch before reading it.
    if source::detect(path).is_err() && looks_like_hevc_annexb(path)? {
        let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        let _lease = crate::memory_budget::reserve_host_memory(
            len.checked_mul(2).ok_or("HEVC stream size overflow")?, 0,
        )?;
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let (width, height, fps, frame_count) =
            crate::legacy_footage::hevc::probe_annexb_timed(&data)?;
        return Ok(PrecisionHeader {
            width, height, fps, frame_count, bit_depth: 8,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
            has_alpha: false, color: disc_library::time_remap::ColorMetadata::bt709(),
            color_explicit: false, icc_profile: None,
            is_native_yuv: false, audio_tracks: 0,
            audio_track_estimated_bytes: Vec::new(), audio_track_compressed_bytes: Vec::new(),
            audio_track_decode_peak_bytes: Vec::new(), estimated_audio_bytes: 0,
            supports_streaming: false, presentation_ns: None,
        });
    }
    let info = source::probe(path)?;
    if info.size.0 == 0 || info.size.1 == 0 {
        return Err("Time remap requires video".into());
    }
    let fps = if info.fps.0 > 0 && info.fps.1 > 0 {
        info.fps
    } else {
        (25, 1)
    };
    let duration_secs = info.ticks as f64 / 10_000_000.0;
    let est_frames = if duration_secs > 0.0 && duration_secs.is_finite() {
        ((duration_secs * f64::from(fps.0) / f64::from(fps.1)).ceil() as usize).max(1)
    } else if matches!(source::detect(path), Ok(source::SourceKind::Mpeg2Elementary)) {
        count_mpeg2_pictures_streaming(path).unwrap_or(1).max(1)
    } else {
        1
    };
    let audio_tracks = usize::from(info.audio != 0);
    let est_audio = if audio_tracks > 0 && duration_secs > 0.0 && duration_secs.is_finite() {
        ((duration_secs * 48_000.0).ceil() as u64).saturating_mul(2 * 4)
    } else {
        0
    };
    Ok(PrecisionHeader {
        width: info.size.0 as usize,
        height: info.size.1 as usize,
        fps,
        frame_count: est_frames,
        bit_depth: 8,
        chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
        has_alpha: false,
        color: disc_library::time_remap::ColorMetadata::bt709(),
        color_explicit: false,
        icc_profile: None,
        is_native_yuv: false,
        audio_tracks,
        audio_track_estimated_bytes: if audio_tracks > 0 { vec![est_audio] } else { Vec::new() },
        audio_track_compressed_bytes: if audio_tracks > 0 { vec![est_audio / 4] } else { Vec::new() },
        audio_track_decode_peak_bytes: if audio_tracks > 0 {
            vec![est_audio.saturating_add(est_audio / 4)]
        } else {
            Vec::new()
        },
        estimated_audio_bytes: est_audio,
        supports_streaming: false,
        presentation_ns: None,
    })
}

fn count_mpeg2_pictures_streaming(path: &Path) -> Result<usize, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut buf = [0u8; 64 * 1024];
    let mut tail = [0u8; 3];
    let mut tail_len = 0usize;
    let mut count = 0usize;
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let mut window = Vec::with_capacity(tail_len + n);
        window.extend_from_slice(&tail[..tail_len]);
        window.extend_from_slice(&buf[..n]);
        let mut i = 0usize;
        while i + 4 <= window.len() {
            if window[i] == 0x00 && window[i + 1] == 0x00 && window[i + 2] == 0x01 && window[i + 3] == 0x00 {
                count += 1;
                i += 4;
            } else {
                i += 1;
            }
        }
        tail_len = window.len().min(3);
        tail[..tail_len].copy_from_slice(&window[window.len() - tail_len..]);
    }
    Ok(count)
}

enum PrecisionReaderBackend {
    Mp4 {
        path: std::path::PathBuf,
        file: std::fs::File,
        video: mp4::Mp4Track,
        display_to_decode: Vec<usize>,
        decode_to_display: Vec<usize>,
        color: disc_library::time_remap::ColorMetadata,
        avc_state: Option<(usize, crate::media_pipeline::h264::BaselineH264Decoder)>,
    },
    Matroska {
        path: std::path::PathBuf,
        file: std::fs::File,
        index: crate::legacy_footage::MkvPrecisionIndex,
        decode_to_display: Vec<usize>,
        avc_state: Option<(usize, crate::media_pipeline::h264::BaselineH264Decoder)>,
    },
    Avi {
        path: std::path::PathBuf,
        file: std::fs::File,
        index: crate::legacy_footage::AviPrecisionIndex,
        avc_state: Option<(usize, crate::media_pipeline::h264::BaselineH264Decoder)>,
    },
    Loaded {
        frames: Vec<PrecisionFrame>,
        audio: Vec<Soundtrack>,
    },
}

/// On-demand bounded-memory precision video reader supporting MP4, MOV, MKV,
/// and AVI with LRU frame caching, plus pre-budgeted fallback for legacy formats.
pub struct PrecisionVideoReader {
    header: PrecisionHeader,
    backend: PrecisionReaderBackend,
    cache: std::collections::HashMap<usize, (PrecisionFrame, disc_library::time_remap::ColorMetadata)>,
    lru: std::collections::VecDeque<usize>,
    max_cached_frames: usize,
    bytes_read: u64,
    cache_bytes: u64,
    frames_decoded: usize,
}

impl PrecisionVideoReader {
    pub fn open(path: &Path, max_cached_frames: usize) -> Result<Self, String> {
        Self::open_budgeted(path, max_cached_frames, |_| Ok(()))
    }

    /// Let sequential decoders report their growing working set before
    /// allocation. Indexed sources still decode only requested pictures.
    pub(crate) fn open_budgeted(
        path: &Path,
        max_cached_frames: usize,
        admit: impl FnMut(DecodeBudgetProgress) -> Result<(), String>,
    ) -> Result<Self, String> {
        let cap = max_cached_frames.max(2);
        if (is_mp4_like_extension(path) && mp4::read_tracks(path).is_ok())
            || matches!(source::detect(path), Ok(SourceKind::Mp4))
        {
            let header = probe_mp4_precision_header(path)?;
            let tracks = mp4::read_tracks(path)?;
            let video = tracks
                .into_iter()
                .find(|t| t.is_video())
                .ok_or("Time remap requires video")?;
            let mut timed: Vec<(i128, usize)> = Vec::with_capacity(video.sizes.len());
            let mut decode_tick = 0i128;
            for index in 0..video.sizes.len() {
                let display_tick = decode_tick
                    + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
                timed.push((display_tick, index));
                decode_tick += i128::from(video.sample_durations[index]);
            }
            timed.sort_by_key(|&(tick, idx)| (tick, idx));
            let display_to_decode: Vec<usize> = timed.iter().map(|&(_, idx)| idx).collect();
            let mut decode_to_display = vec![0usize; display_to_decode.len()];
            for (disp, &dec) in display_to_decode.iter().enumerate() {
                decode_to_display[dec] = disp;
            }
            let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let initial_cap = cap.min(header.frame_count.max(2)).min(256);
            return Ok(Self {
                header: header.clone(),
                backend: PrecisionReaderBackend::Mp4 {
                    path: path.to_path_buf(),
                    file,
                    video,
                    display_to_decode,
                    decode_to_display,
                    color: header.color,
                    avc_state: None,
                },
                cache: std::collections::HashMap::with_capacity(initial_cap),
                lru: std::collections::VecDeque::with_capacity(initial_cap + 1),
                max_cached_frames: cap,
                bytes_read: 0,
                cache_bytes: 0,
                frames_decoded: 0,
            });
        }
        if let Ok(SourceKind::Matroska) = source::detect(path) {
            let index = crate::legacy_footage::probe_matroska_precision_index(path)?;
            let mut decode_to_display = vec![0; index.frames.len()];
            for (display, &decode) in index.video_display_to_decode.iter().enumerate() {
                decode_to_display[decode] = display;
            }
            let header = PrecisionHeader {
                width: index.width,
                height: index.height,
                fps: index.fps,
                frame_count: index.frames.len(),
                bit_depth: index.bit_depth,
                chroma: index.chroma,
                has_alpha: index.has_alpha,
                color: index.color,
                color_explicit: index.color_explicit,
                icc_profile: None,
                is_native_yuv: !index.has_alpha,
                audio_tracks: index.audio_tracks,
                audio_track_estimated_bytes: index.audio_track_estimated_bytes.clone(),
                audio_track_compressed_bytes: index.audio_track_compressed_bytes.clone(),
                audio_track_decode_peak_bytes: index.audio_track_decode_peak_bytes.clone(),
                estimated_audio_bytes: index.estimated_audio_bytes,
                supports_streaming: true,
                presentation_ns: Some(index.video_presentation_ns.clone()),
            };
            let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let initial_cap = cap.min(header.frame_count.max(2)).min(256);
            return Ok(Self {
                header,
                backend: PrecisionReaderBackend::Matroska {
                    path: path.to_path_buf(),
                    file,
                    index,
                    decode_to_display,
                    avc_state: None,
                },
                cache: std::collections::HashMap::with_capacity(initial_cap),
                lru: std::collections::VecDeque::with_capacity(initial_cap + 1),
                max_cached_frames: cap,
                bytes_read: 0,
                cache_bytes: 0,
                frames_decoded: 0,
            });
        }
        if let Ok(SourceKind::Avi) = source::detect(path) {
            if let Some(index) = crate::legacy_footage::probe_avi_precision_index(path)? {
                let is_native_yuv = matches!(
                    index.encoding,
                    crate::legacy_footage::AviFrameEncoding::V210
                        | crate::legacy_footage::AviFrameEncoding::Yuv16 { .. }
                        | crate::legacy_footage::AviFrameEncoding::H264Avcc { .. }
                );
                let header = PrecisionHeader {
                    width: index.width,
                    height: index.height,
                    fps: index.fps,
                    frame_count: index.frames.len(),
                    bit_depth: index.bit_depth,
                    chroma: index.chroma,
                    has_alpha: index.has_alpha,
                    color: disc_library::time_remap::ColorMetadata::bt709(),
                    color_explicit: false,
                    icc_profile: None,
                    is_native_yuv,
                    audio_tracks: index.audio_tracks,
                    audio_track_estimated_bytes: index.audio_track_estimated_bytes.clone(),
                    audio_track_compressed_bytes: index.audio_track_compressed_bytes.clone(),
                    audio_track_decode_peak_bytes: index.audio_track_decode_peak_bytes.clone(),
                    estimated_audio_bytes: index.estimated_audio_bytes,
                    supports_streaming: true,
                    presentation_ns: None,
                };
                let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
                let initial_cap = cap.min(header.frame_count.max(2)).min(256);
                return Ok(Self {
                    header,
                    backend: PrecisionReaderBackend::Avi {
                        path: path.to_path_buf(),
                        file,
                        index,
                        avc_state: None,
                    },
                    cache: std::collections::HashMap::with_capacity(initial_cap),
                    lru: std::collections::VecDeque::with_capacity(initial_cap + 1),
                    max_cached_frames: cap,
                    bytes_read: 0,
                    cache_bytes: 0,
                    frames_decoded: 0,
                });
            }
        }
        let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let clip = read_precision_budgeted(path, admit)?;
        if clip.frames.is_empty() {
            return Err("Time remap requires video".into());
        }
        let is_native_yuv = matches!(clip.frames.first(), Some(PrecisionFrame::Yuv(_)));
        let audio_track_estimated_bytes: Vec<u64> = clip
            .audio
            .iter()
            .map(|a| (a.samples.len() * std::mem::size_of::<f32>()) as u64)
            .collect();
        let est_audio: u64 = audio_track_estimated_bytes.iter().copied().sum();
        let loaded_video_bytes: u64 = clip.frames.iter().map(precision_frame_bytes).sum();
        let header = PrecisionHeader {
            width: clip.width,
            height: clip.height,
            fps: clip.fps,
            frame_count: clip.frames.len(),
            bit_depth: clip.bit_depth,
            chroma: clip.chroma,
            has_alpha: clip.has_alpha,
            color: clip.color,
            color_explicit: clip.color != disc_library::time_remap::ColorMetadata::bt709(),
            icc_profile: None,
            is_native_yuv,
            audio_tracks: clip.audio.len(),
            audio_track_estimated_bytes: audio_track_estimated_bytes.clone(),
            audio_track_compressed_bytes: vec![0; clip.audio.len()],
            audio_track_decode_peak_bytes: audio_track_estimated_bytes,
            estimated_audio_bytes: est_audio,
            supports_streaming: false,
            presentation_ns: None,
        };
        let loaded_frame_count = clip.frames.len();
        Ok(Self {
            header,
            backend: PrecisionReaderBackend::Loaded {
                frames: clip.frames,
                audio: clip.audio,
            },
            cache: std::collections::HashMap::new(),
            lru: std::collections::VecDeque::new(),
            max_cached_frames: cap,
            bytes_read: file_len,
            cache_bytes: loaded_video_bytes,
            frames_decoded: loaded_frame_count,
        })
    }

    pub fn header(&self) -> &PrecisionHeader {
        &self.header
    }

    pub(crate) fn hdr_boxes(&self) -> &[([u8; 4], Vec<u8>)] {
        match &self.backend {
            PrecisionReaderBackend::Mp4 { video, .. } => &video.hdr_boxes,
            _ => &[],
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.header.supports_streaming
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    pub fn cache_resident_bytes(&self) -> u64 {
        self.cache_bytes
    }

    /// Additional input and decoded-picture storage needed by a streaming
    /// read. Most codecs consume one packet. The HEVC reader can collect
    /// every packet and decoded picture back to the preceding sync sample.
    pub(crate) fn decode_group_bytes(&self) -> Result<u64, String> {
        let mut group = 0u128;
        let mut peak = 0u128;
        let picture = self.header.width as u128 * self.header.height as u128 * 8
            + std::mem::size_of::<PrecisionFrame>() as u128;
        let mut account = |len: usize, sync: bool, hevc: bool| {
            if sync || !hevc {
                group = 0;
            }
            group += len as u128;
            if hevc {
                group += picture + std::mem::size_of::<Vec<u8>>() as u128;
            }
            peak = peak.max(group);
        };
        match &self.backend {
            PrecisionReaderBackend::Mp4 { video, .. } => {
                let hevc = matches!(video.codec.as_str(), "hvc1" | "hev1");
                let mut sync = video.sync_samples.iter().copied().peekable();
                for (i, &len) in video.sizes.iter().enumerate() {
                    let key = video.sync_samples.is_empty()
                        || sync.next_if_eq(&(i as u32 + 1)).is_some();
                    account(len as usize, key, hevc);
                }
            }
            PrecisionReaderBackend::Matroska { index, .. } => {
                for &(_, len, key) in &index.frames {
                    account(len, key, index.codec == "V_MPEGH/ISO/HEVC");
                }
            }
            PrecisionReaderBackend::Avi { index, .. } => {
                for &(_, len) in &index.frames {
                    account(len, true, false);
                }
            }
            PrecisionReaderBackend::Loaded { .. } => {}
        }
        u64::try_from(peak).map_err(|_| "Video decode group size overflow".into())
    }

    /// Apply the admitted batch size before decoding any frame.
    pub(crate) fn with_cache_capacity(mut self, frames: usize) -> Self {
        self.clear_cache();
        self.max_cached_frames = frames.max(2);
        self
    }

    /// The maximum number of decoded frames this reader caches.
    pub fn cache_capacity(&self) -> usize {
        self.max_cached_frames
    }

    pub fn frames_decoded(&self) -> usize {
        self.frames_decoded
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.lru.clear();
        if !matches!(self.backend, PrecisionReaderBackend::Loaded { .. }) {
            self.cache_bytes = 0;
        }
    }

    fn cache_put(
        &mut self,
        index: usize,
        frame: PrecisionFrame,
        color: disc_library::time_remap::ColorMetadata,
    ) {
        let fb = precision_frame_bytes(&frame);
        if let Some((prev, _)) = self.cache.insert(index, (frame, color)) {
            self.cache_bytes = self
                .cache_bytes
                .saturating_sub(precision_frame_bytes(&prev))
                .saturating_add(fb);
            return;
        }
        while self.cache.len() > self.max_cached_frames {
            if let Some(evict) = self.lru.pop_front() {
                if let Some((old, _)) = self.cache.remove(&evict) {
                    self.cache_bytes = self
                        .cache_bytes
                        .saturating_sub(precision_frame_bytes(&old));
                }
            } else {
                break;
            }
        }
        self.lru.push_back(index);
        self.cache_bytes = self.cache_bytes.saturating_add(fb);
    }

    pub fn load_frame(&mut self, display_index: usize) -> Result<PrecisionFrame, String> {
        self.load_frame_with_color(display_index).map(|(frame, _)| frame)
    }

    /// RGB pictures store pixels only. Keep their decoded colour tags with
    /// the corresponding frame, including on cache hits and timeline seeks.
    pub(crate) fn load_frame_with_color(
        &mut self,
        display_index: usize,
    ) -> Result<(PrecisionFrame, disc_library::time_remap::ColorMetadata), String> {
        if display_index >= self.header.frame_count {
            return Err(format!(
                "Requested source frame {display_index} exceeds clip length {}",
                self.header.frame_count
            ));
        }
        // A loaded clip already owns every decoded frame. Inserting a
        // second copy into the streaming cache wastes memory and distorts
        // cache_resident_bytes().
        if let PrecisionReaderBackend::Loaded { frames, .. } = &self.backend {
            return Ok((frames[display_index].clone(), self.header.color));
        }
        if let Some(cached) = self.cache.get(&display_index) {
            return Ok(cached.clone());
        }
        let est_read = match &self.backend {
            PrecisionReaderBackend::Mp4 {
                video,
                display_to_decode,
                ..
            } => u64::from(video.sizes.get(display_to_decode[display_index]).copied().unwrap_or(0)),
            PrecisionReaderBackend::Matroska { index, .. } => {
                index.frames.get(index.video_display_to_decode[display_index]).map_or(0, |f| f.1 as u64)
            }
            PrecisionReaderBackend::Avi { index, .. } => {
                index.frames.get(display_index).map_or(0, |f| f.1 as u64)
            }
            PrecisionReaderBackend::Loaded { .. } => 0,
        };
        let before_decoded = self.frames_decoded;
        let mut color = self.header.color;
        let decoded = self.decode_frame_uncached(display_index, &mut color)?;
        if self.frames_decoded == before_decoded
            && !matches!(self.backend, PrecisionReaderBackend::Loaded { .. })
        {
            self.frames_decoded = self.frames_decoded.saturating_add(1);
        }
        self.bytes_read = self.bytes_read.saturating_add(est_read);
        self.cache_put(display_index, decoded.clone(), color);
        Ok((decoded, color))
    }

    fn decode_frame_uncached(
        &mut self,
        display_index: usize,
        frame_color: &mut disc_library::time_remap::ColorMetadata,
    ) -> Result<PrecisionFrame, String> {
        use std::io::{Read, Seek, SeekFrom};
        use disc_library::parse_budget::{BoundedReader, ParseBudget};
        let read_raw = |file: &mut std::fs::File, offset: u64, len: usize| -> Result<Vec<u8>, String> {
            let available = file.metadata().map_err(|e| e.to_string())?.len()
                .checked_sub(offset).ok_or("Media packet starts past end of file")?;
            file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
            BoundedReader::new(file, usize::try_from(available).unwrap_or(usize::MAX))
                .read_exact_vec(len, ParseBudget::system().remaining())
        };
        match &mut self.backend {
            PrecisionReaderBackend::Loaded { frames, .. } => Ok(frames[display_index].clone()),
            PrecisionReaderBackend::Mp4 {
                path,
                file,
                video,
                display_to_decode,
                decode_to_display,
                color,
                avc_state,
            } => {
                let dec_idx = display_to_decode[display_index];
                let w = video.width as usize;
                let h = video.height as usize;
                let col = *color;
                if video.codec == "av01" {
                    use disc_library::time_remap::YuvPicture;
                    let mut picture = None;
                    crate::media_pipeline::video_track::stream_ordered_av1_frames_from(
                        file,
                        video,
                        display_index,
                        |_, frame| {
                            let depth = frame.bit_depth();
                            if depth != self.header.bit_depth {
                                return Err("AV1 picture depth differs from its track".into());
                            }
                            let planes = if depth > 8 {
                                YuvPicture::new(
                                    frame.width as u32,
                                    frame.height as u32,
                                    depth,
                                    self.header.chroma,
                                    col,
                                    frame.y16,
                                    frame.u16_plane,
                                    frame.v16_plane,
                                    None,
                                )
                            } else {
                                YuvPicture::from_yuv420p8(
                                    frame.width,
                                    frame.height,
                                    col,
                                    &frame.y,
                                    &frame.u,
                                    &frame.v,
                                )
                            };
                            picture = Some(PrecisionFrame::Yuv(planes.map_err(|e| e.to_string())?));
                            Ok(false)
                        },
                    )?;
                    return picture.ok_or_else(|| "AV1 decoder returned no picture".into());
                }
                if matches!(video.codec.as_str(), "AVdh" | "AVdn") {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return vc3_precision(&sample, w, h, col);
                }
                if video.codec == "vp08" {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    let (fw, fh, y, u, v) =
                        crate::media_pipeline::vp8::decode_vp8_keyframe(&sample)?;
                    if (fw, fh) != (w, h) {
                        return Err("VP8 picture dimensions differ from the track".into());
                    }
                    return Ok(PrecisionFrame::Yuv(
                        disc_library::time_remap::YuvPicture::from_yuv420p8(
                            fw, fh, col, &y, &u, &v,
                        )
                        .map_err(|e| e.to_string())?,
                    ));
                }
                if video.codec == "v210" {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return Ok(PrecisionFrame::Yuv(unpack_v210(&sample, w, h, col)?));
                }
                if let Some(ch) = yuv16_chroma_for_fourcc(video.codec.as_bytes()) {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return Ok(PrecisionFrame::Yuv(unpack_yuv16(&sample, w, h, ch, col)?));
                }
                if video.codec == "png " {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return Ok(PrecisionFrame::Rgb16(decode_png_sample_rgb16(
                        path, &sample, w, h, (!self.header.color_explicit).then_some(frame_color),
                    )?));
                }
                if video.codec == "b64a" {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return Ok(PrecisionFrame::Rgb16(unpack_b64a(&sample, w, h)?));
                }
                if codec_fourcc(&video.codec)
                    .and_then(|code| {
                        disc_library::mezzanine_codecs::ProResProfile::from_fourcc(&code)
                    })
                    .is_some()
                {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    return Ok(PrecisionFrame::Rgb16(decode_prores_rgba16(
                        &sample, w, h, (!self.header.color_explicit).then_some(frame_color),
                    )?));
                }
                if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                    let sample = mp4::read_sample(file, video, dec_idx)?;
                    if let Ok((dw, dh, mut pics)) =
                        crate::legacy_footage::hevc::decode_hvcc_precision(
                            &video.avcc_record,
                            std::slice::from_ref(&sample),
                        )
                    {
                        if dw == w && dh == h {
                            if let Some(f) = pics.pop() {
                                return Ok(PrecisionFrame::Yuv(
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
                        }
                    }
                    // Non-IDR inter HEVC: decode from nearest prior sync sample up to dec_idx.
                    let gop_start = video
                        .sync_samples
                        .iter()
                        .copied()
                        .map(|s| s.saturating_sub(1) as usize)
                        .filter(|&s| s <= dec_idx)
                        .max()
                        .unwrap_or(0);
                    let mut gop_samples = Vec::with_capacity(dec_idx - gop_start + 1);
                    for i in gop_start..=dec_idx {
                        gop_samples.push(mp4::read_sample(file, video, i)?);
                    }
                    let (_, _, mut pics) = crate::legacy_footage::hevc::decode_hvcc_precision(
                        &video.avcc_record,
                        &gop_samples,
                    )?;
                    let f = pics.pop().ok_or("HEVC decoder returned no frame")?;
                    return Ok(PrecisionFrame::Yuv(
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
                // H.264/AVC: seek directly to the nearest prior IDR when a newer
                // keyframe lies ahead of `last_dec`, otherwise advance sequentially.
                let nearest_idr = video
                    .sync_samples
                    .iter()
                    .copied()
                    .map(|s| s.saturating_sub(1) as usize)
                    .filter(|&s| s <= dec_idx)
                    .max()
                    .or_else(|| {
                        if video.sync_samples.is_empty() {
                            mp4::read_sample(file, video, dec_idx)
                                .ok()
                                .filter(|s| avcc_has_idr(s, &video.avcc_record))
                                .map(|_| dec_idx)
                        } else {
                            None
                        }
                    });
                let start_from = match avc_state.as_ref() {
                    Some((last_dec, _))
                        if *last_dec < dec_idx
                            && nearest_idr.is_none_or(|gs| gs <= *last_dec + 1) =>
                    {
                        *last_dec + 1
                    }
                    _ => {
                        let gop_start = nearest_idr.unwrap_or(0);
                        let dec = crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(
                            &video.avcc_record,
                        )?;
                        *avc_state = Some((usize::MAX, dec));
                        gop_start
                    }
                };
                let (last_dec, dec) = avc_state.as_mut().unwrap();
                let mut result = None;
                let mut extra_cached = Vec::new();
                let mut decoded_here = 0usize;
                for i in start_from..=dec_idx {
                    let sample = mp4::read_sample(file, video, i)?;
                    let frame = dec.decode_avcc_sample(&sample)?;
                    decoded_here += 1;
                    *last_dec = i;
                    let pf = PrecisionFrame::Yuv(
                        disc_library::time_remap::YuvPicture::from_yuv420p8(
                            frame.width,
                            frame.height,
                            col,
                            &frame.y,
                            &frame.u,
                            &frame.v,
                        )
                        .map_err(|e| e.to_string())?,
                    );
                    if i == dec_idx {
                        result = Some(pf);
                    } else if dec_idx - i < self.max_cached_frames {
                        extra_cached.push((decode_to_display[i], pf));
                    }
                }
                self.frames_decoded = self.frames_decoded.saturating_add(decoded_here);
                for (disp_i, pf) in extra_cached {
                    self.cache_put(disp_i, pf, self.header.color);
                }
                result.ok_or_else(|| "H.264 decoder returned no picture".into())
            }
            PrecisionReaderBackend::Matroska {
                file,
                index,
                decode_to_display,
                avc_state,
                ..
            } => {
                let dec_idx = index.video_display_to_decode[display_index];
                let (off, len, _) = index.frames[dec_idx];
                let w = index.width;
                let h = index.height;
                let col = index.color;
                match index.codec.as_str() {
                    "V_UNCOMPRESSED" => {
                        let raw = read_raw(file, off, len)?;
                        match &index.fourcc {
                            b"b64a" => Ok(PrecisionFrame::Rgb16(unpack_b64a(&raw, w, h)?)),
                            b"v210" => Ok(PrecisionFrame::Yuv(unpack_v210(&raw, w, h, col)?)),
                            other if yuv16_chroma_for_fourcc(other).is_some() => {
                                let ch = yuv16_chroma_for_fourcc(other).unwrap();
                                Ok(PrecisionFrame::Yuv(unpack_yuv16(&raw, w, h, ch, col)?))
                            }
                            _ => Err("Unsupported Matroska uncompressed FourCC".into()),
                        }
                    }
                    "V_QUICKTIME" => {
                        let raw = read_raw(file, off, len)?;
                        Ok(PrecisionFrame::Rgb16(decode_prores_rgba16(
                            &raw, w, h, (!self.header.color_explicit).then_some(frame_color),
                        )?))
                    }
                    "V_MPEGH/ISO/HEVC" => {
                        let gop_start = (0..=dec_idx)
                            .rev()
                            .find(|&i| index.frames[i].2)
                            .unwrap_or(0);
                        let mut gop_samples = Vec::with_capacity(dec_idx - gop_start + 1);
                        for i in gop_start..=dec_idx {
                            let (fo, fl, _) = index.frames[i];
                            gop_samples.push(read_raw(file, fo, fl)?);
                        }
                        let (_, _, pics) = crate::legacy_footage::hevc::decode_hvcc_precision(
                            &index.private,
                            &gop_samples,
                        )?;
                        let f = pics.into_iter().nth(dec_idx - gop_start)
                            .ok_or("Matroska HEVC returned no requested picture")?;
                        Ok(PrecisionFrame::Yuv(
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
                        ))
                    }
                    "V_MPEG4/ISO/AVC" => {
                        let start_from = match avc_state.as_ref() {
                            Some((last, _)) if *last < dec_idx => *last + 1,
                            _ => {
                                let mut gop_start = 0;
                                for i in (0..=dec_idx).rev() {
                                    let (fo, fl, _) = index.frames[i];
                                    if avcc_has_idr(&read_raw(file, fo, fl)?, &index.private) {
                                        gop_start = i;
                                        break;
                                    }
                                }
                                let dec =
                                    crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(
                                        &index.private,
                                    )?;
                                *avc_state = Some((usize::MAX, dec));
                                gop_start
                            }
                        };
                        let (last_dec, dec) = avc_state.as_mut().unwrap();
                        let mut result = None;
                        let mut extra_cached = Vec::new();
                        for i in start_from..=dec_idx {
                            let (fo, fl, _) = index.frames[i];
                            let raw = read_raw(file, fo, fl)?;
                            let f = dec.decode_avcc_sample(&raw)?;
                            *last_dec = i;
                            let pf = PrecisionFrame::Yuv(
                                disc_library::time_remap::YuvPicture::from_yuv420p8(
                                    f.width, f.height, col, &f.y, &f.u, &f.v,
                                )
                                .map_err(|e| e.to_string())?,
                            );
                            if i == dec_idx {
                                result = Some(pf);
                            } else if dec_idx - i < self.max_cached_frames {
                                extra_cached.push((decode_to_display[i], pf));
                            }
                        }
                        for (idx_i, pf) in extra_cached {
                            self.cache_put(idx_i, pf, self.header.color);
                        }
                        result.ok_or_else(|| "Matroska AVC returned no frame".into())
                    }
                    "V_VP8" => {
                        let raw = read_raw(file, off, len)?;
                        let (fw, fh, y, u, v) =
                            crate::media_pipeline::vp8::decode_vp8_keyframe(&raw)?;
                        if (fw, fh) != (w, h) {
                            return Err("Matroska VP8 picture dimensions differ from track".into());
                        }
                        Ok(PrecisionFrame::Yuv(
                            disc_library::time_remap::YuvPicture::from_yuv420p8(
                                fw, fh, col, &y, &u, &v,
                            )
                            .map_err(|e| e.to_string())?,
                        ))
                    }
                    other => Err(format!("Unsupported Matroska video codec {other}")),
                }
            }
            PrecisionReaderBackend::Avi {
                file,
                index,
                avc_state,
                ..
            } => {
                let (off, len) = index.frames[display_index];
                let w = index.width;
                let h = index.height;
                let col = disc_library::time_remap::ColorMetadata::bt709();
                match &index.encoding {
                    crate::legacy_footage::AviFrameEncoding::V210 => {
                        let raw = read_raw(file, off, len)?;
                        Ok(PrecisionFrame::Yuv(unpack_v210(&raw, w, h, col)?))
                    }
                    crate::legacy_footage::AviFrameEncoding::Yuv16 { chroma } => {
                        let raw = read_raw(file, off, len)?;
                        Ok(PrecisionFrame::Yuv(unpack_yuv16(&raw, w, h, *chroma, col)?))
                    }
                    crate::legacy_footage::AviFrameEncoding::Rgba32 { top_down } => {
                        let raw = read_raw(file, off, len)?;
                        let stride = (w * 4 + 3) & !3;
                        if raw.len() < stride * h {
                            return Err("Truncated 32-bit BGRA AVI frame".into());
                        }
                        let mut rgb = Vec::with_capacity(w * h);
                        let mut alpha = Vec::with_capacity(w * h);
                        for y in 0..h {
                            let sy = if *top_down { y } else { h - 1 - y };
                            for x in 0..w {
                                let at = sy * stride + x * 4;
                                rgb.push(disc_library::time_remap::Colour::new(
                                    u16::from(raw[at + 2]) * 257,
                                    u16::from(raw[at + 1]) * 257,
                                    u16::from(raw[at]) * 257,
                                ));
                                alpha.push(u16::from(raw[at + 3]) * 257);
                            }
                        }
                        Ok(PrecisionFrame::Rgb16(
                            disc_library::time_remap::Picture::with_alpha(
                                w as u32,
                                h as u32,
                                rgb,
                                Some(alpha),
                            )
                            .map_err(|e| e.to_string())?,
                        ))
                    }
                    crate::legacy_footage::AviFrameEncoding::Rgb24 { top_down } => {
                        let raw = read_raw(file, off, len)?;
                        let stride = (w * 3 + 3) & !3;
                        if raw.len() < stride * h {
                            return Err("Truncated 24-bit BGR AVI frame".into());
                        }
                        let mut rgb = Vec::with_capacity(w * h);
                        for y in 0..h {
                            let sy = if *top_down { y } else { h - 1 - y };
                            for x in 0..w {
                                let at = sy * stride + x * 3;
                                rgb.push(disc_library::time_remap::Colour::new(
                                    u16::from(raw[at + 2]) * 257,
                                    u16::from(raw[at + 1]) * 257,
                                    u16::from(raw[at]) * 257,
                                ));
                            }
                        }
                        Ok(PrecisionFrame::Rgb16(
                            disc_library::time_remap::Picture::with_alpha(
                                w as u32, h as u32, rgb, None,
                            )
                            .map_err(|e| e.to_string())?,
                        ))
                    }
                    crate::legacy_footage::AviFrameEncoding::H264Avcc { avcc } => {
                        let start_from = match avc_state.as_ref() {
                            Some((last, _)) if *last < display_index => *last + 1,
                            _ => {
                                let dec =
                                    crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(
                                        avcc,
                                    )?;
                                *avc_state = Some((usize::MAX, dec));
                                0
                            }
                        };
                        let (last_dec, dec) = avc_state.as_mut().unwrap();
                        let mut result = None;
                        let mut extra_cached = Vec::new();
                        for i in start_from..=display_index {
                            let (fo, fl) = index.frames[i];
                            let raw = read_raw(file, fo, fl)?;
                            let f = dec.decode_avcc_sample(&raw)?;
                            *last_dec = i;
                            let pf = PrecisionFrame::Yuv(
                                disc_library::time_remap::YuvPicture::from_yuv420p8(
                                    f.width, f.height, col, &f.y, &f.u, &f.v,
                                )
                                .map_err(|e| e.to_string())?,
                            );
                            if i == display_index {
                                result = Some(pf);
                            } else if display_index - i < self.max_cached_frames {
                                extra_cached.push((i, pf));
                            }
                        }
                        for (idx_i, pf) in extra_cached {
                            self.cache_put(idx_i, pf, self.header.color);
                        }
                        result.ok_or_else(|| "AVI H.264 returned no frame".into())
                    }
                }
            }
        }
    }

    pub fn read_audio_track(
        &mut self,
        index: usize,
        budget_bytes: Option<u64>,
    ) -> Result<(Soundtrack, u64), String> {
        if index >= self.header.audio_tracks {
            return Err(format!(
                "Audio track {index} exceeds available track count {}",
                self.header.audio_tracks
            ));
        }
        match &mut self.backend {
            PrecisionReaderBackend::Mp4 { path, .. } => {
                let (sound, read, peak) = read_mp4_audio_track(path, index, budget_bytes)?;
                self.bytes_read = self.bytes_read.saturating_add(read);
                Ok((sound, peak))
            }
            PrecisionReaderBackend::Matroska { path, .. } => {
                let (sound, read, peak) =
                    crate::legacy_footage::read_matroska_audio_track(path, index, budget_bytes)?;
                self.bytes_read = self.bytes_read.saturating_add(read);
                Ok((sound, peak))
            }
            PrecisionReaderBackend::Avi { path, .. } => {
                let (sound, read, peak) =
                    crate::legacy_footage::read_avi_audio_track(path, index, budget_bytes)?;
                self.bytes_read = self.bytes_read.saturating_add(read);
                Ok((sound, peak))
            }
            PrecisionReaderBackend::Loaded { audio, .. } => {
                if index < audio.len() {
                    let s = audio[index].clone();
                    let peak = (s.samples.len() * std::mem::size_of::<f32>()) as u64;
                    Ok((s, peak))
                } else {
                    Err(format!("Loaded audio track {index} missing"))
                }
            }
        }
    }

    pub fn read_audio_tracks(&mut self) -> Result<Vec<Soundtrack>, String> {
        if self.header.audio_tracks == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(self.header.audio_tracks);
        let mut leases = Vec::with_capacity(self.header.audio_tracks);
        for idx in 0..self.header.audio_tracks {
            let budget = active_mp4_audio_budget();
            let (sound, _) = self.read_audio_track(idx, budget)?;
            let lease = disc_library::memory_budget::reserve_host_memory(
                soundtrack_resident_bytes(&sound),
                0,
            )?;
            leases.push(lease);
            out.push(sound);
        }
        Ok(out)
    }
}

pub(crate) fn precision_frame_bytes(frame: &PrecisionFrame) -> u64 {
    match frame {
        PrecisionFrame::Yuv(y) => {
            let samples = y.y().len()
                + y.cb().len()
                + y.cr().len()
                + y.alpha().map_or(0, <[u16]>::len);
            (samples * std::mem::size_of::<u16>()) as u64
        }
        PrecisionFrame::Rgb16(p) => {
            let pixels = (p.width() as usize).saturating_mul(p.height() as usize);
            let per_px = if p.has_alpha() { 8usize } else { 6usize };
            (pixels * per_px) as u64
        }
    }
}

/// Progress snapshot reported to a caller-supplied budget guard BEFORE
/// allocating the next decoded picture or buffer during fallback decode.
#[derive(Clone, Copy, Debug)]
pub struct DecodeBudgetProgress {
    pub width: usize,
    pub height: usize,
    pub frame_count: usize,
    pub is_native_yuv: bool,
    pub audio_bytes: u64,
    pub live_bytes: u64,
}

fn soundtracks_resident_bytes(audio: &[Soundtrack]) -> Result<u64, String> {
    let mut total = 0u64;
    for sound in audio {
        let track = u64::try_from(sound.samples.len())
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or("Decoded audio track size overflows memory accounting")?;
        total = total
            .checked_add(track)
            .ok_or("Decoded audio footprint overflows memory accounting")?;
    }
    Ok(total)
}

fn drain_mpeg2_precision_pictures(
    decoder: &mut Mpeg2Reader,
    frames: &mut Vec<PrecisionFrame>,
    width: &mut usize,
    height: &mut usize,
    audio_bytes: u64,
    extra_live_bytes: u64,
    admit: &mut dyn FnMut(DecodeBudgetProgress) -> Result<(), String>,
) -> Result<(), String> {
    loop {
        let pictures = decoder.next_pictures_admitted(|_, _| Ok(()))?;
        if pictures.is_empty() {
            break;
        }
        for picture in pictures {
            if *width != 0 && (picture.width, picture.height) != (*width, *height) {
                return Err("Picture dimensions change within the source".into());
            }
            *width = picture.width;
            *height = picture.height;
            let pixels = u64::try_from(*width)
                .ok()
                .and_then(|w| w.checked_mul(u64::try_from(*height).ok()?))
                .ok_or("MPEG picture dimensions overflow memory accounting")?;
            let rgb16_bytes = pixels
                .checked_mul(6)
                .ok_or("MPEG RGB16 frame size overflows memory accounting")?;
            let rgb24_scratch = pixels
                .checked_mul(3)
                .ok_or("MPEG RGB24 scratch overflows memory accounting")?;
            let next_count = frames
                .len()
                .checked_add(1)
                .ok_or("MPEG frame count overflows memory accounting")?;
            let next_frames_bytes = rgb16_bytes
                .checked_mul(
                    u64::try_from(next_count)
                        .map_err(|_| "MPEG frame count overflows memory accounting")?,
                )
                .ok_or("MPEG video memory footprint overflows memory accounting")?;
            let input_bytes = u64::try_from(decoder.input_bytes()).unwrap_or(u64::MAX);
            let live_bytes = next_frames_bytes
                .checked_add(rgb24_scratch)
                .and_then(|b| b.checked_add(input_bytes))
                .and_then(|b| b.checked_add(audio_bytes))
                .and_then(|b| b.checked_add(extra_live_bytes))
                .ok_or("MPEG decode working set overflows memory accounting")?;
            admit(DecodeBudgetProgress {
                width: *width,
                height: *height,
                frame_count: next_count,
                is_native_yuv: false,
                audio_bytes,
                live_bytes,
            })?;
            let rgb = color::yuv420p_to_rgb24(
                &picture.y,
                &picture.cb,
                &picture.cr,
                *width,
                *height,
            )?;
            let pic = disc_library::time_remap::Picture::from_rgb24(*width, *height, &rgb)
                .map_err(|e| e.to_string())?;
            drop(rgb);
            frames.push(PrecisionFrame::Rgb16(pic));
        }
    }
    Ok(())
}

fn read_mpeg_precision_budgeted(
    path: &Path,
    program: bool,
    admit: &mut dyn FnMut(DecodeBudgetProgress) -> Result<(), String>,
) -> Result<PrecisionClip, String> {
    let info = source::probe(path)?;
    let mut decoder = Mpeg2Reader::new();
    let mut frames = Vec::new();
    let mut raw_audio: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut raw_audio_bytes = 0u64;
    let (mut width, mut height) = (0usize, 0usize);

    if program {
        let mut demux = PsDemuxer::open(path)?.all_audio();
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                EsKind::Video => {
                    let current_frames_bytes = u64::try_from(width)
                        .ok()
                        .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
                        .and_then(|p| p.checked_mul(6))
                        .and_then(|b| b.checked_mul(u64::try_from(frames.len()).ok()?))
                        .unwrap_or(0);
                    let next_input = u64::try_from(decoder.input_bytes())
                        .unwrap_or(u64::MAX)
                        .saturating_add(u64::try_from(chunk.data.len()).unwrap_or(u64::MAX));
                    let live_bytes = current_frames_bytes
                        .checked_add(next_input)
                        .and_then(|b| b.checked_add(raw_audio_bytes))
                        .ok_or("MPEG program stream buffer overflows memory accounting")?;
                    admit(DecodeBudgetProgress {
                        width,
                        height,
                        frame_count: frames.len(),
                        is_native_yuv: false,
                        audio_bytes: raw_audio_bytes,
                        live_bytes,
                    })?;
                    decoder.push(&chunk.data);
                    drain_mpeg2_precision_pictures(
                        &mut decoder,
                        &mut frames,
                        &mut width,
                        &mut height,
                        raw_audio_bytes,
                        0,
                        admit,
                    )?;
                }
                EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    let next_audio = raw_audio_bytes
                        .checked_add(u64::try_from(chunk.data.len()).unwrap_or(u64::MAX))
                        .ok_or("MPEG audio stream buffer overflows memory accounting")?;
                    let current_frames_bytes = u64::try_from(width)
                        .ok()
                        .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
                        .and_then(|p| p.checked_mul(6))
                        .and_then(|b| b.checked_mul(u64::try_from(frames.len()).ok()?))
                        .unwrap_or(0);
                    let live_bytes = current_frames_bytes
                        .checked_add(u64::try_from(decoder.input_bytes()).unwrap_or(u64::MAX))
                        .and_then(|b| b.checked_add(next_audio))
                        .ok_or("MPEG program stream buffer overflows memory accounting")?;
                    admit(DecodeBudgetProgress {
                        width,
                        height,
                        frame_count: frames.len(),
                        is_native_yuv: false,
                        audio_bytes: next_audio,
                        live_bytes,
                    })?;
                    raw_audio_bytes = next_audio;
                    if let Some((_, bytes)) = raw_audio.iter_mut().find(|(track, _)| *track == id) {
                        bytes.extend_from_slice(&chunk.data);
                    } else {
                        raw_audio.push((id, chunk.data));
                    }
                }
            }
        }
    } else {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let current_frames_bytes = u64::try_from(width)
                .ok()
                .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
                .and_then(|p| p.checked_mul(6))
                .and_then(|b| b.checked_mul(u64::try_from(frames.len()).ok()?))
                .unwrap_or(0);
            let next_input = u64::try_from(decoder.input_bytes())
                .unwrap_or(u64::MAX)
                .saturating_add(n as u64);
            let live_bytes = current_frames_bytes
                .checked_add(next_input)
                .ok_or("MPEG elementary stream buffer overflows memory accounting")?;
            admit(DecodeBudgetProgress {
                width,
                height,
                frame_count: frames.len(),
                is_native_yuv: false,
                audio_bytes: 0,
                live_bytes,
            })?;
            decoder.push(&buf[..n]);
            drain_mpeg2_precision_pictures(
                &mut decoder,
                &mut frames,
                &mut width,
                &mut height,
                0,
                0,
                admit,
            )?;
        }
    }

    decoder.finish();
    drain_mpeg2_precision_pictures(
        &mut decoder,
        &mut frames,
        &mut width,
        &mut height,
        raw_audio_bytes,
        0,
        admit,
    )?;
    drop(decoder);

    let frames_bytes = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
        .and_then(|p| p.checked_mul(6))
        .and_then(|b| b.checked_mul(u64::try_from(frames.len()).ok()?))
        .unwrap_or(0);
    let mut soundtracks = Vec::with_capacity(raw_audio.len());
    let mut decoded_audio_bytes = 0u64;
    for (id, bytes) in raw_audio {
        let compressed_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let (mut track, number) = if (0xC0..=0xDF).contains(&id) {
            (pcm_from_mp2(&bytes)?, id - 0xC0 + 1)
        } else {
            (pcm_from_ac3(&bytes)?, id - 0x80 + 1)
        };
        drop(bytes);
        raw_audio_bytes = raw_audio_bytes.saturating_sub(compressed_len);
        let track_bytes = u64::try_from(track.samples.len())
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or("Decoded MPEG audio size overflows memory accounting")?;
        decoded_audio_bytes = decoded_audio_bytes
            .checked_add(track_bytes)
            .ok_or("Decoded MPEG audio footprint overflows memory accounting")?;
        let live_bytes = frames_bytes
            .checked_add(decoded_audio_bytes)
            .and_then(|b| b.checked_add(raw_audio_bytes))
            .ok_or("MPEG audio working set overflows memory accounting")?;
        admit(DecodeBudgetProgress {
            width,
            height,
            frame_count: frames.len(),
            is_native_yuv: false,
            audio_bytes: decoded_audio_bytes,
            live_bytes,
        })?;
        track.name = format!("Sound {number}");
        track.language = dvd_language(path, id).unwrap_or(*b"und");
        soundtracks.push(track);
    }
    soundtracks.sort_by_key(|track| if track.language == *b"eng" { 0 } else { 1 });

    if frames.is_empty() {
        if !soundtracks.is_empty() {
            return Ok(PrecisionClip {
                width: 0,
                height: 0,
                fps: (0, 1),
                bit_depth: 8,
                chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
                has_alpha: false,
                color: disc_library::time_remap::ColorMetadata::bt709(),
                frames: Vec::new(),
                audio: soundtracks,
            });
        }
        return Err("The source contains no decodable pictures".into());
    }

    Ok(PrecisionClip {
        width,
        height,
        fps: info.fps,
        bit_depth: 8,
        chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
        has_alpha: false,
        color: disc_library::time_remap::ColorMetadata::bt709(),
        frames,
        audio: soundtracks,
    })
}

fn read_transport_precision_budgeted(
    path: &Path,
    admit: &mut dyn FnMut(DecodeBudgetProgress) -> Result<(), String>,
) -> Result<PrecisionClip, String> {
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    admit(DecodeBudgetProgress {
        width: 0,
        height: 0,
        frame_count: 0,
        is_native_yuv: false,
        audio_bytes: 0,
        live_bytes: file_len,
    })?;
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let tracks = transport::demux(&bytes)?;
    drop(bytes);

    let mut video: Option<(transport::Codec, Vec<u8>)> = None;
    let mut audio = Vec::new();
    let mut audio_bytes = 0u64;
    for track in tracks {
        match track.codec {
            transport::Codec::Video | transport::Codec::H264 => {
                if video.is_none() {
                    video = Some((track.codec, track.bytes));
                }
            }
            transport::Codec::Pgs => {}
            transport::Codec::Hevc | transport::Codec::Vc1 => {
                return Err(
                    "This transport video codec is only supported in lossless preservation mode"
                        .into(),
                );
            }
            codec => {
                let mut sound = match codec {
                    transport::Codec::Ac3 => pcm_from_ac3(&track.bytes)?,
                    transport::Codec::MpegAudio => pcm_from_mp2(&track.bytes)?,
                    transport::Codec::Aac => decode_adts(&track.bytes)?,
                    transport::Codec::Eac3
                    | transport::Codec::Dts
                    | transport::Codec::TrueHd
                    | transport::Codec::Lpcm => {
                        return Err(format!(
                            "Unsupported transport audio codec {codec:?} on PID {}",
                            track.pid
                        ));
                    }
                    transport::Codec::Video
                    | transport::Codec::H264
                    | transport::Codec::Hevc
                    | transport::Codec::Vc1
                    | transport::Codec::Pgs => unreachable!(),
                };
                let track_bytes = u64::try_from(sound.samples.len())
                    .ok()
                    .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
                    .ok_or("Transport audio size overflows memory accounting")?;
                audio_bytes = audio_bytes
                    .checked_add(track_bytes)
                    .ok_or("Transport audio footprint overflows memory accounting")?;
                admit(DecodeBudgetProgress {
                    width: 0,
                    height: 0,
                    frame_count: 0,
                    is_native_yuv: false,
                    audio_bytes,
                    live_bytes: audio_bytes.saturating_add(
                        video
                            .as_ref()
                            .map_or(0, |(_, v)| u64::try_from(v.len()).unwrap_or(u64::MAX)),
                    ),
                })?;
                sound.language = track.language;
                sound.name = format!("Sound {}", track.pid);
                audio.push(sound);
            }
        }
    }
    audio.sort_by_key(|track| if track.language.eq_ignore_ascii_case(b"eng") { 0 } else { 1 });

    match video {
        Some((transport::Codec::Video, video_bytes)) => {
            let sequence = crate::media_pipeline::mpeg2::find_sequence_header(&video_bytes)
                .ok_or("Transport stream has no MPEG-2 sequence header")?;
            let fps = (sequence.frame_rate_num, sequence.frame_rate_den);
            let mut decoder = Mpeg2Reader::new();
            let mut frames = Vec::new();
            let (mut width, mut height) = (0usize, 0usize);
            for chunk in video_bytes.chunks(64 * 1024) {
                decoder.push(chunk);
                drain_mpeg2_precision_pictures(
                    &mut decoder,
                    &mut frames,
                    &mut width,
                    &mut height,
                    audio_bytes,
                    u64::try_from(video_bytes.len()).unwrap_or(u64::MAX),
                    admit,
                )?;
            }
            drop(video_bytes);
            decoder.finish();
            drain_mpeg2_precision_pictures(
                &mut decoder,
                &mut frames,
                &mut width,
                &mut height,
                audio_bytes,
                0,
                admit,
            )?;
            if frames.is_empty() {
                return Err("The source contains no decodable pictures".into());
            }
            Ok(PrecisionClip {
                width,
                height,
                fps,
                bit_depth: 8,
                chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
                has_alpha: false,
                color: disc_library::time_remap::ColorMetadata::bt709(),
                frames,
                audio,
            })
        }
        Some((transport::Codec::H264, video_bytes)) => {
            let mut decoder =
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&video_bytes)?;
            let yuv_frames = decoder.decode_annexb_stream(&video_bytes)?;
            drop(video_bytes);
            if yuv_frames.is_empty() {
                return Err("Transport stream contains no decodable H.264 pictures".into());
            }
            let width = yuv_frames[0].width;
            let height = yuv_frames[0].height;
            let total = yuv_frames.len();
            let pixels = u64::try_from(width)
                .ok()
                .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
                .ok_or("Transport H.264 dimensions overflow memory accounting")?;
            let rgb16_bytes = pixels
                .checked_mul(6)
                .ok_or("Transport H.264 RGB16 size overflows memory accounting")?;
            let rgb24_scratch = pixels
                .checked_mul(3)
                .ok_or("Transport H.264 scratch overflows memory accounting")?;
            let mut frames = Vec::with_capacity(total);
            for (idx, picture) in yuv_frames.into_iter().enumerate() {
                if (picture.width, picture.height) != (width, height) {
                    return Err("Picture dimensions change within the source".into());
                }
                let converted_bytes = rgb16_bytes
                    .checked_mul(u64::try_from(idx + 1).map_err(|_| "Frame count overflow")?)
                    .ok_or("Transport H.264 video size overflows memory accounting")?;
                let live_bytes = converted_bytes
                    .checked_add(rgb24_scratch)
                    .and_then(|b| b.checked_add(audio_bytes))
                    .ok_or("Transport H.264 working set overflows memory accounting")?;
                admit(DecodeBudgetProgress {
                    width,
                    height,
                    frame_count: total,
                    is_native_yuv: false,
                    audio_bytes,
                    live_bytes,
                })?;
                let rgb = color::yuv420p_to_rgb24(&picture.y, &picture.u, &picture.v, width, height)?;
                let pic = disc_library::time_remap::Picture::from_rgb24(width, height, &rgb)
                    .map_err(|e| e.to_string())?;
                drop(rgb);
                frames.push(PrecisionFrame::Rgb16(pic));
            }
            Ok(PrecisionClip {
                width,
                height,
                fps: (25, 1),
                bit_depth: 8,
                chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
                has_alpha: false,
                color: disc_library::time_remap::ColorMetadata::bt709(),
                frames,
                audio,
            })
        }
        None if !audio.is_empty() => Ok(PrecisionClip {
            width: 0,
            height: 0,
            fps: (0, 1),
            bit_depth: 8,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
            has_alpha: false,
            color: disc_library::time_remap::ColorMetadata::bt709(),
            frames: Vec::new(),
            audio,
        }),
        _ => Err("Transport stream has no media tracks".into()),
    }
}

/// Read a media file while preserving native planar bit depth (8/10/12/16-bit),
/// chroma subsampling (4:2:0 / 4:2:2 / 4:4:4), alpha, and colourimetry when
/// carried by the source container (MP4, MOV, MKV, AVI), and falling back
/// cleanly across all legacy formats (MPEG-2, TS, FLV, DV, Bink, Smacker, ASF,
/// audio-only).
pub fn read_precision(path: &Path) -> Result<PrecisionClip, String> {
    read_precision_budgeted(path, |_| Ok(()))
}

/// Like [`read_precision`], while invoking `admit` BEFORE allocating fallback
/// decode buffers and frames so callers can enforce an active R16 memory
/// budget before over-allocation occurs.
pub fn read_precision_budgeted(
    path: &Path,
    mut admit: impl FnMut(DecodeBudgetProgress) -> Result<(), String>,
) -> Result<PrecisionClip, String> {
    if path.extension().is_some_and(|ext| {
        ["mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::read_tracks(path).is_ok()
    {
        return read_mp4_precision(path);
    }
    if let Ok(kind) = source::detect(path) {
        match kind {
            SourceKind::Mp4 => return read_mp4_precision(path),
            SourceKind::Matroska => return crate::legacy_footage::read_matroska_precision(path),
            SourceKind::Avi => {
                return crate::legacy_footage::read_avi_precision_budgeted(path, &mut admit)
            }
            SourceKind::ProgramStream => {
                return read_mpeg_precision_budgeted(path, true, &mut admit)
            }
            SourceKind::Mpeg2Elementary => {
                return read_mpeg_precision_budgeted(path, false, &mut admit)
            }
            SourceKind::TransportStream => {
                return read_transport_precision_budgeted(path, &mut admit)
            }
            _ => {}
        }
    }
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    admit(DecodeBudgetProgress {
        width: 0,
        height: 0,
        frame_count: 0,
        is_native_yuv: false,
        audio_bytes: 0,
        live_bytes: file_len,
    })?;
    let Clip {
        width,
        height,
        fps,
        frames: rgb_frames,
        audio,
    } = read(path)?;
    let audio_bytes = soundtracks_resident_bytes(&audio)?;
    let total = rgb_frames.len();
    let pixels = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(u64::try_from(height).ok()?))
        .ok_or("Clip picture dimensions overflow memory accounting")?;
    let rgb24_frame = pixels
        .checked_mul(3)
        .ok_or("RGB24 frame size overflows memory accounting")?;
    let rgb16_frame = pixels
        .checked_mul(6)
        .ok_or("RGB16 frame size overflows memory accounting")?;
    let mut frames = Vec::with_capacity(total);
    for (idx, rgb) in rgb_frames.into_iter().enumerate() {
        let converted = rgb16_frame
            .checked_mul(u64::try_from(idx + 1).map_err(|_| "Frame index overflow")?)
            .ok_or("RGB16 conversion size overflows memory accounting")?;
        let remaining = rgb24_frame
            .checked_mul(
                u64::try_from(total.saturating_sub(idx)).map_err(|_| "Frame count overflow")?,
            )
            .ok_or("RGB24 remaining buffer size overflows memory accounting")?;
        let live_bytes = converted
            .checked_add(remaining)
            .and_then(|b| b.checked_add(audio_bytes))
            .ok_or("Sequential fallback working set overflows memory accounting")?;
        admit(DecodeBudgetProgress {
            width,
            height,
            frame_count: total,
            is_native_yuv: false,
            audio_bytes,
            live_bytes,
        })?;
        let pic = disc_library::time_remap::Picture::from_rgb24(width, height, &rgb)
            .map_err(|e| e.to_string())?;
        drop(rgb);
        frames.push(PrecisionFrame::Rgb16(pic));
    }
    Ok(PrecisionClip {
        width,
        height,
        fps,
        bit_depth: 8,
        chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
        has_alpha: false,
        color: disc_library::time_remap::ColorMetadata::bt709(),
        frames,
        audio,
    })
}

pub(crate) struct CompressedAudioTrack {
    pub spec: AudioTrackSpec,
    pub samples: Vec<Vec<u8>>,
    pub durations: Vec<u32>,
    pub media_start: u64,
    pub video_delay_ms: u64,
    pub audio_delay_ms: u64,
}

pub(crate) fn mp4_compressed_audio(path: &Path) -> Result<Option<Vec<CompressedAudioTrack>>, String> {
    let tracks = mp4::read_tracks(path)?;
    let mut sounds: Vec<_> = tracks.iter().filter(|track| track.handler == *b"soun").collect();
    sounds.sort_by_key(|track| match (track.language == *b"eng", track.enabled) {
        (true, true) => 0, (true, false) => 1, (false, true) => 2, (false, false) => 3,
    });
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut result = Vec::new();
    for track in sounds {
        // An unstarted track must not force a lossy re-encode of its peers.
        if track.sizes.is_empty() && track.sample_durations.is_empty() {
            continue;
        }
        if track.codec != "mp4a" { return Ok(None); }
        let (rate, channels) =
            crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
        if !matches!(channels, 1 | 2 | 6) { return Ok(None); }
        if track.timescale != rate || track.sample_durations.is_empty() { return Ok(None); }
        if track.sample_durations.iter().any(|duration| *duration == 0)
            || track.sizes.len() != track.sample_durations.len() { return Ok(None); }
        let mut samples = Vec::with_capacity(track.sizes.len());
        for index in 0..track.sizes.len() { samples.push(mp4::read_sample(&mut file, track, index)?); }
        result.push(CompressedAudioTrack { spec: AudioTrackSpec::aac(
            &track.name, track.language, rate, channels, track.audio_specific_config),
            samples, durations: track.sample_durations.clone(), media_start: track.media_start,
            audio_delay_ms: track.start_delay_ms,
            video_delay_ms: tracks.iter().find(|track| track.is_video()).map_or(0, |t| t.start_delay_ms) });
    }
    Ok(Some(result))
}

pub(crate) fn skip_id3v2_prefix(data: &[u8]) -> usize {
    if data.len() >= 10
        && &data[..3] == b"ID3"
        && data[6] < 0x80
        && data[7] < 0x80
        && data[8] < 0x80
        && data[9] < 0x80
    {
        let size = ((usize::from(data[6]) << 21)
            | (usize::from(data[7]) << 14)
            | (usize::from(data[8]) << 7)
            | usize::from(data[9]))
            + 10
            + if data[5] & 0x10 != 0 { 10 } else { 0 };
        size.min(data.len())
    } else {
        0
    }
}

pub(crate) fn decode_adts(data: &[u8]) -> Result<Soundtrack, String> {
    let mut offset = skip_id3v2_prefix(data);
    let mut samples = Vec::new();
    let mut format = None;
    while offset < data.len() {
        if data[offset..].iter().all(|&b| b == 0) {
            break;
        }
        if data[offset..].starts_with(b"TAG") && data.len() - offset == 128 {
            break;
        }
        let header = data
            .get(offset..offset + 7)
            .ok_or("Truncated AAC frame header")?;
        if header[0] != 0xff || header[1] & 0xf0 != 0xf0 || header[1] & 0x06 != 0 {
            return Err("Invalid AAC frame sync".into());
        }
        let profile = (header[2] >> 6) & 0x03;
        if profile != 1 {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let rate = match (header[2] >> 2) & 0x0f {
            0 => 96_000,
            1 => 88_200,
            2 => 64_000,
            3 => 48_000,
            4 => 44_100,
            5 => 32_000,
            6 => 24_000,
            7 => 22_050,
            8 => 16_000,
            9 => 12_000,
            10 => 11_025,
            11 => 8_000,
            12 => 7_350,
            _ => return Err("Unsupported AAC sample rate".into()),
        };
        let raw_ch = ((header[2] & 1) << 2) | (header[3] >> 6);
        let channels = match raw_ch {
            0 => 2usize,
            n @ 1..=6 => usize::from(n),
            7 => 8usize,
            _ => return Err("Unsupported AAC channel layout".into()),
        };
        if format.is_some_and(|old| old != (rate, channels)) {
            return Err("AAC format changes within the file".into());
        }
        format = Some((rate, channels));
        let raw_blocks = usize::from(header[6] & 0x03) + 1;
        let length = (usize::from(header[3] & 0x03) << 11)
            | (usize::from(header[4]) << 3)
            | usize::from(header[5] >> 5);
        let no_crc = header[1] & 1 != 0;
        let header_len = if no_crc {
            7
        } else if raw_blocks == 1 {
            9
        } else {
            7 + 2 * raw_blocks
        };
        if length < header_len {
            return Err("Invalid AAC frame length".into());
        }
        let frame = data
            .get(offset + header_len..offset + length)
            .ok_or("Truncated AAC frame")?;
        if raw_blocks == 1 {
            samples.push(frame.to_vec());
        } else if !no_crc && header_len <= length {
            // Multiple raw data blocks with per-block 16-bit offsets in ADTS CRC header.
            let hdr_full = data
                .get(offset..offset + header_len)
                .ok_or("Truncated AAC frame header")?;
            let mut starts = vec![0usize];
            for blk in 0..(raw_blocks - 1) {
                let pos_off = 7 + blk * 2;
                let rel = usize::from(u16::from_be_bytes([hdr_full[pos_off], hdr_full[pos_off + 1]]));
                starts.push(rel.saturating_sub(header_len).min(frame.len()));
            }
            starts.push(frame.len().saturating_sub(2));
            for w in starts.windows(2) {
                if w[1] > w[0] {
                    samples.push(frame[w[0]..w[1]].to_vec());
                }
            }
        } else {
            samples.push(frame.to_vec());
        }
        offset = offset
            .checked_add(length)
            .ok_or("AAC file offset overflow")?;
    }
    let (rate, channels) = format.ok_or("The AAC file has no frames")?;
    let pcm = crate::media_pipeline::aac_lc::decode_audio_with_rate(&samples, channels, rate)?;
    Ok(Soundtrack::new(rate, channels, pcm))
}

fn read_adts(path: &Path) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    Ok(Clip {
        width: 0,
        height: 0,
        fps: (0, 1),
        frames: Vec::new(),
        audio: vec![decode_adts(&data)?],
    })
}

/// Stream at most `max_frames` PCM frames from an ADTS AAC file (with optional
/// leading ID3v2 tag) without reading the entire file into memory.
fn read_adts_prefix(path: &Path, max_frames: usize) -> Result<(Soundtrack, u64), String> {
    use std::io::{Read, Seek, SeekFrom};

    if max_frames == 0 {
        return Err("Bounded ADTS read requires max_frames > 0".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;
    let mut probe = [0u8; 10];
    let n = file.read(&mut probe).map_err(|e| e.to_string())?;
    bytes_read += n as u64;
    let start_offset = if n >= 10
        && &probe[..3] == b"ID3"
        && probe[6] < 0x80
        && probe[7] < 0x80
        && probe[8] < 0x80
        && probe[9] < 0x80
    {
        ((u64::from(probe[6]) << 21)
            | (u64::from(probe[7]) << 14)
            | (u64::from(probe[8]) << 7)
            | u64::from(probe[9]))
            + 10
            + if probe[5] & 0x10 != 0 { 10 } else { 0 }
    } else {
        0
    };
    file.seek(SeekFrom::Start(start_offset))
        .map_err(|e| e.to_string())?;

    let mut decoder: Option<(u32, usize, crate::media_pipeline::aac_lc::AacLcStreamDecoder)> = None;
    let mut pcm: Vec<f32> = Vec::new();
    let mut frame_pcm: Vec<f32> = Vec::new();
    let mut decoded_frames = 0usize;

    while decoded_frames < max_frames {
        let mut header = [0u8; 7];
        match file.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        }
        bytes_read += 7;
        if header.iter().all(|&b| b == 0) || &header[..3] == b"TAG" {
            break;
        }
        if header[0] != 0xff || header[1] & 0xf0 != 0xf0 || header[1] & 0x06 != 0 {
            return Err("Invalid AAC frame sync".into());
        }
        let profile = (header[2] >> 6) & 0x03;
        if profile != 1 {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let rate = match (header[2] >> 2) & 0x0f {
            0 => 96_000,
            1 => 88_200,
            2 => 64_000,
            3 => 48_000,
            4 => 44_100,
            5 => 32_000,
            6 => 24_000,
            7 => 22_050,
            8 => 16_000,
            9 => 12_000,
            10 => 11_025,
            11 => 8_000,
            12 => 7_350,
            _ => return Err("Unsupported AAC sample rate".into()),
        };
        let raw_ch = ((header[2] & 1) << 2) | (header[3] >> 6);
        let channels = match raw_ch {
            0 => 2usize,
            n @ 1..=6 => usize::from(n),
            7 => 8usize,
            _ => return Err("Unsupported AAC channel layout".into()),
        };
        let raw_blocks = usize::from(header[6] & 0x03) + 1;
        let length = (usize::from(header[3] & 0x03) << 11)
            | (usize::from(header[4]) << 3)
            | usize::from(header[5] >> 5);
        let no_crc = header[1] & 1 != 0;
        let header_len = if no_crc {
            7
        } else if raw_blocks == 1 {
            9
        } else {
            7 + 2 * raw_blocks
        };
        if length < header_len {
            return Err("Invalid AAC frame length".into());
        }
        let mut rest = vec![0u8; length - 7];
        file.read_exact(&mut rest)
            .map_err(|_| "Truncated AAC frame".to_owned())?;
        bytes_read += rest.len() as u64;

        let (_, ch, dec) = match decoder.as_mut() {
            Some(existing) => {
                if existing.0 != rate || existing.1 != channels {
                    return Err("AAC format changes within the file".into());
                }
                existing
            }
            None => {
                let d = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(channels, rate)?;
                decoder.insert((rate, channels, d))
            }
        };
        let payload = &rest[(header_len - 7)..];
        if raw_blocks == 1 {
            frame_pcm.clear();
            dec.decode_frame(payload, &mut frame_pcm)?;
            let avail = frame_pcm.len() / *ch;
            let take = avail.min(max_frames - decoded_frames);
            pcm.extend_from_slice(&frame_pcm[..take * *ch]);
            decoded_frames += take;
        } else if !no_crc && header_len <= length {
            let mut starts = vec![0usize];
            for blk in 0..(raw_blocks - 1) {
                let pos_off = blk * 2;
                let rel = usize::from(u16::from_be_bytes([rest[pos_off], rest[pos_off + 1]]));
                starts.push(rel.saturating_sub(header_len).min(payload.len()));
            }
            starts.push(payload.len().saturating_sub(2));
            for w in starts.windows(2) {
                if w[1] > w[0] && decoded_frames < max_frames {
                    frame_pcm.clear();
                    dec.decode_frame(&payload[w[0]..w[1]], &mut frame_pcm)?;
                    let avail = frame_pcm.len() / *ch;
                    let take = avail.min(max_frames - decoded_frames);
                    pcm.extend_from_slice(&frame_pcm[..take * *ch]);
                    decoded_frames += take;
                }
            }
        } else {
            frame_pcm.clear();
            dec.decode_frame(payload, &mut frame_pcm)?;
            let avail = frame_pcm.len() / *ch;
            let take = avail.min(max_frames - decoded_frames);
            pcm.extend_from_slice(&frame_pcm[..take * *ch]);
            decoded_frames += take;
        }
    }
    let (rate, channels, _) = decoder.ok_or("The AAC file has no frames")?;
    if pcm.is_empty() {
        return Err("The AAC file decoded zero frames".into());
    }
    Ok((Soundtrack::new(rate, channels, pcm), bytes_read))
}

/// Stream at most `max_frames` PCM frames from a bare AC-3 elementary file by
/// decoding one syncframe at a time without reading the entire file into memory.
fn read_ac3_prefix(path: &Path, max_frames: usize) -> Result<(Soundtrack, u64), String> {
    use std::io::Read;

    if max_frames == 0 {
        return Err("Bounded AC-3 read requires max_frames > 0".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut chunk = [0u8; 32 * 1024];
    let mut eof = false;
    let mut format: Option<(u32, usize)> = None;
    let mut pcm: Vec<f32> = Vec::new();
    let mut decoded_frames = 0usize;

    while decoded_frames < max_frames {
        while buf.len() < 4096 && !eof {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                eof = true;
            } else {
                bytes_read += n as u64;
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        if buf.len() < 7 {
            break;
        }
        let Some(sync_pos) = buf.windows(2).position(|w| w == [0x0b, 0x77]) else {
            if eof {
                break;
            }
            let keep = usize::from(buf.last() == Some(&0x0b));
            let drop_n = buf.len() - keep;
            buf.drain(..drop_n);
            continue;
        };
        if sync_pos > 0 {
            buf.drain(..sync_pos);
        }
        if buf.len() < 7 {
            if eof {
                break;
            }
            continue;
        }
        let Some(info) = crate::media_pipeline::ac3::parse_frame_header(&buf) else {
            buf.drain(..2);
            continue;
        };
        let frame_len = info.frame_bytes;
        if frame_len == 0 || frame_len > 65_536 {
            buf.drain(..2);
            continue;
        }
        while buf.len() < frame_len && !eof {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                eof = true;
            } else {
                bytes_read += n as u64;
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        if buf.len() < frame_len {
            break;
        }
        let decoded = pcm_from_ac3(&buf[..frame_len])?;
        buf.drain(..frame_len);
        let ch = decoded.channels.max(1);
        let rate = decoded.sample_rate;
        if let Some((prev_r, prev_c)) = format {
            if prev_r != rate || prev_c != ch {
                break;
            }
        } else {
            format = Some((rate, ch));
        }
        let avail = decoded.samples.len() / ch;
        let take = avail.min(max_frames - decoded_frames);
        pcm.extend_from_slice(&decoded.samples[..take * ch]);
        decoded_frames += take;
    }

    let (rate, channels) = format.ok_or("The AC-3 file contains no decodable syncframes")?;
    if pcm.is_empty() {
        return Err("The AC-3 file decoded zero frames".into());
    }
    Ok((Soundtrack::new(rate, channels, pcm), bytes_read))
}

/// Stream at most `max_frames` PCM frames from the first decodable audio track
/// of an ISO BMFF (`.m4a`, `.mp4`, `.mov`) file without reading or decoding the
/// full track.
fn read_mp4_audio_prefix(
    path: &Path,
    max_frames: usize,
) -> Result<Option<(Soundtrack, u64)>, String> {
    if max_frames == 0 {
        return Err("Bounded MP4 audio read requires max_frames > 0".into());
    }
    let tracks = mp4::read_tracks(path)?;
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let Some(track) = sound_tracks.first().copied() else {
        return Ok(None);
    };
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;

    let sound = if track.codec == "mp4a" {
        let (rate, channels) =
            crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
        if track.sizes.is_empty() {
            return Ok(None);
        }
        let ch = usize::from(channels);
        let mut decoder = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(ch, rate)?;
        let mut pcm = Vec::with_capacity(max_frames.saturating_mul(ch));
        let mut frame_pcm = Vec::new();
        let mut decoded_frames = 0usize;
        for index in 0..track.sizes.len() {
            if decoded_frames >= max_frames {
                break;
            }
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            frame_pcm.clear();
            decoder.decode_frame(&s, &mut frame_pcm)?;
            let avail = frame_pcm.len() / ch;
            let take = avail.min(max_frames - decoded_frames);
            pcm.extend_from_slice(&frame_pcm[..take * ch]);
            decoded_frames += take;
        }
        if pcm.is_empty() {
            return Ok(None);
        }
        Soundtrack::new(rate, ch, pcm)
    } else if track.codec == "alac" {
        let decoder = disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)?;
        let ch = decoder.channels().max(1);
        let mut pcm = Vec::with_capacity(max_frames.saturating_mul(ch));
        let mut frame_pcm = Vec::new();
        let mut decoded_frames = 0usize;
        for index in 0..track.sizes.len() {
            if decoded_frames >= max_frames {
                break;
            }
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            frame_pcm.clear();
            decoder.decode_packet(&s, &mut frame_pcm)?;
            let avail = frame_pcm.len() / ch;
            let take = avail.min(max_frames - decoded_frames);
            pcm.extend_from_slice(&frame_pcm[..take * ch]);
            decoded_frames += take;
        }
        if pcm.is_empty() {
            return Ok(None);
        }
        Soundtrack::new(decoder.sample_rate(), ch, pcm)
    } else if track.is_ac3 {
        let mut pcm = Vec::new();
        let mut format: Option<(u32, usize)> = None;
        let mut decoded_frames = 0usize;
        for index in 0..track.sizes.len() {
            if decoded_frames >= max_frames {
                break;
            }
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            let decoded = pcm_from_ac3(&s)?;
            let ch = decoded.channels.max(1);
            let rate = decoded.sample_rate;
            if let Some((pr, pc)) = format {
                if pr != rate || pc != ch {
                    break;
                }
            } else {
                format = Some((rate, ch));
            }
            let avail = decoded.samples.len() / ch;
            let take = avail.min(max_frames - decoded_frames);
            pcm.extend_from_slice(&decoded.samples[..take * ch]);
            decoded_frames += take;
        }
        let Some((rate, ch)) = format else {
            return Ok(None);
        };
        if pcm.is_empty() {
            return Ok(None);
        }
        Soundtrack::new(rate, ch, pcm)
    } else if matches!(
        track.codec.as_str(),
        "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
    ) {
        let ch = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let sample_width = match track.codec.as_str() {
            "sowt" | "twos" | "lpcm" => 2usize,
            "in24" => 3usize,
            _ => 4usize,
        };
        let frame_bytes = sample_width * ch;
        let need_samples = max_frames.saturating_mul(ch);
        let mut pcm = Vec::with_capacity(need_samples);
        let codec_name = track.codec.as_str();
        for index in 0..track.sizes.len() {
            if pcm.len() >= need_samples {
                break;
            }
            let s = mp4::read_sample(&mut file, track, index)?;
            bytes_read = bytes_read.saturating_add(s.len() as u64);
            let rem_frames = (need_samples - pcm.len()) / ch;
            let usable_bytes = (s.len() / frame_bytes).min(rem_frames) * frame_bytes;
            let raw = &s[..usable_bytes];
            match codec_name {
                "sowt" => {
                    for c in raw.chunks_exact(2) {
                        pcm.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
                    }
                }
                "twos" | "lpcm" => {
                    for c in raw.chunks_exact(2) {
                        pcm.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
                    }
                }
                "in24" => {
                    for c in raw.chunks_exact(3) {
                        let v = ((i32::from(c[0]) << 24)
                            | (i32::from(c[1]) << 16)
                            | (i32::from(c[2]) << 8))
                            >> 8;
                        pcm.push((f64::from(v) / 8_388_608.0) as f32);
                    }
                }
                "in32" => {
                    for c in raw.chunks_exact(4) {
                        pcm.push(
                            i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0,
                        );
                    }
                }
                _ => {
                    for c in raw.chunks_exact(4) {
                        pcm.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
        }
        if pcm.is_empty() {
            return Ok(None);
        }
        Soundtrack::new(rate, ch, pcm)
    } else {
        return Ok(None);
    };
    Ok(Some((sound, bytes_read)))
}

/// Stream and decode at most `max_frames` PCM frames from an audio file using
/// incremental/bounded decoders only. Returns `Ok(None)` when the format does
/// not have a bounded incremental decoder (never materializing the whole clip).
pub(crate) fn read_bounded_audio_prefix(
    path: &Path,
    max_frames: usize,
) -> Result<Option<(Soundtrack, u64)>, String> {
    use std::io::{Read, Seek, SeekFrom};

    if max_frames == 0 {
        return Ok(None);
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; 12];
    let length = file.read(&mut header).map_err(|e| e.to_string())?;
    if length >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        return crate::audio_mastering::read_wave_bounded(path, max_frames).map(Some);
    }
    if length >= 12
        && &header[..4] == b"FORM"
        && (&header[8..12] == b"AIFF" || &header[8..12] == b"AIFC")
    {
        let (tr, bytes_read) =
            disc_library::audio_codecs::aiff::decode_aiff_prefix_from_file(path, max_frames)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Some((s, bytes_read)));
    }
    if length >= 4 && &header[..4] == b"fLaC" {
        let (tr, bytes_read) =
            disc_library::audio_codecs::flac::decode_flac_prefix_from_file(path, max_frames)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Some((s, bytes_read)));
    }
    if length >= 4 && &header[..4] == b"OggS" {
        let (tr, bytes_read) =
            disc_library::audio_codecs::ogg::decode_ogg_prefix_from_file(path, max_frames)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Some((s, bytes_read)));
    }
    if length >= 7 && header[0] == 0xff && header[1] & 0xf0 == 0xf0 && header[1] & 0x06 == 0 {
        return read_adts_prefix(path, max_frames).map(Some);
    }
    if length >= 10
        && &header[..3] == b"ID3"
        && header[6] < 0x80
        && header[7] < 0x80
        && header[8] < 0x80
        && header[9] < 0x80
    {
        let id3_end = ((u64::from(header[6]) << 21)
            | (u64::from(header[7]) << 14)
            | (u64::from(header[8]) << 7)
            | u64::from(header[9]))
            + 10
            + if header[5] & 0x10 != 0 { 10 } else { 0 };
        if file.seek(SeekFrom::Start(id3_end)).is_ok() {
            let mut post = [0u8; 7];
            if file.read_exact(&mut post).is_ok()
                && post[0] == 0xff
                && post[1] & 0xf0 == 0xf0
                && post[1] & 0x06 == 0
            {
                return read_adts_prefix(path, max_frames).map(Some);
            }
        }
        return Ok(None);
    }
    if length >= 7 && header[0] == 0x0b && header[1] == 0x77 {
        return read_ac3_prefix(path, max_frames).map(Some);
    }
    if (length >= 8 && &header[4..8] == b"ftyp") || is_mp4_like_extension(path) {
        if let Ok(found) = read_mp4_audio_prefix(path, max_frames) {
            return Ok(found);
        }
    }
    Ok(None)
}

fn read_transport(path: &Path) -> Result<Clip, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let tracks = transport::demux(&bytes)?;
    let mut video: Option<(transport::Codec, Vec<u8>)> = None;
    let mut audio = Vec::new();
    for track in tracks {
        match track.codec {
            transport::Codec::Video | transport::Codec::H264 => {
                if video.is_none() {
                    video = Some((track.codec, track.bytes));
                }
            }
            transport::Codec::Pgs => {}
            transport::Codec::Hevc | transport::Codec::Vc1 => {
                return Err("This transport video codec is only supported in lossless preservation mode".into());
            }
            codec => {
                let mut sound = match codec {
                    transport::Codec::Ac3 => pcm_from_ac3(&track.bytes)?,
                    transport::Codec::MpegAudio => pcm_from_mp2(&track.bytes)?,
                    transport::Codec::Aac => decode_adts(&track.bytes)?,
                    transport::Codec::Eac3
                    | transport::Codec::Dts
                    | transport::Codec::TrueHd
                    | transport::Codec::Lpcm => {
                        return Err(format!(
                            "Unsupported transport audio codec {codec:?} on PID {}",
                            track.pid
                        ));
                    }
                    transport::Codec::Video
                    | transport::Codec::H264
                    | transport::Codec::Hevc
                    | transport::Codec::Vc1
                    | transport::Codec::Pgs => unreachable!(),
                };
                sound.language = track.language;
                sound.name = format!("Sound {}", track.pid);
                audio.push(sound);
            }
        }
    }
    audio.sort_by_key(|track| if track.language.eq_ignore_ascii_case(b"eng") { 0 } else { 1 });
    match video {
        Some((transport::Codec::Video, video_bytes)) => {
            let sequence = crate::media_pipeline::mpeg2::find_sequence_header(&video_bytes)
                .ok_or("Transport stream has no MPEG-2 sequence header")?;
            decode_mpeg_video(&video_bytes, (sequence.frame_rate_num, sequence.frame_rate_den), audio)
        }
        Some((transport::Codec::H264, video_bytes)) => {
            let mut decoder =
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&video_bytes)?;
            let yuv_frames = decoder.decode_annexb_stream(&video_bytes)?;
            if yuv_frames.is_empty() {
                return Err("Transport stream contains no decodable H.264 pictures".into());
            }
            let width = yuv_frames[0].width;
            let height = yuv_frames[0].height;
            let mut frames = Vec::with_capacity(yuv_frames.len());
            for picture in yuv_frames {
                if (picture.width, picture.height) != (width, height) {
                    return Err("Picture dimensions change within the source".into());
                }
                frames.push(color::yuv420p_to_rgb24(
                    &picture.y,
                    &picture.u,
                    &picture.v,
                    width,
                    height,
                )?);
            }
            Ok(Clip {
                width,
                height,
                fps: (25, 1),
                frames,
                audio,
            })
        }
        None if !audio.is_empty() => Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio,
        }),
        _ => Err("Transport stream has no media tracks".into()),
    }
}

pub(crate) fn dvd_language(path: &Path, id: u8) -> Option<[u8; 3]> {
    let stem = path.file_stem()?.to_str()?.to_ascii_uppercase();
    let parts: Vec<_> = stem.split('_').collect();
    if parts.len() != 3 || parts[0] != "VTS" || parts[2] == "0" { return None; }
    let ifo = path.with_file_name(format!("VTS_{}_0.IFO", parts[1]));
    let bytes = std::fs::read(&ifo).or_else(|_| {
        std::fs::read(path.with_file_name(format!("vts_{}_0.ifo", parts[1])))
    }).ok()?;
    let tracks = crate::disc_optical::ifo::parse_vts_audio_map(&bytes).ok()?;
    let language = tracks.into_iter().find(|track| track.substream_id == id)?.track.language;
    let code = u16::from_be_bytes(language.as_bytes().try_into().ok()?);
    crate::playback::iso639_2(u64::from(code)).as_bytes().try_into().ok()
}

pub fn read(path: &Path) -> Result<Clip, String> {
    let mut header = [0u8; 12];
    let length = std::io::Read::read(
        &mut std::fs::File::open(path).map_err(|e| e.to_string())?,
        &mut header,
    )
    .map_err(|e| e.to_string())?;
    if length >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![crate::audio_mastering::read_wave(path)?],
        });
    }
    if length >= 12
        && &header[..4] == b"FORM"
        && (&header[8..12] == b"AIFF" || &header[8..12] == b"AIFC")
    {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::aiff::decode_aiff(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4 && &header[..4] == b"fLaC" {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::flac::decode_flac(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4 && &header[..4] == b"OggS" {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let decoded = disc_library::audio_codecs::ogg::decode_ogg(&raw)?;
        let audio = decoded
            .into_iter()
            .map(|tr| {
                let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
                s.language = tr.language;
                s.name = tr.name;
                s
            })
            .collect();
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio,
        });
    }
    if length >= 7 && header[0] == 0xff && header[1] & 0xf0 == 0xf0 && header[1] & 0x06 == 0 {
        return read_adts(path);
    }
    if length >= 10 && &header[..3] == b"ID3" {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let off = skip_id3v2_prefix(&data);
        if data.len() >= off + 7
            && data[off] == 0xff
            && data[off + 1] & 0xf0 == 0xf0
            && data[off + 1] & 0x06 == 0
        {
            return Ok(Clip {
                width: 0,
                height: 0,
                fps: (0, 1),
                frames: Vec::new(),
                audio: vec![decode_adts(&data)?],
            });
        }
        if crate::media_pipeline::mp2::looks_like_mpeg_audio(&data[off..]) {
            return Ok(Clip {
                width: 0,
                height: 0,
                fps: (0, 1),
                frames: Vec::new(),
                audio: vec![pcm_from_mp2(&data)?],
            });
        }
        let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&data)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4
        && header[0] == 0xff
        && (header[1] & 0xe0) == 0xe0
        && (header[1] & 0x06) == 0x02
    {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if path.extension().is_some_and(|ext| {
        ["mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::read_tracks(path).is_ok()
    {
        return read_mp4(path);
    }
    let detected = match source::detect(path) {
        Ok(kind) => kind,
        Err(error) => {
            if looks_like_hevc_annexb(path)? {
                return crate::legacy_footage::read_hevc_annexb(path);
            }
            let data = std::fs::read(path).map_err(|e| e.to_string())?;
            let off = skip_id3v2_prefix(&data);
            if crate::media_pipeline::mp2::looks_like_mpeg_audio(&data[off..]) {
                return Ok(Clip {
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    frames: Vec::new(),
                    audio: vec![pcm_from_mp2(&data)?],
                });
            }
            return Err(error);
        }
    };
    match detected {
        SourceKind::Mp4 => read_mp4(path),
        SourceKind::ProgramStream => read_mpeg(path, true),
        SourceKind::TransportStream => read_transport(path),
        SourceKind::Mpeg2Elementary => read_mpeg(path, false),
        SourceKind::Ac3Elementary => Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![pcm_from_ac3(
                &std::fs::read(path).map_err(|e| e.to_string())?,
            )?],
        }),
        kind => crate::legacy_footage::read(path).map_err(|error| {
            format!(
                "The detected {:?} source could not be decoded: {error}",
                kind
            )
        }),
    }
}

/// Recognize a raw HEVC parameter-set sequence from its NAL headers. A lone
/// MPEG start code is insufficient: the stream must begin with a VPS, then
/// carry SPS and PPS headers in that order.
fn looks_like_hevc_annexb(path: &Path) -> Result<bool, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut buffer = Vec::with_capacity(8198);
    let mut chunk = [0u8; 8192];
    let mut first = true;
    let mut stage = 0u8;
    let mut base = 0usize;
    loop {
        let count = file.read(&mut chunk).map_err(|e| e.to_string())?;
        if count == 0 { return Ok(false); }
        buffer.extend_from_slice(&chunk[..count]);
        let mut at = 0usize;
        while at + 5 <= buffer.len() {
        let marker = if buffer[at..].starts_with(&[0, 0, 0, 1]) { 4 }
            else if buffer[at..].starts_with(&[0, 0, 1]) { 3 }
            else { at += 1; continue };
        if first && base + at > 4 {
            return Ok(false);
        }
        let nal = at + marker;
        if nal + 2 > buffer.len() {
            break;
        }
        let lead = buffer[nal];
        let follow = buffer[nal + 1];
        let valid = lead & 0x80 == 0 && (lead & 1) == 0 && follow & 0xf8 == 0 && follow & 7 != 0;
        if !valid {
            return Ok(false);
        }
        let kind = (lead >> 1) & 0x3f;
        if first {
            if kind != 32 { return Ok(false); }
            first = false;
            stage = 1;
        } else if stage == 1 && kind == 33 {
            stage = 2;
        } else if stage == 2 && kind == 34 {
            return Ok(true);
        }
        at = nal + 2;
        }
        let consumed = at.min(buffer.len().saturating_sub(5));
        buffer.drain(..consumed);
        base += consumed;
    }
}

pub fn write(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<(), String> {
    // A clip assembled by the caller already has its main track first.
    write_movie(path, clip, bitrate_kbps, &MediaTags::default(), None, None, false)
}

pub fn write_with_tags(
    path: &Path,
    clip: &Clip,
    bitrate_kbps: u32,
    tags: &MediaTags,
) -> Result<(), String> {
    write_with_audio(path, clip, bitrate_kbps, tags, None, None)
}

// The muxer preserves declaration order. Choose the main decoded soundtrack
// here, keeping the sample source paired with the exact label it belongs to.
// Application stems have no language and stay in their declared order.
fn order_soundtracks(tracks: &mut [&Soundtrack], languages: &[[u8; 3]]) {
    if tracks.len() < 2 || tracks.iter().all(|s| s.language.eq_ignore_ascii_case(b"und")) {
        return;
    }
    let commentary = |s: &Soundtrack| {
        s.name.split(|c: char| !c.is_alphanumeric())
            .any(|word| word.eq_ignore_ascii_case("commentary"))
    };
    tracks.sort_by_cached_key(|s| {
        let rank = languages.iter().position(|code| code.eq_ignore_ascii_case(&s.language))
            .unwrap_or(languages.len());
        (rank, commentary(s))
    });
    // A commentary-only preferred language must not displace a main mix.
    if let Some(main) = tracks.iter().position(|s| !commentary(s)) {
        tracks[..=main].rotate_right(1);
    }
}

pub(crate) fn write_with_chapters(
    path: &Path,
    clip: &Clip,
    bitrate_kbps: u32,
    tags: &MediaTags,
    chapters: &[crate::media_pipeline::types::MarkerSpan],
) -> Result<(), String> {
    write_with_audio_and_chapters(path, clip, bitrate_kbps, tags, None, None, true, chapters)
}

pub(crate) fn write_with_audio(
    path: &Path, clip: &Clip, bitrate_kbps: u32, tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
    xmp: Option<&[u8]>,
) -> Result<(), String> {
    write_movie(path, clip, bitrate_kbps, tags, compressed, xmp, true)
}

fn write_movie(
    path: &Path, clip: &Clip, bitrate_kbps: u32, tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
    xmp: Option<&[u8]>,
    select_main: bool,
) -> Result<(), String> {
    write_with_audio_and_chapters(path, clip, bitrate_kbps, tags, compressed, xmp, select_main, &[])
}

fn write_with_audio_and_chapters(
    path: &Path, clip: &Clip, bitrate_kbps: u32, tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
    xmp: Option<&[u8]>,
    select_main: bool,
    chapters: &[crate::media_pipeline::types::MarkerSpan],
) -> Result<(), String> {
    if path.exists() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() {
        if clip.width != 0 || clip.height != 0 {
            return Err("Video has no pictures".into());
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            return Err("Audio-only output must be WAV".into());
        }
        let audio = clip.audio.first().ok_or("The clip has no sound")?;
        if clip.audio.len() != 1 {
            return Err("WAV output supports one soundtrack".into());
        }
        return crate::audio_mastering::write_wave(path, audio, WaveFormat::Float32);
    }
    if clip.width < 16
        || clip.height < 16
        || clip.width % 2 != 0
        || clip.height % 2 != 0
        || clip.width > u32::MAX as usize
        || clip.height > u32::MAX as usize
    {
        return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGB24 length".into());
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Err("Video output must be MP4".into());
    }
    let mut decoded: Vec<_> = if compressed.is_some() { Vec::new() } else { clip.audio.iter().collect() };
    for sound in &decoded {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }
    let policy = disc_library::memory_budget::shared_system_policy();
    let row_bytes = clip
        .width
        .checked_mul(4)
        .and_then(|n| n.checked_add(1))
        .ok_or("MOV PNG row size overflows")?;
    let png_workspace = u64::try_from(
        row_bytes
            .checked_mul(clip.height)
            .and_then(|n| n.checked_mul(2))
            .ok_or("MOV PNG encoder size overflows")?,
    )
    .ok()
    .and_then(|n| n.checked_add(8192 * std::mem::size_of::<usize>() as u64))
    .ok_or("MOV PNG encoder memory accounting overflow")?;
    // Verify per-frame PNG encode budget before creating the output container.
    let probe_lease = disc_library::memory_budget::reserve_dispatch(&policy, png_workspace, None)
        .map_err(|err| {
            format!(
                "MOV RGBA PNG writer requires {png_workspace} bytes under the {} memory policy: {err}",
                policy.mode.label()
            )
        })?;
    drop(probe_lease);

    let fps = (u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1);
    let fps = u32::try_from(fps.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
    let mut encoder = RealH264Encoder::new(clip.width, clip.height, fps, bitrate_kbps);
    let topology = active_topology();
    let mut writer =
        Mp4Writer::create(path, clip.width as u32, clip.height as u32, fps, tags, chapters)?;
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_config(encoder.avcc_record());
    if let Some(xmp) = xmp {
        if !xmp.is_empty() {
            writer.set_xmp(xmp.to_vec());
        }
    }
    let mut audio_encoders = Vec::new();
    if select_main && decoded.len() > 1 {
        let preferred: Vec<[u8; 3]> = crate::playback::preferred_languages().iter()
            .filter_map(|code| {
                let short: [u8; 2] = code.as_bytes().try_into().ok()?;
                let language = crate::playback::iso639_2(u64::from(u16::from_be_bytes(short)));
                language.as_bytes().try_into().ok().filter(|c| c != b"und")
            }).collect();
        order_soundtracks(&mut decoded, &preferred);
    }
    for track in decoded {
        let rate = if matches!(
            track.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            track.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        audio_encoders.push((index, enc, track));
    }
    if let Some(tracks) = compressed {
        if let Some(first) = tracks.first() {
            writer.set_video_delay_ms(first.video_delay_ms)?;
        }
        for track in tracks {
            let index = writer.add_audio(track.spec.clone());
            writer.set_audio_media_start(index, track.media_start)?;
        }
    }
    for (index, rgb) in clip.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let pts =
            (index as u128 * 1_000_000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
    }
    for (track, enc, sound) in &audio_encoders {
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
            writer.write_audio_sample(*track, &sample.data)?;
        }
    }
    if let Some(tracks) = compressed {
        for (index, track) in tracks.iter().enumerate() {
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                writer.write_audio_sample_with_duration(index, &sample, *duration)?;
            }
        }
    }
    writer.finish()
}

/// Write a QuickTime `.mov` carrying lossless straight-alpha 32-bit RGBA PNG
/// video frames (`png ` sample entry, depth 32) and preserved audio tracks.
pub(crate) fn write_rgba_mov_with_audio(
    path: &Path,
    clip: &RgbaClip,
    bitrate_kbps: u32,
    tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
) -> Result<(), String> {
    if std::fs::symlink_metadata(path).is_ok() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err("Video has no pictures".into());
    }
    if clip.width > u16::MAX as usize || clip.height > u16::MAX as usize {
        return Err("Video dimensions exceed QuickTime sample entry range".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGBA8 length".into());
    }
    for sound in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }
    let policy = disc_library::memory_budget::shared_system_policy();
    let row_bytes = clip
        .width
        .checked_mul(4)
        .and_then(|n| n.checked_add(1))
        .ok_or("MOV PNG row size overflows")?;
    let png_workspace = u64::try_from(
        row_bytes
            .checked_mul(clip.height)
            .and_then(|n| n.checked_mul(2))
            .ok_or("MOV PNG encoder size overflows")?,
    )
    .ok()
    .and_then(|n| n.checked_add(8192 * std::mem::size_of::<usize>() as u64))
    .ok_or("MOV PNG encoder memory accounting overflow")?;
    // Verify per-frame PNG encode budget before creating the output container.
    let probe_lease = disc_library::memory_budget::reserve_dispatch(&policy, png_workspace, None)
        .map_err(|err| {
            format!(
                "MOV RGBA PNG writer requires {png_workspace} bytes under the {} memory policy: {err}",
                policy.mode.label()
            )
        })?;
    drop(probe_lease);

    let fps = (u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1);
    let fps = u32::try_from(fps.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
    let mut writer = Mp4Writer::create_exclusive(
        path,
        clip.width as u32,
        clip.height as u32,
        fps,
        tags,
        &[],
    )?;
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_codec(*b"png ", *b"glbl", Vec::new());
    writer.set_video_sample_depth(0x0020);

    let mut audio_encoders = Vec::new();
    for track in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        let rate = if matches!(
            track.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            track.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        audio_encoders.push((index, enc));
    }
    if let Some(tracks) = compressed {
        if let Some(first) = tracks.first() {
            writer.set_video_delay_ms(first.video_delay_ms)?;
        }
        for track in tracks {
            let index = writer.add_audio(track.spec.clone());
            writer.set_audio_media_start(index, track.media_start)?;
        }
    }
    for rgba in &clip.frames {
        let png = crate::color_scopes::encode_rgba8_png(
            clip.width as u32,
            clip.height as u32,
            rgba,
        )?;
        writer.write_video_sample(&png, true)?;
    }
    for ((track, enc), sound) in audio_encoders.iter().zip(&clip.audio) {
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
            writer.write_audio_sample(*track, &sample.data)?;
        }
    }
    if let Some(tracks) = compressed {
        for (index, track) in tracks.iter().enumerate() {
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                writer.write_audio_sample_with_duration(index, &sample, *duration)?;
            }
        }
    }
    writer.finish()
}

/// Write a Matroska `.mkv` carrying lossless RFC 9043 FFV1 Version 3 YUVA444p
/// video frames (`V_FFV1`, `alpha_plane = 1`, `AlphaMode = 1`) and preserved
/// audio tracks.
pub(crate) fn write_rgba_mkv_with_audio(
    path: &Path,
    clip: &RgbaClip,
    bitrate_kbps: u32,
    compressed: Option<&[CompressedAudioTrack]>,
) -> Result<(), String> {
    use crate::media_pipeline::{
        ffv1::Ffv1Encoder,
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        profile::Colour,
    };
    if std::fs::symlink_metadata(path).is_ok() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err("Video has no pictures".into());
    }
    if clip.width > u32::MAX as usize || clip.height > u32::MAX as usize {
        return Err("Video dimensions exceed Matroska range".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGBA8 length".into());
    }
    for sound in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }

    let mut encoder = Ffv1Encoder::new_yuva444p(clip.width, clip.height);
    let default_duration_ns =
        (u128::from(clip.fps.1) * 1_000_000_000 / u128::from(clip.fps.0)) as u64;
    let colour = Colour {
        primaries: Some("bt709".into()),
        transfer: Some("bt709".into()),
        space: Some("bt709".into()),
        range: Some("pc".into()),
    };
    let mut specs = vec![MkvTrackSpec {
        track_number: 1,
        codec_id: "V_FFV1".into(),
        codec_private: encoder.codec_private.clone(),
        language: *b"und",
        name: String::new(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: clip.width as u32,
            height: clip.height as u32,
            default_duration_ns,
            colour,
            bits_per_channel: 8,
        },
    }];

    let mut audio_encoders = Vec::new();
    if let Some(tracks) = compressed {
        for (idx, track) in tracks.iter().enumerate() {
            let (codec_id, codec_private) = match &track.spec.codec {
                mp4::AudioCodec::Aac {
                    audio_specific_config,
                } => ("A_AAC", audio_specific_config.to_vec()),
                mp4::AudioCodec::Alac { magic_cookie } => ("A_ALAC", magic_cookie.clone()),
                mp4::AudioCodec::Ac3 => ("A_AC3", Vec::new()),
                mp4::AudioCodec::Pcm { depth } => (
                    match depth {
                        mp4::PcmDepth::Bits24 | mp4::PcmDepth::Bits32 => "A_PCM/INT/BIG",
                        mp4::PcmDepth::Float32 | mp4::PcmDepth::Float64 => "A_PCM/FLOAT/IEEE",
                        mp4::PcmDepth::Bits16 => "A_PCM/INT/LIT",
                    },
                    Vec::new(),
                ),
            };
            specs.push(MkvTrackSpec {
                track_number: 2 + idx as u64,
                codec_id: codec_id.into(),
                codec_private,
                language: track.spec.language_iso639_2,
                name: track.spec.name.clone(),
                default_track: idx == 0,
                kind: MkvTrackKind::Audio {
                    sample_rate: track.spec.sample_rate,
                    channels: track.spec.channels,
                },
            });
        }
    } else {
        for (idx, track) in clip.audio.iter().enumerate() {
            let rate = if matches!(
                track.sample_rate,
                32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
            ) {
                track.sample_rate
            } else {
                48_000
            };
            let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
            specs.push(MkvTrackSpec {
                track_number: 2 + idx as u64,
                codec_id: "A_AAC".into(),
                codec_private: enc.audio_specific_config().to_vec(),
                language: track.language,
                name: track.name.clone(),
                default_track: idx == 0,
                kind: MkvTrackKind::Audio {
                    sample_rate: enc.sample_rate,
                    channels: enc.channels,
                },
            });
            audio_encoders.push((2 + idx as u64, enc));
        }
    }

    let pixel_count = clip
        .width
        .checked_mul(clip.height)
        .ok_or("Matroska FFV1 frame dimensions overflow")?;
    let planes_bytes = u64::try_from(
        pixel_count
            .checked_mul(4)
            .ok_or("Matroska FFV1 plane byte size overflows")?,
    )
    .map_err(|_| "Matroska FFV1 plane byte size overflows")?;
    let policy = disc_library::memory_budget::shared_system_policy();
    let _planes_lease = disc_library::memory_budget::reserve_dispatch(&policy, planes_bytes, None)
        .map_err(|err| {
            format!(
                "Matroska FFV1 writer requires {planes_bytes} bytes under the {} memory policy: {err}",
                policy.mode.label()
            )
        })?;
    let mut y_plane = Vec::new();
    y_plane
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Could not allocate FFV1 Y plane: {e}"))?;
    y_plane.resize(pixel_count, 0);
    let mut u_plane = Vec::new();
    u_plane
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Could not allocate FFV1 U plane: {e}"))?;
    u_plane.resize(pixel_count, 0);
    let mut v_plane = Vec::new();
    v_plane
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Could not allocate FFV1 V plane: {e}"))?;
    v_plane.resize(pixel_count, 0);
    let mut a_plane = Vec::new();
    a_plane
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Could not allocate FFV1 alpha plane: {e}"))?;
    a_plane.resize(pixel_count, 0);

    let mut mkv = MkvWriter::create(path, "", &specs)?;
    for (index, rgba) in clip.frames.iter().enumerate() {
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let r = f64::from(px[0]) / 255.0;
            let g = f64::from(px[1]) / 255.0;
            let b = f64::from(px[2]) / 255.0;
            let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
            let cb = ((b - y) / 1.8556 + 0.5).clamp(0.0, 1.0);
            let cr = ((r - y) / 1.5748 + 0.5).clamp(0.0, 1.0);
            y_plane[i] = (y * 255.0).round().clamp(0.0, 255.0) as u8;
            u_plane[i] = (cb * 255.0).round().clamp(0.0, 255.0) as u8;
            v_plane[i] = (cr * 255.0).round().clamp(0.0, 255.0) as u8;
            a_plane[i] = px[3];
        }
        let packet = encoder.encode_yuva444p(&y_plane, &u_plane, &v_plane, &a_plane);
        let pts_ms =
            (index as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        mkv.write_block(1, pts_ms, true, &packet)?;
    }

    if let Some(tracks) = compressed {
        for (idx, track) in tracks.iter().enumerate() {
            let track_num = 2 + idx as u64;
            let rate = u128::from(track.spec.sample_rate.max(1));
            let mut ticks = 0u128;
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                let pts_ms = (ticks * 1000 / rate) as u64;
                mkv.write_block(track_num, pts_ms, true, &sample)?;
                ticks += u128::from(*duration);
            }
        }
    } else {
        for ((track_num, enc), sound) in audio_encoders.iter().zip(&clip.audio) {
            let mut pcm: Vec<i16> = sound
                .samples
                .iter()
                .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect();
            if enc.sample_rate != sound.sample_rate {
                pcm = crate::media_pipeline::aac::resample_pcm_i16(
                    &pcm,
                    sound.channels,
                    sound.sample_rate,
                    enc.sample_rate,
                );
            }
            let frame_len = 1024 * sound.channels;
            if pcm.len() % frame_len != 0 {
                pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
            }
            let rate = u128::from(enc.sample_rate.max(1));
            let mut ticks = 0u128;
            for sample in enc.encode_pcm(&pcm, 0) {
                let pts_ms = (ticks * 1000 / rate) as u64;
                mkv.write_block(*track_num, pts_ms, true, &sample.data)?;
                ticks += sample.samples_per_channel as u128;
            }
        }
    }

    let total_duration_ms =
        (clip.frames.len() as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    mkv.finish(Some(total_duration_ms))
}

/// Incremental in-process MP4 writer for capture and replay operations.
/// Pictures are encoded on arrival; only an incomplete AAC audio frame is retained.
pub struct MovieSink {
    writer: Mp4Writer,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_index: u64,
    audio_stream: Option<AacPcmStream>,
    audio_track: Option<usize>,
    audio_channels: usize,
    input_rate: u32,
    output_rate: u32,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    audio_samples_pushed: u64,
}

impl MovieSink {
    pub fn create(
        path: &Path,
        width: usize,
        height: usize,
        fps: (u32, u32),
        bitrate_kbps: u32,
        audio_format: Option<(u32, usize)>,
    ) -> Result<Self, String> {
        if path.exists() {
            return Err("The output already exists".into());
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
        {
            return Err("Movie output must be MP4".into());
        }
        if width < 16
            || height < 16
            || width % 2 != 0
            || height % 2 != 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize
        {
            return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
        }
        if fps.0 == 0 || fps.1 == 0 || bitrate_kbps == 0 {
            return Err("Invalid picture rate or bitrate".into());
        }
        if let Some((rate, channels)) = audio_format {
            if !matches!(channels, 1 | 2 | 6) || rate == 0 {
                return Err("The audio format is unsupported by the AAC encoder".into());
            }
        }
        let rounded = (u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1);
        let rounded =
            u32::try_from(rounded.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
        let encoder = RealH264Encoder::new(width, height, rounded, bitrate_kbps);
        let mut writer = Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_video_config(encoder.avcc_record());
        let audio_encoder = audio_format.map(|(rate, channels)| {
            let output_rate = if matches!(rate, 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000)
            {
                rate
            } else {
                48_000
            };
            AacEncoder::new(output_rate, channels as u16, bitrate_kbps / 8)
        });
        let output_rate = audio_encoder
            .as_ref()
            .map_or(0, |encoder| encoder.sample_rate);
        let audio_track = audio_encoder.as_ref().map(|enc| {
            writer.add_audio(AudioTrackSpec::aac(
                "Sound",
                *b"und",
                enc.sample_rate,
                enc.channels,
                enc.audio_specific_config(),
            ))
        });
        Ok(Self {
            writer,
            encoder,
            topology: active_topology(),
            width,
            height,
            fps,
            frame_index: 0,
            audio_stream: audio_encoder.map(AacPcmStream::new),
            audio_track,
            audio_channels: audio_format.map_or(0, |(_, channels)| channels),
            input_rate: audio_format.map_or(0, |(rate, _)| rate),
            output_rate,
            last_input: Vec::new(),
            input_frames: 0,
            output_frames: 0,
            audio_samples_pushed: 0,
        })
    }

    pub fn push_rgb24(&mut self, rgb: &[u8]) -> Result<(), String> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("Picture dimensions overflow")?;
        let expected = pixels
            .checked_mul(3)
            .ok_or("Picture dimensions overflow")?;
        if rgb.len() != expected {
            return Err("A picture has invalid RGB24 length".into());
        }
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, self.width, self.height)?;
        let pts = (u128::from(self.frame_index) * 1_000_000 * u128::from(self.fps.1)
            / u128::from(self.fps.0)) as u64;
        let (sample, _) =
            self.encoder
                .encode_yuv420p(&self.topology, &y, &u, &v, pts, self.frame_index == 0);
        self.writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        self.frame_index += 1;
        Ok(())
    }

    pub fn push_bgra(&mut self, frame: &[u8]) -> Result<(), String> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("Picture dimensions overflow")?;
        if frame.len() != pixels.checked_mul(4).ok_or("Picture dimensions overflow")? {
            return Err("A picture has invalid BGRA length".into());
        }
        let mut rgb = Vec::with_capacity(pixels * 3);
        for pixel in frame.chunks_exact(4) {
            rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        }
        self.push_rgb24(&rgb)
    }

    pub fn push_audio(&mut self, samples: &[f32]) -> Result<(), String> {
        let stream = self
            .audio_stream
            .as_mut()
            .ok_or("No audio track was declared")?;
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
        if samples.len() % self.audio_channels != 0 {
            return Err("Audio samples are not channel-aligned".into());
        }
        let pcm: Vec<i16> = if self.input_rate == self.output_rate {
            samples
                .iter()
                .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect()
        } else {
            let mut converted = Vec::new();
            for frame in samples.chunks_exact(self.audio_channels) {
                let index = u128::from(self.input_frames);
                while u128::from(self.output_frames) * u128::from(self.input_rate)
                    <= index * u128::from(self.output_rate)
                {
                    let phase = u128::from(self.output_frames) * u128::from(self.input_rate);
                    let fraction = if self.input_frames == 0 {
                        1.0
                    } else {
                        (phase - (index - 1) * u128::from(self.output_rate)) as f64
                            / f64::from(self.output_rate)
                    };
                    for channel in 0..self.audio_channels {
                        let previous = self
                            .last_input
                            .get(channel)
                            .copied()
                            .unwrap_or(frame[channel]);
                        let value = f64::from(previous) * (1.0 - fraction)
                            + f64::from(frame[channel]) * fraction;
                        converted.push((value.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                    }
                    self.output_frames += 1;
                }
                self.last_input.clear();
                self.last_input.extend_from_slice(frame);
                self.input_frames += 1;
            }
            converted
        };
        for sample in stream.push(&pcm) {
            let track = self.audio_track.ok_or("No audio track was declared")?;
            self.writer
                .set_audio_frame_samples(track, sample.samples_per_channel as u32);
            self.writer.write_audio_sample(track, &sample.data)?;
        }
        self.audio_samples_pushed += (pcm.len() / self.audio_channels.max(1)) as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.frame_index == 0 {
            return Err("The movie contains no pictures".into());
        }
        if self.audio_stream.is_some() && self.audio_samples_pushed == 0 && self.audio_channels > 0 {
            let rate = u128::from(self.input_rate.max(48_000));
            let silent_frames = ((u128::from(self.frame_index)
                * rate
                * u128::from(self.fps.1.max(1)))
                / u128::from(self.fps.0.max(1)))
            .max(1024) as usize;
            let silence = vec![0.0f32; silent_frames * self.audio_channels];
            self.push_audio(&silence)?;
        }
        if let Some(stream) = self.audio_stream.as_mut() {
            for sample in stream.finish() {
                let track = self.audio_track.ok_or("No audio track was declared")?;
                self.writer
                    .set_audio_frame_samples(track, sample.samples_per_channel as u32);
                self.writer.write_audio_sample(track, &sample.data)?;
            }
        }
        self.writer.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn matroska_b_pictures_follow_presentation_order() {
        use crate::media_pipeline::h264::H264EncoderConfig;
        use crate::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
        let path = Path::new("bloat/tmp").join(format!(
            "footage-b-order-{}.mkv",
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig {
            b_frames: 1,
            ..H264EncoderConfig::new(64, 48, 25, 4_000)
        });
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: encoder.avcc_record(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: 64,
                height: 48,
                default_duration_ns: 40_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        };
        let mut writer = MkvWriter::create(&path, "", &[track]).unwrap();
        let mut coded = Vec::new();
        for (i, level) in [40u8, 75, 110, 145, 180, 215].into_iter().enumerate() {
            coded.extend(encoder.encode_picture(
                &topo, &vec![level; 64 * 48], &vec![128; 32 * 24],
                &vec![128; 32 * 24], i as u64 * 40_000, i == 0,
            ).into_iter().map(|(frame, _)| frame));
        }
        coded.extend(encoder.flush_pictures(&topo).into_iter().map(|(frame, _)| frame));
        assert!(coded.iter().any(|f| f.composition_offset_frames < 0));
        for frame in &coded {
            writer.write_block(1, frame.pts_us / 1_000, frame.keyframe, &frame.avcc_sample).unwrap();
        }
        writer.finish(Some(240)).unwrap();
        let mut reader = PrecisionVideoReader::open(&path, 2).unwrap();
        assert_eq!(reader.header().presentation_ns().unwrap().len(), 7);
        for (i, expected) in [40u8, 75, 110, 145, 180, 215].into_iter().enumerate() {
            let picture = reader.load_frame(i).unwrap();
            let PrecisionFrame::Yuv(yuv) = picture else { panic!("expected YUV picture") };
            let mean = yuv.y().iter().map(|&v| u64::from(v)).sum::<u64>() / yuv.y().len() as u64;
            assert!((mean as i64 - i64::from(expected)).abs() < 24, "display frame {i}: {mean} vs {expected}");
        }
    }

    #[test]
    fn raw_hevc_signature_requires_ordered_parameter_sets() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("hevc-signature-{}.bin", std::process::id()));
        let mut parameter_sets = vec![0, 0, 0, 1, 0x40, 1, 0x11];
        parameter_sets.extend(std::iter::repeat_n(0x55, (1 << 20) + 16));
        parameter_sets.extend([0, 0, 1, 0x42, 1, 0x22]);
        parameter_sets.extend(std::iter::repeat_n(0x55, 9000));
        parameter_sets.extend([0, 0, 1, 0x44, 1, 0x33]);
        std::fs::write(&path, parameter_sets).unwrap();
        assert!(looks_like_hevc_annexb(&path).unwrap());
        std::fs::write(&path, [0, 0, 1, 0xb3, 0x20, 0x18, 0x13, 0, 0, 1, 0xb8]).unwrap();
        assert!(!looks_like_hevc_annexb(&path).unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn recording_recovery_decodes_pictures_before_the_first_audio_packet() {
        let dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("first-picture-{}.mp4", std::process::id()));
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::new(16, 16, 25, 400);
        let mut writer = Mp4Writer::create(&path, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        let audio = AacEncoder::new(48_000, 2, 128);
        writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", 48_000, 2, audio.audio_specific_config()));
        let (picture, _) = encoder.encode_yuv420p(&topology, &[64; 256], &[128; 64], &[128; 64], 0, true);
        writer.write_video_sample(&picture.avcc_sample, picture.keyframe).unwrap();
        writer.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!(clip.frames.len(), 1);
        assert!(clip.audio.is_empty());
        assert!(mp4_compressed_audio(&path).unwrap().unwrap().is_empty());
        assert!(mp4::read_tracks(&path).unwrap().iter()
            .any(|t| t.handler == *b"soun" && t.sizes.is_empty()));
    }

    #[test]
    fn decoded_track_preference_keeps_main_sound_and_stem_identity() {
        let track = |language, name: &str, sample| {
            let mut s = Soundtrack::new(48_000, 2, vec![sample; 2]);
            s.language = language;
            s.name = name.into();
            s
        };
        let first = track(*b"eng", "Commentary", 0.1);
        let second = track(*b"fra", "Main", 0.2);
        let third = track(*b"spa", "Spanish", 0.3);
        let mut sounds = [&first, &second, &third];
        order_soundtracks(&mut sounds, &[*b"eng", *b"spa"]);
        assert_eq!(sounds.map(|s| s.samples[0]), [0.3, 0.1, 0.2]);
        let room = track(*b"und", "Commentary", 0.4);
        let game = track(*b"und", "Game", 0.5);
        let mut stems = [&room, &game];
        order_soundtracks(&mut stems, &[*b"eng"]);
        assert_eq!(stems.map(|s| s.samples[0]), [0.4, 0.5]);
    }

    #[test]
    fn movie_preserves_all_audio_tracks_and_order() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = dir.join(format!("multitrack-{stamp}.mp4"));
        let mut french = Soundtrack::new(48_000, 2, vec![0.1; 4096 * 2]);
        french.language = *b"fra";
        french.name = "French".into();
        let mut english = Soundtrack::new(48_000, 2, vec![0.2; 4096 * 2]);
        english.language = *b"eng";
        english.name = "English".into();
        let mut commentary = Soundtrack::new(48_000, 2, vec![0.3; 4096 * 2]);
        commentary.language = *b"eng";
        commentary.name = "English commentary".into();
        let mut spanish = Soundtrack::new(48_000, 2, vec![0.4; 4096 * 2]);
        spanish.language = *b"spa";
        spanish.name = "Spanish".into();
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (25, 1),
            frames: vec![vec![90; 16 * 16 * 3]],
            audio: vec![french, commentary, spanish, english],
        };
        write(&path, &clip, 500).unwrap();
        let tracks = mp4::read_tracks(&path).unwrap();
        let sound: Vec<_> = tracks.iter().filter(|track| &track.handler == b"soun").collect();
        assert_eq!(sound.len(), 4);
        // The first declared track is the selected main track on disk.
        // Language preference applies when reopening for editing.
        assert_eq!(sound[0].language, *b"fra");
        assert_eq!(sound[0].name, "French");
        assert!(sound[0].enabled);
        assert!(!sound[1].enabled);
        assert_eq!(sound.iter().map(|track| track.name.as_str()).collect::<Vec<_>>(),
            ["French", "English commentary", "Spanish", "English"]);
        assert!(sound.iter().all(|track| track.alternate_group == 1));
        assert!(sound.iter().skip(1).all(|track| !track.enabled));
        // Compare each label with its actual encoded PCM, both when keeping
        // the declared order and when selecting the preferred main mix.
        let check_audio = |file_path: &Path, tracks: &[&mp4::Mp4Track], order: [usize; 4]| {
            let mut file = std::fs::File::open(file_path).unwrap();
            assert_eq!(tracks.len(), order.len());
            for (track, source) in tracks.iter().zip(order) {
                assert_eq!(track.name, clip.audio[source].name);
                let pcm: Vec<_> = clip.audio[source].samples.iter()
                    .map(|value| (value * 32767.0).round() as i16).collect();
                let packets = AacEncoder::new(48_000, 2, 500 / 8).encode_pcm(&pcm, 0);
                assert_eq!(track.sizes.len(), packets.len());
                for (index, packet) in packets.iter().enumerate() {
                    let actual = mp4::read_sample(&mut file, track, index).unwrap();
                    assert!(actual == packet.data, "audio mismatch for {} at {index}", track.name);
                }
            }
        };
        check_audio(&path, &sound, [0, 1, 2, 3]);
        let preferred = dir.join(format!("preferred-{stamp}.mp4"));
        write_with_tags(&preferred, &clip, 500, &MediaTags::default()).unwrap();
        let preferred_tracks = mp4::read_tracks(&preferred).unwrap();
        let mixes: Vec<_> = preferred_tracks.iter().filter(|t| t.is_audio()).collect();
        check_audio(&preferred, &mixes, [3, 1, 0, 2]);
        std::fs::remove_file(preferred).unwrap();
        let reopened = read(&path).unwrap();
        assert_eq!(reopened.audio.len(), 4);
        assert_eq!(reopened.audio.iter().map(|track| track.name.as_str()).collect::<Vec<_>>(),
            ["English commentary", "English", "French", "Spanish"]);
        assert_eq!(reopened.audio[2].language, *b"fra");
        assert_eq!(reopened.audio[2].name, "French");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn avc_ac3_clip_decodes_with_sound() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("footage-avc-ac3.mp4");
        let mut encoder = RealH264Encoder::new(16, 16, 25, 400);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut writer = Mp4Writer::create(&path, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        let audio_track = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"und", 48_000, 2));
        for index in 0..4 {
            let y = vec![64 + index * 24; 16 * 16];
            let u = vec![128; 8 * 8];
            let v = vec![128; 8 * 8];
            let (picture, _) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, index as u64 * 40_000, index == 0);
            writer
                .write_video_sample(&picture.avcc_sample, picture.keyframe)
                .unwrap();
        }
        let ac3 = ac3::generate_ac3_stream(4, ac3::Ac3Role::Main);
        for frame in ac3::split_syncframes(&ac3).frames {
            writer.set_audio_frame_samples(audio_track, 1536);
            writer.write_audio_sample(audio_track, &frame).unwrap();
        }
        writer.finish().unwrap();
        let timing = probe_precision_header(&path).unwrap();
        let starts = timing.presentation_ns().unwrap();
        assert_eq!(starts.len(), 5);
        assert!(starts.windows(2).all(|pair| pair[0] < pair[1]));
        let clip = read(&path).unwrap();
        assert_eq!((clip.width, clip.height, clip.frames.len()), (16, 16, 4));
        assert_eq!(
            clip.audio.first().map(|a| (a.sample_rate, a.channels)),
            Some((48_000, 2))
        );
        assert!(clip
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.0001));
    }

    #[test]
    fn encoded_movie_reopens_with_sound_and_fractional_rate() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-roundtrip-{stamp}.mp4"));
        let audio = Soundtrack::new(
            48_000,
            2,
            (0..4096 * 2)
                .map(|index| ((index / 2) as f32 * 0.06).sin() * 0.3)
                .collect(),
        );
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (30_000, 1001),
            frames: (0..4)
                .map(|index| vec![index * 48 + 20; 16 * 16 * 3])
                .collect(),
            audio: vec![audio],
        };
        write(&path, &clip, 500).unwrap();
        let reopened = read(&path).unwrap();
        assert_eq!(
            (reopened.width, reopened.height, reopened.frames.len()),
            (16, 16, 4)
        );
        assert_eq!(reopened.fps, (30_000, 1001));
        assert_eq!(
            reopened.audio.first().map(|a| (a.sample_rate, a.channels)),
            Some((48_000, 2))
        );
        assert!(reopened
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn streaming_movie_keeps_audio_across_chunk_boundaries() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-stream-{stamp}.mp4"));
        let mut sink = MovieSink::create(&path, 16, 16, (25, 1), 500, Some((48_000, 2))).unwrap();
        for _ in 0..3 {
            sink.push_bgra(&vec![60; 16 * 16 * 4]).unwrap();
        }
        let audio: Vec<f32> = (0..4096 * 2)
            .map(|index| ((index / 2) as f32 * 0.03).sin() * 0.25)
            .collect();
        for chunk in audio.chunks(300) {
            sink.push_audio(chunk).unwrap();
        }
        sink.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!(clip.frames.len(), 3);
        assert!(clip
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn audio_only_iso_track_decodes() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let movie = dir.join(format!("footage-audio-source-{stamp}.mp4"));
        let sound = Soundtrack::new(
            48_000,
            2,
            (0..4096 * 2)
                .map(|index| ((index / 2) as f32 * 0.05).sin() * 0.25)
                .collect(),
        );
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (25, 1),
            frames: vec![vec![90; 16 * 16 * 3]],
            audio: vec![sound],
        };
        write(&movie, &clip, 500).unwrap();
        let mut bytes = std::fs::read(&movie).unwrap();
        let handler = bytes
            .windows(4)
            .position(|window| window == b"vide")
            .unwrap();
        bytes[handler..handler + 4].copy_from_slice(b"hint");
        let audio_only = dir.join(format!("footage-audio-only-{stamp}.m4a"));
        std::fs::write(&audio_only, bytes).unwrap();
        let decoded = read(&audio_only).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.frames.len()),
            (0, 0, 0)
        );
        assert!(decoded
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn aac_transport_frames_decode() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-aac-{stamp}.aac"));
        let pcm: Vec<i16> = (0..4096 * 2)
            .map(|index| ((index / 2) as f32 * 0.04).sin().mul_add(9000.0, 0.0) as i16)
            .collect();
        let encoded = AacEncoder::new(48_000, 2, 128).encode_pcm(&pcm, 0);
        let mut bytes = Vec::new();
        for sample in encoded {
            let length = sample.data.len() + 7;
            assert!(length < 8192);
            bytes.extend_from_slice(&[
                0xff,
                0xf1,
                (1 << 6) | (3 << 2),
                (2 << 6) | ((length >> 11) as u8 & 3),
                (length >> 3) as u8,
                ((length as u8 & 7) << 5) | 0x1f,
                0xfc,
            ]);
            bytes.extend_from_slice(&sample.data);
        }
        std::fs::write(&path, bytes).unwrap();
        let decoded = read(&path).unwrap();
        assert_eq!(
            decoded
                .audio
                .first()
                .map(|track| (track.sample_rate, track.channels)),
            Some((48_000, 2))
        );
        assert!(decoded
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn movie_reads_sample_durations_and_display_order() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-timing-{stamp}.mp4"));
        let mut encoder = RealH264Encoder::new(16, 16, 25, 800);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut writer = Mp4Writer::create(&path, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        for (index, level) in [40u8, 90, 140, 200].into_iter().enumerate() {
            let (sample, _) = encoder.encode_yuv420p(
                &topology,
                &vec![level; 256],
                &vec![128; 64],
                &vec![128; 64],
                index as u64 * 40_000,
                index == 0,
            );
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, [0, 4, -2, -1][index])
                .unwrap();
        }
        writer
            .set_video_durations(&[1000, 2000, 3000, 4000])
            .unwrap();
        writer.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!(clip.fps, (10, 1));
        let timing = probe_precision_header(&path).unwrap();
        let starts = timing.presentation_ns().unwrap();
        assert_eq!(starts.len(), 5);
        // The final two decode samples in display order share a composition instant.
        assert_eq!(starts, &[0, 40_000_000, 200_000_000, 200_000_000, 360_000_000]);
        assert_eq!(clip.frames.len(), 4);
        let mean = |frame: &[u8]| {
            frame
                .iter()
                .step_by(3)
                .map(|value| u64::from(*value))
                .sum::<u64>()
        };
        assert!(mean(&clip.frames[1]) > mean(&clip.frames[2]));
    }

    #[test]
    fn vp8_webm_readback_and_scoped_failure_across_product_readers() {
        use crate::media_pipeline::mkv::{
            xiph_lace_vorbis_headers, MkvTrackKind, MkvTrackSpec, MkvWriter,
        };
        use crate::media_pipeline::vp8::Vp8Encoder;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let work_dir = std::env::temp_dir().join(format!(
            "vp8-readback-unit-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&work_dir).unwrap();

        let webm_path = work_dir.join("real_vp8_with_audio.webm");
        let (w, h) = (64usize, 48usize);

        // Encode 4 distinct real YUV420p frames with the in-house VP8 encoder
        // plus stereo sine-wave audio with the in-house Vorbis encoder (silent, written to file).
        let luma_levels = [36u8, 96u8, 156u8, 216u8];
        let u_plane = vec![118u8; (w / 2) * (h / 2)];
        let v_plane = vec![142u8; (w / 2) * (h / 2)];
        let mut vp8_enc = Vp8Encoder::new(w, h, 18, 1200);
        let vp8_packets: Vec<Vec<u8>> = luma_levels
            .iter()
            .map(|&luma| {
                let y_plane = vec![luma; w * h];
                vp8_enc.encode_keyframe(&y_plane, &u_plane, &v_plane)
            })
            .collect();

        let samples_per_channel = 48_000 * 4 / 25;
        let mut pcm = Vec::with_capacity(samples_per_channel * 2);
        for i in 0..samples_per_channel {
            let t = i as f32 / 48_000.0;
            pcm.push((2.0 * std::f32::consts::PI * 330.0 * t).sin() * 0.25);
            pcm.push((2.0 * std::f32::consts::PI * 550.0 * t).sin() * 0.25);
        }
        let pcm_track = disc_library::audio_codecs::PcmTrack {
            sample_rate: 48_000,
            channels: 2,
            samples: pcm,
            language: *b"eng",
            name: "Stereo".to_owned(),
        };
        let (vorbis_headers, vorbis_packets) =
            disc_library::audio_codecs::ogg::encode_vorbis_packets(&pcm_track, 128).unwrap();
        let vorbis_private = xiph_lace_vorbis_headers(&vorbis_headers).unwrap();

        let tracks = [
            MkvTrackSpec {
                track_number: 1,
                codec_id: "V_VP8".to_owned(),
                codec_private: Vec::new(),
                language: *b"und",
                name: "Video".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width: w as u32,
                    height: h as u32,
                    default_duration_ns: 40_000_000,
                    colour: Default::default(),
                    bits_per_channel: 8,
                },
            },
            MkvTrackSpec {
                track_number: 2,
                codec_id: "A_VORBIS".to_owned(),
                codec_private: vorbis_private,
                language: *b"eng",
                name: "Stereo".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 2,
                },
            },
        ];
        let mut writer = MkvWriter::create(&webm_path, "vp8-unit", &tracks).unwrap();
        for (idx, pkt) in vp8_packets.iter().enumerate() {
            writer.write_block(1, idx as u64 * 40, true, pkt).unwrap();
        }
        for (pkt, granule) in &vorbis_packets {
            let pts_ms = (*granule * 1000) / 48_000;
            writer.write_block(2, pts_ms, true, pkt).unwrap();
        }
        writer.finish(Some(160)).unwrap();

        let raw_bytes = std::fs::read(&webm_path).unwrap();
        assert!(raw_bytes.windows(5).any(|win| win == b"V_VP8"));
        assert!(raw_bytes.windows(8).any(|win| win == b"A_VORBIS"));

        // 1. crate::footage::read (RGB + decoded Vorbis audio)
        let clip = read(&webm_path).expect("footage::read must decode V_VP8 WebM");
        assert_eq!((clip.width, clip.height), (w, h));
        assert_eq!(clip.frames.len(), 4);
        assert_eq!(clip.audio.len(), 1);
        assert_eq!(clip.audio[0].channels, 2);
        assert!(
            clip.audio[0].samples.iter().any(|s| s.abs() > 0.01),
            "decoded Vorbis soundtrack must preserve real audio signal"
        );
        let frame_mean_r = |rgb: &[u8]| -> f64 {
            rgb.iter().step_by(3).map(|&b| f64::from(b)).sum::<f64>() / (w * h) as f64
        };
        assert!(
            frame_mean_r(&clip.frames[3]) > frame_mean_r(&clip.frames[0]) + 80.0,
            "decoded VP8 frames must reflect distinct encoded luma levels"
        );

        // 2. crate::footage::read_picture_only and crate::footage::read_rgba
        let pic_only = read_picture_only(&webm_path).expect("read_picture_only must decode V_VP8");
        assert_eq!(pic_only.frames.len(), 4);
        assert!(pic_only.audio.is_empty());
        let rgba = read_rgba(&webm_path, true).expect("read_rgba must decode V_VP8");
        assert_eq!(rgba.frames.len(), 4);
        assert_eq!(rgba.frames[0].len(), w * h * 4);
        assert_eq!(rgba.frames[0][3], 255);
        assert_eq!(rgba.audio.len(), 1);

        // 3. crate::footage::probe_precision_header + read_precision + PrecisionVideoReader
        let header = probe_precision_header(&webm_path)
            .expect("probe_precision_header must accept V_VP8 WebM");
        assert_eq!((header.width, header.height, header.frame_count), (w, h, 4));
        assert_eq!(header.bit_depth, 8);
        assert_eq!(header.audio_tracks, 1);
        assert!(header.supports_streaming);

        let precision = read_precision(&webm_path)
            .expect("read_precision must decode V_VP8 WebM");
        assert_eq!(precision.frames.len(), 4);
        assert_eq!(precision.audio.len(), 1);

        let mut reader = PrecisionVideoReader::open(&webm_path, 2)
            .expect("PrecisionVideoReader::open must accept V_VP8 WebM");
        for idx in 0..4 {
            let frame = reader
                .load_frame(idx)
                .unwrap_or_else(|e| panic!("PrecisionVideoReader failed on VP8 frame {idx}: {e}"));
            match frame {
                PrecisionFrame::Yuv(yuv) => {
                    assert_eq!((yuv.width() as usize, yuv.height() as usize), (w, h));
                    let mean_y = yuv.y().iter().map(|&v| f64::from(v)).sum::<f64>()
                        / (w * h) as f64;
                    assert!(
                        (mean_y - f64::from(luma_levels[idx])).abs() < 12.0,
                        "frame {idx} mean_y={mean_y} vs expected {}",
                        luma_levels[idx]
                    );
                }
                PrecisionFrame::Rgb16(_) => panic!("expected YUV precision frame for VP8"),
            }
        }
        let (audio_track, _) = reader
            .read_audio_track(0, None)
            .expect("PrecisionVideoReader audio readback must decode Vorbis");
        assert!(audio_track.samples.iter().any(|s| s.abs() > 0.01));

        // 4. legacy_footage::matroska_video_packets
        let packets = crate::legacy_footage::matroska_video_packets(&webm_path)
            .expect("matroska_video_packets must accept V_VP8");
        assert_eq!(packets.codec, "V_VP8");
        assert_eq!(packets.packets.len(), 4);
        assert_eq!((packets.width, packets.height), (w, h));

        // 5. Scoped failure: corrupt VP8 bitstream inside valid Matroska/WebM container
        // must fail cleanly without panicking and without affecting subsequent valid reads.
        let corrupt_path = work_dir.join("corrupt_vp8.webm");
        let track_spec = crate::media_pipeline::mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_VP8".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "Video".to_owned(),
            default_track: true,
            kind: crate::media_pipeline::mkv::MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 40_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        };
        let mut corrupt_writer =
            crate::media_pipeline::mkv::MkvWriter::create(&corrupt_path, "corrupt", &[track_spec])
                .unwrap();
        // Set bit 0 = 1 (inter-predicted frame without prior keyframe).
        corrupt_writer
            .write_block(1, 0, true, &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
            .unwrap();
        corrupt_writer.finish(Some(40)).unwrap();

        let err_read = read(&corrupt_path).unwrap_err();
        assert!(
            err_read.contains("VP8"),
            "scoped corrupt VP8 error must name VP8: {err_read}"
        );
        let err_prec = read_precision(&corrupt_path).unwrap_err();
        assert!(err_prec.contains("VP8"), "unexpected error: {err_prec}");
        let mut corrupt_reader = PrecisionVideoReader::open(&corrupt_path, 2).unwrap();
        let err_stream = corrupt_reader.load_frame(0).unwrap_err();
        assert!(err_stream.contains("VP8"), "unexpected error: {err_stream}");

        // Valid WebM still decodes cleanly right after the scoped failure.
        let retry_clip = read(&webm_path).expect("valid V_VP8 WebM must decode after scoped failure");
        assert_eq!(retry_clip.frames.len(), 4);

        let _ = std::fs::remove_dir_all(&work_dir);
    }
}
