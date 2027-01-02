//! The movie reader presents decoded pictures in display order. Only the
//! edited pictures and audio samples are muxed. No original video payload
//! or subtitle text is embedded in the output.
//! Fixed cache, batch, memory-reservation and precision values are listed in
//! docs/private-data-redaction.md under "Fixed implementation references".
use super::{check_cancel, count, mask, reserve, Kind, Policy, Rect, NAME, R};
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer},
    MediaTags,
};
use disc_library::{
    audio_codecs::alac::AlacStreamEncoder,
    memory_budget,
    time_remap::{ChromaSubsampling, Picture, YuvPicture},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

const AUDIO_SAMPLE_BATCH_FRAMES: usize = 4096;

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

fn path<'a>(request: &'a Value, key: &str) -> R<&'a Path> {
    request[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(Path::new)
        .ok_or_else(|| format!("Provide a {key} path"))
}

fn same_file(source: &Path, output: &Path) -> R<bool> {
    let a = source
        .canonicalize()
        .map_err(|e| format!("Cannot open source: {e}"))?;
    if let Ok(b) = output.canonicalize() {
        if a == b {
            return Ok(true);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let left = a.metadata().map_err(|e| e.to_string())?;
            let right = b.metadata().map_err(|e| e.to_string())?;
            if left.dev() == right.dev() && left.ino() == right.ino() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn tick_ms(header: &PrecisionHeader, index: usize) -> R<u64> {
    if let Some(times) = header.presentation_ns() {
        if let Some(&ns) = times.get(index) {
            // Regions are specified in milliseconds; floor nanoseconds at
            // the exact SI conversion of 1,000,000 ns per millisecond.
            return Ok(ns / 1_000_000);
        }
    }
    let numerator = (index as u128)
        .checked_mul(1000)
        .and_then(|n| n.checked_mul(u128::from(header.fps.1)))
        .ok_or("Picture time overflow")?;
    u64::try_from(numerator / u128::from(header.fps.0))
        .map_err(|_| "Picture time exceeds the u64 millisecond representation".into())
}

fn write_audio(
    writer: &mut Mp4Writer,
    reader: &mut PrecisionVideoReader,
    source: &Path,
    tracks: &[Mp4Track],
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    let audio: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
    if !tracks.is_empty() && audio.len() != reader.header().audio_tracks {
        return Err("The movie audio track table is inconsistent".into());
    }
    for index in 0..reader.header().audio_tracks {
        check_cancel(cancel)?;
        if let Some(&track) = audio.get(index) {
            let name = if crate::media_pipeline::metadata::looks_like_provenance(&track.name) {
                ""
            } else {
                &track.name
            };
            let (rate, channels, lang) = (track.sample_rate, track.channels, track.language);
            let spec = match track.codec.as_str() {
                "mp4a" if track.aac_config().len() >= 2 => {
                    let cfg = track.aac_config();
                    AudioTrackSpec::aac(name, lang, rate, channels, [cfg[0], cfg[1]])
                }
                "ac-3" => AudioTrackSpec::ac3(name, lang, rate, channels),
                "alac" if !track.alac_cookie.is_empty() => {
                    AudioTrackSpec::alac(name, lang, rate, channels, track.alac_cookie.clone())
                }
                _ if track.pcm.is_some() => {
                    AudioTrackSpec::pcm(name, lang, rate, channels, track.pcm.unwrap().depth)
                }
                _ => return Err(format!("Cannot preserve {} audio", track.codec)),
            };
            if rate == 0 || channels == 0 || track.timescale != rate {
                return Err("Audio sample rate and media clock disagree".into());
            }
            let id = writer.add_audio(spec);
            if track.codec == "mp4a" {
                writer.set_aac_config(id, track.aac_config())?;
            }
            writer.set_audio_default(id, track.enabled);
            writer.set_audio_lead_ms(id, track.start_delay_ms);
            writer.set_audio_media_start(id, track.media_start)?;
            let _packet = reserve(track.sizes.iter().max().copied().unwrap_or_default() as usize)?;
            let mut packet = Vec::new();
            for (i, &duration) in track.sample_durations.iter().enumerate() {
                check_cancel(cancel)?;
                mp4::read_sample_into(&mut file, track, i, &mut packet)?;
                if let Some(pcm) = track.pcm {
                    let little = pcm.depth == mp4::PcmDepth::Bits16;
                    if little != (pcm.order == mp4::PcmOrder::Little) {
                        for sample in packet.chunks_exact_mut(usize::from(pcm.depth.bits() / 8)) {
                            sample.reverse();
                        }
                    }
                }
                writer.write_audio_sample_with_duration(id, &packet, duration)?;
            }
            if track.sample_durations.len() != track.sizes.len() {
                return Err("Incomplete audio timing table".into());
            }
        } else {
            // Non-ISO sources use one decoded soundtrack at a time, without
            // resampling, downmixing, or synthesizing an absent track.
            let peak = reader.header().audio_track_decode_peak_bytes[index];
            let _audio = reserve(usize::try_from(peak).map_err(|_| "Audio size overflow")?)?;
            let (sound, _) = reader.read_audio_track(index, None)?;
            let channels =
                u16::try_from(sound.channels).map_err(|_| "Audio channel count overflow")?;
            if channels == 0 || sound.sample_rate == 0 || sound.samples.len() % sound.channels != 0
            {
                return Err("Invalid audio layout".into());
            }
            if let Some(samples) = sound.source_f64_samples {
                let id = writer.add_audio(AudioTrackSpec::pcm(
                    "Audio",
                    sound.language,
                    sound.sample_rate,
                    channels,
                    mp4::PcmDepth::Float64,
                ));
                writer.write_pcm_samples_f64(id, &samples)?;
            } else if sound.source_pcm_float {
                let id = writer.add_audio(AudioTrackSpec::pcm(
                    "Audio",
                    sound.language,
                    sound.sample_rate,
                    channels,
                    mp4::PcmDepth::Float32,
                ));
                writer.write_pcm_samples(id, &sound.samples)?;
            } else {
                let mut encoder = AlacStreamEncoder::new(sound.sample_rate, sound.channels)?;
                let id = writer.add_audio(AudioTrackSpec::alac(
                    "Audio",
                    sound.language,
                    sound.sample_rate,
                    channels,
                    encoder.magic_cookie(),
                ));
                // Submit 4096 interleaved sample frames per ALAC batch. This
                // bounds transient packet assembly without limiting duration.
                for chunk in sound
                    .samples
                    .chunks(AUDIO_SAMPLE_BATCH_FRAMES * sound.channels)
                {
                    check_cancel(cancel)?;
                    for (bytes, duration) in encoder.push_f32(chunk)? {
                        writer.write_audio_sample_with_duration(id, &bytes, duration)?;
                    }
                }
                if let Some((bytes, duration)) = encoder.finish()? {
                    writer.write_audio_sample_with_duration(id, &bytes, duration)?;
                }
            }
        }
    }
    Ok(())
}

fn video_clock(writer: &mut Mp4Writer, h: &PrecisionHeader, tracks: &[Mp4Track]) -> R<Vec<u32>> {
    if let Some(track) = tracks.iter().find(|t| t.is_video()) {
        let timeline = track.presentation_timeline()?;
        let mut durations = timeline
            .samples
            .iter()
            .map(|s| {
                u32::try_from(s.duration)
                    .ok()
                    .filter(|d| *d != 0)
                    .ok_or("Invalid picture duration")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if durations.len() != h.frame_count || durations.is_empty() {
            return Err("Picture timing table disagrees with the decoded frames".into());
        }
        writer.set_picture_rate(track.timescale, durations[0])?;
        if track.start_delay_ms != 0 {
            let (scale, _) =
                mp4::delayed_rate(track.timescale, durations[0], track.start_delay_ms)?;
            for d in &mut durations {
                *d = d
                    .checked_mul(scale / track.timescale)
                    .ok_or("Picture delay exceeds media clock")?;
            }
            writer.set_video_delay_ms(track.start_delay_ms)?;
        }
        writer.set_hdr_boxes(
            track
                .hdr_boxes
                .iter()
                .filter(|(tag, _)| matches!(tag, b"mdcv" | b"clli"))
                .cloned()
                .collect(),
        );
        return Ok(durations);
    }
    if let Some(ns) = h.presentation_ns() {
        if ns.len() != h.frame_count + 1 {
            return Err("Missing picture timestamps".into());
        }
        let durations = ns
            .windows(2)
            .map(|s| {
                u32::try_from(s[1].saturating_sub(s[0]))
                    .ok()
                    .filter(|d| *d != 0)
                    .ok_or("Invalid presentation interval")
            })
            .collect::<Result<Vec<_>, _>>()?;
        writer.set_picture_rate(1_000_000_000, durations[0])?;
        return Ok(durations);
    }
    writer.set_picture_rate(h.fps.0, h.fps.1)?;
    Ok(vec![])
}

enum Encoder {
    Avc(Box<RealH264Encoder>),
    Hevc(Box<HevcPrecisionIntraEncoder>),
    Rgba,
    Yuv16,
}

// Keep all untouched source samples at their original precision. Chroma
// cells intersecting an edited rectangle are regenerated from the edited RGB.
fn planar(
    native: Option<YuvPicture>,
    rgb: &Picture,
    areas: &[(Rect, Kind)],
    h: &PrecisionHeader,
) -> YuvPicture {
    let Some(mut original) =
        native.filter(|p| p.chroma() == h.chroma && p.bit_depth() == h.bit_depth)
    else {
        return YuvPicture::from_picture(rgb, h.bit_depth, h.chroma, h.color);
    };
    if areas.is_empty() {
        return original;
    }
    let edited = YuvPicture::from_picture(rgb, h.bit_depth, h.chroma, h.color);
    let mono = h.chroma == ChromaSubsampling::Yuv400;
    let (sx, sy) = match h.chroma {
        ChromaSubsampling::Yuv400 => (1, 1),
        ChromaSubsampling::Yuv420 => (2, 2),
        ChromaSubsampling::Yuv422 => (2, 1),
        ChromaSubsampling::Yuv444 => (1, 1),
    };
    let (y, cb, cr) = original.color_planes_mut();
    for (r, _) in areas {
        for row in r.y..r.end_y {
            let range = row * h.width + r.x..row * h.width + r.end_x;
            y[range.clone()].copy_from_slice(&edited.y()[range]);
        }
        if !mono {
            for row in r.y / sy..r.end_y.div_ceil(sy) {
                let base = row * h.width.div_ceil(sx);
                let range = base + r.x / sx..base + r.end_x.div_ceil(sx);
                cb[range.clone()].copy_from_slice(&edited.cb()[range.clone()]);
                cr[range.clone()].copy_from_slice(&edited.cr()[range]);
            }
        }
    }
    original
}

pub(super) fn process(
    request: &Value,
    policy: &Policy,
    cancel: Option<&AtomicBool>,
    mut view: Option<super::Preview<'_>>,
) -> R<Value> {
    let source = path(request, "source")?;
    let output = path(request, "output")?;
    let preview = request["action"] == "preview";
    let overwrite = request["overwrite"].as_bool().unwrap_or(false);
    if same_file(source, output)? {
        return Err("Source and output must be different files".into());
    }
    if let Ok(existing) = output.symlink_metadata() {
        if !overwrite || !existing.is_file() {
            return Err("Output exists or is not a regular file".into());
        }
    }
    if !policy.targets() {
        return Err("Select at least one text category or recorded region".into());
    }
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if preview && ext != "png" {
        return Err("Preview needs a PNG output".into());
    }
    if !preview && !matches!(ext.as_str(), "mov" | "mp4") {
        return Err("Choose an MP4 or MOV output".into());
    }

    let probe = footage::probe_precision_header(source)?;
    let pixels = probe
        .width
        .checked_mul(probe.height)
        .ok_or("Picture size overflow")?;
    let retained = if probe.supports_streaming {
        0
    } else {
        probe.frame_count
    };
    // Reserve 48 bytes per source pixel for the active working set, plus 10
    // bytes per retained non-streaming frame. Exact accounting is in the docs.
    let per_pixel = retained
        .checked_mul(10)
        .and_then(|extra| 48usize.checked_add(extra))
        .ok_or("Movie workspace estimate overflow")?;
    let bytes = pixels.checked_mul(per_pixel).ok_or("Movie size overflow")?;
    let _frames = reserve(bytes)?;
    // Forward-only decoding needs exactly the current/next picture pair.
    let mut reader = PrecisionVideoReader::open(source, 2)?;
    let mut h = reader.header().clone();
    if h.frame_count == 0 || h.fps.0 == 0 || h.fps.1 == 0 || h.width == 0 || h.height == 0 {
        return Err("No timed video pictures".into());
    }
    let output_width =
        u32::try_from(h.width).map_err(|_| "Picture width exceeds the MP4 representation")?;
    let output_height =
        u32::try_from(h.height).map_err(|_| "Picture height exceeds the MP4 representation")?;
    let start = if preview {
        usize::try_from(request["frame"].as_u64().unwrap_or(0))
            .map_err(|_| "Preview frame exceeds the platform index representation")?
    } else {
        0
    };
    if start >= h.frame_count {
        return Err("Preview frame is out of range".into());
    }
    let end = if preview { start + 1 } else { h.frame_count };
    let yolo = memory_budget::shared_config().mode.is_yolo();
    // The operation contract documents the exact u32 representation boundary.
    let bitrate = u32::try_from(count(request, "bitrate_kbps")?).map_err(|_| "Invalid bitrate")?;
    let (stage, file) = mp4::open_unique_scratch_file(output, "redaction")?;
    let mut stage = Stage(stage);
    let mut destination = Some(file);
    let mut movie = None;
    let mut topology = crate::media_pipeline::active_topology(false);
    topology.default_workers = policy.workers;
    let mut codec = "png";
    let mut durations = Vec::new();
    let mut _encoder_lease = None;
    if !preview {
        let mut writer = Mp4Writer::create_with_file(
            &stage.0,
            destination.take().unwrap(),
            output_width,
            output_height,
            crate::media_pipeline::h264::rounded_fps(h.fps.0, h.fps.1),
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(yolo)?;
        if ext == "mov" {
            writer.set_brand(Mp4Brand::QuickTime);
        }
        let color = h.color;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        if let Some(icc) = &h.icc_profile {
            writer.set_color_icc(icc.clone());
        }
        let tracks = if matches!(
            crate::media_pipeline::source::detect(source),
            Ok(crate::media_pipeline::source::SourceKind::Mp4)
        ) {
            Some(mp4::read_tracks_budgeted(source, yolo)?)
        } else {
            None
        };
        let source_tracks = tracks
            .as_ref()
            .map(|table| table.tracks())
            .unwrap_or_default();
        durations = video_clock(&mut writer, &h, source_tracks)?;
        let rc = if bitrate == 0 {
            RateControlMode::Lossless
        } else {
            RateControlMode::Vbr
        };
        // Alpha and source precision above the built-in 12-bit encoder path
        // require the documented uncompressed output path.
        let encoder = if h.has_alpha || h.bit_depth > 12 {
            if bitrate != 0 {
                return Err("Uncompressed precision video requires bitrate_kbps 0".into());
            }
            if h.has_alpha || !h.is_native_yuv {
                writer.set_video_codec(*b"b64a", [0; 4], vec![]);
                codec = "b64a";
                Encoder::Rgba
            } else {
                writer.set_video_codec(footage::yuv16_fourcc(h.chroma), [0; 4], vec![]);
                codec = "yuv16";
                Encoder::Yuv16
            }
        } else if h.bit_depth == 8
            && h.width % 2 == 0
            && h.height % 2 == 0
            && (h.chroma == ChromaSubsampling::Yuv420 || !h.is_native_yuv)
        {
            h.chroma = ChromaSubsampling::Yuv420;
            let mut cfg =
                H264EncoderConfig::new_rational(h.width, h.height, h.fps.0, h.fps.1, bitrate);
            cfg.rate_control = rc;
            cfg.color_primaries = color.primaries.try_into().ok();
            cfg.transfer_characteristics = color.transfer_characteristics.try_into().ok();
            cfg.matrix_coefficients = color.matrix_coefficients.try_into().ok();
            cfg.full_range = color.full_range;
            _encoder_lease = Some(memory_budget::BudgetLease::reserve(
                "redaction encoder",
                RealH264Encoder::streaming_working_bytes(&cfg, &topology)?,
                yolo,
            )?);
            let enc = RealH264Encoder::with_config(cfg);
            writer.set_video_config(enc.avcc_record());
            codec = "avc1";
            Encoder::Avc(Box::new(enc))
        } else {
            if h.width % 2 != 0 || h.height % 2 != 0 {
                h.chroma = ChromaSubsampling::Yuv444;
            }
            let enc = HevcPrecisionIntraEncoder::with_rate_control(
                h.width,
                h.height,
                h.fps,
                h.bit_depth,
                h.chroma,
                color,
                bitrate,
                None,
                rc,
            )?;
            writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
            codec = "hvc1";
            Encoder::Hevc(Box::new(enc))
        };
        write_audio(&mut writer, &mut reader, source, source_tracks, cancel)?;
        movie = Some((writer, encoder));
    }
    let mut counts = [0u64; 4];
    let mut changed = 0;
    for index in start..end {
        check_cancel(cancel)?;
        let (mut picture, native) = match reader.load_frame(index)? {
            PrecisionFrame::Rgb16(p) => (p, None),
            PrecisionFrame::Yuv(p) => (p.to_picture16(), Some(p)),
        };
        if (picture.width() as usize, picture.height() as usize) != (h.width, h.height) {
            return Err("Picture geometry changed during redaction".into());
        }
        let pts = tick_ms(&h, index)?;
        let areas = policy.areas(&picture, pts)?;
        if !areas.is_empty() {
            changed += 1;
        }
        mask::paint_all(policy, &mut picture, &areas)?;
        for &(_, kind) in &areas {
            counts[kind as usize] += 1;
        }
        if let Some((writer, encoder)) = &mut movie {
            match encoder {
                Encoder::Rgba => writer.write_video_sample(&footage::pack_b64a(&picture), true)?,
                _ => {
                    let yuv = planar(native, &picture, &areas, &h);
                    match encoder {
                        Encoder::Avc(enc) => {
                            let (y, u, v) = yuv.to_yuv420p8();
                            let (packet, _) = enc.try_encode_yuv420p(
                                &topology,
                                &y,
                                &u,
                                &v,
                                pts.checked_mul(1000).ok_or(
                                    "Picture time exceeds the encoder microsecond representation",
                                )?,
                                index == 0,
                            )?;
                            writer.write_video_sample(&packet.avcc_sample, packet.keyframe)?;
                        }
                        Encoder::Hevc(enc) => {
                            writer.write_video_sample(&enc.encode_idr_hvcc_rc(&yuv)?.0, true)?
                        }
                        Encoder::Yuv16 => {
                            writer.write_video_sample(&footage::pack_yuv16(&yuv)?.1, true)?
                        }
                        Encoder::Rgba => unreachable!(),
                    }
                }
            }
        } else {
            let rgba: Vec<_> = picture
                .pixels()
                .iter()
                .enumerate()
                .flat_map(|(i, c)| [c.r, c.g, c.b, picture.alpha().map_or(65535, |a| a[i])])
                .collect();
            let png = crate::snapshot_png::encode_rgba16(h.width, h.height, &rgba);
            if let Some(render) = view.take() {
                render(h.width, h.height, &rgba)?;
            }
            let mut file = destination.take().unwrap();
            file.write_all(&png)
                .and_then(|_| file.sync_all())
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some((mut writer, _)) = movie {
        check_cancel(cancel)?;
        if !durations.is_empty() {
            writer.set_video_durations(&durations)?;
        }
        writer.finish()?;
        let tracks = mp4::read_tracks_budgeted(&stage.0, yolo)?;
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("Missing output picture track")?;
        if video.sizes.len() != h.frame_count
            || video.width as usize != h.width
            || video.height as usize != h.height
            || tracks.iter().filter(|t| t.is_audio()).count() != h.audio_tracks
            || (!durations.is_empty() && video.sample_durations != durations)
        {
            return Err("Redacted movie did not preserve the input layout and timing".into());
        }
    }
    let bytes = stage.0.metadata().map_err(|e| e.to_string())?.len();
    let result = json!({"operation":NAME,"action":request["action"],"output":output,"style":request["style"],
        "width":h.width,"height":h.height,"frames":end-start,"frames_redacted":changed,
        "audio_tracks":if preview {0} else {h.audio_tracks},"fps":h.fps,"codec":codec,"bytes":bytes,
        "workers":policy.workers,"emails":counts[0],"phones":counts[1],"cards":counts[2],"regions":counts[3]});
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(&stage.0, output)
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
    }
    .map_err(|e| format!("Cannot publish redaction: {e}"))?;
    stage.0.clear();
    Ok(result)
}
