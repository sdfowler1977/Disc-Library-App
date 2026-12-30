// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Camera and movie adapters for the same per-stream gaze tracker.
use super::{json, Value, R};
use crate::footage::{self, PrecisionFrame, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth, PcmOrder};
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{shared_mode, BudgetLease};
use crate::screen_capture::studio::sources::FrameSource;
use crate::time_remap::{Colour, YuvPicture};
use disc_library::eye_contact::{Landmarks, Measurement, Point, Settings, State, Tracker};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const NAME: &str = "eye_contact_correction";
const TUNING: &[&str] = &[
    "correction_strength",
    "gaze_yaw_low",
    "gaze_yaw_high",
    "gaze_pitch_low",
    "gaze_pitch_high",
    "blink_sensitivity",
    "temporal_smoothing",
    "min_confidence",
    "analysis_width",
    "workers",
    "live_enabled",
];

pub(crate) fn schema() -> Value {
    let share = json!({"type":"number","minimum":0,"maximum":1});
    let angle = json!({"type":"number","minimum":0,"maximum":90});
    let uint = json!({"type":"integer","minimum":0});
    let dimension = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    let text = json!({"type":"string","minLength":1});
    json!({
        "action":{"type":"string","enum":["correct","analyze","camera","live"]},
        "source":text, "output":text, "device":text,
        "duration_ms":{"type":"integer","minimum":1},
        "width":dimension,"height":dimension,"frame_rate":text,"pixel_format":text,
        "camera_input":{"type":"integer","minimum":0,"maximum":u32::MAX},
        "correction_strength":share, "blink_sensitivity":share,
        "temporal_smoothing":share, "min_confidence":share,
        "gaze_yaw_low":angle, "gaze_yaw_high":angle, "gaze_pitch_low":angle, "gaze_pitch_high":angle,
        "analysis_width":uint, "workers":uint, "live_enabled":{"type":"boolean"}
    })
}

pub(crate) fn settings(input: &Value, defaults: bool) -> R<Settings> {
    let map = input.as_object().ok_or("Expected eye contact settings")?;
    if defaults {
        for field in map.keys() {
            if !TUNING.contains(&field.as_str()) {
                return Err(format!("{field} cannot be saved as an eye contact default"));
            }
        }
    }
    let mut s = Settings::default();
    let number = |key: &str, v: f32| -> R<f32> {
        match map.get(key) {
            None => Ok(v),
            Some(value) => value
                .as_f64()
                .map(|n| n as f32)
                .ok_or_else(|| format!("Invalid {key}")),
        }
    };
    let count = |key: &str, v: usize| -> R<usize> {
        match map.get(key) {
            None => Ok(v),
            Some(value) => value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("Invalid {key}")),
        }
    };
    s.correction_strength = number("correction_strength", s.correction_strength)?;
    s.blink_sensitivity = number("blink_sensitivity", s.blink_sensitivity)?;
    s.gaze_yaw_low = number("gaze_yaw_low", s.gaze_yaw_low)?;
    s.gaze_yaw_high = number("gaze_yaw_high", s.gaze_yaw_high)?;
    s.gaze_pitch_low = number("gaze_pitch_low", s.gaze_pitch_low)?;
    s.gaze_pitch_high = number("gaze_pitch_high", s.gaze_pitch_high)?;
    s.temporal_smoothing = number("temporal_smoothing", s.temporal_smoothing)?;
    s.min_confidence = number("min_confidence", s.min_confidence)?;
    s.workers = count("workers", s.workers)?;
    s.analysis_width = count("analysis_width", s.analysis_width)?;
    s.validate()?;
    Ok(s)
}

fn check(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || crate::net::operation_cancelled()
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err("Eye contact correction cancelled".into())
    } else {
        Ok(())
    }
}

fn lease(bytes: u64) -> R<BudgetLease> {
    BudgetLease::reserve(NAME, bytes, shared_mode().is_yolo())
}

fn point(p: Point) -> Value {
    json!([p.x, p.y])
}

fn landmarks(face: Landmarks) -> Value {
    let eyes = face.eyes.map(|eye| {
        json!({
            "iris":point(eye.iris),"left":point(eye.left),"right":point(eye.right),
            "upper":point(eye.upper),"lower":point(eye.lower),"openness":eye.openness(),
            "shift":point(eye.shift),
        })
    });
    json!({"eyes":eyes,"nose":point(face.nose),"mouth":point(face.mouth),
        "confidence":face.confidence,"yaw_degrees":face.yaw,"pitch_degrees":face.pitch})
}

#[derive(Default)]
struct Stats {
    frames: usize,
    corrected: usize,
    blink: usize,
    outside: usize,
    absent: usize,
    workers: usize,
    last: Option<(usize, Landmarks)>,
}

impl Stats {
    fn observe(&mut self, m: Measurement) {
        if let Some(face) = m.face {
            self.last = Some((self.frames, face));
        }
        self.frames += 1;
        self.workers = self.workers.max(m.workers);
        match m.state {
            State::Corrected => self.corrected += 1,
            State::Blink => self.blink += 1,
            State::Outside => self.outside += 1,
            State::NoFace => self.absent += 1,
            State::Aligned => {}
        }
    }

    fn result(
        &self,
        input: &Value,
        action: &str,
        width: usize,
        height: usize,
        fps: (u32, u32),
    ) -> Value {
        let mut result = json!({
            "operation":NAME,"action":action,"frames":self.frames,"width":width,"height":height,
            "frame_rate":format!("{}/{}",fps.0,fps.1), "workers":self.workers,
            "corrected_frames":if action=="analyze" {0} else {self.corrected},
            "eligible_frames":self.corrected,"blink_frames":self.blink,
            "outside_frames":self.outside,"no_face_frames":self.absent,
            "landmarks":self.last.map(|(_,f)|landmarks(f)),
            "landmark_frame":self.last.map(|(i,_)|i),
            "settings":tuning(input)
        });
        if let Some(source) = input.get("source") {
            result["source"] = source.clone();
        }
        if let Some(output) = input.get("output") {
            result["output"] = output.clone();
        }
        result
    }
}

fn tuning(input: &Value) -> Value {
    let mut saved = input.clone();
    if let Some(map) = saved.as_object_mut() {
        map.retain(|k, _| TUNING.contains(&k.as_str()));
    }
    saved
}

// Each physical camera owns its tracker. A disabled filter introduces no
// per-frame allocation, detection or conversion in the studio compositor.
pub(crate) fn live_tracker() -> R<Option<Tracker>> {
    let input = super::operation_input(NAME, "{}", false)?;
    if input["live_enabled"] == true {
        Ok(Some(Tracker::new(settings(&input, false)?)?))
    } else {
        Ok(None)
    }
}

fn live(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    use crate::settings_registry::SettingValue;
    let saved = tuning(input);
    let mut registry = super::runtime_settings()?;
    registry
        .set_user(NAME, SettingValue::Text(saved.to_string()))
        .map_err(|e| e.to_string())?;
    check(cancel)?;
    super::save_studio_settings(&registry)?;
    Ok(
        json!({"operation":NAME,"action":"live","settings":saved,"live_enabled":input["live_enabled"],
        "status":"saved","applies_to":"New studio camera sources"}),
    )
}

pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check(cancel)?;
    let action = input["action"].as_str().unwrap_or("correct");
    let options = settings(input, false)?;
    for (key, allowed) in [
        ("source", matches!(action, "correct" | "analyze")),
        ("output", matches!(action, "correct" | "camera")),
        ("duration_ms", action == "camera"),
        ("device", action == "camera"),
        ("width", action == "camera"),
        ("height", action == "camera"),
        ("frame_rate", action == "camera"),
        ("pixel_format", action == "camera"),
        ("camera_input", action == "camera"),
    ] {
        if !allowed && input.get(key).is_some() {
            return Err(format!("{key} does not apply to {action}"));
        }
    }
    if action == "live" {
        return live(input, cancel);
    }
    let mut tracker = Tracker::new(options)?;
    let output = if action == "analyze" {
        None
    } else {
        let path = path(input, "output")?;
        if !matches!(
            path.extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("mp4" | "mov" | "m4v")
        ) {
            return Err("Use an MP4 or MOV output for eye contact correction".into());
        }
        if fs::symlink_metadata(path).is_ok_and(|meta| !meta.is_file()) {
            return Err("The output must be a regular file".into());
        }
        Some(path)
    };
    if action == "camera" {
        let duration = input["duration_ms"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or("Camera capture needs a positive duration_ms")?;
        let (mut source, rate) = crate::video_capture_device::camera_source(input)?;
        return camera(
            &mut source,
            rate,
            Duration::from_millis(duration),
            output.ok_or("Missing output")?,
            input,
            &mut tracker,
            cancel,
        );
    }
    let source = path(input, "source")?;
    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err("The source must be a nonempty movie".into());
    }
    if let Some(out) = output {
        if out.exists()
            && out.canonicalize().map_err(|e| e.to_string())?
                == source.canonicalize().map_err(|e| e.to_string())?
        {
            return Err("Choose a separate output for the corrected video".into());
        }
    }
    recorded(source, output, input, action, &mut tracker, cancel)
}

fn path<'a>(input: &'a Value, key: &str) -> R<&'a Path> {
    let raw = input[key]
        .as_str()
        .filter(|s| !s.trim().is_empty() && !s.chars().any(char::is_control))
        .ok_or_else(|| format!("Eye contact correction requires a valid {key} path"))?;
    Ok(Path::new(raw))
}

/// A sibling opened with create_new. No prior output is opened, moved or
/// truncated. Only a fully finalized movie can reach the final rename.
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Stage {
    fn writer(
        output: &Path,
        width: usize,
        height: usize,
        fps: (u32, u32),
        source: Option<&Path>,
    ) -> R<(Self, Mp4Writer)> {
        let width = u16::try_from(width).map_err(|_| "Width exceeds movie sample entry")?;
        let height = u16::try_from(height).map_err(|_| "Height exceeds movie sample entry")?;
        if width == 0 || height == 0 || fps.0 == 0 || fps.1 == 0 {
            return Err("Invalid picture dimensions or rate".into());
        }
        let chapters = source
            .map(mp4::read_chapters)
            .transpose()?
            .unwrap_or_default();
        let mut tags = MediaTags::default();
        if let Some(src) = source {
            if let Some(title) = mp4::read_mp4_title(src)? {
                tags.title = title;
            }
        }
        let (staged, file) = mp4::open_unique_scratch_file(
            output,
            output.extension().and_then(|s| s.to_str()).unwrap_or("mp4"),
        )?;
        let guard = Stage(staged);
        let nominal = (f64::from(fps.0) / f64::from(fps.1)).round().max(1.) as u32;
        let mut writer = Mp4Writer::create_with_file(
            &guard.0,
            file,
            width.into(),
            height.into(),
            nominal,
            &tags,
            &chapters,
        )?;
        writer.set_yolo(shared_mode().is_yolo())?;
        writer.set_picture_rate(fps.0, fps.1)?;
        Ok((guard, writer))
    }

    fn finish(
        self,
        writer: Mp4Writer,
        output: &Path,
        frames: usize,
        audio: usize,
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        check(cancel)?;
        writer.finish()?;
        let tracks = mp4::read_tracks_budgeted(&self.0, shared_mode().is_yolo())?;
        if frames == 0
            || tracks.iter().find(|t| t.is_video()).map(|t| t.sizes.len()) != Some(frames)
            || tracks.iter().filter(|t| t.is_audio()).count() != audio
        {
            return Err("Incomplete eye contact movie".into());
        }
        File::open(&self.0)
            .and_then(|f| f.sync_all())
            .map_err(|e| e.to_string())?;
        check(cancel)?;
        fs::rename(&self.0, output).map_err(|e| format!("Cannot publish {}: {e}", output.display()))
    }
}

// A camera source supplies video frames only. Studio audio remains on its
// existing mixer path. Preserve capture timestamps even across dropped frames.
fn camera(
    source: &mut dyn FrameSource,
    rate: (u32, u32),
    duration: Duration,
    output: &Path,
    input: &Value,
    tracker: &mut Tracker,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let start = Instant::now();
    let mut stats = Stats::default();
    let mut sink = None;
    let mut shape = (0, 0);
    let mut pts = Vec::new();
    let mut memory = BudgetLease::empty();
    while start.elapsed() < duration {
        check(cancel)?;
        let Some(mut frame) = source.read_frame()? else {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        };
        if let Some(&first) = pts.first() {
            if Duration::from_millis(frame.pts_ms.saturating_sub(first)) >= duration {
                break;
            }
        }
        let (w, h) = (frame.width as usize, frame.height as usize);
        if sink.is_none() {
            shape = (w, h);
            memory.resize(
                NAME,
                (w as u64).saturating_mul(h as u64).saturating_mul(48),
                shared_mode().is_yolo(),
            )?;
            let (stage, mut writer) = Stage::writer(output, w, h, rate, None)?;
            writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
            writer.set_video_sample_depth(64);
            sink = Some((stage, writer));
        }
        if (w, h) != shape {
            return Err("The camera changed resolution during capture".into());
        }
        stats.observe(tracker.filter_bgra(&mut frame.bgra, w, h)?);
        let mut packed = Vec::with_capacity(frame.bgra.len() * 2);
        for p in frame.bgra.chunks_exact(4) {
            for c in [3, 2, 1, 0] {
                packed.extend([p[c], p[c]]);
            }
        }
        pts.push(frame.pts_ms);
        if let Some((_, writer)) = &mut sink {
            writer.write_video_sample(&packed, true)?;
        }
    }
    let (stage, mut writer) = sink.ok_or("The camera produced no frames")?;
    if pts.windows(2).all(|p| p[1] > p[0]) {
        let mut durations = pts
            .windows(2)
            .map(|p| {
                u32::try_from(p[1] - p[0])
                    .map_err(|_| "Camera timestamp gap exceeds container clock")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let last = (1000.0 * f64::from(rate.1) / f64::from(rate.0))
            .round()
            .max(1.) as u32;
        durations.push(last);
        writer.set_picture_rate(1000, last)?;
        writer.set_video_durations(&durations)?;
    }
    let mut result = stats.result(input, "camera", shape.0, shape.1, rate);
    result["audio_tracks"] = json!(0);
    result["video_codec"] = json!("b64a");
    stage.finish(writer, output, stats.frames, 0, cancel)?;
    Ok(result)
}

/// Move colour in the original sample space. A YUV frame never takes a
/// round trip through RGB. Leave the alpha plane and every other pixel alone.
fn process(frame: &mut PrecisionFrame, tracker: &mut Tracker, render: bool) -> R<Measurement> {
    match frame {
        PrecisionFrame::Rgb16(pic) => {
            let (w, h) = (pic.width() as usize, pic.height() as usize);
            let result = tracker.measure(w, h, |x, y| {
                let c = pic.pixels()[y * w + x];
                let y = (c.r as f32 * 0.299 + c.g as f32 * 0.587 + c.b as f32 * 0.114) / 257.;
                (y, (c.b as f32 / 257. - y) * 0.564)
            })?;
            if render {
                let edits = result.warp(w, h, 1., 1., |i| {
                    let p = pic.pixels()[i];
                    [p.r as f32, p.g as f32, p.b as f32]
                });
                for (i, [r, g, b]) in edits {
                    pic.set(
                        (i % w) as u32,
                        (i / w) as u32,
                        Colour::new(r.round() as u16, g.round() as u16, b.round() as u16),
                    );
                }
            }
            Ok(result)
        }
        PrecisionFrame::Yuv(pic) => {
            let (w, h) = (pic.width() as usize, pic.height() as usize);
            let (cw, ch) = pic.chroma_dimensions();
            let (sx, sy) = pic.chroma().chroma_scale();
            let (sx, sy) = ((1. / sx) as usize, (1. / sy) as usize);
            let unit = 1u32 << (pic.bit_depth() - 8);
            let result = tracker.measure(w, h, |x, y| {
                (
                    pic.y()[y * w + x] as f32 / unit as f32,
                    pic.cb()[y / sy * cw as usize + x / sx] as f32 / unit as f32 - 128.,
                )
            })?;
            if render && result.state == State::Corrected {
                let mut luma = pic.y().to_vec();
                let mut cb = pic.cb().to_vec();
                let mut cr = pic.cr().to_vec();
                for (i, [v]) in result.warp(w, h, 1., 1., |i| [pic.y()[i] as f32]) {
                    luma[i] = v.round() as u16;
                }
                for (i, [u, v]) in
                    result.warp(cw as usize, ch as usize, sx as f32, sy as f32, |i| {
                        [pic.cb()[i] as f32, pic.cr()[i] as f32]
                    })
                {
                    cb[i] = u.round() as u16;
                    cr[i] = v.round() as u16;
                }
                *pic = YuvPicture::new(
                    pic.width(),
                    pic.height(),
                    pic.bit_depth(),
                    pic.chroma(),
                    pic.color(),
                    luma,
                    cb,
                    cr,
                    pic.alpha().map(<[u16]>::to_vec),
                )
                .map_err(|e| e.to_string())?;
            }
            Ok(result)
        }
    }
}

enum Encoder {
    Rgb,
    Planar,
    Hevc(HevcPrecisionIntraEncoder),
}

impl Encoder {
    fn new(writer: &mut Mp4Writer, header: &footage::PrecisionHeader) -> R<Self> {
        let color = header.color;
        if header.color_explicit {
            writer.set_color_info(
                color.primaries,
                color.transfer_characteristics,
                color.matrix_coefficients,
                color.full_range,
            );
        }
        if let Some(icc) = &header.icc_profile {
            writer.set_color_icc(icc.clone());
        }
        if header.has_alpha || !header.is_native_yuv {
            writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
            writer.set_video_sample_depth(64);
            Ok(Self::Rgb)
        } else if header.bit_depth == 16 {
            writer.set_video_codec(footage::yuv16_fourcc(header.chroma), [0; 4], Vec::new());
            Ok(Self::Planar)
        } else {
            let encoder = HevcPrecisionIntraEncoder::new(
                header.width,
                header.height,
                header.fps,
                header.bit_depth,
                header.chroma,
                color,
            )?;
            writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
            Ok(Self::Hevc(encoder))
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Rgb => "b64a",
            Self::Planar => "yuv16",
            Self::Hevc(_) => "hevc",
        }
    }

    fn packet(&self, frame: &PrecisionFrame) -> R<Vec<u8>> {
        match (self, frame) {
            (Self::Rgb, PrecisionFrame::Rgb16(pic)) => Ok(footage::pack_b64a(pic)),
            (Self::Rgb, PrecisionFrame::Yuv(pic)) => Ok(footage::pack_b64a(&pic.to_picture16())),
            (Self::Planar, PrecisionFrame::Yuv(pic)) => Ok(footage::pack_yuv16(pic)?.1),
            (Self::Hevc(encoder), PrecisionFrame::Yuv(pic)) => encoder.encode_idr_hvcc(pic),
            _ => Err("Unexpected source sample format change".into()),
        }
    }
}

fn recorded(
    source: &Path,
    output: Option<&Path>,
    input: &Value,
    action: &str,
    tracker: &mut Tracker,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let header = footage::probe_precision_header(source)?;
    let pixels = (header.width as u64).saturating_mul(header.height as u64);
    let mut bytes = pixels
        .saturating_mul(80)
        .saturating_add((header.frame_count as u64).saturating_mul(160));
    if !header.supports_streaming {
        bytes = bytes
            .saturating_add(
                pixels
                    .saturating_mul(8)
                    .saturating_mul(header.frame_count as u64),
            )
            .saturating_add(header.estimated_audio_bytes)
            .saturating_add(source.metadata().map_err(|e| e.to_string())?.len());
    }
    let _memory = lease(bytes)?;
    check(cancel)?;
    let mut reader = PrecisionVideoReader::open(source, 2)?;
    let header = reader.header().clone();
    if header.frame_count == 0 || header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("The source has no timed video".into());
    }
    let mut stats = Stats::default();
    let mut sink = None;
    let mut durations = None;
    if let Some(output) = output {
        let iso = matches!(
            crate::media_pipeline::source::detect(source),
            Ok(crate::media_pipeline::SourceKind::Mp4)
        ) || ["mov", "mp4", "m4v", "3gp", "3g2"].iter().any(|s| {
            source
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(s))
        });
        let (stage, mut writer) = Stage::writer(
            output,
            header.width,
            header.height,
            header.fps,
            iso.then_some(source),
        )?;
        let encoder = Encoder::new(&mut writer, &header)?;
        if iso {
            let yolo = shared_mode().is_yolo();
            let movie = mp4::top_level_box_budgeted(source, b"moov", yolo)?;
            let tracks = mp4::tracks_from_header_budgeted(movie.as_slice(), yolo)?;
            writer.copy_video_layout(movie.as_slice())?;
            drop(movie);
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("Missing movie video track")?;
            let timeline = video.presentation_timeline()?;
            let deltas = timeline
                .samples
                .iter()
                .map(|sample| {
                    u32::try_from(sample.duration)
                        .ok()
                        .filter(|d| *d != 0)
                        .ok_or("Invalid picture duration")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let first = *deltas.first().ok_or("Missing picture durations")?;
            writer.set_video_delay_ms(video.start_delay_ms)?;
            // The video clock is already exact. Preserve the edit without
            // multiplying variable frame durations by a different timescale.
            writer.set_picture_rate(video.timescale, first)?;
            durations = Some(deltas);
            writer.set_hdr_boxes(video.hdr_boxes.clone());
            copy_tracks(source, tracks.tracks(), &mut writer, cancel)?;
        } else {
            if let Some(pts) = header.presentation_ns() {
                let deltas = pts
                    .windows(2)
                    .map(|pair| {
                        let a = (pair[0] as u128 + 500) / 1000;
                        let b = (pair[1] as u128 + 500) / 1000;
                        b.checked_sub(a)
                            .and_then(|v| u32::try_from(v).ok())
                            .filter(|v| *v > 0)
                            .ok_or("Invalid presentation timestamps")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if deltas.len() != header.frame_count {
                    return Err("Missing picture timestamps".into());
                }
                writer.set_picture_rate(1_000_000, deltas[0])?;
                durations = Some(deltas);
            }
            decoded_audio(&mut reader, &mut writer, cancel)?;
        }
        sink = Some((stage, writer, encoder, output));
    }
    for i in 0..header.frame_count {
        check(cancel)?;
        let mut frame = reader.load_frame(i)?;
        stats.observe(process(&mut frame, tracker, sink.is_some())?);
        if let Some((_, writer, encoder, _)) = &mut sink {
            check(cancel)?;
            writer.write_video_sample(&encoder.packet(&frame)?, true)?;
        }
    }
    check(cancel)?;
    let mut result = stats.result(input, action, header.width, header.height, header.fps);
    result["audio_tracks"] = json!(header.audio_tracks);
    result["source_depth"] = json!(header.bit_depth);
    result["chroma"] = json!(header.chroma.label());
    if let Some((stage, mut writer, encoder, output)) = sink {
        if let Some(timing) = durations {
            writer.set_video_durations(&timing)?;
        }
        result["video_codec"] = json!(encoder.label());
        stage.finish(writer, output, stats.frames, header.audio_tracks, cancel)?;
    }
    Ok(result)
}

fn copy_tracks(
    source: &Path,
    tracks: &[Mp4Track],
    writer: &mut Mp4Writer,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    for track in tracks.iter().filter(|t| t.is_audio() || t.is_subtitle()) {
        let _packet = lease(u64::from(track.sizes.iter().copied().max().unwrap_or(0)) * 2)?;
        if track.timescale == 0 || track.sizes.len() != track.sample_durations.len() {
            return Err("Invalid track timing".into());
        }
        if track.is_subtitle() {
            let mut palette_yuv = [0; 64];
            if track.audio_specific_config_raw.len() == 64 {
                palette_yuv.copy_from_slice(&track.audio_specific_config_raw);
            }
            let spec = mp4::SubtitleTrackSpec {
                name: track.name.clone(),
                language_iso639_2: track.language,
                width: track.width,
                height: track.height,
                palette_yuv,
                enabled: track.enabled,
            };
            let index = match track.codec.as_str() {
                "tx3g" => writer.add_text_subtitle(spec),
                "mp4s" => writer.add_subtitle(spec),
                _ => return Err(format!("Cannot preserve {} subtitle stream", track.codec)),
            };
            let ms = |tick: u128| (tick * 1000 / u128::from(track.timescale)) as u64;
            let mut tick = 0u128;
            for (i, &duration) in track.sample_durations.iter().enumerate() {
                check(cancel)?;
                let end = tick + u128::from(duration);
                writer.write_subtitle_sample(
                    index,
                    track.start_delay_ms + ms(tick),
                    ms(end) - ms(tick),
                    &mp4::read_sample(&mut file, track, i)?,
                )?;
                tick = end;
            }
            continue;
        }
        let (name, lang, rate, channels) = (
            &track.name,
            track.language,
            track.sample_rate,
            track.channels,
        );
        let spec = if let Some(pcm) = track.pcm {
            AudioTrackSpec::pcm(name, lang, rate, channels, pcm.depth)
        } else if track.is_ac3 {
            AudioTrackSpec::ac3(name, lang, rate, channels)
        } else if track.codec == "alac" {
            AudioTrackSpec::alac(name, lang, rate, channels, track.alac_cookie.clone())
        } else if track.codec == "mp4a" {
            AudioTrackSpec::aac(name, lang, rate, channels, track.audio_specific_config)
        } else {
            return Err(format!("Cannot preserve {} audio", track.codec));
        };
        if rate == 0 || channels == 0 {
            return Err("Missing audio layout".into());
        }
        let index = writer.add_audio(spec);
        if track.codec == "mp4a" {
            writer.set_aac_config(index, track.aac_config())?;
        }
        writer.set_audio_default(index, track.enabled);
        writer.set_audio_lead_ms(index, track.start_delay_ms);
        let ticks = |n: u128| {
            (n * u128::from(rate) + u128::from(track.timescale) / 2) / u128::from(track.timescale)
        };
        writer.set_audio_media_start(
            index,
            u64::try_from(ticks(track.media_start.into())).map_err(|_| "Invalid audio edit")?,
        )?;
        let mut clock = 0u128;
        for (i, &duration) in track.sample_durations.iter().enumerate() {
            check(cancel)?;
            let mut bytes = mp4::read_sample(&mut file, track, i)?;
            if let Some(pcm) = track.pcm {
                let little = pcm.depth == PcmDepth::Bits16;
                if little != (pcm.order == PcmOrder::Little) {
                    for sample in bytes.chunks_exact_mut(usize::from(pcm.depth.bits() / 8)) {
                        sample.reverse();
                    }
                }
            }
            let next = clock + u128::from(duration);
            let delta = u32::try_from(ticks(next) - ticks(clock))
                .map_err(|_| "Audio duration exceeds movie clock")?;
            writer.write_audio_sample_with_duration(index, &bytes, delta)?;
            clock = next;
        }
    }
    Ok(())
}

fn decoded_audio(
    reader: &mut PrecisionVideoReader,
    writer: &mut Mp4Writer,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    for i in 0..reader.header().audio_tracks {
        check(cancel)?;
        let peak = reader
            .header()
            .audio_track_decode_peak_bytes
            .get(i)
            .copied()
            .unwrap_or(reader.header().estimated_audio_bytes)
            .saturating_mul(2);
        let _budget = lease(peak)?;
        let (sound, _) = reader.read_audio_track(i, (!shared_mode().is_yolo()).then_some(peak))?;
        let depth = if sound.source_f64_samples.is_some() {
            PcmDepth::Float64
        } else if sound.source_pcm_float || sound.source_pcm_bits.is_none() {
            PcmDepth::Float32
        } else {
            PcmDepth::from(sound.source_pcm_bits.unwrap_or(24))
        };
        let channels = u16::try_from(sound.channels).map_err(|_| "Unsupported audio layout")?;
        let index = writer.add_audio(AudioTrackSpec::pcm(
            sound.name,
            sound.language,
            sound.sample_rate,
            channels,
            depth,
        ));
        if let Some(samples) = sound.source_f64_samples {
            writer.write_pcm_samples_f64(index, &samples)?;
        } else {
            writer.write_pcm_samples(index, &sound.samples)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/support/gaze_movie.rs"]
pub(crate) mod material;

#[cfg(test)]
mod tests {
    use super::{
        material::{gaze::*, movie, POSES},
        *,
    };
    use crate::screen_capture::frame::Frame;
    use std::collections::VecDeque;

    struct Camera<'a> {
        frames: VecDeque<Frame>,
        cancel: Option<&'a AtomicBool>,
    }

    impl FrameSource for Camera<'_> {
        fn read_frame(&mut self) -> R<Option<Frame>> {
            let frame = self.frames.pop_front().ok_or("Disconnected camera")?;
            if self.frames.is_empty() {
                if let Some(flag) = self.cancel {
                    flag.store(true, Ordering::Release);
                }
            }
            Ok(Some(frame))
        }
    }

    #[test]
    fn eye_contact_live_camera_tracks_blinks_timestamps_and_cancellation() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("eye-contact-camera");
        let output = data.path.join("camera.mov");
        let opts = json!({"live_enabled":true,"workers":2,"blink_sensitivity":0.22});
        assert!(live_tracker().unwrap().is_none());
        super::super::operation(
            NAME,
            &json!({"action":"live","live_enabled":true,"workers":2,"blink_sensitivity":0.22})
                .to_string(),
        )
        .unwrap();
        let mut tracker = live_tracker().unwrap().unwrap();
        let frames: VecDeque<_> = POSES
            .into_iter()
            .zip([20, 60, 105, 150, 184, 1020])
            .map(|((dx, dy, gap), t)| {
                Frame::from_bgra(W as u32, H as u32, t, portrait(dx, dy, gap)).unwrap()
            })
            .collect();
        let mut source = Camera {
            frames: frames.clone(),
            cancel: None,
        };
        let result = camera(
            &mut source,
            (25, 1),
            Duration::from_secs(1),
            &output,
            &opts,
            &mut tracker,
            None,
        )
        .unwrap();
        assert_eq!(result["frames"], 5);
        assert_eq!(result["corrected_frames"], 3);
        assert_eq!(result["workers"], 2);
        assert_eq!(result["blink_frames"], 1);
        let video = &mp4::read_tracks(&output).unwrap()[0];
        assert_eq!(video.sample_durations, [40, 45, 45, 34, 40]);
        let mut reader = PrecisionVideoReader::open(&output, 2).unwrap();
        for (i, frame) in frames.iter().take(2).enumerate() {
            let PrecisionFrame::Rgb16(picture) = reader.load_frame(i).unwrap() else {
                panic!("Expected RGB")
            };
            let same = picture
                .pixels()
                .iter()
                .zip(frame.bgra.chunks_exact(4))
                .all(|(p, q)| p.g == u16::from(q[1]) * 257);
            assert_eq!(same, i == 1);
        }
        let old = fs::read(&output).unwrap();
        for cancelled in [true, false] {
            let flag = AtomicBool::new(false);
            let mut broken = Camera {
                frames: frames.iter().take(2).cloned().collect(),
                cancel: cancelled.then_some(&flag),
            };
            let err = camera(
                &mut broken,
                (25, 1),
                Duration::from_secs(5),
                &output,
                &opts,
                &mut tracker,
                Some(&flag),
            )
            .unwrap_err();
            assert!(
                err.contains(if cancelled {
                    "cancelled"
                } else {
                    "Disconnected"
                }),
                "{err}"
            );
            assert!(fs::read(&output).unwrap() == old);
        }
        super::super::operation(NAME, r#"{"action":"live","live_enabled":false}"#).unwrap();
        assert!(live_tracker().unwrap().is_none());
    }

    #[test]
    fn eye_contact_cancellable_cli_preserves_destination_and_source() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("eye-contact-cancel");
        let source = data.path.join("faces.mov");
        let output = data.path.join("out.mov");
        movie(&source);
        fs::write(&output, b"original").unwrap();
        let before = fs::read(&source).unwrap();
        let request = json!({"source":source,"output":output});
        let error =
            super::super::operation_cancellable(NAME, &request.to_string(), &AtomicBool::new(true))
                .unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(fs::read(&output).unwrap(), b"original");
        assert!(fs::read(&source).unwrap() == before);
    }
}
