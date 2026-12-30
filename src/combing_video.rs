//! Video operation for field artifact analysis and review.
mod preview;
mod publication;

use crate::disc::R;
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::media_pipeline::{
    mp4,
    source::{self, SourceKind},
};
use crate::memory_budget::{self, BudgetLease};
use disc_library::combing_detection::{Artifact, Detector, Finding, Region};
use publication::Stage;
use serde_json::{json, Map, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    frames: AtomicUsize,
    completed: AtomicUsize,
}

impl Progress {
    pub fn status(&self) -> String {
        let total = self.frames.load(Ordering::Relaxed);
        let done = self.completed.load(Ordering::Relaxed);
        if self.cancel.load(Ordering::Acquire) {
            "Cancelling analysis…".into()
        } else if total == 0 {
            "Reading video…".into()
        } else if done > total {
            format!("Preview   {} / {total} frames", done - total)
        } else {
            format!("Field analysis   {done} / {total} frames")
        }
    }
}

pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if matches!(
            key.as_str(),
            "action" | "source" | "output" | "report" | "overwrite"
        ) {
            return Err(format!("{key} applies to one analysis only"));
        }
    }
    Ok(())
}

fn count(request: &Value, key: &str) -> R<usize> {
    request[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("{key} must be a non-negative whole number"))
}

fn detector(request: &Value, header: &PrecisionHeader) -> R<Detector> {
    let x = count(request, "region_x")?;
    let y = count(request, "region_y")?;
    let extent = |key, remaining| -> R<usize> {
        Ok(match count(request, key)? {
            0 => remaining,
            n => n,
        })
    };
    Ok(Detector {
        region: Region {
            x,
            y,
            width: extent("region_width", header.width.saturating_sub(x))?,
            height: extent("region_height", header.height.saturating_sub(y))?,
        },
        workers: match count(request, "workers")? {
            0 => memory_budget::host_cpu_cores(),
            n => n,
        },
        min_pixels: count(request, "min_pixels")?,
        min_duration_ms: request["min_duration_ms"]
            .as_u64()
            .ok_or("Invalid min_duration_ms")?,
        tracking_radius: count(request, "tracking_radius")?,
        sensitivity: request["sensitivity"]
            .as_f64()
            .ok_or("Invalid sensitivity")?,
        motion_threshold: request["motion_threshold"]
            .as_f64()
            .ok_or("Invalid motion_threshold")?,
        only: match request["artifacts"].as_str() {
            Some("both") => None,
            Some("combing") => Some(Artifact::Combing),
            Some("blended_fields") => Some(Artifact::BlendedFields),
            _ => return Err("Select both, combing or blended_fields".into()),
        },
    })
}

struct Clock {
    ticks: Vec<u64>,
    scale: u32,
    offset_ms: f64,
}

impl Clock {
    fn read(source: &Path, header: &PrecisionHeader, iso: bool) -> R<Self> {
        let n = header.frame_count;
        if n == 0 || header.fps.0 == 0 || header.fps.1 == 0 {
            return Err("The source has no timed video pictures".into());
        }
        if iso {
            let tracks = mp4::read_tracks_budgeted(source, memory_budget::shared_mode().is_yolo())?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("Missing video track")?;
            let timeline = video.presentation_timeline()?;
            if timeline.samples.len() != n || video.timescale == 0 {
                return Err("Invalid presentation clock".into());
            }
            let first = timeline.samples[0].decode_index;
            let pts = video.sample_durations[..first]
                .iter()
                .map(|&d| f64::from(d))
                .sum::<f64>()
                + video.composition_offsets.get(first).copied().unwrap_or(0) as f64;
            let offset_ms = 1000.0
                * (video.edit_delay_ticks as f64 / f64::from(video.movie_timescale.max(1))
                    + (pts - video.media_start as f64) / f64::from(video.timescale));
            let mut ticks: Vec<_> = timeline.samples.iter().map(|s| s.pts).collect();
            ticks.push(timeline.duration_ticks);
            return Ok(Self {
                ticks,
                scale: video.timescale,
                offset_ms,
            });
        }
        if let Some(ns) = header.presentation_ns() {
            if ns.len() != n + 1 {
                return Err("Incomplete presentation clock".into());
            }
            return Ok(Self {
                ticks: ns.to_vec(),
                scale: 1_000_000_000,
                offset_ms: 0.0,
            });
        }
        let (scale, step) = header.fps;
        let ticks = (0..=n)
            .map(|i| {
                (i as u64)
                    .checked_mul(u64::from(step))
                    .ok_or("Presentation time overflow")
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            ticks,
            scale,
            offset_ms: 0.0,
        })
    }

    fn ms(&self, start: usize, end: usize) -> f64 {
        (self.ticks[end] - self.ticks[start]) as f64 * 1000.0 / f64::from(self.scale)
    }

    fn timestamp(&self, frame: usize) -> f64 {
        self.offset_ms + self.ms(0, frame)
    }
}

fn luma(frame: PrecisionFrame) -> Vec<u16> {
    match frame {
        PrecisionFrame::Yuv(picture) => {
            let peak = u32::from(picture.max_sample());
            picture
                .y()
                .iter()
                .map(|&s| ((u32::from(s) * 65535 + peak / 2) / peak) as u16)
                .collect()
        }
        PrecisionFrame::Rgb16(picture) => picture
            .pixels()
            .iter()
            .map(|p| {
                ((13933 * u32::from(p.r) + 46871 * u32::from(p.g) + 4732 * u32::from(p.b) + 32768)
                    >> 16) as u16
            })
            .collect(),
    }
}

fn check(cancelled: &dyn Fn() -> bool) -> R<()> {
    if cancelled() {
        return Err("Combing detection cancelled".into());
    }
    Ok(())
}

fn rectangle(r: Region) -> Value {
    json!({"x":r.x, "y":r.y, "width":r.width, "height":r.height})
}

fn report(frames: &[Vec<Finding>], clock: &Clock, cancelled: &dyn Fn() -> bool) -> R<Value> {
    let mut findings = Vec::new();
    let (mut combed, mut blended) = (0, 0);
    for (frame, boxes) in frames.iter().enumerate() {
        check(cancelled)?;
        if boxes.is_empty() {
            continue;
        }
        combed += usize::from(boxes.iter().any(|f| f.artifact == Artifact::Combing));
        blended += usize::from(boxes.iter().any(|f| f.artifact == Artifact::BlendedFields));
        let regions: Vec<_> = boxes
            .iter()
            .map(|f| {
                let mut item = rectangle(f.region);
                item["artifact"] = match f.artifact {
                    Artifact::Combing => "combing",
                    Artifact::BlendedFields => "blended_fields",
                }
                .into();
                item["pixels"] = f.pixels.into();
                item["peak_contrast"] = (f64::from(f.peak_contrast) / 65535.0).into();
                item["start_ms"] = clock.timestamp(f.first).into();
                item["end_ms"] = clock.timestamp(f.last + 1).into();
                item["duration_ms"] = clock.ms(f.first, f.last + 1).into();
                item
            })
            .collect();
        findings.push(json!({
            "frame":frame,"timestamp_ms":clock.timestamp(frame),"duration_ms":clock.ms(frame, frame+1),
            "pts_ticks":clock.ticks[frame],"duration_ticks":clock.ticks[frame+1]-clock.ticks[frame],
            "regions":regions,
        }));
    }
    Ok(json!({
        "operation":"combing_detection","frames":frames.len(),"affected_frames":findings.len(),
        "combed_frames":combed,"blended_frames":blended,"findings":findings,
        "timescale":clock.scale,"first_timestamp_ms":clock.offset_ms,
        "duration_ms":clock.ms(0,frames.len()),
    }))
}

pub(crate) fn operation(
    input: &Value,
    cancel: &AtomicBool,
    progress: Option<&Progress>,
) -> R<Value> {
    let cancelled = || cancel.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested();
    check(&cancelled)?;
    let path = |key: &str| -> R<Option<&Path>> {
        input
            .get(key)
            .map(|s| {
                s.as_str()
                    .filter(|v| !v.trim().is_empty() && !v.contains('\0'))
                    .map(Path::new)
                    .ok_or_else(|| format!("Enter a valid {key} path"))
            })
            .transpose()
    };
    let source = path("source")?.ok_or("Choose a source video")?;
    let output = path("output")?;
    let report_path = path("report")?;
    let action = input["action"].as_str().unwrap_or(if output.is_some() {
        "preview"
    } else {
        "analyze"
    });
    match (action, output) {
        ("preview", None) => return Err("A preview requires an output movie".into()),
        ("analyze", Some(_)) => {
            return Err("Choose preview for a movie or report for a JSON file".into())
        }
        ("analyze", None) | ("preview", Some(_)) => {}
        _ => return Err("Choose analyze or preview".into()),
    }
    if output.is_some_and(|p| {
        !p.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("mov"))
    }) {
        return Err("Use .mp4 or .mov for the preview".into());
    }
    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err("The source must be a video file".into());
    }
    let targets = output.into_iter().chain(report_path).collect::<Vec<_>>();
    publication::validate(source, &targets, overwrite)?;
    let probe = footage::probe_precision_header(source)
        .map_err(|e| format!("Cannot read video {}: {e}", source.display()))?;
    let yolo = memory_budget::shared_mode().is_yolo();
    // Reserve decoder/cache, three luma planes, both copies of the parallel
    // mask, flood stack and annotation buffers. Legacy demuxers can retain
    // decoded pictures in addition to the rolling window.
    let pixels = (probe.width as u64)
        .checked_mul(probe.height as u64)
        .ok_or("Picture size overflow")?;
    let workspace = pixels
        .saturating_mul(80)
        .saturating_add((probe.frame_count as u64).saturating_mul(256));
    let mut bytes = workspace;
    if !probe.supports_streaming {
        bytes = bytes
            .saturating_add(metadata.len().saturating_mul(3))
            .saturating_add(probe.estimated_audio_bytes);
    }
    let mut lease = BudgetLease::reserve("combing_detection", bytes, yolo)?;
    let mut reader = PrecisionVideoReader::open_budgeted(source, 2, |decode| {
        check(&cancelled)?;
        let required = workspace.saturating_add(decode.live_bytes);
        if required > bytes {
            bytes = required.saturating_add(required / 8);
            lease.resize("combing_detection", bytes, yolo)?;
        }
        Ok(())
    })?;
    let header = reader.header().clone();
    let detector = detector(input, &header)?;
    let outline = count(input, "outline_width")?;
    if outline == 0 {
        return Err("outline_width must be positive".into());
    }
    let kind = source::detect(source).ok();
    let iso = matches!(kind, Some(SourceKind::Mp4))
        || (kind.is_none() && mp4::inspect_tracks_streaming(source).is_ok());
    let clock = Clock::read(source, &header, iso)?;
    bytes = bytes
        .saturating_add(reader.decode_group_bytes()?)
        .saturating_add((detector.workers as u64).saturating_mul(64 * 1024));
    lease.resize("combing_detection", bytes, yolo)?;
    if let Some(p) = progress {
        p.frames.store(header.frame_count, Ordering::Relaxed);
    }
    let base_bytes = bytes;
    let frames = detector.scan_budgeted(
        (header.width, header.height),
        &clock.ticks,
        clock.scale,
        |frame| {
            let picture = reader.load_frame(frame)?;
            if let Some(p) = progress {
                p.completed.store(frame + 1, Ordering::Relaxed);
            }
            Ok(luma(picture))
        },
        &cancelled,
        |retained| {
            let required = base_bytes.saturating_add(retained as u64);
            if required > bytes {
                bytes = required;
                lease.resize("combing_detection", bytes, yolo)?;
            }
            Ok(())
        },
    )?;
    // The report contains the full finding list (also returned to RPC).
    let regions: usize = frames.iter().map(Vec::len).sum();
    bytes = bytes.saturating_add((regions as u64).saturating_mul(4096));
    lease.resize("combing_detection", bytes, yolo)?;
    let mut result = report(&frames, &clock, &cancelled)?;
    let mut settings = input
        .as_object()
        .ok_or("Invalid field analysis request")?
        .clone();
    for key in ["action", "source", "report", "output", "overwrite"] {
        settings.remove(key);
    }
    result["settings"] = Value::Object(settings);
    result["action"] = action.into();
    result["source"] = json!(source);
    result["width"] = header.width.into();
    result["height"] = header.height.into();
    result["bit_depth"] = header.bit_depth.into();
    result["audio_tracks"] = header.audio_tracks.into();
    result["region"] = rectangle(detector.region);
    result["workers"] = detector.workers.into();
    result["workers_requested"] = input["workers"].clone();
    let mut pending = Vec::new();
    if let Some(target) = output {
        check(&cancelled)?;
        let (stage, mut file) = Stage::open(target)?;
        let export = preview::Export {
            source,
            header: &header,
            clock: &clock,
            frames: &frames,
            workers: detector.workers,
            outline,
            cancelled: &cancelled,
            progress,
        };
        let codec = export.write(
            &mut reader,
            &stage,
            &mut file,
            iso,
            matches!(kind, Some(SourceKind::Matroska)),
        )?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        export.verify(&stage.path)?;
        result["output"] = json!(target);
        result["preview_codec"] = codec.into();
        result["legend"] = json!({"combing":"red", "blended_fields":"cyan"});
        pending.push(stage);
    }
    if let Some(target) = report_path {
        check(&cancelled)?;
        result["report"] = json!(target);
        let (stage, file) = Stage::open(target)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &result).map_err(|e| e.to_string())?;
        writer
            .into_inner()
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
        pending.push(stage);
    }
    if !pending.is_empty() {
        let after = source.metadata().map_err(|e| e.to_string())?;
        if after.len() != metadata.len() || after.modified().ok() != metadata.modified().ok() {
            return Err("Source changed during analysis".into());
        }
        publication::validate(source, &targets, overwrite)?;
    }
    publication::commit(&pending, overwrite, &cancelled)?;
    Ok(result)
}
