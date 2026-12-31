//! File and operation adapters for canvas extension. The decoded window is
//! bounded by the requested temporal radius, independent of clip duration.
use super::{json, scope_movie, Value, R};
use crate::{
    ai_providers,
    footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader},
    legacy_footage::hevc::HevcPrecisionIntraEncoder,
    media_pipeline::{
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
        source::{detect, SourceKind},
        types::{MediaTags, MemoryPolicy},
    },
};
use crate::memory_budget::{self, BudgetPolicy, ResourceMode};
use disc_library::{
    time_remap::{ChromaSubsampling as Chroma, YuvPicture},
    video_outpainting::{AcceleratorReceipt, Canvas, Extension, Metrics, Pixel, Settings},
};
use std::{
    collections::{BTreeMap, VecDeque},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::Instant,
};

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    completed: AtomicUsize,
    total: AtomicUsize,
}
impl Progress {
    pub fn status(&self) -> String {
        if self.cancel.load(Ordering::Acquire) {
            return "Cancelling outpainting…".into();
        }
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return "Reading source…".into();
        }
        format!(
            "Extending canvas   ·   {} of {total} frames",
            self.completed.load(Ordering::Relaxed)
        )
    }
}

type Stop<'a> = &'a (dyn Fn() -> bool + Sync);
fn check(stop: Stop<'_>) -> R<()> {
    if stop() {
        Err("Video outpainting cancelled".into())
    } else {
        Ok(())
    }
}

// Fold one frame's dispatch receipt into the operation total. Transfers
// accumulate, a device that ran anywhere is reported as having run, and the
// latest honest reason wins.
fn merge_accelerator(target: &mut AcceleratorReceipt, source: &AcceleratorReceipt) {
    if target.reason.is_empty() && !source.reason.is_empty() {
        target.requested = source.requested;
        target.backend = source.backend.clone();
        target.device_name = source.device_name.clone();
        target.device_id = source.device_id.clone();
    }
    target.device_count = target.device_count.max(source.device_count);
    target.transfer_bytes = target.transfer_bytes.saturating_add(source.transfer_bytes);
    if source.dispatch_used {
        target.dispatch_used = true;
        target.device_id = source.device_id.clone();
        target.backend = source.backend.clone();
        target.device_name = source.device_name.clone();
    }
    if source.fallback {
        target.fallback = true;
        if !source.reason.is_empty() {
            target.reason = source.reason.clone();
        }
    }
}

pub(super) fn settings(x: &Value) -> R<Settings> {
    let d = Settings::default();
    let positive = |k: &str| -> R<Option<u32>> {
        x.get(k)
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n != 0)
                    .ok_or_else(|| format!("Invalid {k}, expected a positive dimension"))
            })
            .transpose()
    };
    let count = |k: &str, default: usize| -> R<usize> {
        x.get(k).map_or(Ok(default), |v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("Invalid {k}, expected a whole number"))
        })
    };
    let fraction = |k: &str, default: f64| -> R<f64> {
        x.get(k).map_or(Ok(default), |v| {
            v.as_f64().ok_or_else(|| format!("Invalid {k}"))
        })
    };
    let side = |k: &str, a: &str, b: &str| -> R<Extension> {
        match x.get(k).map(Value::as_str) {
            None | Some(Some("both")) => Ok(Extension::Both),
            Some(Some(s)) if s == a => Ok(Extension::Before),
            Some(Some(s)) if s == b => Ok(Extension::After),
            _ => Err(format!("Choose {a}, {b} or both for {k}")),
        }
    };
    let aspect_ratio = if let Some(v) = x.get("aspect_ratio") {
        let (w, h) = v
            .as_str()
            .and_then(|v| v.split_once([':', '/']))
            .ok_or("Use an aspect_ratio such as 16:9")?;
        Some((
            w.trim().parse().map_err(|_| "Invalid aspect_ratio width")?,
            h.trim()
                .parse()
                .map_err(|_| "Invalid aspect_ratio height")?,
        ))
    } else {
        None
    };
    let settings = Settings {
        width: positive("width")?,
        height: positive("height")?,
        aspect_ratio,
        horizontal: side("horizontal", "left", "right")?,
        vertical: side("vertical", "top", "bottom")?,
        patch_size: count("patch_size", d.patch_size)?,
        candidates: count("candidates", d.candidates)?,
        feather: count("feather", d.feather)?,
        blend: fraction("blend", d.blend)?,
        protect_source: x.get("protect_source").map_or(Ok(d.protect_source), |v| {
            v.as_bool().ok_or("Invalid protect_source")
        })?,
        temporal_radius: count("temporal_radius", d.temporal_radius)?,
        temporal_strength: fraction("temporal_strength", d.temporal_strength)?,
        search_radius: count("search_radius", d.search_radius)?,
        scene_cut_threshold: fraction("scene_cut_threshold", d.scene_cut_threshold)?,
        workers: count("workers", d.workers)?,
        long_range: x.get("long_range").map_or(Ok(d.long_range), |v| {
            v.as_bool().ok_or("Invalid long_range")
        })?,
        long_range_stride: count("long_range_stride", d.long_range_stride)?.clamp(1, 1_000_000),
        coarse_to_fine: x.get("coarse_to_fine").map_or(Ok(d.coarse_to_fine), |v| {
            v.as_bool().ok_or("Invalid coarse_to_fine")
        })?,
        accelerator: match x.get("accelerator").map(Value::as_str) {
            None | Some(None) => Ok(d.accelerator),
            Some(Some(s)) => disc_library::halftone_print::AcceleratorMode::parse(s),
        }?,
    };
    settings.validate()?;
    Ok(settings)
}

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn destination(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    match fs::symlink_metadata(output) {
        Ok(m) if !m.is_file() => Err("The output must be a regular file".into()),
        Ok(_) if disc_os_ffi::fs::same_file_identity(source, output) => {
            Err("The output would replace the source".into())
        }
        Ok(_) if !overwrite => Err("Output exists. Choose another path or enable overwrite".into()),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("Cannot inspect output: {e}"))
        }
        _ => Ok(()),
    }
}

pub(crate) fn operation(
    x: &Value,
    cancel: Option<&AtomicBool>,
    progress: Option<&Progress>,
) -> R<Value> {
    let stop = || {
        cancel.is_some_and(|v| v.load(Ordering::Acquire)) || disc_os_ffi::fs::shutdown_requested()
    };
    check(&stop)?;
    let valid_path = |p: &str| !p.trim().is_empty() && !p.chars().any(char::is_control);
    let output = x["output"]
        .as_str()
        .filter(|p| valid_path(p))
        .map(PathBuf::from)
        .ok_or("Choose a valid output path")?;
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    let policy = memory_budget::shared_system_policy();
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());

    // Text guidance: deterministic keyword hints fill in the side choices
    // the request leaves open. The report records every hint that fired.
    let (request, text_guidance) = text_guidance(x);

    // The AI route is an optional proposer or refiner, never a runtime gate.
    let (request, ai_report) = ai_route(&request, x)?;
    let opt = settings(&request)?;

    // Input resolution: an explicit sources array, a scanned source
    // directory, or a single source file.
    let sources: Vec<PathBuf> = if let Some(array) = x["sources"]
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let mut paths = Vec::with_capacity(array.len());
        for (index, value) in array.iter().enumerate() {
            let text = value
                .as_str()
                .filter(|p| valid_path(p))
                .ok_or_else(|| format!("sources[{index}] is not a valid path"))?;
            paths.push(PathBuf::from(text));
        }
        paths
    } else if let Some(text) = x["source"].as_str() {
        if !valid_path(text) {
            return Err("Choose a valid source path".into());
        }
        let source = PathBuf::from(text);
        if source.is_dir() {
            scan_stills(&source)?
        } else {
            vec![source]
        }
    } else {
        return Err("Choose a source file, a source directory, or a sources array".into());
    };

    let format = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let render_started = Instant::now();
    let mut result = if sources.len() > 1 {
        multi_source(
            &sources,
            &output,
            &format,
            &opt,
            &policy,
            &topology,
            progress,
            &stop,
            overwrite,
        )?
    } else {
        single_source(
            &sources[0],
            &output,
            &format,
            overwrite,
            &opt,
            &policy,
            &topology,
            progress,
            &stop,
        )?
    };
    result["execution"]["elapsed_us"] = json!(render_started.elapsed().as_micros() as u64);
    result["execution"]["text_guidance"] = text_guidance;
    result["execution"]["ai"] = ai_report;
    result["operation"] = json!("video_outpainting");
    result["resource_mode"] = json!(policy.mode.key());
    result["workers"] = json!(opt.worker_count());
    result["protect_source"] = json!(opt.protect_source);
    Ok(result)
}

// One source: a still picture or a movie, rendered to a single file. A movie
// whose canvas exceeds the movie sample entry is delivered by movie() as a
// PNG sequence directory instead, and the staging file is discarded.
fn single_source(
    source: &Path,
    output: &Path,
    format: &str,
    overwrite: bool,
    opt: &Settings,
    policy: &BudgetPolicy,
    topology: &ComputeTopology,
    progress: Option<&Progress>,
    stop: Stop<'_>,
) -> R<Value> {
    let mut input =
        File::open(source).map_err(|e| format!("Cannot open source {}: {e}", source.display()))?;
    let meta = input.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("Choose a source file".into());
    }
    let mut sig = [0; 8];
    let n = input.read(&mut sig).map_err(|e| e.to_string())?;
    let still = [b"\x89PNG".as_slice(), b"BM", b"P6", b"\xff\xd8"]
        .iter()
        .any(|prefix| sig[..n].starts_with(prefix));
    drop(input);
    if still && !matches!(format, "ppm" | "png") {
        return Err("Choose a PNG or PPM picture output".into());
    }
    if !still && !matches!(format, "mov" | "mp4" | "") {
        return Err("Choose a MOV, MP4 or PNG sequence output".into());
    }
    // A PNG sequence delivery: an extensionless output or an existing
    // directory names the sequence directory instead of a movie file.
    let sequence = !still && (format.is_empty() || output.is_dir());
    destination(source, output, overwrite)?;
    let (temporary, mut file) = mp4::open_unique_scratch_file(output, format)?;
    let stage = Stage(temporary);
    let mut result = if still {
        still_picture(
            source,
            meta.len(),
            &mut file,
            format,
            opt,
            policy,
            topology,
            stop,
        )?
    } else {
        movie(
            source,
            &stage.0,
            &mut file,
            output,
            overwrite,
            format == "mov",
            sequence,
            opt,
            policy,
            topology,
            progress,
            stop,
        )?
    };
    let sequence = result["container"].as_str() == Some("png_sequence");
    if !sequence {
        file.sync_all()
            .map_err(|e| format!("Cannot sync output: {e}"))?;
    }
    let bytes = if sequence {
        result["output_bytes"].as_u64().unwrap_or(0)
    } else {
        file.metadata().map_err(|e| e.to_string())?.len()
    };
    drop(file);
    if !sequence {
        result["output"] = json!(output);
        result["format"] = json!(format);
        result["output_bytes"] = json!(bytes);
        check(stop)?;
        if overwrite {
            fs::rename(&stage.0, output).map_err(|e| format!("Cannot replace output: {e}"))?;
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
                .map_err(|e| format!("Cannot publish output: {e}"))?;
        }
    }
    Ok(result)
}

// A multi-source timeline: every picture is one frame of one clip, decoded,
// extended, and delivered in source order. The whole set stays resident, so
// every frame can reference every other frame across the full timeline.
fn multi_source(
    sources: &[PathBuf],
    output: &Path,
    format: &str,
    opt: &Settings,
    policy: &BudgetPolicy,
    topology: &ComputeTopology,
    progress: Option<&Progress>,
    stop: Stop<'_>,
    overwrite: bool,
) -> R<Value> {
    let movie_out = matches!(format, "mp4" | "mov");
    let mut pictures: Vec<Vec<Pixel>> = Vec::with_capacity(sources.len());
    let mut width = 0;
    let mut height = 0;
    let mut alpha = false;
    let mut depth = 16;
    for source in sources {
        let data =
            fs::read(source).map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
        let (frame, _) = crate::color_scopes::decode_still_picture(source, &data, true)?;
        if width == 0 {
            width = frame.width;
            height = frame.height;
            alpha = frame.alpha.is_some();
            depth = frame.depth;
        } else if frame.width != width || frame.height != height {
            return Err("Every source must share the source dimensions".into());
        }
        // Every picture lives at the 16-bit working scale, matching the
        // movie path: an 8-bit source expands by its own peak so the plane
        // quantizer and the 16-bit sequence frames stay honest.
        let peak = ((1u32 << frame.depth.min(16)) - 1).max(1);
        let expand = |v: u16| ((u32::from(v) * 65535 + peak / 2) / peak) as u16;
        pictures.push(
            (0..frame.width * frame.height)
                .map(|i| {
                    [
                        expand(frame.red[i]),
                        expand(frame.green[i]),
                        expand(frame.blue[i]),
                        expand(frame.alpha.as_ref().map_or(65535, |a| a[i])),
                    ]
                })
                .collect(),
        );
    }
    let count = pictures.len();
    let c = opt.canvas(width, height)?;
    if movie_out && (c.width > u16::MAX as usize || c.height > u16::MAX as usize) {
        return Err(
            "Canvas dimensions exceed the movie sample entry; choose a PNG sequence output"
                .into(),
        );
    }
    if let Some(p) = progress {
        p.total.store(count, Ordering::Relaxed);
    }
    let _working = reserve_resident(c, count, opt, policy, 0, count)?;
    let radius = opt.radius();
    let mut metrics = Metrics::default();
    let mut previous: Option<Vec<Pixel>> = None;
    let mut rendered: Vec<Vec<Pixel>> = Vec::with_capacity(count);
    for (i, frame) in pictures.iter().enumerate() {
        check(stop)?;
        // Every source is a reference: past and future alike.
        let context: Vec<(usize, &[Pixel])> = pictures
            .iter()
            .enumerate()
            .map(|(g, other)| (g, other.as_slice()))
            .collect();
        let (pixels, stats) = opt.render_with_context(
            width,
            height,
            &context,
            i,
            previous.as_deref(),
            topology,
            stop,
        )?;
        merge_metrics(&mut metrics, &stats, i);
        previous = (radius != 0).then_some(pixels.clone());
        rendered.push(pixels);
        if let Some(progress) = progress {
            progress.completed.store(i + 1, Ordering::Relaxed);
        }
    }
    let mut result;
    if movie_out {
        let header = PrecisionHeader {
            width,
            height,
            fps: (30, 1),
            frame_count: count,
            // An opaque picture set is delivered as a native YUV timeline:
            // H.264 that software decoders read directly. A transparent set
            // keeps the 16-bit RGBA container.
            bit_depth: if alpha { depth } else { 8 },
            chroma: Chroma::Yuv420,
            has_alpha: alpha,
            color: Default::default(),
            color_explicit: false,
            icc_profile: None,
            is_native_yuv: !alpha,
            audio_tracks: 0,
            audio_track_estimated_bytes: Vec::new(),
            audio_track_compressed_bytes: Vec::new(),
            audio_track_decode_peak_bytes: Vec::new(),
            estimated_audio_bytes: 0,
            supports_streaming: false,
            presentation_ns: None,
        };
        destination(&sources[0], output, overwrite)?;
        let (temporary, mut file) = mp4::open_unique_scratch_file(output, format)?;
        let stage = Stage(temporary);
        let (mut encoder, visual, chroma) = Encoder::new(c, &header, opt, policy.mode)?;
        let codec = String::from_utf8_lossy(&visual.codec).into_owned();
        let mut writer = Mp4Writer::create_with_file(
            &stage.0,
            file.try_clone().map_err(|e| e.to_string())?,
            c.width as u32,
            c.height as u32,
            30,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        if format == "mov" {
            writer.set_brand(Mp4Brand::QuickTime);
        }
        let color = header.color;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let (tag, config) = visual.config.unwrap_or_default();
        writer.set_video_codec(visual.codec, tag, config);
        writer.set_video_sample_depth(visual.dimensions.2);
        writer.set_picture_rate(30, 1)?;
        for (i, pixels) in rendered.iter().enumerate() {
            check(stop)?;
            let sample = encoder.encode(pixels, c, &header, chroma, i)?;
            writer.write_video_sample(&sample, true)?;
        }
        writer.finish()?;
        file.sync_all()
            .map_err(|e| format!("Cannot sync output: {e}"))?;
        let bytes = file.metadata().map_err(|e| e.to_string())?.len();
        drop(file);
        check(stop)?;
        if overwrite {
            fs::rename(&stage.0, output).map_err(|e| format!("Cannot replace output: {e}"))?;
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
                .map_err(|e| format!("Cannot publish output: {e}"))?;
        }
        result = report(c, count, if header.is_native_yuv { header.bit_depth } else { 16 }, alpha, &metrics);
        result["video_codec"] = json!(codec);
        result["audio_tracks"] = json!(0);
        result["audio"] = json!("none");
        result["fps"] = json!([30, 1]);
        result["temporal_radius"] = json!(radius);
        result["output"] = json!(output);
        result["format"] = json!(format);
        result["output_bytes"] = json!(bytes);
    } else {
        destination_sequence(output, overwrite)?;
        fs::create_dir_all(output)
            .map_err(|e| format!("Cannot create output directory: {e}"))?;
        let mut total = 0u64;
        let mut files = Vec::with_capacity(count);
        for (i, pixels) in rendered.iter().enumerate() {
            let name = format!("frame_{i:06}.png");
            let frame = sequence_frame(c, pixels);
            let data = crate::color_scopes::media::encode_png(&frame)?;
            fs::write(output.join(&name), &data)
                .map_err(|e| format!("Cannot write {name}: {e}"))?;
            total = total.saturating_add(data.len() as u64);
            files.push(name);
        }
        let manifest = json!({
            "operation": "video_outpainting",
            "container": "png_sequence",
            "width": c.width,
            "height": c.height,
            "frames": count,
            "bit_depth": 16,
            "fps": [30, 1],
            "files": files,
        });
        let data = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(output.join("manifest.json"), &data)
            .map_err(|e| format!("Cannot write the sequence manifest: {e}"))?;
        total = total.saturating_add(data.len() as u64);
        result = report(c, count, 16, alpha, &metrics);
        result["container"] = json!("png_sequence");
        result["output"] = json!(output);
        result["format"] = json!("png_sequence");
        result["output_bytes"] = json!(total);
        result["frames_written"] = json!(count);
        result["video_codec"] = json!("png");
        result["audio_tracks"] = json!(0);
        result["audio"] = json!("none");
        result["fps"] = json!([30, 1]);
        result["temporal_radius"] = json!(radius);
    }
    Ok(result)
}

// Scan a directory for still pictures in a stable order.
fn scan_stills(directory: &Path) -> R<Vec<PathBuf>> {
    let entries =
        fs::read_dir(directory).map_err(|e| format!("Cannot read {}: {e}", directory.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let still = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "png" | "ppm" | "bmp" | "jpg" | "jpeg"
                )
            });
        if still {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "The source directory {} holds no still pictures",
            directory.display()
        ));
    }
    Ok(paths)
}

// A PNG sequence output is a directory: it must not exist as a file, and an
// existing directory needs an explicit overwrite.
fn destination_sequence(output: &Path, overwrite: bool) -> R<()> {
    match fs::symlink_metadata(output) {
        Ok(m) if m.is_file() => Err("A PNG sequence output must be a directory path".into()),
        Ok(_) if !overwrite => Err("Output directory exists. Choose another path or enable overwrite".into()),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("Cannot inspect output: {e}"))
        }
        _ => Ok(()),
    }
}

fn sequence_frame(c: Canvas, pixels: &[Pixel]) -> crate::color_scopes::Frame {
    crate::color_scopes::Frame {
        width: c.width,
        height: c.height,
        red: pixels.iter().map(|p| p[0]).collect(),
        green: pixels.iter().map(|p| p[1]).collect(),
        blue: pixels.iter().map(|p| p[2]).collect(),
        depth: 16,
        alpha: Some(pixels.iter().map(|p| p[3]).collect()),
        primaries: None,
        transfer: None,
        matrix: None,
    }
}

// Fold one frame's statistics into the operation total. Worker counts are a
// maximum, vector counters accumulate, and the guidance confidence is a
// running average.
fn merge_metrics(target: &mut Metrics, stats: &Metrics, index: usize) {
    target.revealed_pixels += stats.revealed_pixels;
    target.propagated_pixels += stats.propagated_pixels;
    target.excluded_neighbours += stats.excluded_neighbours;
    target.long_range_references += stats.long_range_references;
    target.long_range_error_sum += stats.long_range_error_sum;
    target.long_range_error_samples += stats.long_range_error_samples;
    merge_accelerator(&mut target.accelerator, &stats.accelerator);
    target.cpu_workers = target.cpu_workers.max(stats.cpu_workers);
    target.cpu_vector_calls = target.cpu_vector_calls.saturating_add(stats.cpu_vector_calls);
    target.cpu_vector_samples = target.cpu_vector_samples.saturating_add(stats.cpu_vector_samples);
    target.cpu_vector_accelerators_enabled = stats.cpu_vector_accelerators_enabled;
    target.cpu_vector_backend = match (target.cpu_vector_backend, stats.cpu_vector_backend) {
        (None, backend) => backend,
        (Some(previous), Some(next)) if previous != next => Some("mixed_cpu_vector"),
        (existing, _) => existing,
    };
    target.global_guidance_confidence =
        (target.global_guidance_confidence * index as f64 + stats.global_guidance_confidence)
            / (index + 1) as f64;
}

const AI_GOAL: &str = "Refine video outpainting settings for the given request. Answer with a single JSON object only, no prose.";

// The AI route: an optional proposer or refiner over the request. Without a
// provider it reports "AI unavailable" and the deterministic path continues;
// nothing in the product gates on the AI answer. A proposal is validated
// key by key, applied only where allowed, and rejected entirely when the
// merged settings would not validate.
fn ai_route(request: &Value, original: &Value) -> R<(Value, Value)> {
    let mode = original["ai_route"].as_str().unwrap_or("propose");
    let report = |decision: &str, provider: Option<&str>, note: &str, proposal: Value| {
        json!({
            "mode": mode,
            "decision": decision,
            "provider": provider,
            "note": note,
            "proposal": proposal,
        })
    };
    if mode == "off" {
        return Ok((
            request.clone(),
            report("off", None, "The AI route is switched off", Value::Null),
        ));
    }
    if !matches!(mode, "propose" | "refine") {
        return Err("Choose propose or refine for ai_route".into());
    }
    let registry =
        ai_providers::Registry::read(&ai_providers::config_path(&crate::queue::home()))?;
    let selection = registry.select(ai_providers::Capability::Plan);
    let plan = match selection {
        ai_providers::Selection::Ready(plan) => plan,
        ai_providers::Selection::Unavailable { note, .. } => {
            return Ok((
                request.clone(),
                report(
                    "deterministic",
                    None,
                    &format!("AI unavailable: {note}"),
                    Value::Null,
                ),
            ));
        }
    };
    let transport: Box<dyn ai_providers::Transport> = match &plan.primary.endpoint {
        ai_providers::Endpoint::Http { .. } => Box::new(ai_providers::HttpTransport),
        ai_providers::Endpoint::Stdio { .. } => Box::new(ai_providers::StdioTransport::new()),
    };
    let context = serde_json::to_string(original).unwrap_or_else(|_| "{}".to_owned());
    let task = ai_providers::Task::new(AI_GOAL).with_context(&context);
    let reply = match plan.primary.call(&task, transport.as_ref()) {
        Ok(reply) => reply,
        Err(e) => {
            return Ok((
                request.clone(),
                report(
                    "deterministic",
                    Some(plan.primary.id.as_str()),
                    &format!("The peer call failed: {e}"),
                    Value::Null,
                ),
            ));
        }
    };
    let proposal = match extract_json_object(&reply.text)
        .as_deref()
        .and_then(|t| serde_json::from_str::<Value>(t).ok())
    {
        Some(Value::Object(map)) => Value::Object(map),
        _ => {
            return Ok((
                request.clone(),
                report(
                    "deterministic",
                    Some(plan.primary.id.as_str()),
                    "The peer reply carried no settings object",
                    Value::Null,
                ),
            ));
        }
    };
    // Validate every proposed value; invalid keys are dropped with a note.
    let mut accepted = serde_json::Map::new();
    let mut rejected: Vec<String> = Vec::new();
    for (key, value) in proposal.as_object().cloned().unwrap_or_default() {
        match validate_proposal(&key, &value) {
            Ok(()) => {
                accepted.insert(key, value);
            }
            Err(e) => rejected.push(format!("{key}: {e}")),
        }
    }
    // Propose fills gaps only; refine also tunes keys the request set.
    let mut merged = request.clone();
    let mut applied: Vec<String> = Vec::new();
    for (key, value) in accepted {
        if mode == "propose" && request.get(key.as_str()).is_some() {
            continue;
        }
        merged[key.as_str()] = value;
        applied.push(key);
    }
    if let Err(e) = settings(&merged) {
        return Ok((
            request.clone(),
            report(
                "deterministic",
                Some(plan.primary.id.as_str()),
                &format!("The proposal failed validation: {e}"),
                Value::Null,
            ),
        ));
    }
    let mut final_report = report("ai", Some(plan.primary.id.as_str()), "", proposal);
    final_report["applied"] = json!(applied);
    final_report["rejected"] = json!(rejected);
    final_report["provider_model"] = json!(plan.primary.model);
    Ok((merged, final_report))
}

const PROPOSAL_KEYS: [&str; 19] = [
    "width",
    "height",
    "aspect_ratio",
    "horizontal",
    "vertical",
    "patch_size",
    "candidates",
    "feather",
    "blend",
    "protect_source",
    "temporal_radius",
    "temporal_strength",
    "search_radius",
    "scene_cut_threshold",
    "workers",
    "long_range",
    "long_range_stride",
    "coarse_to_fine",
    "accelerator",
];

fn validate_proposal(key: &str, value: &Value) -> Result<(), String> {
    if !PROPOSAL_KEYS.contains(&key) {
        return Err("not a video outpainting setting".into());
    }
    let whole = |v: &Value, min: u64| -> Result<(), String> {
        v.as_u64()
            .filter(|n| *n >= min && *n <= 1_000_000)
            .map(|_| ())
            .ok_or_else(|| format!("expected a whole number from {min} to 1000000"))
    };
    let fraction = |v: &Value| -> Result<(), String> {
        v.as_f64()
            .filter(|n| n.is_finite() && (0.0..=1.0).contains(n))
            .map(|_| ())
            .ok_or_else(|| "expected a fraction from 0 to 1".into())
    };
    match key {
        "horizontal" => match value.as_str() {
            Some("left") | Some("right") | Some("both") => Ok(()),
            _ => Err("expected left, right or both".into()),
        },
        "vertical" => match value.as_str() {
            Some("top") | Some("bottom") | Some("both") => Ok(()),
            _ => Err("expected top, bottom or both".into()),
        },
        "aspect_ratio" => {
            let text = value.as_str().ok_or("expected a ratio such as 16:9")?;
            let (w, h) = text
                .split_once([':', '/'])
                .ok_or("expected a ratio such as 16:9")?;
            let w: u32 = w.trim().parse().map_err(|_| "invalid ratio width")?;
            let h: u32 = h.trim().parse().map_err(|_| "invalid ratio height")?;
            if w == 0 || h == 0 {
                return Err("the ratio needs nonzero sides".into());
            }
            Ok(())
        }
        "width" | "height" | "patch_size" | "candidates" => whole(value, 1),
        "feather" | "temporal_radius" | "search_radius" | "workers" => whole(value, 0),
        "long_range_stride" => whole(value, 1),
        "blend" | "temporal_strength" | "scene_cut_threshold" => fraction(value),
        "protect_source" | "long_range" | "coarse_to_fine" => {
            value.as_bool().map(|_| ()).ok_or_else(|| "expected a boolean".into())
        }
        "accelerator" => match value.as_str() {
            Some("auto") | Some("gpu") | Some("npu") | Some("simd") | Some("cpu") => Ok(()),
            _ => Err("expected auto, gpu, npu, simd or cpu".into()),
        },
        _ => Ok(()),
    }
}

// Find the first JSON object in a peer reply that may carry prose around it.
fn extract_json_object(text: &str) -> Option<String> {
    let start = text.find('{')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in text.as_bytes().iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if *byte == b'\\' {
                escaped = true;
            } else if *byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=index].to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

// Deterministic text guidance: keyword hints fill in the side choices a
// request leaves open. Explicit request values always win.
fn text_guidance(x: &Value) -> (Value, Value) {
    let mut request = x.clone();
    let mut applied: Vec<String> = Vec::new();
    let joined: String = [x.get("text"), x.get("prompt")]
        .into_iter()
        .filter_map(|v| v.and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let words: Vec<&str> = joined
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .collect();
    // A carried "both" is the default the settings layer injects into every
    // request, not a choice the request made: it leaves the slot open for
    // keyword guidance instead of blocking it.
    let carried = |key: &str| x.get(key).and_then(Value::as_str);
    let mut horizontal = match carried("horizontal") {
        None | Some("both") => None,
        Some(value) => Some(value.to_owned()),
    };
    let mut vertical = match carried("vertical") {
        None | Some("both") => None,
        Some(value) => Some(value.to_owned()),
    };
    let explicit_horizontal = carried("horizontal").is_some_and(|value| value != "both");
    let explicit_vertical = carried("vertical").is_some_and(|value| value != "both");
    let mut fired_horizontal = false;
    let mut fired_vertical = false;
    for word in &words {
        let (key, value) = match *word {
            "left" => ("horizontal", "left"),
            "right" => ("horizontal", "right"),
            "up" | "top" | "sky" => ("vertical", "top"),
            "down" | "bottom" | "ground" | "floor" => ("vertical", "bottom"),
            _ => continue,
        };
        let slot = if key == "horizontal" {
            &mut horizontal
        } else {
            &mut vertical
        };
        if key == "horizontal" && explicit_horizontal {
            continue;
        }
        if key == "vertical" && explicit_vertical {
            continue;
        }
        if slot.as_deref() == Some(value) {
            continue;
        }
        // The text names two different sides: extend both.
        if slot.is_some() {
            *slot = Some("both".to_owned());
        } else {
            *slot = Some(value.to_owned());
        }
        if key == "horizontal" {
            fired_horizontal = true;
        } else {
            fired_vertical = true;
        }
    }
    if joined.contains("zoom out")
        || words.iter().any(|w| {
            matches!(
                *w,
                "pan" | "wider" | "expand" | "environment" | "surround" | "outpaint"
            )
        })
    {
        if !explicit_horizontal && horizontal.as_deref() != Some("both") {
            horizontal = Some("both".to_owned());
            fired_horizontal = true;
        }
        if !explicit_vertical && vertical.as_deref() != Some("both") {
            vertical = Some("both".to_owned());
            fired_vertical = true;
        }
    }
    // Record the keys the guidance actually wrote into the request.
    if fired_horizontal {
        applied.push("horizontal".to_owned());
        if let Some(value) = &horizontal {
            request["horizontal"] = json!(value);
        }
    }
    if fired_vertical {
        applied.push("vertical".to_owned());
        if let Some(value) = &vertical {
            request["vertical"] = json!(value);
        }
    }
    let report = json!({
        "applied": applied,
        "source": "keyword guidance",
    });
    (request, report)
}

fn report(c: Canvas, frames: usize, depth: u8, alpha: bool, metrics: &Metrics) -> Value {
    let vector_backend = metrics.cpu_vector_backend.unwrap_or("cpu_scalar");
    let cpu_engine = if metrics.cpu_workers > 1 {
        "cpu-multicore"
    } else {
        "cpu-single"
    };
    let engine = metrics.cpu_vector_backend.map_or_else(
        || format!("{cpu_engine}-scalar"),
        |backend| format!("{cpu_engine}+{backend}"),
    );
    let fallback_reason = metrics.cpu_vector_backend.is_none().then(|| {
        if metrics.cpu_vector_accelerators_enabled {
            format!("No compatible CPU vector kernel ran; deterministic {cpu_engine} CPU processing completed")
        } else {
            format!("CPU vector acceleration is disabled by the active policy; deterministic {cpu_engine} CPU processing completed")
        }
    });
    let accelerator = &metrics.accelerator;
    let long_range_error = if metrics.long_range_error_samples > 0 {
        metrics.long_range_error_sum / metrics.long_range_error_samples as f64
    } else {
        0.0
    };
    json!({"width":c.width,"height":c.height,"frames":frames,"bit_depth":depth,"alpha":alpha,
        "source_width":c.source_width,"source_height":c.source_height,
        "left":c.left,"top":c.top,"right":c.width-c.source_width-c.left,"bottom":c.height-c.source_height-c.top,
        "revealed_pixels":metrics.revealed_pixels,"propagated_pixels":metrics.propagated_pixels,
        "excluded_neighbours":metrics.excluded_neighbours,
        "execution":{"device_id":accelerator.device_id,"device_name":accelerator.device_name,
            "engine":engine,"worker_threads":metrics.cpu_workers,
            "cpu_vector_backend":vector_backend,"cpu_vector_calls":metrics.cpu_vector_calls,
            "cpu_vector_samples":metrics.cpu_vector_samples,
            "vector_bytes_processed":metrics.cpu_vector_samples.saturating_mul(size_of::<Pixel>() * 2),
            "host_device_transfers":accelerator.transfer_bytes,"residency":"system-memory","numeric_format":"u16-rgba",
            "fallback_used":metrics.cpu_vector_backend.is_none() || accelerator.fallback,
            "fallback_reason":fallback_reason,
            "accelerator":{"requested":accelerator.requested,"device_id":accelerator.device_id,
                "backend":accelerator.backend,"device_name":accelerator.device_name,
                "device_count":accelerator.device_count,"transfer_bytes":accelerator.transfer_bytes,
                "dispatch_used":accelerator.dispatch_used,"fallback":accelerator.fallback,
                "reason":accelerator.reason},
            "global_guidance_confidence":metrics.global_guidance_confidence},
        "long_range_references":metrics.long_range_references,
        "long_range_temporal_error":long_range_error})
}

// Account for the input window, the reader's two cached pictures, decoder
// scratch, two output canvases and overlapping strips, motion fields and muxing.
fn reserve(
    c: Canvas,
    frames: usize,
    opt: &Settings,
    policy: &BudgetPolicy,
    extra: u64,
) -> R<memory_budget::DispatchLease> {
    reserve_resident(c, frames, opt, policy, extra, 0)
}

// `resident` counts pictures kept in memory for the whole render, such as a
// multi-source timeline where every source is a reference frame.
fn reserve_resident(
    c: Canvas,
    frames: usize,
    opt: &Settings,
    policy: &BudgetPolicy,
    extra: u64,
    resident: usize,
) -> R<memory_budget::DispatchLease> {
    let window = opt.radius().saturating_mul(2).saturating_add(1).min(frames) as u128;
    // Whole-clip reference frames stay resident for the whole render.
    let long_range = if opt.long_range && opt.temporal_strength != 0.0 {
        (frames as u128)
            .div_ceil(opt.long_range_stride.max(1) as u128)
            .min(frames as u128)
    } else {
        0
    };
    let resident = (window + long_range).max(resident as u128);
    let pixels = c.width as u128 * c.height as u128;
    let source = c.source_width as u128 * c.source_height as u128;
    let blocks = 2
        * (c.source_width.div_ceil(opt.patch_size) as u128
            + c.source_height.div_ceil(opt.patch_size) as u128);
    let bytes = pixels * 96
        + source * (resident + 6) * 8
        + blocks * (resident * 32 + 128)
        + opt.worker_count() as u128 * size_of::<std::thread::Thread>() as u128
        + extra as u128;
    memory_budget::reserve_dispatch(
        policy,
        u64::try_from(bytes).map_err(|_| "Canvas memory size overflow")?,
        None,
    )
}

fn still_picture(
    source: &Path,
    length: u64,
    file: &mut File,
    format: &str,
    opt: &Settings,
    policy: &BudgetPolicy,
    topology: &ComputeTopology,
    stop: Stop<'_>,
) -> R<Value> {
    let _input = memory_budget::reserve_dispatch(policy, length, None)?;
    let data = fs::read(source).map_err(|e| e.to_string())?;
    let (mut frame, _) = crate::color_scopes::decode_still_picture(source, &data, true)?;
    drop(data);
    drop(_input);
    let c = opt.canvas(frame.width, frame.height)?;
    let _working = reserve(c, 1, opt, policy, 0)?;
    let alpha = frame.alpha.is_some();
    if alpha && format == "ppm" && frame.alpha.as_ref().unwrap().iter().any(|&v| v != 65535) {
        return Err("Choose PNG to preserve source transparency".into());
    }
    let input: Vec<Pixel> = (0..frame.width * frame.height)
        .map(|i| {
            [
                frame.red[i],
                frame.green[i],
                frame.blue[i],
                frame.alpha.as_ref().map_or(65535, |p| p[i]),
            ]
        })
        .collect();
    let (pixels, metrics) = opt.render_with_topology(
        frame.width,
        frame.height,
        &[&input],
        0,
        None,
        topology,
        stop,
    )?;
    frame.width = c.width;
    frame.height = c.height;
    frame.red = pixels.iter().map(|p| p[0]).collect();
    frame.green = pixels.iter().map(|p| p[1]).collect();
    frame.blue = pixels.iter().map(|p| p[2]).collect();
    if alpha {
        frame.alpha = Some(pixels.iter().map(|p| p[3]).collect());
    }
    check(stop)?;
    let data = if format == "ppm" {
        crate::color_scopes::media::encode_ppm(&frame)?
    } else {
        crate::color_scopes::media::encode_png(&frame)?
    };
    file.write_all(&data).map_err(|e| e.to_string())?;
    Ok(report(
        c,
        1,
        frame.depth,
        alpha && format == "png",
        &metrics,
    ))
}

fn factors(chroma: Chroma) -> (usize, usize) {
    match chroma {
        Chroma::Yuv420 => (2, 2),
        Chroma::Yuv422 => (2, 1),
        Chroma::Yuv444 => (1, 1),
    }
}

// Keep YCbCr in its own colour space, including code values outside studio
// range. Repeating a chroma sample on its support and reducing on the same
// grid is exactly reversible for every protected sample.
fn unpack(frame: PrecisionFrame, h: &PrecisionHeader) -> R<Vec<Pixel>> {
    let (w, height) = (h.width, h.height);
    match frame {
        PrecisionFrame::Rgb16(pic) if !h.is_native_yuv && pic.pixels().len() == w * height => {
            Ok(pic
                .pixels()
                .iter()
                .enumerate()
                .map(|(i, p)| [p.r, p.g, p.b, pic.alpha().map_or(65535, |a| a[i])])
                .collect())
        }
        PrecisionFrame::Yuv(pic)
            if h.is_native_yuv
                && pic.width() as usize == w
                && pic.height() as usize == height
                && pic.bit_depth() == h.bit_depth =>
        {
            let (sx, sy) = factors(pic.chroma());
            let cw = pic.chroma_dimensions().0 as usize;
            let peak = (1u32 << h.bit_depth) - 1;
            let expand = |v: u16| ((u32::from(v) * 65535 + peak / 2) / peak) as u16;
            Ok((0..w * height)
                .map(|i| {
                    let uv = i / w / sy * cw + i % w / sx;
                    [
                        expand(pic.y()[i]),
                        expand(pic.cb()[uv]),
                        expand(pic.cr()[uv]),
                        65535,
                    ]
                })
                .collect())
        }
        _ => Err("Decoded picture changed dimensions or sample format".into()),
    }
}

fn planes(pixels: &[Pixel], c: Canvas, h: &PrecisionHeader, chroma: Chroma) -> R<YuvPicture> {
    let (sx, sy) = factors(chroma);
    let quantize = |v: u16| ((u32::from(v) * ((1u32 << h.bit_depth) - 1) + 32767) / 65535) as u16;
    let luma = pixels.iter().map(|p| quantize(p[0])).collect();
    let channel = |k: usize| {
        let mut values = Vec::with_capacity(c.width * c.height / (sx * sy));
        for y in (0..c.height).step_by(sy) {
            for x in (0..c.width).step_by(sx) {
                let mut sum = 0;
                for dy in 0..sy {
                    for dx in 0..sx {
                        sum += pixels[(y + dy) * c.width + x + dx][k] as usize;
                    }
                }
                values.push(quantize(((sum + sx * sy / 2) / (sx * sy)) as u16));
            }
        }
        values
    };
    YuvPicture::new(
        c.width as u32,
        c.height as u32,
        h.bit_depth,
        chroma,
        h.color,
        luma,
        channel(1),
        channel(2),
        None,
    )
    .map_err(|e| e.to_string())
}

enum Encoder {
    Avc(Box<RealH264Encoder>, ComputeTopology),
    Hevc(Box<HevcPrecisionIntraEncoder>),
    Planar,
    Argb,
}

impl Encoder {
    fn new(
        c: Canvas,
        h: &PrecisionHeader,
        opt: &Settings,
        mode: ResourceMode,
    ) -> R<(Self, scope_movie::IntraFormat, Chroma)> {
        let (sx, sy) = factors(h.chroma);
        // A half-cell placement must not average generated colour into the
        // original. Promote to full chroma when the new grid is out of phase.
        let chroma = if c.left % sx
            + c.top % sy
            + c.width % sx
            + c.height % sy
            + c.source_width % sx
            + c.source_height % sy
            == 0
        {
            h.chroma
        } else {
            Chroma::Yuv444
        };
        let (w, height) = (c.width, c.height);
        let (encoder, codec, config, depth) = if !h.is_native_yuv {
            (Self::Argb, *b"b64a", None, 64)
        } else if h.bit_depth == 16 {
            (Self::Planar, footage::yuv16_fourcc(chroma), None, 48)
        } else if h.bit_depth == 8 && chroma == Chroma::Yuv420 && w >= 16 && height >= 16 {
            let mut cfg = H264EncoderConfig::new_rational(w, height, h.fps.0, h.fps.1, 0);
            cfg.rate_control = RateControlMode::Lossless;
            cfg.color_primaries = u8::try_from(h.color.primaries).ok();
            cfg.transfer_characteristics = u8::try_from(h.color.transfer_characteristics).ok();
            cfg.matrix_coefficients = u8::try_from(h.color.matrix_coefficients).ok();
            cfg.full_range = h.color.full_range;
            let enc = Box::new(RealH264Encoder::with_config(cfg));
            let config = Some((*b"avcC", enc.avcc_record()));
            let mut topology = ComputeTopology::discover(
                match mode {
                    ResourceMode::Standard => MemoryPolicy::Standard,
                    ResourceMode::Performance => MemoryPolicy::Performance,
                    ResourceMode::Yolo => MemoryPolicy::Yolo,
                },
                false,
            );
            topology.default_workers = opt.worker_count();
            (Self::Avc(enc, topology), *b"avc1", config, 24)
        } else {
            let enc = Box::new(HevcPrecisionIntraEncoder::new(
                w,
                height,
                h.fps,
                h.bit_depth,
                chroma,
                h.color,
            )?);
            let config = Some((*b"hvcC", enc.hvcc()));
            (Self::Hevc(enc), *b"hvc1", config, 24)
        };
        Ok((
            encoder,
            scope_movie::IntraFormat {
                dimensions: (w as u32, height as u32, depth),
                codec,
                config,
                extensions: Vec::new(),
            },
            chroma,
        ))
    }

    fn encode(
        &mut self,
        pixels: &[Pixel],
        c: Canvas,
        h: &PrecisionHeader,
        chroma: Chroma,
        i: usize,
    ) -> R<Vec<u8>> {
        if let Self::Argb = self {
            let mut bytes = Vec::with_capacity(pixels.len() * 8);
            for &[r, g, b, a] in pixels {
                for channel in [a, r, g, b] {
                    bytes.extend(channel.to_be_bytes());
                }
            }
            return Ok(bytes);
        }
        let pic = planes(pixels, c, h, chroma)?;
        match self {
            Self::Avc(enc, topology) => {
                let as_bytes = |s: &[u16]| s.iter().map(|&v| v as u8).collect::<Vec<_>>();
                let pts = h
                    .presentation_ns()
                    .and_then(|times| times.get(i))
                    .map(|n| n / 1000)
                    .unwrap_or_else(|| {
                        (i as u128 * 1_000_000 * h.fps.1 as u128 / h.fps.0 as u128) as u64
                    });
                Ok(enc
                    .encode_yuv420p_checked(
                        topology,
                        &as_bytes(pic.y()),
                        &as_bytes(pic.cb()),
                        &as_bytes(pic.cr()),
                        pts,
                        true,
                    )?
                    .0
                    .avcc_sample)
            }
            Self::Hevc(enc) => enc.encode_idr_hvcc(&pic),
            Self::Planar => Ok(footage::pack_yuv16(&pic)?.1),
            Self::Argb => unreachable!(),
        }
    }
}

struct Stream<'a> {
    reader: PrecisionVideoReader,
    header: PrecisionHeader,
    canvas: Canvas,
    encoder: Encoder,
    chroma: Chroma,
    opt: &'a Settings,
    topology: &'a ComputeTopology,
    metrics: Metrics,
    progress: Option<&'a Progress>,
    stop: Stop<'a>,
}

impl Stream<'_> {
    fn render(&mut self, mut write: impl FnMut(&[u8]) -> R<()>) -> R<()> {
        let h = &self.header;
        let mut window = VecDeque::new();
        let mut first = 0;
        let mut previous: Option<Vec<Pixel>> = None;
        let radius = self.opt.radius();
        // Whole-clip reference selection keeps every stride-th picture that
        // has already been decoded, so late frames are still guided by the
        // whole timeline instead of only the adjacent few.
        let stride = if self.opt.long_range && self.opt.temporal_strength != 0.0 {
            self.opt.long_range_stride.max(1)
        } else {
            0
        };
        let mut long_range: BTreeMap<usize, Vec<Pixel>> = BTreeMap::new();
        for i in 0..h.frame_count {
            check(self.stop)?;
            while first < i.saturating_sub(radius) {
                window.pop_front();
                first += 1;
            }
            let last = i.saturating_add(radius).min(h.frame_count - 1);
            while first + window.len() <= last {
                check(self.stop)?;
                let at = first + window.len();
                let picture = self.reader.load_frame(at)?;
                let frame = unpack(picture, h)?;
                if stride != 0 && at % stride == stride / 2 {
                    long_range.entry(at).or_insert(frame.clone());
                }
                window.push_back(frame);
            }
            // The reference set: past whole-clip references outside the local
            // window plus the sliding window, ordered by timeline position.
            let mut context: Vec<(usize, &[Pixel])> =
                Vec::with_capacity(long_range.len() + window.len());
            if stride != 0 {
                for (&at, frame) in long_range.iter() {
                    if at < i && at.abs_diff(i) > radius {
                        context.push((at, frame.as_slice()));
                    }
                }
            }
            for (offset, frame) in window.iter().enumerate() {
                context.push((first + offset, frame.as_slice()));
            }
            let (pixels, stats) = self.opt.render_with_context(
                h.width,
                h.height,
                &context,
                i,
                previous.as_deref(),
                self.topology,
                self.stop,
            )?;
            merge_metrics(&mut self.metrics, &stats, i);
            let sample = self
                .encoder
                .encode(&pixels, self.canvas, h, self.chroma, i)?;
            check(self.stop)?;
            write(&sample)?;
            previous = (radius != 0).then_some(pixels);
            if let Some(progress) = self.progress {
                progress.completed.store(i + 1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    // Other indexed containers supply a presentation timeline in nanoseconds.
    // Pass AAC packets directly where available, otherwise keep the decoded
    // sample rate, channels and precision in floating-point PCM.
    fn remux(
        &mut self,
        source: &Path,
        stage: &Path,
        file: &File,
        mov: bool,
        visual: scope_movie::IntraFormat,
        yolo: bool,
    ) -> R<&'static str> {
        let mut writer = Mp4Writer::create_with_file(
            stage,
            file.try_clone().map_err(|e| e.to_string())?,
            visual.dimensions.0,
            visual.dimensions.1,
            self.header.fps.0.div_ceil(self.header.fps.1),
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(yolo)?;
        if mov {
            writer.set_brand(Mp4Brand::QuickTime);
        }
        let color = self.header.color;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let (tag, config) = visual.config.unwrap_or_default();
        writer.set_video_codec(visual.codec, tag, config);
        writer.set_video_sample_depth(visual.dimensions.2);
        let times = self.header.presentation_ns();
        let durations = if let Some(times) = times {
            if times.len() != self.header.frame_count + 1 {
                return Err("Incomplete video clock".into());
            }
            let changes = times
                .windows(2)
                .map(|w| {
                    w[1].checked_sub(w[0])
                        .filter(|&v| v > 0)
                        .ok_or("Invalid picture interval")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut tick = 1_000_000_000u64;
            for &duration in &changes {
                let mut rem = duration;
                while rem != 0 {
                    (tick, rem) = (rem, tick % rem);
                }
            }
            let deltas = changes
                .iter()
                .map(|v| {
                    u32::try_from(*v / tick).map_err(|_| "Picture interval exceeds movie clock")
                })
                .collect::<Result<Vec<_>, _>>()?;
            writer.set_picture_rate((1_000_000_000 / tick) as u32, deltas[0])?;
            Some(deltas)
        } else {
            writer.set_picture_rate(self.header.fps.0, self.header.fps.1)?;
            None
        };
        let tracks =
            if self.header.audio_tracks > 0 && matches!(detect(source), Ok(SourceKind::Matroska)) {
                crate::legacy_footage::matroska_compressed_audio(source)?
            } else {
                None
            };
        let audio = if let Some(tracks) = tracks {
            if tracks.len() != self.header.audio_tracks {
                return Err("Incomplete source audio".into());
            }
            if let Some(track) = tracks.first() {
                writer.set_video_delay_ms(track.video_delay_ms)?;
            }
            for track in tracks {
                let index = writer.add_audio(track.spec);
                writer.set_audio_media_start(index, track.media_start)?;
                if track.samples.len() != track.durations.len() {
                    return Err("Incomplete audio clock".into());
                }
                for (sample, delta) in track.samples.iter().zip(track.durations) {
                    check(self.stop)?;
                    writer.write_audio_sample_with_duration(index, sample, delta)?;
                }
            }
            "copy"
        } else {
            for index in 0..self.header.audio_tracks {
                check(self.stop)?;
                let (track, _) = self.reader.read_audio_track(index, None)?;
                let channel_count =
                    u16::try_from(track.channels).map_err(|_| "Audio channel count overflow")?;
                let output = writer.add_audio(AudioTrackSpec::pcm(
                    track.name,
                    track.language,
                    track.sample_rate,
                    channel_count,
                    PcmDepth::Float32,
                ));
                writer.write_pcm_samples(output, &track.samples)?;
            }
            "pcm"
        };
        self.render(|packet| writer.write_video_sample(packet, true))?;
        if let Some(deltas) = durations {
            writer.set_video_durations_budgeted(&deltas, yolo)?;
        }
        writer.finish()?;
        Ok(audio)
    }
}

fn movie(
    source: &Path,
    stage: &Path,
    file: &mut File,
    output: &Path,
    overwrite: bool,
    mov: bool,
    sequence: bool,
    opt: &Settings,
    policy: &BudgetPolicy,
    topology: &ComputeTopology,
    progress: Option<&Progress>,
    stop: Stop<'_>,
) -> R<Value> {
    let iso = matches!(detect(source), Ok(SourceKind::Mp4));
    let _index = if iso {
        Some(scope_movie::index_budget(source)?)
    } else {
        None
    };
    // A probe can only estimate the clock of an elementary stream. Use the
    // reader's actual decoded header and account for its live fallback clip.
    let mut resident = memory_budget::reserve_dispatch(policy, 0, None)?;
    let reader = PrecisionVideoReader::open_budgeted(source, 2, |decode| {
        check(stop)?;
        if decode.live_bytes > resident.host_bytes() {
            resident.resize(policy, decode.live_bytes)?;
        }
        Ok(())
    })?;
    let h = reader.header().clone();
    if h.frame_count == 0 || h.fps.0 == 0 || h.fps.1 == 0 {
        return Err("Source has no timed pictures".into());
    }
    if let Some(p) = progress {
        p.total.store(h.frame_count, Ordering::Relaxed);
    }
    let c = opt.canvas(h.width, h.height)?;
    if sequence || c.width > u16::MAX as usize || c.height > u16::MAX as usize {
        // The movie sample entry caps at 16 bits per dimension, so an
        // environment-scale canvas — or an explicit sequence directory — is
        // delivered as a PNG sequence instead of a movie file.
        return movie_sequence(
            reader,
            h,
            c,
            opt,
            policy,
            topology,
            progress,
            stop,
            output,
            overwrite,
        );
    }
    let extra = if iso {
        0
    } else {
        let compressed = h
            .audio_track_compressed_bytes
            .iter()
            .fold(0u64, |a, b| a.saturating_add(*b));
        let decoded = h
            .audio_track_decode_peak_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        compressed.saturating_add(decoded)
    };
    let _working = reserve(c, h.frame_count, opt, policy, extra)?;
    let _decode = memory_budget::reserve_dispatch(policy, reader.decode_group_bytes()?, None)?;
    let (encoder, visual, chroma) = Encoder::new(c, &h, opt, policy.mode)?;
    let codec = String::from_utf8_lossy(&visual.codec).into_owned();
    let depth = if h.is_native_yuv { h.bit_depth } else { 16 };
    let mut stream = Stream {
        reader,
        header: h,
        canvas: c,
        encoder,
        chroma,
        opt,
        topology,
        metrics: Metrics::default(),
        progress,
        stop,
    };
    let audio = if iso {
        scope_movie::rewrite_iso(source, file, mov, &stop, |_, out, count| {
            if count != stream.header.frame_count {
                return Err("Video clock and decoder disagree".into());
            }
            let mut sizes = Vec::with_capacity(count);
            stream.render(|packet| {
                sizes.push(
                    u32::try_from(packet.len()).map_err(|_| "Video sample exceeds movie format")?,
                );
                out.write_all(packet).map_err(|e| e.to_string())
            })?;
            Ok((visual, sizes))
        })?;
        "copy"
    } else {
        stream.remux(source, stage, file, mov, visual, policy.mode.is_yolo())?
    };
    check(stop)?;
    let h = &stream.header;
    let mut result = report(c, h.frame_count, depth, h.has_alpha, &stream.metrics);
    result["video_codec"] = json!(codec);
    result["audio_tracks"] = json!(h.audio_tracks);
    result["audio"] = json!(if h.audio_tracks == 0 { "none" } else { audio });
    result["fps"] = json!([h.fps.0, h.fps.1]);
    result["temporal_radius"] = json!(opt.radius());
    Ok(result)
}

// Environment-scale delivery: render the whole clip and write every frame as
// a PNG inside a sequence directory, because the movie sample entry caps at
// 16 bits per dimension. Whole-clip reference frames are retained exactly as
// the movie stream does, so long-range temporal consistency holds here too.
fn movie_sequence(
    mut reader: PrecisionVideoReader,
    h: PrecisionHeader,
    c: Canvas,
    opt: &Settings,
    policy: &BudgetPolicy,
    topology: &ComputeTopology,
    progress: Option<&Progress>,
    stop: Stop<'_>,
    output: &Path,
    overwrite: bool,
) -> R<Value> {
    destination_sequence(output, overwrite)?;
    let _working = reserve(c, h.frame_count, opt, policy, 0)?;
    fs::create_dir_all(output).map_err(|e| format!("Cannot create output directory: {e}"))?;
    let mut metrics = Metrics::default();
    let mut previous: Option<Vec<Pixel>> = None;
    let mut window = VecDeque::new();
    let mut first = 0;
    let radius = opt.radius();
    let stride = if opt.long_range && opt.temporal_strength != 0.0 {
        opt.long_range_stride.max(1)
    } else {
        0
    };
    let mut long_range: BTreeMap<usize, Vec<Pixel>> = BTreeMap::new();
    let mut total = 0u64;
    let mut files = Vec::with_capacity(h.frame_count);
    for i in 0..h.frame_count {
        check(stop)?;
        while first < i.saturating_sub(radius) {
            window.pop_front();
            first += 1;
        }
        let last = i.saturating_add(radius).min(h.frame_count - 1);
        while first + window.len() <= last {
            check(stop)?;
            let at = first + window.len();
            let picture = reader.load_frame(at)?;
            let frame = unpack(picture, &h)?;
            if stride != 0 && at % stride == stride / 2 {
                long_range.entry(at).or_insert(frame.clone());
            }
            window.push_back(frame);
        }
        let mut context: Vec<(usize, &[Pixel])> =
            Vec::with_capacity(long_range.len() + window.len());
        if stride != 0 {
            for (&at, frame) in long_range.iter() {
                if at < i && at.abs_diff(i) > radius {
                    context.push((at, frame.as_slice()));
                }
            }
        }
        for (offset, frame) in window.iter().enumerate() {
            context.push((first + offset, frame.as_slice()));
        }
        let (pixels, stats) = opt.render_with_context(
            h.width,
            h.height,
            &context,
            i,
            previous.as_deref(),
            topology,
            stop,
        )?;
        merge_metrics(&mut metrics, &stats, i);
        let name = format!("frame_{i:06}.png");
        let frame = sequence_frame(c, &pixels);
        let data = crate::color_scopes::media::encode_png(&frame)?;
        fs::write(output.join(&name), &data)
            .map_err(|e| format!("Cannot write {name}: {e}"))?;
        total = total.saturating_add(data.len() as u64);
        files.push(name);
        previous = (radius != 0).then_some(pixels);
        if let Some(progress) = progress {
            progress.completed.store(i + 1, Ordering::Relaxed);
        }
    }
    let manifest = json!({
        "operation": "video_outpainting",
        "container": "png_sequence",
        "width": c.width,
        "height": c.height,
        "frames": h.frame_count,
        "bit_depth": 16,
        "fps": [h.fps.0, h.fps.1],
        "files": files,
    });
    let data = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(output.join("manifest.json"), &data)
        .map_err(|e| format!("Cannot write the sequence manifest: {e}"))?;
    total = total.saturating_add(data.len() as u64);
    let mut result = report(c, h.frame_count, 16, h.has_alpha, &metrics);
    result["container"] = json!("png_sequence");
    result["output"] = json!(output);
    result["format"] = json!("png_sequence");
    result["output_bytes"] = json!(total);
    result["frames_written"] = json!(h.frame_count);
    result["video_codec"] = json!("png");
    result["audio_tracks"] = json!(0);
    result["audio"] = json!("none");
    result["fps"] = json!([h.fps.0, h.fps.1]);
    result["temporal_radius"] = json!(radius);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_accept_the_new_controls_and_reject_bad_values() {
        let mut request = json!({});
        let opt = settings(&request).unwrap();
        assert!(opt.long_range);
        assert_eq!(opt.long_range_stride, 4);
        assert!(opt.coarse_to_fine);
        assert_eq!(
            opt.accelerator,
            disc_library::halftone_print::AcceleratorMode::Auto
        );
        request["long_range"] = json!(false);
        request["long_range_stride"] = json!(8);
        request["coarse_to_fine"] = json!(false);
        request["accelerator"] = json!("npu");
        let opt = settings(&request).unwrap();
        assert!(!opt.long_range);
        assert_eq!(opt.long_range_stride, 8);
        assert!(!opt.coarse_to_fine);
        assert_eq!(
            opt.accelerator,
            disc_library::halftone_print::AcceleratorMode::Npu
        );
        request["accelerator"] = json!("cuda");
        assert!(settings(&request).is_err());
        request["accelerator"] = json!(" AUTO ");
        assert_eq!(
            settings(&request).unwrap().accelerator,
            disc_library::halftone_print::AcceleratorMode::Auto
        );
        request["long_range"] = json!("yes");
        assert!(settings(&request).is_err());
    }

    #[test]
    fn text_guidance_fills_open_sides_and_keeps_explicit_ones() {
        let (request, report) = text_guidance(&json!({"text": "extend the scene left"}));
        assert_eq!(request["horizontal"], json!("left"));
        assert!(request.get("vertical").is_none());
        assert_eq!(report["applied"], json!(["horizontal"]));

        let (request, report) =
            text_guidance(&json!({"text": "pan to reveal the wider environment"}));
        assert_eq!(request["horizontal"], json!("both"));
        assert_eq!(request["vertical"], json!("both"));
        assert_eq!(report["applied"], json!(["horizontal", "vertical"]));

        let (request, _) = text_guidance(&json!({"text": "fill the sky", "vertical": "bottom"}));
        assert_eq!(request["vertical"], json!("bottom"));

        let (request, _) = text_guidance(&json!({"text": "left and right"}));
        assert_eq!(request["horizontal"], json!("both"));
        assert!(request.get("vertical").is_none());

        let (request, report) = text_guidance(&json!({"text": "nothing here"}));
        assert!(request.get("horizontal").is_none());
        assert!(request.get("vertical").is_none());
        assert_eq!(report["applied"], json!([]));
    }

    #[test]
    fn extract_json_object_finds_the_first_object() {
        assert_eq!(
            extract_json_object("here you go: {\"a\":1} thanks"),
            Some("{\"a\":1}".to_owned())
        );
        assert_eq!(extract_json_object("no object here"), None);
        assert_eq!(
            extract_json_object("{\"a\":{\"b\":\"}\"}} tail"),
            Some("{\"a\":{\"b\":\"}\"}}".to_owned())
        );
    }

    #[test]
    fn validate_proposal_accepts_known_settings_and_rejects_the_rest() {
        assert!(validate_proposal("horizontal", &json!("left")).is_ok());
        assert!(validate_proposal("horizontal", &json!("middle")).is_err());
        assert!(validate_proposal("blend", &json!(0.5)).is_ok());
        assert!(validate_proposal("blend", &json!(1.5)).is_err());
        assert!(validate_proposal("workers", &json!(0)).is_ok());
        assert!(validate_proposal("feather", &json!(0)).is_ok());
        assert!(validate_proposal("aspect_ratio", &json!("16:9")).is_ok());
        assert!(validate_proposal("aspect_ratio", &json!("16x9")).is_err());
        assert!(validate_proposal("accelerator", &json!("gpu")).is_ok());
        assert!(validate_proposal("accelerator", &json!("cuda")).is_err());
        assert!(validate_proposal("long_range_stride", &json!(4)).is_ok());
        assert!(validate_proposal("long_range", &json!(true)).is_ok());
        assert!(validate_proposal("mystery", &json!(1)).is_err());
    }

    #[test]
    fn merge_accelerator_combines_receipts_truthfully() {
        let mut target = AcceleratorReceipt::default();
        let source = AcceleratorReceipt {
            requested: "gpu",
            device_id: "gpu:0".into(),
            backend: "gpu".into(),
            device_name: "Test device".into(),
            device_count: 1,
            transfer_bytes: 4096,
            dispatch_used: true,
            fallback: false,
            reason: "verified on device".into(),
        };
        merge_accelerator(&mut target, &source);
        assert_eq!(target.requested, "gpu");
        assert_eq!(target.device_id, "gpu:0");
        assert_eq!(target.backend, "gpu");
        assert!(target.dispatch_used);
        assert_eq!(target.transfer_bytes, 4096);
        assert_eq!(target.device_count, 1);
        // A later CPU-only receipt keeps the device identity and adds up.
        let cpu = AcceleratorReceipt {
            device_id: "cpu:0".into(),
            backend: "cpu".into(),
            device_name: "deterministic CPU".into(),
            ..AcceleratorReceipt::default()
        };
        merge_accelerator(&mut target, &cpu);
        assert_eq!(target.device_id, "gpu:0");
        assert!(target.dispatch_used);
        assert_eq!(target.transfer_bytes, 4096);
    }

    #[test]
    fn destination_sequence_rejects_files_and_existing_directories() {
        let dir = std::env::temp_dir().join(format!(
            "outpainting-sequence-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("not-a-directory");
        fs::write(&file, b"x").unwrap();
        assert!(destination_sequence(&file, true).is_err());
        assert!(destination_sequence(&dir, false).is_err());
        assert!(destination_sequence(&dir, true).is_ok());
        assert!(destination_sequence(&dir.join("new"), false).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }
}
