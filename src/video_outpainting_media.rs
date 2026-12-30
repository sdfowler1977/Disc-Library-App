//! File and operation adapters for canvas extension. The decoded window is
//! bounded by the requested temporal radius, independent of clip duration.
use super::{json, scope_movie, Value, R};
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
    source::{detect, SourceKind},
    types::{MediaTags, MemoryPolicy},
};
use crate::memory_budget::{self, BudgetPolicy, ResourceMode};
use disc_library::{
    time_remap::{ChromaSubsampling as Chroma, YuvPicture},
    video_outpainting::{Canvas, Extension, Metrics, Pixel, Settings},
};
use std::{
    collections::VecDeque,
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
    let path = |name: &str| {
        x[name]
            .as_str()
            .filter(|p| !p.trim().is_empty() && !p.chars().any(char::is_control))
            .map(Path::new)
            .ok_or_else(|| format!("Choose a valid {name} path"))
    };
    let source = path("source")?;
    let output = path("output")?;
    let opt = settings(x)?;
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    let policy = memory_budget::shared_system_policy();
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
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
    let format = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if still && !matches!(format.as_str(), "ppm" | "png") {
        return Err("Choose a PNG or PPM picture output".into());
    }
    if !still && !matches!(format.as_str(), "mov" | "mp4") {
        return Err("Choose a MOV or MP4 video output".into());
    }
    destination(source, output, overwrite)?;
    let (temporary, mut file) = mp4::open_unique_scratch_file(output, &format)?;
    let stage = Stage(temporary);
    let render_started = Instant::now();
    let mut result = if still {
        still_picture(
            source,
            meta.len(),
            &mut file,
            &format,
            &opt,
            &policy,
            &topology,
            &stop,
        )?
    } else {
        movie(
            source,
            &stage.0,
            &mut file,
            format == "mov",
            &opt,
            &policy,
            &topology,
            progress,
            &stop,
        )?
    };
    result["execution"]["elapsed_us"] = json!(render_started.elapsed().as_micros() as u64);
    file.sync_all()
        .map_err(|e| format!("Cannot sync output: {e}"))?;
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    drop(file);
    result["operation"] = json!("video_outpainting");
    result["output"] = json!(output);
    result["format"] = json!(format);
    result["output_bytes"] = json!(bytes);
    result["resource_mode"] = json!(policy.mode.key());
    result["workers"] = json!(opt.worker_count());
    result["protect_source"] = json!(opt.protect_source);
    destination(source, output, overwrite)?;
    check(&stop)?;
    if overwrite {
        fs::rename(&stage.0, output).map_err(|e| format!("Cannot replace output: {e}"))?;
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
            .map_err(|e| format!("Cannot publish output: {e}"))?;
    }
    Ok(result)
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
    json!({"width":c.width,"height":c.height,"frames":frames,"bit_depth":depth,"alpha":alpha,
        "source_width":c.source_width,"source_height":c.source_height,
        "left":c.left,"top":c.top,"right":c.width-c.source_width-c.left,"bottom":c.height-c.source_height-c.top,
        "revealed_pixels":metrics.revealed_pixels,"propagated_pixels":metrics.propagated_pixels,
        "excluded_neighbours":metrics.excluded_neighbours,
        "execution":{"device_id":"cpu:0","engine":engine,"worker_threads":metrics.cpu_workers,
            "cpu_vector_backend":vector_backend,"cpu_vector_calls":metrics.cpu_vector_calls,
            "cpu_vector_samples":metrics.cpu_vector_samples,
            "vector_bytes_processed":metrics.cpu_vector_samples.saturating_mul(size_of::<Pixel>() * 2),
            "host_device_transfers":0,"residency":"system-memory","numeric_format":"u16-rgba",
            "fallback_used":metrics.cpu_vector_backend.is_none(),
            "fallback_reason":fallback_reason,
            "global_guidance_confidence":metrics.global_guidance_confidence}})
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
    let window = opt.radius().saturating_mul(2).saturating_add(1).min(frames) as u128;
    let pixels = c.width as u128 * c.height as u128;
    let source = c.source_width as u128 * c.source_height as u128;
    let blocks = 2
        * (c.source_width.div_ceil(opt.patch_size) as u128
            + c.source_height.div_ceil(opt.patch_size) as u128);
    let bytes = pixels * 96
        + source * (window + 6) * 8
        + blocks * (window * 32 + 128)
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
        for i in 0..h.frame_count {
            check(self.stop)?;
            while first < i.saturating_sub(radius) {
                window.pop_front();
                first += 1;
            }
            let last = i.saturating_add(radius).min(h.frame_count - 1);
            while first + window.len() <= last {
                check(self.stop)?;
                let picture = self.reader.load_frame(first + window.len())?;
                window.push_back(unpack(picture, h)?);
            }
            let neighbours = window.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let (pixels, stats) = self.opt.render_with_topology(
                h.width,
                h.height,
                &neighbours,
                i - first,
                previous.as_deref(),
                self.topology,
                self.stop,
            )?;
            self.metrics.revealed_pixels += stats.revealed_pixels;
            self.metrics.propagated_pixels += stats.propagated_pixels;
            self.metrics.excluded_neighbours += stats.excluded_neighbours;
            self.metrics.cpu_workers = self.metrics.cpu_workers.max(stats.cpu_workers);
            self.metrics.cpu_vector_calls = self
                .metrics
                .cpu_vector_calls
                .saturating_add(stats.cpu_vector_calls);
            self.metrics.cpu_vector_samples = self
                .metrics
                .cpu_vector_samples
                .saturating_add(stats.cpu_vector_samples);
            self.metrics.cpu_vector_accelerators_enabled = stats.cpu_vector_accelerators_enabled;
            self.metrics.cpu_vector_backend =
                match (self.metrics.cpu_vector_backend, stats.cpu_vector_backend) {
                    (None, backend) => backend,
                    (Some(previous), Some(next)) if previous != next => Some("mixed_cpu_vector"),
                    (existing, _) => existing,
                };
            self.metrics.global_guidance_confidence = (self.metrics.global_guidance_confidence
                * i as f64
                + stats.global_guidance_confidence)
                / (i + 1) as f64;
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
    mov: bool,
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
    if c.width > u16::MAX as usize || c.height > u16::MAX as usize {
        return Err("Canvas dimensions exceed the movie sample entry".into());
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
