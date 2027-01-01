//! Movie adapter shared by headless, served and interactive requests.

use super::{json, operation_path, scope_container, scope_movie, Value, R};
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    compute::ComputeTopology,
    h264::{self, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, Mp4Brand, Mp4Writer},
};
use crate::memory_budget::{shared_mode, BudgetLease};
use crate::time_remap::{ChromaSubsampling, Picture, YuvPicture};
use disc_library::keyframe_restoration::{self, Correction, Propagation, Report, Settings};
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    total: AtomicUsize,
    completed: AtomicUsize,
}

impl Progress {
    pub fn status(&self) -> String {
        let done = self.completed.load(Ordering::Relaxed);
        let total = self.total.load(Ordering::Relaxed);
        if self.cancel.load(Ordering::Acquire) {
            "Cancelling restoration…".into()
        } else if done == 0 {
            "Detecting cuts and aligning keyframes…".into()
        } else if done == total {
            "Finishing movie…".into()
        } else {
            format!("Restored {done} of {total} frames")
        }
    }
}

fn index(v: &Value) -> R<usize> {
    v.as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or_else(|| "Expected a nonnegative whole number".into())
}

fn correction(v: &Value, mut edit: Correction) -> R<Correction> {
    for (name, field) in [
        ("denoise", &mut edit.denoise),
        ("sharpen", &mut edit.sharpen),
        ("brightness", &mut edit.brightness),
        ("contrast", &mut edit.contrast),
    ] {
        if let Some(value) = v.get(name) {
            *field = value.as_f64().ok_or_else(|| format!("Invalid {name}"))?;
        }
    }
    for (channel, name) in ["red", "green", "blue"].into_iter().enumerate() {
        edit.tint[channel] = v.get(name).and_then(Value::as_f64).unwrap_or_default();
    }
    if ["x", "y", "width", "height"]
        .iter()
        .any(|&k| v.get(k).is_some())
    {
        edit.region = Some([
            index(&v["x"])?,
            index(&v["y"])?,
            index(&v["width"])?,
            index(&v["height"])?,
        ]);
    }
    edit.strength *= v.get("strength").and_then(Value::as_f64).unwrap_or(1.);
    edit.validate()?;
    Ok(edit)
}

pub(crate) fn settings(v: &Value) -> R<Settings> {
    crate::operation_contract::check("keyframe_restoration", v, true)?;
    let mut s = Settings::default();
    s.correction = correction(v, s.correction)?;
    for (name, field) in [
        ("correction_strength", &mut s.correction.strength),
        ("decay", &mut s.decay),
        ("scene_cut_threshold", &mut s.scene_cut_threshold),
        ("color_tolerance", &mut s.color_tolerance),
        ("consistency", &mut s.consistency),
    ] {
        if let Some(value) = v.get(name) {
            *field = value.as_f64().ok_or_else(|| format!("Invalid {name}"))?;
        }
    }
    for (name, field) in [
        ("keyframe_interval", &mut s.interval),
        ("max_distance", &mut s.max_distance),
        ("search_radius", &mut s.search_radius),
        ("window_radius", &mut s.window_radius),
        ("refinements", &mut s.refinements),
        ("workers", &mut s.workers),
    ] {
        if let Some(value) = v.get(name) {
            *field = index(value).map_err(|e| format!("{name}: {e}"))?;
        }
    }
    s.propagation = match v["propagation"].as_str().unwrap_or("bidirectional") {
        "bidirectional" => Propagation::Bidirectional,
        "forward" => Propagation::Forward,
        "backward" => Propagation::Backward,
        "none" => Propagation::None,
        _ => return Err("Unknown propagation direction".into()),
    };
    for key in ["keyframes", "cuts"] {
        for row in v[key].as_array().into_iter().flatten() {
            let i = index(row.get("frame").unwrap_or(row))?;
            let duplicate = if key == "cuts" {
                !s.cuts.insert(i)
            } else {
                let edit = correction(row, s.correction).map_err(|e| {
                    format!("Keyframe {i}: {e}. Supply all four region coordinates together.")
                })?;
                s.keyframes.insert(i, edit).is_some()
            };
            if duplicate {
                return Err(format!("Duplicate frame {i} in {key}"));
            }
        }
    }
    s.validate()?;
    Ok(s)
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn stopped(cancel: &AtomicBool) -> bool {
    cancel.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested()
}

fn check_cancel(cancel: &AtomicBool) -> R<()> {
    if stopped(cancel) {
        Err("Keyframe restoration cancelled".into())
    } else {
        Ok(())
    }
}

// Use independently decodable, lossless samples. Unmodified regions keep
// their source YUV values, including headroom outside the RGB display gamut.
enum Encoder {
    Avc(Box<RealH264Encoder>, ComputeTopology),
    Hevc(Box<HevcPrecisionIntraEncoder>),
    Rgba,
    Planar,
}

impl Encoder {
    fn new(h: &PrecisionHeader, workers: usize) -> R<(Self, scope_movie::IntraFormat)> {
        let (w, height) = (h.width, h.height);
        let mut entry = scope_movie::IntraFormat {
            dimensions: (w as u32, height as u32, 24),
            codec: *b"b64a",
            config: None,
            color: None,
            extensions: Vec::new(),
        };
        let encoder = if h.has_alpha || !h.is_native_yuv {
            entry.dimensions.2 = 32;
            Self::Rgba
        } else if h.bit_depth == 16 {
            entry.codec = footage::yuv16_fourcc(h.chroma);
            Self::Planar
        } else if h.bit_depth == 8
            && h.chroma == ChromaSubsampling::Yuv420
            && w >= 16
            && height >= 16
        {
            let mut config = H264EncoderConfig::new_rational(w, height, h.fps.0, h.fps.1, 0);
            config.rate_control = RateControlMode::Lossless;
            config.color_primaries = h.color.primaries.try_into().ok();
            config.transfer_characteristics = h.color.transfer_characteristics.try_into().ok();
            config.matrix_coefficients = h.color.matrix_coefficients.try_into().ok();
            config.full_range = h.color.full_range;
            let codec = RealH264Encoder::with_config(config);
            entry.codec = *b"avc1";
            entry.config = Some((*b"avcC", codec.avcc_record()));
            let mut topology = crate::media_pipeline::active_topology(
                crate::overrides::accelerators_enabled(),
            );
            if workers > 0 {
                topology.default_workers = workers;
            }
            Self::Avc(Box::new(codec), topology)
        } else {
            let codec =
                HevcPrecisionIntraEncoder::new(w, height, h.fps, h.bit_depth, h.chroma, h.color)?;
            entry.codec = *b"hvc1";
            entry.config = Some((*b"hvcC", codec.hvcc()));
            Self::Hevc(Box::new(codec))
        };
        Ok((encoder, entry))
    }

    fn encode(
        &mut self,
        source: Option<YuvPicture>,
        original: &Picture,
        result: &Picture,
        pts: u64,
    ) -> R<Vec<u8>> {
        if matches!(self, Self::Rgba) {
            return Ok(footage::pack_b64a(result));
        }
        let source = source.ok_or("The source pixel format changed")?;
        let yuv = if original == result {
            source
        } else {
            let convert = |picture| {
                YuvPicture::from_picture(
                    picture,
                    source.bit_depth(),
                    source.chroma(),
                    source.color(),
                )
            };
            let a = convert(original);
            let b = convert(result);
            let adjust = |src: &[u16], before: &[u16], after: &[u16]| {
                src.iter()
                    .zip(before)
                    .zip(after)
                    .map(|((&v, &a), &b)| {
                        (i32::from(v) + i32::from(b) - i32::from(a))
                            .clamp(0, i32::from(source.max_sample())) as u16
                    })
                    .collect()
            };
            YuvPicture::new(
                source.width(),
                source.height(),
                source.bit_depth(),
                source.chroma(),
                source.color(),
                adjust(source.y(), a.y(), b.y()),
                adjust(source.cb(), a.cb(), b.cb()),
                adjust(source.cr(), a.cr(), b.cr()),
                None,
            )
            .map_err(|e| e.to_string())?
        };
        match self {
            Self::Avc(codec, topology) => {
                let (y, u, v) = yuv.to_yuv420p8();
                let (sample, _) = codec.try_encode_yuv420p(topology, &y, &u, &v, pts, true)?;
                if !sample.keyframe {
                    return Err("The video encoder produced a dependent picture".into());
                }
                let data = h264::strip_non_playback_sei(&sample.avcc_sample);
                h264::verify_avcc_sample_clean(&data)?;
                Ok(data)
            }
            Self::Hevc(codec) => codec.encode_idr_hvcc(&yuv),
            Self::Planar => Ok(footage::pack_yuv16(&yuv)?.1),
            Self::Rgba => unreachable!(),
        }
    }
}

fn pictures(
    reader: &mut PrecisionVideoReader,
    codec: &mut Encoder,
    settings: &Settings,
    cancel: &AtomicBool,
    progress: Option<&Progress>,
    work: &mut File,
    convolution: Option<&keyframe_restoration::MotionConvolution<'_>>,
    write: &mut dyn FnMut(&[u8]) -> R<()>,
) -> R<Report> {
    let h = reader.header().clone();
    let planes = RefCell::new(None);
    keyframe_restoration::restore_with_convolution(
        (h.width, h.height),
        h.frame_count,
        settings,
        cancel,
        work,
        convolution,
        |i| {
            check_cancel(cancel)?;
            match reader.load_frame(i)? {
                PrecisionFrame::Yuv(yuv) => {
                    let rgb = yuv.to_picture16();
                    planes.replace(Some(yuv));
                    Ok(rgb)
                }
                PrecisionFrame::Rgb16(pic) => {
                    planes.take();
                    Ok(pic)
                }
            }
        },
        |i, original, result| {
            check_cancel(cancel)?;
            let pts = h
                .presentation_ns()
                .and_then(|times| times.get(i))
                .map(|ns| ns / 1000)
                .unwrap_or_else(|| {
                    (i as u128 * 1_000_000 * u128::from(h.fps.1) / u128::from(h.fps.0)) as u64
                });
            let bytes = codec.encode(planes.take(), original, result, pts)?;
            write(&bytes)?;
            if let Some(p) = progress {
                p.completed.store(i + 1, Ordering::Relaxed);
            }
            Ok(())
        },
    )
}

fn timeline(movie: &mut Mp4Writer, h: &PrecisionHeader) -> R<()> {
    if let Some(times) = h.presentation_ns() {
        if times.len() != h.frame_count + 1 {
            return Err("Missing video timestamps".into());
        }
        let mut tick = 1_000_000_000u64;
        let mut intervals = Vec::with_capacity(h.frame_count);
        for pair in times.windows(2) {
            let mut n = pair[1]
                .checked_sub(pair[0])
                .filter(|&v| v != 0)
                .ok_or("Invalid video timestamp")?;
            intervals.push(n);
            while n > 0 {
                (tick, n) = (n, tick % n);
            }
        }
        let durations = intervals
            .into_iter()
            .map(|v| {
                u32::try_from(v / tick).map_err(|_| "Video duration exceeds the container clock")
            })
            .collect::<Result<Vec<_>, _>>()?;
        movie.set_picture_rate((1_000_000_000 / tick) as u32, durations[0])?;
        movie.set_video_durations(&durations)
    } else {
        movie.set_picture_rate(h.fps.0, h.fps.1)
    }
}

pub(crate) fn operation(
    input: &Value,
    cancel: &AtomicBool,
    progress: Option<&Progress>,
) -> R<Value> {
    check_cancel(cancel)?;
    let s = settings(input)?;
    let accelerator_choice = input
        .get("accelerator")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let motion_accelerator = crate::sound::KeyframeMotionConvolver::new(accelerator_choice)?;
    let convolution = |pixels: &[f32], width, height, kernel: &[f32; 9]| {
        motion_accelerator.convolve(pixels, width, height, kernel)
    };
    let cache_frames = input
        .get("read_cache_frames")
        .map(index)
        .transpose()?
        .unwrap_or(2);
    let source = operation_path(input, "source")?.ok_or("Choose a source video")?;
    let output = operation_path(input, "output")?.ok_or("Choose an output movie")?;
    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    let quicktime = match output
        .extension()
        .and_then(|v| v.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp4" | "m4v") => false,
        Some("mov") => true,
        _ => return Err("Choose an MP4 or MOV output".into()),
    };
    if output.components().any(|p| p == Component::ParentDir) {
        return Err("Parent traversal in output path".into());
    }
    if !source.is_file() {
        return Err(format!("Source movie not found: {}", source.display()));
    }
    if source == output || disc_os_ffi::fs::same_file_identity(&source, &output) {
        return Err("Choose an output different from the source".into());
    }
    if let Ok(metadata) = fs::symlink_metadata(&output) {
        if !metadata.is_file() || !overwrite {
            return Err(
                "Output exists. Choose another path or allow replacement of a regular file".into(),
            );
        }
    }
    let format = scope_container(&source)?;
    let iso = matches!(format, "mp4" | "mov");
    let yolo = shared_mode().is_yolo();
    let _index = if iso {
        Some(scope_movie::index_budget(&source)?)
    } else {
        None
    };
    let probe = footage::probe_precision_header(&source)?;
    let pixels = (probe.width as u64)
        .checked_mul(probe.height as u64)
        .ok_or("Frame size overflow")?;
    // Live decode cache, original and corrected RGB, two motion pyramids,
    // both flows, forward and reverse fields, parallel stripes and encoding.
    let working = pixels
        .checked_mul(256)
        .ok_or("Restoration workspace overflow")?;
    // The base workspace includes the two frames needed for a motion pair.
    let additional_cache = pixels
        .saturating_mul(8)
        .saturating_mul(cache_frames.min(probe.frame_count).saturating_sub(2) as u64);
    let retained = if probe.supports_streaming {
        0
    } else {
        pixels
            .saturating_mul(16)
            .saturating_mul(probe.frame_count as u64)
            .saturating_add(fs::metadata(&source).map_err(|e| e.to_string())?.len())
    };
    let audio = if iso {
        0
    } else {
        probe.estimated_audio_bytes.saturating_mul(2)
    };
    let _lease = BudgetLease::reserve(
        "keyframe_restoration",
        working
            .saturating_add(additional_cache)
            .saturating_add(retained)
            .saturating_add(audio)
            .saturating_add((probe.frame_count as u64).saturating_mul(128)),
        yolo,
    )?;
    let mut reader = PrecisionVideoReader::open(&source, cache_frames)?;
    let h = reader.header().clone();
    if h.width == 0
        || h.height == 0
        || h.width > u16::MAX as usize
        || h.height > u16::MAX as usize
        || h.frame_count == 0
        || h.fps.0 == 0
        || h.fps.1 == 0
        || (probe.width, probe.height) != (h.width, h.height)
    {
        return Err("Invalid movie dimensions, frame count or clock".into());
    }
    if let Some(p) = progress {
        p.total.store(h.frame_count, Ordering::Relaxed);
    }
    let (mut encoder, entry) = Encoder::new(&h, s.workers)?;
    let codec = String::from_utf8_lossy(&entry.codec).into_owned();
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let (stage, file) =
        mp4::open_unique_scratch_file(&output, if quicktime { "mov" } else { "mp4" })?;
    let stage = Scratch(stage);
    let mut file = file;
    let (path, work) = mp4::open_unique_scratch_file(&output, "flow")?;
    let _scratch = Scratch(path);
    let mut work = work;
    let cancelled = || stopped(cancel);
    let report = if iso {
        let mut measured = None;
        scope_movie::rewrite_iso(
            &source,
            &mut file,
            quicktime,
            &cancelled,
            |_, out, count| {
                if count != h.frame_count {
                    return Err("Source picture tables disagree".into());
                }
                let mut sizes = Vec::with_capacity(count);
                measured = Some(pictures(
                    &mut reader,
                    &mut encoder,
                    &s,
                    cancel,
                    progress,
                    &mut work,
                    Some(&convolution),
                    &mut |bytes| {
                        sizes.push(
                            u32::try_from(bytes.len()).map_err(|_| "Video sample exceeds 4 GiB")?,
                        );
                        out.write_all(bytes).map_err(|e| e.to_string())
                    },
                )?);
                Ok((entry, sizes))
            },
        )?;
        measured.ok_or("The source contained no video")?
    } else {
        let mut movie = Mp4Writer::create_with_file(
            &stage.0,
            file.try_clone().map_err(|e| e.to_string())?,
            h.width as u32,
            h.height as u32,
            h264::rounded_fps(h.fps.0, h.fps.1),
            &Default::default(),
            &[],
        )?;
        movie.set_yolo(yolo)?;
        movie.set_brand(if quicktime {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        let (config_tag, config_record) = entry.config.unwrap_or_default();
        movie.set_video_codec(entry.codec, config_tag, config_record);
        movie.set_video_sample_depth(entry.dimensions.2);
        movie.set_color_info(
            h.color.primaries,
            h.color.transfer_characteristics,
            h.color.matrix_coefficients,
            h.color.full_range,
        );
        let report = pictures(
            &mut reader,
            &mut encoder,
            &s,
            cancel,
            progress,
            &mut work,
            Some(&convolution),
            &mut |data| movie.write_video_sample(data, true),
        )?;
        timeline(&mut movie, &h)?;
        if format == "mkv" {
            scope_movie::matroska_sound(&mut movie, &source, &cancelled)?;
        } else if h.audio_tracks > 0 {
            scope_movie::write_sound(&mut movie, &reader.read_audio_tracks()?, &cancelled)?;
        }
        check_cancel(cancel)?;
        movie.finish()?;
        report
    };
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    check_cancel(cancel)?;
    let tracks = mp4::read_tracks_budgeted(&stage.0, yolo)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing restored video track")?;
    let audio_tracks = tracks.iter().filter(|t| t.is_audio()).count();
    if video.sizes.len() != h.frame_count
        || video.sizes.contains(&0)
        || (video.width as usize, video.height as usize) != (h.width, h.height)
        || audio_tracks != h.audio_tracks
    {
        return Err("Exported video or audio layout differs from the source".into());
    }
    let response = json!({"operation":"keyframe_restoration","source":source,"output":output,
        "width":h.width,"height":h.height,"frames":h.frame_count,"audio_tracks":audio_tracks,
        "timescale":video.timescale,"duration_ticks":video.duration_ticks,"codec":codec,
        "scene_count":report.cuts.len()+1,"cuts":report.cuts,"keyframes":report.keyframes,
        "propagated_frames":report.propagated_frames,"changed_pixels":report.changed_pixels,
        "flow_pairs":report.flow_pairs,"workers_requested":s.workers,"workers":report.workers,
        "workers_used":report.workers_used,"compute":motion_accelerator.receipt(),"settings":input});
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(&stage.0, &output)
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, &output)
    }
    .map_err(|e| format!("Could not publish the restored movie: {e}"))?;
    Ok(response)
}
