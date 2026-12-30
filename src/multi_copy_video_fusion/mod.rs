//! Restoration on the reference copy's presentation clock.
//! Keep only compact descriptors across the first pass. The second pass
//! reads matched pictures on demand and streams one fused picture at a time.

mod alignment;
mod fusion;
mod media;

use crate::footage::{probe_precision_header, PrecisionHeader, PrecisionVideoReader};
use crate::memory_budget::{host_cpu_cores, shared_mode, BudgetLease};
use alignment::{Descriptor, Shift};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

type R<T> = Result<T, String>;

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    done: AtomicUsize,
    total: AtomicUsize,
}

impl Progress {
    pub fn status(&self) -> String {
        if self.cancel.load(Ordering::Acquire) {
            return "Cancelling fusion…".into();
        }
        let total = self.total.load(Ordering::Relaxed);
        let done = self.done.load(Ordering::Relaxed);
        if total == 0 {
            "Reading copies…".into()
        } else if done == total {
            "Finishing movie…".into()
        } else {
            format!("Aligning and fusing   ·   {done} of {total} frames")
        }
    }
}

struct Job<'a> {
    stop: &'a AtomicBool,
    progress: Option<&'a Progress>,
}

impl Job<'_> {
    fn check(&self) -> R<()> {
        if self.stop.load(Ordering::Acquire) {
            Err("Video fusion cancelled".into())
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Weighted,
    Median,
    Best,
    Repair,
}

struct Settings {
    reference: usize,
    temporal_radius: usize,
    spatial_radius: usize,
    local_radius: usize,
    tile_size: usize,
    sample_step: usize,
    grid_size: usize,
    drift_penalty: f64,
    subpixel: bool,
    mode: Mode,
    damage_threshold: f64,
    clip_margin: f64,
    max_error: f64,
    quality_power: f64,
    strength: f64,
    workers: usize,
}

impl Settings {
    // Built-in values live in the registry. Saved defaults and explicit
    // request fields are layered over them by the operation dispatcher.
    fn read(input: &Value) -> R<Self> {
        let count = |key: &str| {
            input[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("{key} must be a nonnegative integer"))
        };
        let positive = |key: &str| match count(key)? {
            0 => Err(format!("{key} must be positive")),
            value => Ok(value),
        };
        let number = |key: &str| {
            input[key]
                .as_f64()
                .filter(|n| n.is_finite() && *n >= 0.)
                .ok_or_else(|| format!("{key} must be a finite nonnegative number"))
        };
        let fraction = |key: &str| {
            let n = number(key)?;
            if n > 1. {
                return Err(format!("{key} must be between 0 and 1"));
            }
            Ok(n)
        };
        let workers = count("workers")?;
        let clip_margin = fraction("clip_margin")?;
        if clip_margin >= 0.5 {
            return Err("clip_margin must be less than 0.5".into());
        }
        let damage_threshold = fraction("damage_threshold")?;
        if damage_threshold == 0. {
            return Err("damage_threshold must be positive".into());
        }
        Ok(Self {
            reference: positive("reference")? - 1,
            temporal_radius: count("temporal_radius")?,
            spatial_radius: count("spatial_radius")?,
            local_radius: count("local_radius")?,
            tile_size: positive("tile_size")?,
            sample_step: positive("sample_step")?,
            grid_size: positive("grid_size")?,
            drift_penalty: fraction("drift_penalty")?,
            subpixel: match input["precision"].as_str() {
                Some("pixel") => false,
                Some("subpixel") => true,
                _ => return Err("Choose pixel or subpixel precision".into()),
            },
            mode: match input["mode"].as_str() {
                Some("weighted") => Mode::Weighted,
                Some("median") => Mode::Median,
                Some("best") => Mode::Best,
                Some("repair") => Mode::Repair,
                _ => return Err("Unknown fusion mode".into()),
            },
            damage_threshold,
            clip_margin,
            max_error: fraction("max_error")?,
            quality_power: number("quality_power")?,
            strength: fraction("strength")?,
            workers: if workers == 0 {
                host_cpu_cores()
            } else {
                workers
            },
        })
    }
}

pub(crate) fn validate_defaults(input: &Value) -> R<()> {
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "multi_copy_video_fusion")
        .ok_or("Missing fusion defaults")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (key, value) in input.as_object().ok_or("Expected fusion settings")? {
        if merged.get(key).is_none() {
            return Err(format!("Cannot save {key} as a fusion default"));
        }
        merged[key] = value.clone();
    }
    Settings::read(&merged).map(|_| ())
}

struct CopySpec {
    path: PathBuf,
    offset: i64,
    shift: Shift,
    weight: f64,
}

fn copies(input: &Value, reference: usize) -> R<Vec<CopySpec>> {
    let list = input["copies"].as_array().ok_or("Provide a copies array")?;
    if list.len() < 2 {
        return Err("Provide at least two video copies".into());
    }
    if reference >= list.len() {
        return Err("Reference copy number exceeds the copy count".into());
    }
    list.iter()
        .enumerate()
        .map(|(i, v)| {
            let path = v
                .as_str()
                .or_else(|| v["path"].as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Copy {} needs a path", i + 1))?;
            let shift = Shift {
                x: v["shift_x"].as_f64().unwrap_or(0.),
                y: v["shift_y"].as_f64().unwrap_or(0.),
            };
            let weight = v["weight"].as_f64().unwrap_or(1.);
            let offset = match v.get("offset_frames") {
                Some(n) => n
                    .as_i64()
                    .ok_or("offset_frames must be a signed frame count")?,
                None => 0,
            };
            if !weight.is_finite() || weight <= 0. {
                return Err(format!("Copy {} needs a positive weight", i + 1));
            }
            if i == reference && (offset != 0 || shift != Shift::default()) {
                return Err("Offsets apply only to non-reference copies".into());
            }
            Ok(CopySpec {
                path: path.into(),
                offset,
                shift,
                weight,
            })
        })
        .collect()
}

struct Input {
    spec: CopySpec,
    reader: PrecisionVideoReader,
    descriptors: Vec<Descriptor>,
    frames: Vec<Option<usize>>,
    stats: Summary,
    _memory: BudgetLease,
}

fn estimate(
    h: &PrecisionHeader,
    grid: usize,
    reference: &PrecisionHeader,
    workers: usize,
    copies: usize,
) -> R<u64> {
    let area = h.width as u128 * h.height as u128;
    let ref_area = reference.width as u128 * reference.height as u128;
    // Reader cache and decoder scratch, full-depth working pictures,
    // alignment descriptors, tables, output planes and worker-local votes.
    let resident = if h.supports_streaming {
        0
    } else {
        area * h.frame_count as u128 * 16 + h.estimated_audio_bytes as u128 * 2
    };
    let cells = grid.min(h.width) as u128 * grid.min(h.height) as u128;
    let bytes = resident
        + area * 64
        + ref_area * 64
        + (cells * 4 + 256) * h.frame_count as u128
        + 16 * reference.frame_count as u128
        + workers as u128 * (copies as u128 * 128 + 4096);
    u64::try_from(bytes).map_err(|_| "Fusion working set is too large".into())
}

impl Input {
    fn open(
        spec: CopySpec,
        h: &PrecisionHeader,
        reference: &PrecisionHeader,
        count: usize,
        s: &Settings,
    ) -> R<Self> {
        let yolo = shared_mode().is_yolo();
        let mut memory = BudgetLease::reserve(
            "video fusion",
            estimate(h, s.grid_size, reference, s.workers, count)?,
            yolo,
        )?;
        // Two pictures suffice for monotone access, including repeats.
        let reader = PrecisionVideoReader::open(&spec.path, 2)?;
        let actual = reader.header();
        let bytes = estimate(actual, s.grid_size, reference, s.workers, count)?
            .checked_add(reader.decode_group_bytes()?)
            .ok_or("Decode group too large")?;
        memory.resize("video fusion", bytes, yolo)?;
        if actual.width == 0
            || actual.height == 0
            || actual.frame_count == 0
            || actual.fps.0 == 0
            || actual.fps.1 == 0
        {
            return Err("No timed pictures in this copy".into());
        }
        Ok(Self {
            spec,
            reader,
            descriptors: Vec::new(),
            frames: Vec::new(),
            stats: Summary::default(),
            _memory: memory,
        })
    }
}

#[derive(Default)]
struct Summary {
    matched: usize,
    used: usize,
    quality: f64,
    weight: f64,
    error: f64,
    dx: f64,
    dy: f64,
    last: Option<Shift>,
    supplied: u64,
}

impl Input {
    fn summary(&self, index: usize) -> Value {
        let stats = &self.stats;
        let divisor = stats.matched.max(1) as f64;
        let accepted = stats.used.max(1) as f64;
        let offset = |(i, j): (usize, &Option<usize>)| j.map(|v| v as i64 - i as i64);
        json!({
            "copy": index+1, "frames": self.reader.header().frame_count,
            "first_offset": self.frames.iter().enumerate().find_map(offset),
            "last_offset": self.frames.iter().enumerate().rev().find_map(offset),
            "matched":stats.matched, "accepted":stats.used,
            "mean_quality": stats.quality/divisor, "mean_weight": stats.weight/divisor,
            "mean_error":stats.error/accepted, "mean_shift_x":stats.dx/accepted,
            "mean_shift_y":stats.dy/accepted, "contributing_pixels":stats.supplied
        })
    }
}

pub(crate) fn operation(input: &Value, stop: &AtomicBool, progress: Option<&Progress>) -> R<Value> {
    let job = Job { stop, progress };
    job.check()?;
    let s = Settings::read(input)?;
    let specs = copies(input, s.reference)?;
    let output = match input["action"].as_str().unwrap_or("fuse") {
        "analyze" if input.get("output").is_some() => return Err("Omit output for analysis".into()),
        "analyze" => None,
        "fuse" => Some(media::destination(
            input["output"]
                .as_str()
                .ok_or("Provide an output movie path")?,
        )?),
        _ => return Err("Choose analyze or fuse".into()),
    };
    let headers = specs
        .iter()
        .enumerate()
        .map(|(i, c)| {
            job.check()?;
            if !c.path.is_file() {
                return Err(format!(
                    "Copy {} is missing or is not a file: {}",
                    i + 1,
                    c.path.display()
                ));
            }
            probe_precision_header(&c.path)
                .map_err(|e| format!("Copy {} ({}): {e}", i + 1, c.path.display()))
        })
        .collect::<R<Vec<_>>>()?;
    let mut inputs = specs
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            Input::open(c, &headers[i], &headers[s.reference], headers.len(), &s)
                .map_err(|e| format!("Copy {}: {e}", i + 1))
        })
        .collect::<R<Vec<_>>>()?;
    let reference = inputs[s.reference].reader.header().clone();
    let format = media::Format::new(&reference);
    alignment::plan(&mut inputs, &s, &job)?;
    if !inputs
        .iter()
        .enumerate()
        .any(|(i, input)| i != s.reference && input.frames.iter().any(Option::is_some))
    {
        return Err("No overlapping times in the supplied copies".into());
    }
    fusion::initial_shifts(&mut inputs, &format, &s, &job)?;
    if let Some(p) = job.progress {
        p.total.store(reference.frame_count, Ordering::Relaxed);
    }
    let mut repaired = 0u64;
    let mut changed = 0u64;
    let mut supported = 0usize;
    let source_path = inputs[s.reference].spec.path.clone();
    let mut render = |frame: usize| -> R<Vec<fusion::Pixel>> {
        job.check()?;
        let result = fusion::render(&mut inputs, &format, frame, &s, &job)?;
        repaired += result.repaired;
        changed += result.changed;
        supported += usize::from(result.supported);
        if let Some(p) = job.progress {
            p.done.store(frame + 1, Ordering::Relaxed);
        }
        Ok(result.pixels)
    };
    let mut codec = None;
    let mut staged = None;
    if let Some(path) = &output {
        let mut movie = media::Movie::new(path, &format, &reference, &source_path)?;
        for i in 0..reference.frame_count {
            let pixels = render(i)?;
            movie.write(&format, pixels)?;
        }
        codec = Some(movie.codec());
        staged = Some(movie.finish(&mut inputs[s.reference], &job)?);
    } else {
        for i in 0..reference.frame_count {
            render(i)?;
        }
    }
    if supported == 0 {
        return Err("No overlapping, aligned pictures in the supplied copies".into());
    }
    let summaries: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, c)| c.summary(i))
        .collect();
    let result = json!({
        "operation":"multi_copy_video_fusion", "action":if output.is_some(){"fuse"}else{"analyze"},
        "reference":s.reference+1, "frames":reference.frame_count,
        "width":reference.width,"height":reference.height,"fps":reference.fps,
        "audio_tracks":reference.audio_tracks,"mode":input["mode"],"workers":s.workers,
        "supported_frames":supported, "repaired_pixels":repaired, "changed_pixels":changed,
        "copies":summaries,"codec":codec,"output":output
    });
    job.check()?;
    if let (Some(movie), Some(path)) = (staged, output) {
        movie.publish(&path)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    use std::fs;

    #[test]
    fn cancellation_after_staging_discards_partial_movie() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("fusion-cancel");
        let a = dir.path.join("main.m2v");
        let b = dir.path.join("other.m2v");
        let output = dir.path.join("result.mov");
        let film = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 128,
            height: 96,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 12,
            telecined: false,
            letterboxed: false,
            luma_level: 140,
        });
        fs::write(&a, &film).unwrap();
        fs::write(&b, &film).unwrap();
        let request = json!({"copies":[a,b],"output":output,"workers":2}).to_string();
        let p = Progress::default();
        let result = std::thread::scope(|scope| {
            let job = scope.spawn(|| crate::engine_cli::gui_video_fusion(&request, &p));
            while p.done.load(Ordering::Relaxed) == 0 && !job.is_finished() {
                std::thread::yield_now();
            }
            p.cancel.store(true, Ordering::Release);
            job.join().unwrap()
        });
        assert!(result.unwrap_err().contains("cancelled"));
        assert!(p.done.load(Ordering::Relaxed) > 0);
        assert!(!output.exists());
        assert_eq!(fs::read(&a).unwrap(), film);
        assert_eq!(fs::read(&b).unwrap(), film);
        assert!(fs::read_dir(&dir.path).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains("fusion")));
    }
}
