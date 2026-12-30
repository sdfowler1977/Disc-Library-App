//! The recorder and the timed desktop movie reader share one framing,
//! compositing and publication path. A replay never opens a desktop device.
mod desktop;
mod motion;
mod movie;
mod pixels;

use crate::footage::PrecisionVideoReader;
use crate::media_pipeline::{active_topology, mp4, types::MemoryPolicy};
use crate::memory_budget::BudgetLease;
use disc_os_ffi::capture_devices::CaptureRect as Rect;
use motion::{Follow, Track};
use movie::Movie;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

type R<T> = Result<T, String>;
const NAME: &str = "cursor_follow_capture";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    action: Option<String>,
    source: Option<PathBuf>,
    pointer_track: Option<PathBuf>,
    output: Option<PathBuf>,
    #[serde(default)]
    overwrite: bool,
    width: u32,
    height: u32,
    smoothing_ms: f64,
    cursor: bool,
    cursor_size: u32,
    halo: bool,
    halo_color: String,
    halo_radius: u32,
    halo_opacity: f64,
    click_highlights: bool,
    click_color: String,
    middle_color: String,
    right_color: String,
    click_radius: u32,
    click_thickness: u32,
    click_opacity: f64,
    click_ms: u64,
    fps: u32,
    duration_ms: u64,
    poll_ms: u64,
    desktop_audio: bool,
    audio_device: Option<String>,
    audio_bitrate_kbps: u32,
    codec: String,
    bitrate_kbps: u32,
    workers: usize,
}

impl Options {
    fn parse(input: &Value) -> R<Self> {
        let s: Self = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
        for (key, value) in [
            ("halo_color", &s.halo_color),
            ("click_color", &s.click_color),
            ("middle_color", &s.middle_color),
            ("right_color", &s.right_color),
        ] {
            pixels::color(value).map_err(|e| format!("{key} {e}"))?;
        }
        if s.codec == "png" && s.bitrate_kbps != 0 {
            return Err("Lossless PNG requires bitrate_kbps 0".into());
        }
        if s.audio_device
            .as_deref()
            .is_some_and(|id| id.trim().is_empty())
        {
            return Err("Choose an audio device or omit audio_device".into());
        }
        Ok(s)
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let raw = crate::settings_registry::OPERATIONS
        .iter()
        .find(|v| v.0 == NAME)
        .ok_or("Unknown capture settings")?
        .2;
    let mut base: Map<String, Value> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    for (key, value) in values {
        if !base.contains_key(key) && key != "audio_device" {
            return Err(format!("Provide {key} with the capture request"));
        }
        base.insert(key.clone(), value.clone());
    }
    Options::parse(&Value::Object(base)).map(|_| ())
}

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    pub finish: AtomicBool,
    pub frames: AtomicU64,
}

struct Job<'a> {
    options: &'a Options,
    cancel: Option<&'a AtomicBool>,
    progress: Option<&'a Progress>,
    topology: crate::media_pipeline::compute::ComputeTopology,
    workers: usize,
}

impl Job<'_> {
    fn check(&self) -> R<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Acquire))
            || disc_os_ffi::fs::shutdown_requested()
        {
            return Err("Cursor follow capture cancelled".into());
        }
        Ok(())
    }

    fn yolo(&self) -> bool {
        self.topology.memory.policy == MemoryPolicy::Yolo
    }

    fn reserve(&self, bytes: u64) -> R<BudgetLease> {
        BudgetLease::reserve(NAME, bytes, self.yolo())
    }
}

/// The only operation on the final name is an atomic move of the closed,
/// verified file. On any earlier exit Drop removes our private staging file.
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn path<'a>(value: Option<&'a Path>, key: &str) -> R<&'a Path> {
    value
        .filter(|p| !p.as_os_str().to_string_lossy().trim().is_empty())
        .ok_or_else(|| format!("Provide a {key} path"))
}

pub(crate) fn operation(
    input: &Value,
    cancel: Option<&AtomicBool>,
    progress: Option<&Progress>,
) -> R<Value> {
    let options = Options::parse(input)?;
    let action = options.action.as_deref().unwrap_or(
        if options.source.is_some() || options.pointer_track.is_some() {
            "replay"
        } else {
            "record"
        },
    );
    if action == "displays" {
        return desktop::displays();
    }
    if action == "record" && (options.source.is_some() || options.pointer_track.is_some()) {
        return Err("Use replay for a source movie and pointer_track".into());
    }
    let mut topology = active_topology(false);
    let workers = if options.workers == 0 {
        topology.cpu_cores
    } else {
        options.workers
    };
    topology.default_workers = workers;
    let job = Job {
        options: &options,
        cancel,
        progress,
        topology,
        workers,
    };
    job.check()?;
    let output = path(options.output.as_deref(), "output")?;
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(ext.as_str(), "mp4" | "mov") {
        return Err("Choose an MP4 or MOV output".into());
    }
    if let Ok(meta) = fs::symlink_metadata(output) {
        if !meta.is_file() || !options.overwrite {
            return Err(
                "Output exists. Choose a new file or enable overwrite for a regular file".into(),
            );
        }
        for input in [&options.source, &options.pointer_track]
            .into_iter()
            .flatten()
        {
            if disc_os_ffi::fs::same_file_identity(input, output) {
                return Err("Output cannot replace a capture input".into());
            }
        }
    }
    // Original region, parallel strips, assembled planes, codec workspace
    // and compressed sample. Input movie surfaces are reserved separately.
    let _work = job.reserve(u64::from(options.width) * u64::from(options.height) * 64)?;
    let (part, file) = mp4::open_unique_scratch_file(output, &ext)?;
    let stage = Stage(part);
    let mut follow = Follow::default();
    let movie = match action {
        "replay" => replay(&job, &stage.0, file, &mut follow)?,
        "record" => desktop::record(&job, &stage.0, file, &mut follow)?,
        _ => return Err("Choose record, replay or displays".into()),
    };
    job.check()?;
    let mut report = movie.finish(&job, &stage.0)?;
    let region = |r: Rect| json!({"x":r.x,"y":r.y,"width":r.width,"height":r.height});
    report["operation"] = json!(NAME);
    report["action"] = json!(action);
    report["output"] = json!(output);
    report["workers"] = json!(workers);
    report["smoothing_ms"] = json!(options.smoothing_ms);
    report["moves"] = json!(follow.moves);
    report["display_switches"] = json!(follow.switches);
    report["padded_frames"] = json!(follow.padded);
    report["clicks"] = json!(follow.presses);
    report["first_region"] = json!(follow.first.map(region));
    report["last_region"] = json!(follow.last.map(region));
    job.check()?;
    if options.overwrite {
        fs::rename(&stage.0, output).map_err(|e| format!("Cannot publish recording: {e}"))?;
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&stage.0, output)
            .map_err(|e| format!("Cannot publish recording: {e}"))?;
    }
    Ok(report)
}

fn replay(job: &Job, part: &Path, file: File, follow: &mut Follow) -> R<Movie> {
    let options = job.options;
    let source = path(options.source.as_deref(), "source")?;
    let pointer = path(options.pointer_track.as_deref(), "pointer_track")?;
    let tracks = mp4::read_tracks_budgeted(source, job.yolo())
        .map_err(|e| format!("Cannot read source movie {}: {e}", source.display()))?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Source has no video")?;
    let _input = job.reserve(
        u64::from(video.width) * u64::from(video.height) * 64
            + (video.sizes.len() as u64).saturating_mul(128),
    )?;
    let clock = video.presentation_timeline()?;
    let mut stream = File::open(pointer).map_err(|e| format!("Cannot open pointer_track: {e}"))?;
    let meta = stream.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("pointer_track must be a regular JSON file".into());
    }
    let _track = job.reserve(meta.len().saturating_mul(6))?;
    let track: Track =
        serde_json::from_reader(&mut stream).map_err(|e| format!("Invalid pointer_track: {e}"))?;
    let (displays, origin) = track.layout(video.width, video.height)?;
    job.check()?;
    let mut reader = PrecisionVideoReader::open(source, 1)?;
    let header = reader.header();
    if header.frame_count != clock.samples.len()
        || video.timescale == 0
        || header.width != video.width as usize
        || header.height != video.height as usize
    {
        return Err("Source video geometry or timing does not match its sample table".into());
    }
    let mut movie = Movie::open(job, part, file, Some((source, video, header)))?;
    movie.copy_sound(job, source, &tracks)?;
    let mut samples = track.samples.into_iter().peekable();
    for (i, interval) in clock.samples.iter().enumerate() {
        job.check()?;
        let time_ms = interval.pts as f64 * 1000.0 / f64::from(video.timescale);
        while let Some(sample) = samples.next_if(|p| p.time_ms <= time_ms) {
            follow.sample(sample, options);
        }
        let rect = follow.frame(time_ms, &displays, options)?;
        let picture = reader.load_frame(i)?;
        movie.frame(
            job,
            pixels::Source::Movie(&picture, origin),
            rect,
            follow,
            time_ms,
        )?;
        movie.duration(interval.duration)?;
    }
    Ok(movie)
}

#[cfg(test)]
mod tests {
    use super::*;
    use motion::Sample;

    fn options() -> Options {
        let raw = crate::settings_registry::OPERATIONS
            .iter()
            .find(|r| r.0 == NAME)
            .unwrap()
            .2;
        let mut s = Options::parse(&serde_json::from_str(raw).unwrap()).unwrap();
        s.width = 80;
        s.height = 60;
        s
    }

    fn pointer(x: i32, y: i32, time_ms: f64, buttons: u8) -> Sample {
        Sample {
            x,
            y,
            time_ms,
            buttons,
        }
    }

    #[test]
    fn pointer_capture_centers_clamps_and_crosses_negative_origins() {
        let mut s = options();
        let displays = [
            Rect::new(-1920, -150, 1920, 1080),
            Rect::new(0, 0, 1280, 720),
            Rect::new(1280, 0, 48, 40),
        ];
        let mut f = Follow::default();
        f.sample(pointer(-960, 0, 0.0, 0), &s);
        assert_eq!(
            f.frame(0.0, &displays, &s).unwrap(),
            Rect::new(-1000, -30, 80, 60)
        );
        s.smoothing_ms = 0.0;
        for (x, y, left, top) in [(-1920, -150, -1920, -150), (-1, 929, -80, 870)] {
            f.sample(pointer(x, y, 1.0, 0), &s);
            assert_eq!(
                f.frame(1.0, &displays, &s).unwrap(),
                Rect::new(left, top, 80, 60)
            );
        }
        s.smoothing_ms = 10000.0;
        f.sample(pointer(400, 250, 2.0, 0), &s);
        assert_eq!(
            f.frame(2.0, &displays, &s).unwrap(),
            Rect::new(360, 220, 80, 60)
        );
        f.sample(pointer(1279, 719, 3.0, 0), &s);
        assert_eq!(
            f.frame(3.0, &displays, &s).unwrap(),
            Rect::new(1200, 660, 80, 60)
        );
        f.sample(pointer(1300, 36, 4.0, 0), &s);
        assert_eq!(f.frame(4.0, &displays, &s).unwrap(), displays[2]);
        assert_eq!((f.switches, f.padded), (2, 1));
    }

    #[test]
    fn pointer_capture_smoothing_depends_on_elapsed_time_and_keeps_fractional_motion() {
        let s = options();
        let screens = [Rect::new(0, 0, 1024, 768)];
        let run = |steps| {
            let mut f = Follow::default();
            f.sample(pointer(200, 150, 0.0, 0), &s);
            f.frame(0.0, &screens, &s).unwrap();
            f.sample(pointer(230, 170, 0.0, 0), &s);
            for i in 1..=steps {
                f.frame(
                    s.smoothing_ms * f64::from(i) / f64::from(steps),
                    &screens,
                    &s,
                )
                .unwrap();
            }
            f.last.unwrap()
        };
        assert_eq!(run(1), run(240));
        assert_eq!(run(1), Rect::new(179, 133, 80, 60));
    }

    #[test]
    fn pointer_capture_edges_are_not_retriggered_by_held_buttons_and_clicks_expire() {
        let mut s = options();
        let screens = [Rect::new(0, 0, 100, 100)];
        let mut f = Follow::default();
        for (ms, buttons) in [(0, 0), (1, 1), (2, 1), (3, 0), (4, 6), (5, 0)] {
            f.sample(pointer(ms, 32, ms.into(), buttons), &s);
        }
        assert_eq!(f.presses, 3);
        assert_eq!(f.clicks[0].press.x, 1);
        assert_eq!(f.clicks[2].button, 2);
        f.frame(1.0 + s.click_ms as f64, &screens, &s).unwrap();
        assert_eq!(f.clicks.len(), 2);
        f.frame(4.0 + s.click_ms as f64, &screens, &s).unwrap();
        assert!(f.clicks.is_empty());
        s.click_highlights = false;
        f.sample(pointer(5, 32, 500.0, 1), &s);
        assert!(f.clicks.is_empty());
    }

    #[test]
    fn pointer_capture_track_layout_is_bounded_and_time_ordered() {
        for bad in [
            json!({"samples":[]}),
            json!({"samples":[{"time_ms":0,"x":30,"y":-1}]}),
            json!({"samples":[{"time_ms":0,"x":30,"y":10,"buttons":8}]}),
            json!({"samples":[{"time_ms":0,"x":30,"y":10},{"time_ms":5,"x":4,"y":9},{"time_ms":3,"x":8,"y":8}]}),
            json!({"displays":[{"x":i32::MAX,"y":0,"width":64,"height":48}],"samples":[{"time_ms":0,"x":30,"y":10}]}),
            json!({"displays":[{"x":0,"y":0,"width":63,"height":48}],"samples":[{"time_ms":0,"x":30,"y":10}]}),
        ] {
            let track: Track = serde_json::from_value(bad).unwrap();
            assert!(track.layout(64, 48).is_err());
        }
    }

    #[test]
    fn pointer_capture_validates_settings_and_honors_cancellation_before_any_write() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("pointer-cancel");
        let output = data.path.join("old.mp4");
        fs::write(&output, b"old").unwrap();
        for bad in [
            r#"{"workers":-1}"#,
            r#"{"halo_opacity":1.1}"#,
            r#"{"fps":0}"#,
            r#"{"duration_ms":0}"#,
            r##"{"click_color":"#abcdff11"}"##,
            r#"{"pointer_track":"a.json"}"#,
            r#"{"overwrite":true}"#,
        ] {
            assert!(
                crate::engine_cli::validate_operation_defaults(NAME, bad).is_err(),
                "{bad}"
            );
        }
        crate::engine_cli::validate_operation_defaults(
            NAME,
            r#"{"workers":999,"click_radius":5000,"smoothing_ms":0.01}"#,
        )
        .unwrap();
        let args = json!({"action":"record","output":output,"overwrite":true});
        let error = crate::engine_cli::operation_cancellable(
            NAME,
            &args.to_string(),
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(fs::read(output).unwrap(), b"old");
    }
}
