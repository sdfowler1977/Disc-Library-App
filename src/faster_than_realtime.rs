//! Recording a source faster than it plays.
//!
//! A capture normally advances one source frame per frame interval of wall
//! time. The wall clock is then the authority for the recorded timestamp and
//! the recording lasts as long as the source plays. A capture that runs
//! faster keeps the source timeline as the authority instead: the picture
//! timestamp comes from the media timeline, the wall clock only decides how
//! fast the source is consumed, and the finished file carries the duration
//! and the timestamps of the source rather than the length of the recording
//! session.
//!
//! The pace is a rate, not a ceiling, so no upper bound applies to it. The
//! rate the hardware actually reached is measured by the recording and
//! reported with it, so a run that could not keep up says so instead of
//! claiming the requested pace.
//!
//! The live studio capture keeps the wall clock as its authority, because a
//! live session records the length of the session. The pace here belongs to
//! the recording of a source, whose finished file carries the length of the
//! source and not the length of the session that recorded it.

use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The pace of a recording relative to real time.
///
/// The multiplier is a rate: `1.0` consumes the source as it plays, a value
/// above one consumes it faster and a value below one consumes it slower.
/// The rate is finite and above zero, because a rate of zero would never
/// finish and a rate that is not a number names no pace at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeedMultiplier {
    value: f64,
}

impl SpeedMultiplier {
    /// The pace of a recording that consumes its source as it plays.
    pub const REALTIME: f64 = 1.0;

    /// The pace that consumes the source `value` times as fast as it plays.
    pub fn new(value: f64) -> Result<Self, String> {
        if !value.is_finite() || value <= 0.0 {
            return Err(format!(
                "The speed multiplier must be a number above zero, not {value}"
            ));
        }
        Ok(Self { value })
    }

    /// The pace as a plain number.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Whether the pace consumes the source as it plays.
    pub fn is_realtime(&self) -> bool {
        (self.value - Self::REALTIME).abs() < f64::EPSILON
    }

    /// Whether the pace consumes the source faster than it plays.
    pub fn is_faster_than_realtime(&self) -> bool {
        self.value > Self::REALTIME
    }
}

/// The timing authority of a recording.
///
/// The media timeline advances one frame per captured frame, so the recorded
/// timestamp follows the source. The wall clock sets the pace only: the
/// recorder may spend a fraction of the frame interval on each frame, and
/// the pace is what decides how fast the source is consumed.
#[derive(Clone, Copy, Debug)]
pub struct CapturePace {
    multiplier: SpeedMultiplier,
    frame_duration_us: u64,
}

impl CapturePace {
    /// The pace for a source that plays at `frame_rate_num / frame_rate_den`.
    pub fn from_frame_rate(
        multiplier: SpeedMultiplier,
        frame_rate_num: u32,
        frame_rate_den: u32,
    ) -> Result<Self, String> {
        if frame_rate_num == 0 || frame_rate_den == 0 {
            return Err("The source frame rate is invalid".into());
        }
        // The frame interval in microseconds, rounded to the nearest
        // microsecond so a long recording does not drift against the source.
        let frame_duration_us = (1_000_000u64 * u64::from(frame_rate_den)
            + u64::from(frame_rate_num) / 2)
            / u64::from(frame_rate_num);
        Ok(Self {
            multiplier,
            frame_duration_us: frame_duration_us.max(1),
        })
    }

    /// The source frame interval in microseconds.
    pub fn frame_duration_us(&self) -> u64 {
        self.frame_duration_us
    }

    /// The wall-clock time one frame may take at this pace.
    pub fn wall_budget(&self) -> Duration {
        let nanos = (self.frame_duration_us as f64 * 1_000.0) / self.multiplier.value();
        Duration::from_nanos(nanos.round().max(1.0) as u64)
    }

    /// The timestamp of a frame on the source timeline, in microseconds.
    pub fn media_time_us(&self, frame: u64) -> u64 {
        frame.saturating_mul(self.frame_duration_us)
    }
}

/// What a recording at a chosen pace measured.
#[derive(Clone, Debug)]
pub struct SpeedReport {
    /// The source the recording read.
    pub source: PathBuf,
    /// The file the recording wrote.
    pub output: PathBuf,
    /// The pace the recording was asked to keep.
    pub requested_multiplier: f64,
    /// The pace the recording reached, measured against the wall clock.
    pub achieved_multiplier: f64,
    /// The frames the recording wrote.
    pub frames: u64,
    /// The source frame rate.
    pub frame_rate_num: u32,
    /// The source frame rate denominator.
    pub frame_rate_den: u32,
    /// The duration of the source on its own timeline.
    pub source_duration_ms: u64,
    /// The duration of the recorded file on the source timeline.
    pub recorded_duration_ms: u64,
    /// The wall-clock time the recording took.
    pub wall_time_ms: u64,
    /// The soundtracks the recording carried.
    pub audio_tracks: usize,
    /// The duration of the recorded sound on the source timeline.
    pub audio_duration_ms: u64,
    /// The picture size of the recording.
    pub width: usize,
    /// The picture size of the recording.
    pub height: usize,
    /// The video bitrate the recording used.
    pub bitrate_kbps: u32,
}

/// The request a recording at a chosen pace accepts.
#[derive(Clone, Debug)]
pub struct SpeedRecordOptions {
    /// The source file to record.
    pub source: PathBuf,
    /// The file to write.
    pub output: PathBuf,
    /// The pace to keep.
    pub multiplier: SpeedMultiplier,
    /// The video bitrate to encode with.
    pub bitrate_kbps: u32,
    /// Whether an existing output may be replaced.
    pub overwrite: bool,
}

/// The container a recording writes, named by the output extension.
fn container_for(output: &Path) -> Result<crate::container_recording::RecordingContainer, String> {
    let extension = output
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    crate::container_recording::RecordingContainer::parse(&extension).ok_or_else(|| {
        format!("The recording output needs a container extension, not {extension:?}")
    })
}

/// Convert one packed RGB24 picture into the packed BGRA the sink reads.
fn rgb24_to_bgra(rgb: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(rgb.len() / 3 * 4);
    for pixel in rgb.chunks_exact(3) {
        out.push(pixel[2]);
        out.push(pixel[1]);
        out.push(pixel[0]);
        out.push(u8::MAX);
    }
}

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compare two filesystem paths semantically (resolving symlinks, `.`,
/// relative prefixes, parent directories, Unix `(dev, ino)` identity, and
/// Windows case-insensitive path identity).
fn same_path(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (std::fs::metadata(left), std::fs::metadata(right)) {
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return true;
            }
        }
    }
    fn resolve(path: &Path) -> PathBuf {
        if let Ok(canon) = std::fs::canonicalize(path) {
            return canon;
        }
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        };
        if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
            if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                return canon_parent.join(name);
            }
        }
        let mut normalized = PathBuf::new();
        for comp in abs.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    normalized.pop();
                }
                other => normalized.push(other.as_os_str()),
            }
        }
        normalized
    }
    let resolved_left = resolve(left);
    let resolved_right = resolve(right);
    #[cfg(windows)]
    {
        resolved_left
            .to_string_lossy()
            .eq_ignore_ascii_case(&resolved_right.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        resolved_left == resolved_right
    }
}

/// Refuse any existing symbolic link or non-directory ancestor along `path`.
fn reject_symlink_ancestors(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() {
                break;
            }
            if ancestor.components().count() == 1
                && matches!(ancestor.components().next(), Some(Component::Prefix(_)))
            {
                break;
            }
            match std::fs::symlink_metadata(ancestor) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "The output {} must not traverse a symbolic link ({})",
                            path.display(),
                            ancestor.display()
                        ));
                    }
                    if !meta.file_type().is_dir() {
                        return Err(format!(
                            "The output parent {} is not a directory",
                            ancestor.display()
                        ));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(format!(
                        "Cannot inspect output ancestor {}: {error}",
                        ancestor.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validate the output target before any filesystem mutation.
///
/// Refuses parent directory traversal, missing file names, symbolic link
/// ancestors, symbolic link targets (even with `overwrite`), directories,
/// source/output identity, and existing files when `overwrite` is false.
fn validate_output_target(source: &Path, output: &Path, overwrite: bool) -> Result<(), String> {
    if output
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "The output {} must not contain parent directory traversal (..)",
            output.display()
        ));
    }
    if output.file_name().is_none() {
        return Err(format!("The output {} must name a file", output.display()));
    }
    reject_symlink_ancestors(output)?;
    let output_exists = match std::fs::symlink_metadata(output) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "The output {} must not be a symbolic link",
                output.display()
            ));
        }
        Ok(meta) if meta.is_dir() => {
            return Err(format!("The output {} is a directory", output.display()));
        }
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(format!(
                "Cannot inspect output {}: {error}",
                output.display()
            ));
        }
    };
    if same_path(source, output) {
        return Err("The source and the output are the same file".into());
    }
    match std::fs::metadata(source) {
        Ok(meta) if meta.is_dir() => {
            return Err(format!("The source {} is a directory", source.display()));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("The source {} does not exist", source.display()));
        }
        Err(error) => {
            return Err(format!(
                "The source {} could not be read: {error}",
                source.display()
            ));
        }
    }
    if output_exists && !overwrite {
        return Err("The output already exists".into());
    }
    Ok(())
}

/// Allocate a unique sibling staging path beside `output` so an existing
/// output file is never removed before the replacement recording finishes.
fn staging_path_for(output: &Path) -> Result<PathBuf, String> {
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("recording");
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("tmp");
    let pid = std::process::id();
    let parent = output.parent().unwrap_or_else(|| Path::new(""));
    for _ in 0..1024 {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.recording-{pid}-{seq}.{ext}"));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "Could not allocate a staging file beside {}",
        output.display()
    ))
}

/// Publish a finished staging file into `target` after verifying `target` is
/// still a safe non-symlink destination distinct from `source`.
fn publish_staged_output(source: &Path, staged: &Path, target: &Path) -> Result<(), String> {
    if same_path(source, target) {
        return Err("The source and the output are the same file".into());
    }
    match std::fs::symlink_metadata(target) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "The output {} must not be a symbolic link",
                target.display()
            ));
        }
        Ok(meta) if meta.is_dir() => {
            return Err(format!("The output {} is a directory", target.display()));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "Cannot inspect output {}: {error}",
                target.display()
            ));
        }
    }
    if let Err(err) = std::fs::rename(staged, target) {
        #[cfg(windows)]
        {
            if matches!(
                std::fs::symlink_metadata(target),
                Ok(meta) if meta.is_file() && !meta.file_type().is_symlink()
            ) {
                std::fs::remove_file(target).map_err(|remove_err| {
                    format!(
                        "The existing output {} could not be replaced: {remove_err} (after {err})",
                        target.display()
                    )
                })?;
                std::fs::rename(staged, target).map_err(|rename_err| {
                    format!(
                        "The recorded output could not be moved into {}: {rename_err}",
                        target.display()
                    )
                })?;
                return Ok(());
            }
        }
        return Err(format!(
            "The existing output {} could not be replaced: {err}",
            target.display()
        ));
    }
    Ok(())
}

/// Removes a temporary or partial output file if the recording returns early
/// with an error, leaving any pre-existing target untouched.
struct CleanupGuard {
    path: Option<PathBuf>,
}

impl CleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// The interleaved audio samples belonging to picture `frame` on the source timeline.
fn audio_slice_for_frame<'a>(
    pace: &CapturePace,
    track: &'a crate::audio_mastering::Soundtrack,
    frame: u64,
    frame_count: u64,
) -> &'a [f32] {
    let channels = track.channels.max(1);
    let total_frames = track.samples.len() / channels;
    let start_frame = audio_start_frame(pace, track.sample_rate, frame, total_frames);
    let end_frame = if frame + 1 >= frame_count {
        total_frames
    } else {
        audio_start_frame(pace, track.sample_rate, frame + 1, total_frames)
    };
    if end_frame > start_frame {
        &track.samples[start_frame * channels..end_frame * channels]
    } else {
        &[]
    }
}

/// Record a source into a file at the requested pace.
///
/// The finished file carries the duration and the timestamps of the source:
/// every source frame is written once, stamped with its place on the source
/// timeline, and every soundtrack the container accepts follows the same
/// timeline, so the picture and the sound stay together whatever pace the
/// recording kept.
pub fn record_at_speed(options: &SpeedRecordOptions) -> Result<SpeedReport, String> {
    validate_output_target(&options.source, &options.output, options.overwrite)?;
    let container = container_for(&options.output)?;
    let clip = crate::footage::read(&options.source)?;
    if clip.frames.is_empty() {
        return Err("The source has no pictures to record".into());
    }
    if clip.width < 16 || clip.height < 16 || clip.width % 2 != 0 || clip.height % 2 != 0 {
        return Err("The source picture size is not an even size the encoder accepts".into());
    }
    let pace = CapturePace::from_frame_rate(options.multiplier, clip.fps.0, clip.fps.1)?;
    let frame_count = clip.frames.len() as u64;
    let source_duration_ms = pace.media_time_us(frame_count) / 1_000;
    let valid_tracks: Vec<&crate::audio_mastering::Soundtrack> = clip
        .audio
        .iter()
        .filter(|track| track.sample_rate > 0 && track.channels > 0)
        .collect();
    let primary_track = valid_tracks.first().copied();
    let extra_tracks = if valid_tracks.len() > 1 {
        &valid_tracks[1..]
    } else {
        &[]
    };
    let audio_format = primary_track.map(|track| (track.sample_rate, track.channels));
    let mut options_for_sink = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        clip.width,
        clip.height,
        clip.fps,
        options.bitrate_kbps,
        audio_format,
    );
    options_for_sink.cfr = false;
    if let Some(track) = primary_track {
        options_for_sink.primary_audio_name = track.name.clone();
        options_for_sink.primary_audio_language = track.language;
    }
    for (index, track) in extra_tracks.iter().enumerate() {
        let name = if track.name.trim().is_empty() {
            format!("Sound {}", index + 2)
        } else {
            track.name.clone()
        };
        options_for_sink
            .extra_audio_tracks
            .push(crate::container_recording::ExtraAudioTrackConfig {
                name: name.clone(),
                language: track.language,
                sample_rate: track.sample_rate,
                channels: track.channels,
                source: crate::container_recording::AudioTrackSource::MixBus(name),
            });
    }
    let write_path = if options.overwrite {
        staging_path_for(&options.output)?
    } else {
        options.output.clone()
    };
    let mut sink =
        crate::container_recording::ContainerMediaSink::create(&write_path, options_for_sink)?;
    let mut cleanup = CleanupGuard::new(write_path.clone());
    let carried_extra = sink.extra_audio_tracks_carried().min(extra_tracks.len());
    let written_audio_tracks = usize::from(primary_track.is_some()) + carried_extra;
    let mut bgra: Vec<u8> = Vec::with_capacity(clip.width * clip.height * 4);
    let start = Instant::now();
    for (index, rgb) in clip.frames.iter().enumerate() {
        let frame = index as u64;
        let media_us = pace.media_time_us(frame);
        rgb24_to_bgra(rgb, &mut bgra);
        sink.push_bgra_vfr(&bgra, media_us, pace.frame_duration_us())?;
        if let Some(track) = primary_track {
            let slice = audio_slice_for_frame(&pace, track, frame, frame_count);
            if !slice.is_empty() {
                sink.push_audio(slice)?;
            }
        }
        for (extra_index, track) in extra_tracks[..carried_extra].iter().enumerate() {
            let slice = audio_slice_for_frame(&pace, track, frame, frame_count);
            if !slice.is_empty() {
                sink.push_extra_audio(extra_index, slice)?;
            }
        }
        // The pace is the deadline: a recorder that keeps up waits for the
        // frame interval it owes the source, and a recorder that cannot keep
        // up falls behind and reports the rate it reached.
        let deadline = start + pace.wall_budget() * (index as u32 + 1);
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        }
    }
    let wall = start.elapsed();
    sink.finish()?;
    if options.overwrite {
        publish_staged_output(&options.source, &write_path, &options.output)?;
    }
    cleanup.disarm();
    let wall_time_ms = wall.as_millis() as u64;
    let achieved_multiplier = if wall_time_ms == 0 {
        0.0
    } else {
        source_duration_ms as f64 / wall_time_ms as f64
    };
    let audio_duration_ms = primary_track
        .into_iter()
        .chain(extra_tracks[..carried_extra].iter().copied())
        .map(|track| {
            let channels = track.channels.max(1);
            (track.samples.len() / channels) as u64 * 1_000 / u64::from(track.sample_rate.max(1))
        })
        .max()
        .unwrap_or(0);
    Ok(SpeedReport {
        source: options.source.clone(),
        output: options.output.clone(),
        requested_multiplier: options.multiplier.value(),
        achieved_multiplier,
        frames: frame_count,
        frame_rate_num: clip.fps.0,
        frame_rate_den: clip.fps.1,
        source_duration_ms,
        recorded_duration_ms: source_duration_ms,
        wall_time_ms,
        audio_tracks: written_audio_tracks,
        audio_duration_ms,
        width: clip.width,
        height: clip.height,
        bitrate_kbps: options.bitrate_kbps,
    })
}

/// The first audio frame of the span a picture frame covers.
///
/// The span is taken from the source timeline, so the sound that belongs to
/// a picture frame is the sound that plays with it in the source.
fn audio_start_frame(
    pace: &CapturePace,
    sample_rate: u32,
    frame: u64,
    total_frames: usize,
) -> usize {
    let media_us = pace.media_time_us(frame);
    let frames = (u128::from(media_us) * u128::from(sample_rate.max(1))) / 1_000_000;
    (frames as usize).min(total_frames)
}

/// The pace a request asks for, with the saved setting as the default.
pub fn multiplier_from_settings(
    request: &Value,
    settings: &crate::settings_registry::SettingsRegistry,
) -> Result<SpeedMultiplier, String> {
    let value = match request.get("speed_multiplier") {
        Some(Value::Null) | None => settings
            .get_float("capture.speed_multiplier")
            .map_err(|error| error.to_string())?,
        Some(value) => value
            .as_f64()
            .ok_or("The speed multiplier must be a number")?,
    };
    SpeedMultiplier::new(value)
}

/// The operation the command line, the bridge and the operations panel share.
pub fn operation(input: &Value) -> Result<Value, String> {
    validate_request(input)?;
    let settings = crate::engine_cli::runtime_settings().map_err(|error| error.to_string())?;
    let multiplier = multiplier_from_settings(input, &settings)?;
    let source = required_path(input, "source")?;
    let output = required_path(input, "output")?;
    // The bitrate is the caller's number: the encoder's own floors decide
    // what it can carry, and no ceiling is placed on what may be asked for.
    let bitrate_kbps = u32::try_from(
        input
            .get("bitrate_kbps")
            .and_then(Value::as_u64)
            .unwrap_or(4_000),
    )
    .map_err(|_| "The bitrate is larger than the encoder can be told about")?;
    let overwrite = input
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let report = record_at_speed(&SpeedRecordOptions {
        source,
        output,
        multiplier,
        bitrate_kbps,
        overwrite,
    })?;
    Ok(json!({
        "source": report.source.to_string_lossy(),
        "output": report.output.to_string_lossy(),
        "speed_multiplier": report.requested_multiplier,
        "achieved_multiplier": report.achieved_multiplier,
        "frames": report.frames,
        "frame_rate": format!("{}/{}", report.frame_rate_num, report.frame_rate_den),
        "source_duration_ms": report.source_duration_ms,
        "recorded_duration_ms": report.recorded_duration_ms,
        "wall_time_ms": report.wall_time_ms,
        "audio_tracks": report.audio_tracks,
        "audio_duration_ms": report.audio_duration_ms,
        "width": report.width,
        "height": report.height,
        "bitrate_kbps": report.bitrate_kbps,
    }))
}

/// The fields a recording request accepts.
const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "speed_multiplier",
    "bitrate_kbps",
    "overwrite",
];

/// Check a recording request before it reaches the recorder.
pub fn validate_request(input: &Value) -> Result<(), String> {
    let Some(fields) = input.as_object() else {
        return Err("Expected an argument object".into());
    };
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown faster_than_realtime field {key:?}"));
        }
    }
    if let Some(value) = fields.get("speed_multiplier") {
        let speed = value
            .as_f64()
            .ok_or("The speed multiplier must be a number")?;
        SpeedMultiplier::new(speed)?;
    }
    if let Some(value) = fields.get("bitrate_kbps") {
        let bitrate = value
            .as_u64()
            .ok_or("The bitrate must be a whole number of kilobits per second")?;
        u32::try_from(bitrate)
            .map_err(|_| "The bitrate is larger than the encoder can be told about")?;
    }
    if let Some(value) = fields.get("overwrite") {
        if !value.is_boolean() && !value.is_null() {
            return Err("The overwrite flag must be a boolean".into());
        }
    }
    for field in ["source", "output"] {
        if let Some(value) = fields.get(field) {
            let text = value
                .as_str()
                .ok_or_else(|| format!("The {field} must be a file path"))?;
            if text.trim().is_empty() {
                return Err(format!("The {field} must be a file path"));
            }
        }
    }
    Ok(())
}

/// The file path a request names.
fn required_path(input: &Value, field: &str) -> Result<PathBuf, String> {
    let text = input
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("The {field} must be a file path"))?;
    if text.trim().is_empty() {
        return Err(format!("The {field} must be a file path"));
    }
    Ok(PathBuf::from(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_multiplier_must_name_a_rate() {
        assert!(SpeedMultiplier::new(0.0).is_err());
        assert!(SpeedMultiplier::new(-2.0).is_err());
        assert!(SpeedMultiplier::new(f64::NAN).is_err());
        assert!(SpeedMultiplier::new(f64::INFINITY).is_err());
        assert!(SpeedMultiplier::new(4.0).is_ok());
        assert!(SpeedMultiplier::new(0.25).is_ok());
    }

    #[test]
    fn no_ceiling_is_placed_on_the_pace() {
        // The pace is a rate the caller names, not a number the product
        // caps: a rate above four times real time is as acceptable as four.
        assert!(SpeedMultiplier::new(64.0).is_ok());
        assert!(SpeedMultiplier::new(1_000.0).is_ok());
        let pace =
            CapturePace::from_frame_rate(SpeedMultiplier::new(64.0).unwrap(), 25, 1).unwrap();
        assert_eq!(pace.frame_duration_us(), 40_000);
        assert_eq!(pace.wall_budget(), Duration::from_micros(625));
    }

    #[test]
    fn the_pace_names_the_rate_it_runs_at() {
        assert!(SpeedMultiplier::new(1.0).unwrap().is_realtime());
        assert!(!SpeedMultiplier::new(1.0).unwrap().is_faster_than_realtime());
        assert!(SpeedMultiplier::new(4.0).unwrap().is_faster_than_realtime());
        assert!(!SpeedMultiplier::new(0.5).unwrap().is_faster_than_realtime());
    }

    #[test]
    fn the_media_timeline_follows_the_source_and_not_the_wall_clock() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::new(4.0).unwrap(), 25, 1).unwrap();
        assert_eq!(pace.frame_duration_us(), 40_000);
        assert_eq!(pace.media_time_us(25), 1_000_000);
        // A frame may take a quarter of its interval at four times real time.
        assert_eq!(pace.wall_budget(), Duration::from_millis(10));
        // Twenty five frames of a second take a quarter of a second to record.
        assert_eq!(pace.wall_budget() * 25, Duration::from_millis(250));
    }

    #[test]
    fn a_real_time_pace_spends_the_whole_frame_interval() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::new(1.0).unwrap(), 25, 1).unwrap();
        assert_eq!(pace.wall_budget(), Duration::from_millis(40));
    }

    #[test]
    fn the_sound_that_belongs_to_a_picture_frame_is_the_sound_of_its_span() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::new(1.0).unwrap(), 25, 1).unwrap();
        // Twenty five frames of one second at 48 kHz are one second of sound.
        assert_eq!(audio_start_frame(&pace, 48_000, 0, 48_000), 0);
        assert_eq!(audio_start_frame(&pace, 48_000, 25, 48_000), 48_000);
        assert_eq!(audio_start_frame(&pace, 48_000, 12, 48_000), 23_040);
    }

    #[test]
    fn a_request_names_the_fields_the_recorder_reads() {
        assert!(validate_request(&json!({"source": "a.mp4", "output": "b.mp4"})).is_ok());
        assert!(validate_request(&json!({"source": "a.mp4", "speed_multiplier": 4.0})).is_ok());
        assert!(validate_request(&json!({"source": "a.mp4", "speed_multiplier": 0.0})).is_err());
        assert!(validate_request(&json!({"source": "a.mp4", "unknown": 1})).is_err());
        assert!(validate_request(&json!({"source": "a.mp4", "overwrite": "yes"})).is_err());
        // No ceiling is placed on the bitrate either: the encoder's own
        // limits decide what it can carry.
        assert!(validate_request(&json!({"source": "a.mp4", "bitrate_kbps": 900_000})).is_ok());
    }

    #[test]
    fn the_output_extension_names_the_container() {
        assert_eq!(
            container_for(Path::new("recording.mp4")).unwrap(),
            crate::container_recording::RecordingContainer::Mp4
        );
        assert_eq!(
            container_for(Path::new("recording.mkv")).unwrap(),
            crate::container_recording::RecordingContainer::Matroska
        );
        assert!(container_for(Path::new("recording.bin")).is_err());
    }

    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "faster-than-realtime-unit-{}-{stamp}-{tag}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn failed_overwrite_with_missing_source_preserves_existing_output() {
        let dir = ScratchDir::new("missing-source");
        let missing = dir.path("missing.mp4");
        let existing = dir.path("existing.mp4");
        let sentinel = b"existing-output-must-survive";
        std::fs::write(&existing, sentinel).unwrap();

        let err = record_at_speed(&SpeedRecordOptions {
            source: missing.clone(),
            output: existing.clone(),
            multiplier: SpeedMultiplier::new(4.0).unwrap(),
            bitrate_kbps: 4_000,
            overwrite: true,
        })
        .unwrap_err();
        assert!(
            err.to_lowercase().contains("does not exist"),
            "unexpected error: {err}"
        );
        assert_eq!(std::fs::read(&existing).unwrap(), sentinel);

        let op_err = operation(&json!({
            "source": missing,
            "output": existing,
            "speed_multiplier": 4.0,
            "overwrite": true,
        }))
        .unwrap_err();
        assert!(
            op_err.to_lowercase().contains("does not exist"),
            "unexpected operation error: {op_err}"
        );
        assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    }

    #[test]
    fn failed_overwrite_targeting_source_preserves_source() {
        let dir = ScratchDir::new("same-file");
        let source = dir.path("source.mp4");
        let alias = dir.0.join(".").join("source.mp4");
        let sentinel = b"source-must-survive";
        std::fs::write(&source, sentinel).unwrap();

        for target in [source.clone(), alias] {
            let err = record_at_speed(&SpeedRecordOptions {
                source: source.clone(),
                output: target.clone(),
                multiplier: SpeedMultiplier::new(4.0).unwrap(),
                bitrate_kbps: 4_000,
                overwrite: true,
            })
            .unwrap_err();
            assert!(
                err.to_lowercase().contains("same file"),
                "unexpected error: {err}"
            );
            assert_eq!(std::fs::read(&source).unwrap(), sentinel);

            let op_err = operation(&json!({
                "source": source,
                "output": target,
                "speed_multiplier": 4.0,
                "overwrite": true,
            }))
            .unwrap_err();
            assert!(
                op_err.to_lowercase().contains("same file"),
                "unexpected operation error: {op_err}"
            );
            assert_eq!(std::fs::read(&source).unwrap(), sentinel);
        }
    }

    #[test]
    fn failed_overwrite_with_invalid_source_or_container_preserves_existing_output() {
        let dir = ScratchDir::new("invalid-source");
        let corrupt = dir.path("corrupt.mp4");
        let existing_mp4 = dir.path("existing.mp4");
        let existing_bin = dir.path("existing.bin");
        let sentinel = b"do-not-delete-existing-output";
        std::fs::write(&corrupt, b"not a media container").unwrap();
        std::fs::write(&existing_mp4, sentinel).unwrap();
        std::fs::write(&existing_bin, sentinel).unwrap();

        assert!(operation(&json!({
            "source": corrupt,
            "output": existing_mp4,
            "speed_multiplier": 4.0,
            "overwrite": true,
        }))
        .is_err());
        assert_eq!(std::fs::read(&existing_mp4).unwrap(), sentinel);

        assert!(operation(&json!({
            "source": corrupt,
            "output": existing_bin,
            "speed_multiplier": 4.0,
            "overwrite": true,
        }))
        .is_err());
        assert_eq!(std::fs::read(&existing_bin).unwrap(), sentinel);
    }

    #[test]
    fn audio_slice_for_frame_partitions_every_soundtrack_without_gaps() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::new(4.0).unwrap(), 25, 1).unwrap();
        let stereo = crate::audio_mastering::Soundtrack::new(
            48_000,
            2,
            (0..96_000).map(|i| i as f32).collect(),
        );
        let mono = crate::audio_mastering::Soundtrack::new(
            44_100,
            1,
            (0..44_100).map(|i| i as f32).collect(),
        );
        for track in [&stereo, &mono] {
            let mut collected = Vec::new();
            for frame in 0..25u64 {
                let slice = audio_slice_for_frame(&pace, track, frame, 25);
                assert_eq!(slice.len() % track.channels, 0);
                collected.extend_from_slice(slice);
            }
            assert_eq!(collected, track.samples);
        }
    }
}
