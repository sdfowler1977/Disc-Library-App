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
use std::path::{Path, PathBuf};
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

    /// The pace that consumes the source as it plays.
    pub fn realtime() -> Self {
        Self {
            value: Self::REALTIME,
        }
    }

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

    /// The pace for a source that plays at `fps` frames per second.
    ///
    /// A frame rate of zero names no pace, so it reads as one frame per
    /// second rather than as a failure.
    pub fn at_rate(multiplier: SpeedMultiplier, fps: u32) -> Self {
        Self::from_frame_rate(multiplier, fps.max(1), 1).unwrap_or(Self {
            multiplier,
            frame_duration_us: 1_000_000,
        })
    }

    /// The pace of the recording.
    pub fn multiplier(&self) -> SpeedMultiplier {
        self.multiplier
    }

    /// Whether the pace consumes the source as it plays.
    pub fn is_realtime(&self) -> bool {
        self.multiplier.is_realtime()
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

    /// The wall-clock time a span of the source takes to record at this pace.
    pub fn wall_time_for_media_us(&self, media_us: u64) -> Duration {
        let nanos = (media_us as f64 * 1_000.0) / self.multiplier.value();
        Duration::from_nanos(nanos.round().max(0.0) as u64)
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

/// Record a source into a file at the requested pace.
///
/// The finished file carries the duration and the timestamps of the source:
/// every source frame is written once, stamped with its place on the source
/// timeline, and the sound follows the same timeline, so the picture and the
/// sound stay together whatever pace the recording kept.
pub fn record_at_speed(options: &SpeedRecordOptions) -> Result<SpeedReport, String> {
    if options.source == options.output {
        return Err("The source and the output are the same file".into());
    }
    if !options.source.exists() {
        return Err(format!(
            "The source {} does not exist",
            options.source.display()
        ));
    }
    if options.output.exists() && !options.overwrite {
        return Err("The output already exists".into());
    }
    let container = container_for(&options.output)?;
    let clip = crate::footage::read(&options.source)?;
    if clip.frames.is_empty() {
        return Err("The source has no pictures to record".into());
    }
    if clip.width < 2 || clip.height < 2 || clip.width % 2 != 0 || clip.height % 2 != 0 {
        return Err("The source picture size is not an even size the encoder accepts".into());
    }
    let pace = CapturePace::from_frame_rate(options.multiplier, clip.fps.0, clip.fps.1)?;
    let frame_count = clip.frames.len() as u64;
    let source_duration_ms = pace.media_time_us(frame_count) / 1_000;
    let sound = clip.audio.first();
    let audio_format = sound.map(|track| (track.sample_rate, track.channels));
    let mut options_for_sink = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        clip.width,
        clip.height,
        clip.fps,
        options.bitrate_kbps,
        audio_format,
    );
    options_for_sink.cfr = false;
    if let Some(track) = sound {
        options_for_sink.primary_audio_name = track.name.clone();
        options_for_sink.primary_audio_language = track.language;
    }
    let mut sink = crate::container_recording::ContainerMediaSink::create(
        &options.output,
        options_for_sink,
    )?;
    let mut bgra: Vec<u8> = Vec::with_capacity(clip.width * clip.height * 4);
    let mut audio_cursor = 0usize;
    let start = Instant::now();
    for (index, rgb) in clip.frames.iter().enumerate() {
        let frame = index as u64;
        let media_us = pace.media_time_us(frame);
        rgb24_to_bgra(rgb, &mut bgra);
        sink.push_bgra_vfr(&bgra, media_us, pace.frame_duration_us())?;
        if let Some(track) = sound {
            let channels = track.channels.max(1);
            let total_frames = track.samples.len() / channels;
            let start_frame = audio_start_frame(&pace, track.sample_rate, frame, total_frames);
            let end_frame = if frame + 1 >= frame_count {
                total_frames
            } else {
                audio_start_frame(&pace, track.sample_rate, frame + 1, total_frames)
            };
            if end_frame > start_frame {
                let from = start_frame * channels;
                let to = end_frame * channels;
                sink.push_audio(&track.samples[from..to.min(track.samples.len())])?;
                audio_cursor = end_frame;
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
    let wall_time_ms = wall.as_millis() as u64;
    let achieved_multiplier = if wall_time_ms == 0 {
        0.0
    } else {
        source_duration_ms as f64 / wall_time_ms as f64
    };
    let audio_duration_ms = sound
        .map(|track| {
            let channels = track.channels.max(1);
            (track.samples.len() / channels) as u64 * 1_000 / u64::from(track.sample_rate.max(1))
        })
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
        audio_tracks: clip.audio.len(),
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
    if output.exists() && overwrite {
        std::fs::remove_file(&output).map_err(|error| {
            format!("The existing output could not be replaced: {error}")
        })?;
    }
    let report = record_at_speed(&SpeedRecordOptions {
        source,
        output: output.clone(),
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
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::new(64.0).unwrap(), 25, 1).unwrap();
        assert_eq!(pace.frame_duration_us(), 40_000);
        assert_eq!(pace.wall_budget(), Duration::from_micros(625));
    }

    #[test]
    fn the_pace_names_the_rate_it_runs_at() {
        assert!(SpeedMultiplier::realtime().is_realtime());
        assert!(!SpeedMultiplier::realtime().is_faster_than_realtime());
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
        assert_eq!(
            pace.wall_time_for_media_us(1_000_000),
            Duration::from_millis(250)
        );
    }

    #[test]
    fn a_real_time_pace_spends_the_whole_frame_interval() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::realtime(), 25, 1).unwrap();
        assert_eq!(pace.wall_budget(), Duration::from_millis(40));
    }

    #[test]
    fn the_sound_that_belongs_to_a_picture_frame_is_the_sound_of_its_span() {
        let pace = CapturePace::from_frame_rate(SpeedMultiplier::realtime(), 25, 1).unwrap();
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
}
