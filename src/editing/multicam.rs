//! Lining camera angles up and building the program from them.
//!
//! The angles are real files: the sound that lines them up comes out of the
//! samples the files hold and the clocks come from the timecode the caller
//! gives for each angle. The program that comes out is written as an MP4
//! file with its own pictures and its own sound.

use crate::multicam_sync::{Angle, AlignmentSource, FrameRate, SyncGroup, SyncSettings, Timecode};
use serde_json::{json, Value};
use std::path::PathBuf;

use super::media::{self, OutSound, Picture, Sound, Video};
use super::proxy;
use super::{number, text};

/// One camera angle as the caller names it.
#[derive(Debug, Clone)]
pub struct AngleSpec {
    pub name: String,
    pub path: PathBuf,
    /// The clock reading of the angle, as `HH:MM:SS:FF`.
    pub timecode: Option<String>,
    /// The rate of the angle when the caller states it.
    pub fps: Option<u32>,
    /// The sound track of the angle to measure against.
    pub audio_track: Option<usize>,
}

/// Read the angles out of the caller's input.
pub fn read_angles(x: &Value) -> Result<Vec<AngleSpec>, String> {
    let list = x
        .get("angles")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "The input holds no angles".to_string())?;
    if list.is_empty() {
        return Err("The input holds no angles".to_string());
    }
    let mut angles = Vec::with_capacity(list.len());
    let use_proxies = x
        .get("use_proxies")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    for entry in list {
        let name = text(entry, "name").unwrap_or_else(|| "angle".to_string());
        let path = text(entry, "path")
            .ok_or_else(|| format!("The angle {name} holds no path"))?;
        angles.push(AngleSpec {
            name,
            path: proxy::resolve(&PathBuf::from(path), use_proxies),
            timecode: text(entry, "timecode"),
            fps: number(entry, "fps").map(|v| v as u32),
            audio_track: number(entry, "audio_track").map(|v| v as usize),
        });
    }
    Ok(angles)
}

/// The rate a clock with the given number of frames a second runs at.
fn frame_rate(fps: u32, drop_frame: bool) -> FrameRate {
    match (fps, drop_frame) {
        (24, _) => FrameRate::FPS_24,
        (25, _) => FrameRate::FPS_25,
        (30, true) => FrameRate::FPS_29_97_DROP,
        (30, false) => FrameRate::FPS_30,
        (50, _) => FrameRate::FPS_50,
        (60, true) => FrameRate::FPS_59_94_DROP,
        (60, false) => FrameRate::FPS_60,
        (23, _) => FrameRate::FPS_23_976,
        (59, _) => FrameRate::FPS_59_94,
        _ => FrameRate::FPS_25,
    }
}

/// The settings the sound solver runs with.
///
/// The search reaches the lag the caller asked for and the window holds at
/// least two samples, so the settings the solver takes are always sound.
pub fn solver_settings(max_lag_ms: u64, sample_rate: u32) -> Result<SyncSettings, String> {
    let rate = u64::from(sample_rate.max(1));
    let max_lag = ((max_lag_ms * rate) / 1000).max(1) as usize;
    let window = (rate as usize / 50).max(64);
    SyncSettings::new(
        max_lag,
        window,
        (window / 2).max(1),
        (window / 2).max(1),
        0.3,
        0.05,
    )
    .map_err(|error| format!("The sound solver cannot run with these settings: {error}"))
}

/// One angle with its media read in.
struct LoadedAngle {
    spec: AngleSpec,
    rate: FrameRate,
    video: Video,
    sound: Sound,
    /// The sound as the solver measures it.
    samples: Vec<f32>,
    /// The rate the sound of the angle runs at.
    sample_rate: u32,
    /// The number of channels the sound of the angle carries.
    channels: u16,
}

/// Read the media of every angle.
fn load_angles(angles: &[AngleSpec]) -> Result<Vec<LoadedAngle>, String> {
    let mut out = Vec::with_capacity(angles.len());
    for spec in angles {
        let video = media::decode_video(&spec.path)?;
        let tracks = media::read_tracks(&spec.path)?;
        let audio_index = spec.audio_track.unwrap_or_else(|| {
            tracks
                .iter()
                .find(|track| !track.is_video && track.is_pcm)
                .map(|track| track.index)
                .unwrap_or(0)
        });
        let chosen = tracks
            .get(audio_index)
            .ok_or_else(|| format!("The angle {} holds no such sound track", spec.name))?;
        if !chosen.is_pcm {
            return Err(format!(
                "The sound of the angle {} is {} and only uncompressed samples can be measured",
                spec.name, chosen.codec
            ));
        }
        let sound = media::decode_sound(&spec.path, audio_index)?;
        let rate = frame_rate(spec.fps.unwrap_or(video.fps), false);
        let sample_rate = if chosen.sample_rate == 0 {
            sound.sample_rate
        } else {
            chosen.sample_rate
        };
        let channels = if chosen.channels == 0 {
            sound.channels
        } else {
            chosen.channels
        };
        let samples = sound
            .mono()
            .into_iter()
            .map(|value| value as f32)
            .collect();
        out.push(LoadedAngle {
            spec: spec.clone(),
            rate,
            video,
            sound,
            samples,
            sample_rate,
            channels,
        });
    }
    Ok(out)
}

/// Build the group of angles with their sound and their clocks.
fn build_group(angles: &[LoadedAngle]) -> Result<SyncGroup, String> {
    let mut group = SyncGroup::new();
    for angle in angles {
        let mut built = Angle::new(&angle.spec.name, angle.rate, angle.sound.sample_rate)
            .map_err(|e| format!("The angle {} cannot join the group: {e}", angle.spec.name))?
            .with_audio(angle.samples.clone());
        if let Some(clock) = angle.spec.timecode.as_ref() {
            let reading = Timecode::parse(clock, angle.rate)
                .map_err(|e| format!("The clock of {} cannot be read: {e}", angle.spec.name))?;
            built = built.with_timecode(reading);
        }
        group.add_angle(built);
    }
    Ok(group)
}

/// The name of the method that lined the group up.
fn source_name(source: AlignmentSource) -> &'static str {
    match source {
        AlignmentSource::None => "none",
        AlignmentSource::Timecode => "timecode",
        AlignmentSource::Markers => "markers",
        AlignmentSource::Audio => "audio",
    }
}

/// The way the angles are to be lined up.
///
/// The caller's own choice comes first. A choice of "auto" leaves the matter
/// to the setting that was saved, and a setting of "auto" leaves it to the
/// rule of the engine.
fn method_of(x: &Value) -> String {
    let wanted = text(x, "method").unwrap_or_else(|| "auto".to_string());
    if wanted != "auto" {
        return wanted;
    }
    text(x, "sync_method").unwrap_or_else(|| "auto".to_string())
}

/// Line the angles up and report where every one of them sits.
///
/// The method is the one the caller asks for. The automatic method uses the
/// clocks when every angle carries one and falls back to the sound.
pub fn sync(x: &Value) -> Result<Value, String> {
    let specs = read_angles(x)?;
    if specs.len() < 2 {
        return Err("At least two angles are needed to line a group up".into());
    }
    let angles = load_angles(&specs)?;
    let reference = (number(x, "reference")
        .or_else(|| number(x, "reference_angle"))
        .unwrap_or(0.0)
        .max(0.0) as usize)
        .min(angles.len() - 1);
    let wanted = method_of(x);
    let max_lag_ms = number(x, "max_lag_ms").unwrap_or(2_000.0).max(1.0) as u64;

    let mut group = build_group(&angles)?;
    group
        .set_master(reference)
        .map_err(|e| format!("The reference angle cannot be chosen: {e}"))?;

    let mut method = wanted.clone();
    let mut settings = solver_settings(max_lag_ms, angles[reference].sound.sample_rate)?;
    if method == "auto" {
        method = if angles.iter().all(|angle| angle.spec.timecode.is_some()) {
            "timecode".to_string()
        } else {
            "audio".to_string()
        };
    }
    match method.as_str() {
        "timecode" => {
            group
                .align_by_timecode()
                .map_err(|e| format!("The clocks cannot line the angles up: {e}"))?;
        }
        "audio" => {
            group
                .align_by_audio(&settings)
                .map_err(|e| format!("The sound cannot line the angles up: {e}"))?;
        }
        other => return Err(format!("The method {other} is not one this engine knows")),
    }

    let alignment = group.alignment();
    let audio = group.audio_alignment();
    let reference_rate = group
        .angle(reference)
        .map_err(|e| format!("The reference angle cannot be read: {e}"))?
        .rate()
        .exact_fps();
    let mut report = Vec::with_capacity(angles.len());
    for (index, angle) in angles.iter().enumerate() {
        let offset_frames = alignment.offset(index).unwrap_or(0);
        let offset_ms = offset_frames as f64 * 1_000.0 / reference_rate;
        let angle_confidence = if index == reference {
            1.0
        } else if method == "audio" {
            settings = solver_settings(max_lag_ms, angle.sound.sample_rate)?;
            measured_confidence(&angles, index, reference, &settings)?
        } else {
            1.0
        };
        report.push(json!({
            "index": index,
            "name": angle.spec.name,
            "path": angle.spec.path.to_string_lossy(),
            "offset_frames": offset_frames,
            "offset_ms": offset_ms,
            "offset_samples": audio.sample_offsets.get(index).copied().unwrap_or(0),
            "drift_ppm": audio.drift.get(index).copied().unwrap_or(0.0) * 1_000_000.0,
            "confidence": angle_confidence,
            "method": if index == reference { "reference".to_string() } else { source_name(alignment.source).to_string() },
            "timecode": angle.spec.timecode.clone().unwrap_or_default(),
            "fps": angle.video.fps,
            "audio_track": angle.spec.audio_track.unwrap_or(0),
            "audio_sample_rate": angle.sample_rate,
            "audio_channels": angle.channels,
        }));
    }
    let overall = report
        .iter()
        .filter_map(|entry| entry.get("confidence").and_then(|v| v.as_f64()))
        .fold(1.0f64, |acc, value| acc.min(value));
    Ok(json!({
        "method": method,
        "reference": reference,
        "reference_name": angles[reference].spec.name,
        "confidence": overall,
        "angles": report,
    }))
}

/// The correlation the sound solver reaches for one angle, with the settings
/// the caller gave.
fn measured_confidence(
    angles: &[LoadedAngle],
    index: usize,
    reference: usize,
    settings: &SyncSettings,
) -> Result<f64, String> {
    use crate::multicam_sync::AudioSolver;
    let solver = AudioSolver::new(*settings)
        .map_err(|e| format!("The sound solver cannot start: {e}"))?;
    let estimate = solver
        .estimate_with_drift(&angles[reference].samples, &angles[index].samples)
        .map_err(|e| format!("The sound of the angle {} cannot be measured: {e}", angles[index].spec.name))?;
    Ok(estimate.correlation.clamp(0.0, 1.0))
}

/// One piece of the program: the angle that is on and where it starts.
#[derive(Debug, Clone)]
pub struct Segment {
    pub angle: usize,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Read the cuts of the program out of the caller's input.
fn read_segments(x: &Value, angle_count: usize) -> Result<Vec<Segment>, String> {
    let mut segments = Vec::new();
    if let Some(list) = x.get("cuts").and_then(|v| v.as_array()) {
        for entry in list {
            let angle = number(entry, "angle").unwrap_or(0.0).max(0.0) as usize;
            if angle >= angle_count {
                return Err(format!("The cut names the angle {angle}, and there are fewer than that"));
            }
            let start_ms = number(entry, "start_ms").unwrap_or(0.0).max(0.0) as u64;
            let end_ms = number(entry, "end_ms").unwrap_or(0.0).max(0.0) as u64;
            if end_ms <= start_ms {
                return Err("A cut must run for a moment of its own".into());
            }
            segments.push(Segment {
                angle,
                start_ms,
                end_ms,
            });
        }
    }
    if segments.is_empty() {
        return Err("The program holds no cuts".into());
    }
    segments.sort_by_key(|segment| segment.start_ms);
    Ok(segments)
}

/// Build the program from the angles and write it out.
///
/// Every segment takes its pictures from its own angle at the place the
/// alignment says that angle sits, and the sound of the segment follows the
/// pictures, so the sound and the picture on program come from the same
/// angle at the same moment.
pub fn render(x: &Value) -> Result<Value, String> {
    let specs = read_angles(x)?;
    let segments = read_segments(x, specs.len())?;
    let output = text(x, "output").ok_or_else(|| "The input holds no output".to_string())?;
    let target = PathBuf::from(&output);
    let angles = load_angles(&specs)?;

    // The reference angle sets the rate and the size of the program.
    let reference = number(x, "reference").unwrap_or(0.0).max(0.0) as usize;
    let reference = reference.min(angles.len() - 1);
    let program_rate = angles[reference].rate;
    let program_fps = program_rate.exact_fps();
    let width = angles[reference].video.width;
    let height = angles[reference].video.height;

    // Line the angles up so every angle knows where it sits on the program.
    let mut group = build_group(&angles)?;
    group
        .set_master(reference)
        .map_err(|e| format!("The reference angle cannot be chosen: {e}"))?;
    let method = method_of(x);
    if method == "timecode" || (method == "auto" && angles.iter().all(|a| a.spec.timecode.is_some())) {
        group
            .align_by_timecode()
            .map_err(|e| format!("The clocks cannot line the angles up: {e}"))?;
    } else {
        let settings = solver_settings(
            number(x, "max_lag_ms").unwrap_or(2_000.0).max(1.0) as u64,
            angles[reference].sound.sample_rate,
        )?;
        group
            .align_by_audio(&settings)
            .map_err(|e| format!("The sound cannot line the angles up: {e}"))?;
    }

    let program_frames = segments
        .iter()
        .map(|segment| ((segment.end_ms.saturating_sub(segment.start_ms)) as f64 / 1_000.0 * program_fps).round() as u64)
        .sum::<u64>()
        .max(1);
    let mut pictures: Vec<Picture> = Vec::with_capacity(program_frames as usize);
    let mut cut_report = Vec::with_capacity(segments.len());
    for segment in &segments {
        let first_frame = (segment.start_ms as f64 / 1_000.0 * program_fps).round() as i64;
        let length = ((segment.end_ms.saturating_sub(segment.start_ms)) as f64 / 1_000.0 * program_fps)
            .round() as i64;
        let mut taken = 0i64;
        for offset in 0..length {
            let master_frame = first_frame + offset;
            let angle_frame = group
                .to_angle(segment.angle, master_frame)
                .map_err(|e| format!("The angle {} cannot be placed: {e}", segment.angle))?;
            let angle = &angles[segment.angle];
            let picture = if angle_frame >= 0 && (angle_frame as usize) < angle.video.pictures.len() {
                Some(&angle.video.pictures[angle_frame as usize])
            } else {
                None
            };
            match picture {
                Some(picture) => {
                    pictures.push(media::scale_picture(
                        picture,
                        angle.video.width,
                        angle.video.height,
                        width,
                        height,
                    ));
                    taken += 1;
                }
                None => {
                    // The angle has no picture at that moment, so the program
                    // holds the last picture that angle gave.
                    pictures.push(pictures.last().cloned().unwrap_or(Picture {
                        y: vec![0u8; (width * height) as usize],
                        u: vec![128u8; (width * height / 4) as usize],
                        v: vec![128u8; (width * height / 4) as usize],
                    }));
                }
            }
        }
        cut_report.push(json!({
            "angle": segment.angle,
            "angle_name": angles[segment.angle].spec.name,
            "start_ms": segment.start_ms,
            "end_ms": segment.end_ms,
            "frames": taken,
        }));
    }

    // The sound of the program follows the picture: every segment hands the
    // program the sound of its own angle, at the place its pictures came
    // from.
    let program_rate_hz = angles[reference].sound.sample_rate.max(1);
    let program_samples = (program_frames * program_rate_hz as u64 / program_fps.round() as u64) as usize;
    let mut sound = vec![0i16; program_samples];
    for segment in &segments {
        let angle = &angles[segment.angle];
        let channels = angle.sound.channels.max(1) as usize;
        let angle_rate = angle.sound.sample_rate.max(1) as u64;
        // The place in the program the segment's sound starts at.
        let program_start = (segment.start_ms as f64 / 1_000.0 * program_rate_hz as f64).round() as u64;
        // The place in the angle the segment's pictures came from.
        let source_start = (group
            .to_angle(segment.angle, (segment.start_ms as f64 / 1_000.0 * program_fps).round() as i64)
            .map_err(|e| format!("The angle {} cannot be placed: {e}", segment.angle))?)
            .max(0) as u64;
        let length = (segment.end_ms.saturating_sub(segment.start_ms)) as u64 * angle_rate / 1_000;
        for step in 0..length {
            let source = source_start * channels as u64 + step;
            if source + channels as u64 > angle.sound.samples.len() as u64 {
                break;
            }
            let program = program_start + step * program_rate_hz as u64 / angle_rate;
            if program as usize >= sound.len() {
                break;
            }
            for channel in 0..channels {
                let value = angle.sound.samples[source as usize + channel];
                let at = program as usize * channels + channel;
                if at < sound.len() {
                    sound[at] = value;
                }
            }
        }
    }

    let tracks = media::read_tracks(&specs[reference].path)?;
    let language = tracks
        .iter()
        .find(|track| !track.is_video)
        .and_then(|track| track.language.clone())
        .unwrap_or_else(|| "eng".to_string());
    let language_code = language_code(&language);
    let out_sound = OutSound {
        name: "Program".to_string(),
        language: language_code,
        sample_rate: program_rate_hz,
        channels: angles[reference].sound.channels.max(1),
        samples: sound,
    };
    media::write_mp4(
        &target,
        width,
        height,
        program_rate.nominal_fps(),
        &pictures,
        &[out_sound],
        &[],
    )?;

    Ok(json!({
        "output": target.to_string_lossy(),
        "frames": pictures.len(),
        "duration_ms": (pictures.len() as f64 / program_fps * 1_000.0).round() as u64,
        "fps": program_rate.nominal_fps(),
        "width": width,
        "height": height,
        "segments": cut_report,
        "audio_tracks": 1,
    }))
}

/// The ISO 639-2 code of a language name.
pub fn language_code(language: &str) -> [u8; 3] {
    let lower = language.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    if bytes.len() >= 3 && bytes[..3].iter().all(|b| b.is_ascii_alphabetic()) {
        [bytes[0], bytes[1], bytes[2]]
    } else {
        *b"und"
    }
}
