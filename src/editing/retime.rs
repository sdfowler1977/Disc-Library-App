//! Changing the speed of a clip.
//!
//! The pictures of the clip are taken apart and put back together at the
//! speed the curve asks for. The curve may be one speed for the whole clip
//! or a speed that changes across it, and it may run the clip backwards or
//! hold a frame still. The sound follows the curve, and the way it follows
//! is the way the caller asks for.

use crate::time_remap::{
    self, Direction, Interpolation, RampSegment, RampShape, SpeedProfile, SpeedRamp,
};
use serde_json::{json, Value};
use std::path::PathBuf;

use super::media::{self, OutSound};
use super::{number, text};

/// The way the pictures of a retimed clip are built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetimeMode {
    /// The picture that is nearest to the moment is shown.
    Nearest,
    /// The two pictures that meet at the moment are mixed together.
    Blend,
    /// The motion between the two pictures is measured and the picture is
    /// moved along it.
    OpticalFlow,
}

impl RetimeMode {
    /// The name the mode is shown under.
    pub fn label(self) -> &'static str {
        match self {
            RetimeMode::Nearest => "nearest",
            RetimeMode::Blend => "blend",
            RetimeMode::OpticalFlow => "optical_flow",
        }
    }

    /// The method the retiming engine uses for the mode.
    ///
    /// The nearest mode does not go through the mixing of the engine at all:
    /// it shows the frame that lies nearest to the moment, as it is. The
    /// other two modes mix two frames, or move them along their own motion.
    fn method(self) -> Option<Interpolation> {
        match self {
            RetimeMode::Nearest => None,
            RetimeMode::Blend => Some(Interpolation::Blend),
            RetimeMode::OpticalFlow => Some(Interpolation::Motion),
        }
    }

    /// Read the mode out of the caller's input.
    fn read(name: &str) -> Result<RetimeMode, String> {
        match name {
            "nearest" | "nearest_frame" => Ok(RetimeMode::Nearest),
            "blend" | "frame_blend" | "frame_blending" => Ok(RetimeMode::Blend),
            "optical_flow" | "flow" | "motion" => Ok(RetimeMode::OpticalFlow),
            other => Err(format!("The retime mode {other} is not one this engine knows")),
        }
    }
}

/// Build the curve that says how fast the source travels.
///
/// The curve is either one speed for the whole source or a speed that
/// changes from one keyframe to the next. A keyframe that asks for no speed
/// at all holds the frame it names for the length of the span it covers.
fn build_ramp(
    x: &Value,
    duration: f64,
    reverse: bool,
    default_speed: f64,
) -> Result<SpeedRamp, String> {
    let direction = if reverse {
        Direction::Reverse
    } else {
        Direction::Forward
    };
    let mut ramp = SpeedRamp::new();
    let points = x.get("ramp").and_then(|v| v.as_array());
    match points {
        Some(list) => {
            if list.len() < 2 {
                return Err("A ramp needs at least two points".into());
            }
            let mut marks: Vec<(f64, f64)> = Vec::with_capacity(list.len());
            for entry in list {
                let at = number(entry, "time_ms").unwrap_or(0.0) / 1_000.0;
                let speed = number(entry, "speed").unwrap_or(1.0);
                if at < 0.0 {
                    return Err("A point of a ramp cannot lie before the source".into());
                }
                if speed < 0.0 {
                    return Err("A speed cannot be negative".into());
                }
                marks.push((at, speed));
            }
            marks.sort_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(std::cmp::Ordering::Equal));
            for window in marks.windows(2) {
                let (from, from_speed) = window[0];
                let (to, to_speed) = window[1];
                if to <= from {
                    return Err("Two points of a ramp share the same moment".into());
                }
                push_span(&mut ramp, from, to, from_speed, to_speed, direction)?;
            }
            let (last_at, last_speed) = marks[marks.len() - 1];
            if last_at < duration {
                push_span(&mut ramp, last_at, duration, last_speed, last_speed, direction)?;
            }
        }
        None => {
            let speed = number(x, "speed")
                .or_else(|| number(x, "default_speed"))
                .unwrap_or(default_speed);
            if speed <= 0.0 {
                return Err("A speed must be above zero".into());
            }
            ramp.push(RampSegment::Play {
                start: 0.0,
                end: duration,
                direction,
                profile: SpeedProfile::Constant(speed),
            })
            .map_err(|e| format!("The curve cannot be built: {e}"))?;
        }
    }
    if let Some(list) = x.get("hold").and_then(|v| v.as_array()) {
        for entry in list {
            let at = number(entry, "at_ms").unwrap_or(0.0) / 1_000.0;
            let seconds = number(entry, "seconds_ms").unwrap_or(0.0) / 1_000.0;
            if seconds <= 0.0 {
                return Err("A held frame must be held for some time".into());
            }
            ramp.push(RampSegment::Hold { at, seconds })
                .map_err(|e| format!("The curve cannot be built: {e}"))?;
        }
    }
    Ok(ramp)
}

/// Add one span of the curve to the curve.
fn push_span(
    ramp: &mut SpeedRamp,
    from: f64,
    to: f64,
    from_speed: f64,
    to_speed: f64,
    direction: Direction,
) -> Result<(), String> {
    let segment = if from_speed <= 0.0 && to_speed <= 0.0 {
        RampSegment::Hold {
            at: from,
            seconds: to - from,
        }
    } else {
        RampSegment::Play {
            start: from,
            end: to,
            direction,
            profile: SpeedProfile::Ramp {
                from: from_speed,
                to: to_speed,
                shape: RampShape::Linear,
            },
        }
    };
    ramp
        .push(segment)
        .map_err(|e| format!("The curve cannot be built: {e}"))
}

/// Read the sound of the source at a place, with the samples around it mixed
/// in when the place falls between two of them.
fn read_at(samples: &[f64], place: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    if place <= 0.0 {
        return samples[0];
    }
    let last = samples.len() - 1;
    if place >= last as f64 {
        return samples[last];
    }
    let index = place.floor() as usize;
    let fraction = place - index as f64;
    samples[index] * (1.0 - fraction) + samples[index + 1] * fraction
}

/// Rebuild the sound through the curve, letting the pitch follow the speed.
///
/// The sound of every output sample is read from the place on the source
/// that the curve shows at that moment, so a clip that runs twice as fast
/// sounds an octave higher.
fn resample_through_curve(
    samples: &[f64],
    layout: &time_remap::RampLayout,
    output_rate: u32,
) -> Vec<f64> {
    let count = (layout.output_duration() * f64::from(output_rate)).round().max(0.0) as usize;
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let moment = layout.source_at(index as f64 / f64::from(output_rate));
        let place = match moment {
            Some(moment) => moment.source_time,
            None => break,
        };
        out.push(read_at(samples, place * f64::from(output_rate)));
    }
    out
}

/// Take the frame that lies nearest to every moment of the output.
///
/// The moments come from the curve, so the frame that is shown at each of
/// them is the frame of the source that lies nearest to it, and the frames
/// are shown as they are.
fn nearest_frames(
    pictures: &[time_remap::Picture],
    layout: &time_remap::RampLayout,
    source_rate: f64,
    output_rate: f64,
) -> Result<Vec<time_remap::Picture>, String> {
    let samples = time_remap::sample_frames(layout, pictures.len() as u64, source_rate, output_rate)
        .map_err(|e| format!("The moments of the curve cannot be found: {e}"))?;
    let mut out = Vec::with_capacity(samples.len());
    for sample in &samples {
        let index = if sample.fraction < 0.5 {
            sample.source_frame
        } else {
            sample.next_source_frame
        };
        let index = (index as usize).min(pictures.len().saturating_sub(1));
        out.push(pictures[index].clone());
    }
    Ok(out)
}

/// Change the speed of a clip and write the result out.
pub fn apply(x: &Value) -> Result<Value, String> {
    let source = text(x, "source").ok_or_else(|| "The input holds no source".to_string())?;
    let output = text(x, "output").ok_or_else(|| "The input holds no output".to_string())?;
    let mode = RetimeMode::read(
        &text(x, "mode")
            .or_else(|| text(x, "retime_mode"))
            .unwrap_or_else(|| "nearest".to_string()),
    )?;
    let reverse = x
        .get("reverse")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let pitch = text(x, "audio_pitch").unwrap_or_else(|| "keep".to_string());
    let default_speed = number(x, "speed")
        .or_else(|| number(x, "default_speed"))
        .unwrap_or(1.0);

    let source_path = PathBuf::from(source);
    let video = media::decode_video(&source_path)?;
    let tracks = media::read_tracks(&source_path)?;
    let audio_index = tracks
        .iter()
        .find(|track| !track.is_video && track.is_pcm)
        .map(|track| track.index);
    let sound = match audio_index {
        Some(index) => Some(media::decode_sound(&source_path, index)?),
        None => None,
    };

    let source_rate = f64::from(video.fps.max(1));
    let duration = video.duration_ms() as f64 / 1_000.0;
    let ramp = build_ramp(x, duration, reverse, default_speed)?;
    let layout = ramp.layout();
    let output_duration = layout.output_duration();

    // The pictures of the clip are turned into colour, retimed and turned
    // back again.
    let colour: Vec<time_remap::Picture> = video
        .pictures
        .iter()
        .map(|picture| media::to_rgb(picture, video.width, video.height))
        .collect();
    let rendered: Vec<time_remap::Picture> = match mode.method() {
        Some(method) => time_remap::render_frames(&colour, &layout, source_rate, source_rate, method)
            .map_err(|e| format!("The pictures cannot be retimed: {e}"))?,
        None => nearest_frames(&colour, &layout, source_rate, source_rate)?,
    };
    let pictures: Vec<media::Picture> = rendered
        .iter()
        .map(|picture| media::from_rgb(picture, video.width, video.height))
        .collect();

    // The sound follows the curve. The way it follows is the way the caller
    // asks for: either the pitch stays whole or the pitch follows the speed.
    let mut out_sound = None;
    if let Some(sound) = sound.as_ref() {
        let mono = sound.mono();
        let source_duration = if sound.sample_rate == 0 {
            0.0
        } else {
            mono.len() as f64 / f64::from(sound.sample_rate)
        };
        let ratio = if source_duration > 0.0 {
            output_duration / source_duration
        } else {
            1.0
        };
        let retimed = match pitch.as_str() {
            "shift" => resample_through_curve(&mono, &layout, sound.sample_rate),
            "keep" => {
                let frame = (sound.sample_rate as usize / 40).max(64);
                let plan = time_remap::plan_stretch(&mono, ratio.max(0.001), frame, frame / 2)
                    .map_err(|e| format!("The sound cannot be planned: {e}"))?;
                time_remap::synthesize_stretch(&mono, &plan)
            }
            other => {
                return Err(format!(
                    "The way the sound follows the curve {other} is not one this engine knows"
                ))
            }
        };
        let samples: Vec<i16> = retimed
            .iter()
            .map(|value| value.clamp(-32_768.0, 32_767.0) as i16)
            .collect();
        out_sound = Some(OutSound {
            name: "Program".to_string(),
            language: *b"eng",
            sample_rate: sound.sample_rate,
            channels: sound.channels.max(1),
            samples,
        });
    }

    let sounds: Vec<OutSound> = out_sound.into_iter().collect();
    let target = PathBuf::from(output);
    media::write_mp4(
        &target,
        video.width,
        video.height,
        video.fps,
        &pictures,
        &sounds,
        &[],
    )?;

    Ok(json!({
        "output": target.to_string_lossy(),
        "mode": mode.label(),
        "frames": pictures.len(),
        "source_frames": video.pictures.len(),
        "duration_ms": (pictures.len() as f64 / source_rate * 1_000.0).round() as u64,
        "expected_duration_ms": (output_duration * 1_000.0).round() as u64,
        "speed": number(x, "speed")
            .or_else(|| number(x, "default_speed"))
            .unwrap_or(default_speed),
        "reverse": reverse,
        "audio_pitch": pitch,
        "audio_tracks": sounds.len(),
    }))
}
