//! File backed edit operations for the command bridge.

use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Mutex;

fn add_wave_tags(path: &Path, tags: &crate::media_organizer::MediaTags) -> Result<(), String> {
    let mut data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("WAV metadata requires a RIFF wave".into());
    }
    let mut body = Vec::new();
    for (id, value) in [
        (*b"INAM", tags.title.as_deref()),
        (*b"IART", tags.artist.as_deref()),
        (*b"IPRD", tags.album.as_deref()),
    ] {
        if let Some(value) = value {
            let bytes = value.as_bytes();
            let len = u32::try_from(bytes.len() + 1).map_err(|_| "Metadata too large")?;
            body.extend_from_slice(&id);
            body.extend_from_slice(&len.to_le_bytes());
            body.extend_from_slice(bytes);
            body.push(0);
            if len % 2 != 0 {
                body.push(0);
            }
        }
    }
    if body.is_empty() {
        return Ok(());
    }
    let list_len = u32::try_from(body.len() + 4).map_err(|_| "Metadata too large")?;
    data.extend_from_slice(b"LIST");
    data.extend_from_slice(&list_len.to_le_bytes());
    data.extend_from_slice(b"INFO");
    data.extend_from_slice(&body);
    let riff_len = u32::try_from(data.len() - 8).map_err(|_| "WAV too large")?;
    data[4..8].copy_from_slice(&riff_len.to_le_bytes());
    std::fs::write(path, data).map_err(|e| e.to_string())
}

fn field<'a>(x: &'a Value, key: &str) -> Result<&'a str, String> {
    x.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Missing {key}"))
}
fn integer(x: &Value, key: &str) -> Result<u64, String> {
    x.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("Invalid {key}"))
}
fn source(x: &Value) -> Result<Soundtrack, String> {
    let path = x
        .get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .ok_or("Missing source_path")?;
    read_wave(Path::new(path))
}
fn output(x: &Value, track: &Soundtrack) -> Result<Value, String> {
    if track.frames() == 0 {
        return Err("Edit produced no frames".into());
    }
    let path = field(x, "output")?;
    let source_path = x
        .get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .ok_or("Missing source")?;
    if Path::new(path).exists() || Path::new(source_path) == Path::new(path) {
        return Err("Output already exists or matches source".into());
    }
    write_wave(Path::new(path), track, WaveFormat::Float32)?;
    Ok(
        json!({"output":path,"frames":track.frames(),"sample_rate":track.sample_rate,"channels":track.channels}),
    )
}
fn cut(track: &Soundtrack, start: usize, end: usize) -> Result<Soundtrack, String> {
    if start >= end || end > track.frames() {
        return Err("Invalid cut range".into());
    }
    Ok(Soundtrack::new(
        track.sample_rate,
        track.channels,
        track.samples[start * track.channels..end * track.channels].to_vec(),
    ))
}
fn frame_to_sample(frame: u64, fps: u64, denominator: u64, rate: u32) -> Result<usize, String> {
    if fps == 0 || denominator == 0 {
        return Err("Invalid frame rate".into());
    }
    let n = u128::from(frame)
        .checked_mul(u128::from(denominator))
        .and_then(|v| v.checked_mul(u128::from(rate)))
        .ok_or("Frame position overflow")?;
    usize::try_from(n / u128::from(fps)).map_err(|_| "Frame position overflow".into())
}
fn time_to_sample(time: crate::timeline_edl::Rational, rate: u32) -> Result<usize, String> {
    if time.is_negative() {
        return Err("Negative EDL time".into());
    }
    let n = i128::from(time.num())
        .checked_mul(i128::from(rate))
        .ok_or("EDL position overflow")?;
    usize::try_from(n / i128::from(time.den())).map_err(|_| "EDL position overflow".into())
}

pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    match name {
        "timeline_edl" => {
            let track = source(x)?;
            let fps = integer(x, "fps")?;
            let den = integer(x, "denominator")?;
            let rate = crate::timeline_edl::Rational::checked_new(
                i64::try_from(fps).map_err(|_| "Invalid fps")?,
                i64::try_from(den).map_err(|_| "Invalid denominator")?,
            )
            .filter(|v| v.is_positive())
            .ok_or("Invalid frame rate")?;
            let timeline = crate::timeline_edl::Timeline::from_edl_text(field(x, "text")?, rate)
                .map_err(|e| e.to_string())?;
            let edit_track = timeline
                .tracks
                .iter()
                .find(|t| matches!(t.kind, crate::timeline_edl::TrackKind::Audio(_)))
                .or_else(|| {
                    timeline
                        .tracks
                        .iter()
                        .find(|t| t.kind == crate::timeline_edl::TrackKind::Video)
                })
                .ok_or("EDL has no media track")?;
            let mut rendered = Vec::new();
            let mut cursor = 0usize;
            for clip in &edit_track.clips {
                let place = time_to_sample(clip.timeline_in, track.sample_rate)?;
                let start = time_to_sample(clip.source_in, track.sample_rate)?;
                let end = time_to_sample(clip.source_out, track.sample_rate)?;
                if place < cursor {
                    return Err("Overlapping EDL clips".into());
                }
                let span = cut(&track, start, end)?;
                let gap = place
                    .checked_sub(cursor)
                    .and_then(|n| n.checked_mul(track.channels))
                    .ok_or("EDL gap overflow")?;
                rendered.resize(
                    rendered
                        .len()
                        .checked_add(gap)
                        .ok_or("EDL output overflow")?,
                    0.0,
                );
                rendered.extend_from_slice(&span.samples);
                cursor = place
                    .checked_add(span.frames())
                    .ok_or("EDL output overflow")?;
            }
            let result = Soundtrack::new(track.sample_rate, track.channels, rendered);
            let mut receipt = output(x, &result)?;
            receipt["source_frames"] = json!(track.frames());
            receipt["clips"] = json!(edit_track.clips.len());
            receipt["xml"] = json!(timeline.to_xml().map_err(|e| e.to_string())?);
            Ok(receipt)
        }
        "capture_playbooks" => {
            use crate::capture_playbooks::{Action, ActionExecutor, Playbook, VariableTable};
            struct Executor(Mutex<Soundtrack>);
            impl ActionExecutor for Executor {
                fn execute(&self, action: &Action, _vars: &VariableTable) -> Result<(), String> {
                    let mut track = self.0.lock().map_err(|_| "Capture lock poisoned")?;
                    let arg = |key: &str| {
                        action
                            .arguments
                            .iter()
                            .find(|(k, _)| k == key)
                            .map(|(_, v)| v.as_str())
                            .ok_or_else(|| format!("Missing {key}"))
                    };
                    match action.command.as_str() {
                        "trim" => {
                            let start: u64 =
                                arg("start_ms")?.parse().map_err(|_| "Invalid start_ms")?;
                            let end: u64 = arg("end_ms")?.parse().map_err(|_| "Invalid end_ms")?;
                            let a = usize::try_from(
                                u128::from(start) * u128::from(track.sample_rate) / 1000,
                            )
                            .map_err(|_| "Range overflow")?;
                            let b = usize::try_from(
                                u128::from(end) * u128::from(track.sample_rate) / 1000,
                            )
                            .map_err(|_| "Range overflow")?;
                            *track = cut(&track, a, b)?;
                            Ok(())
                        }
                        "gain" => {
                            let level: f32 = arg("level")?.parse().map_err(|_| "Invalid level")?;
                            if !level.is_finite() || level < 0.0 {
                                return Err("Invalid level".into());
                            }
                            for sample in &mut track.samples {
                                *sample = (*sample * level).clamp(-1.0, 1.0);
                            }
                            Ok(())
                        }
                        _ => Err(format!("Unsupported action {}", action.command)),
                    }
                }
            }
            let playbook = Playbook::parse(field(x, "text")?).map_err(|e| e.to_string())?;
            let executor = Executor(Mutex::new(source(x)?));
            let report = crate::capture_playbooks::run(&playbook, &VariableTable::new(), &executor)
                .map_err(|e| e.to_string())?;
            if !report.failures.is_empty() {
                return Err(format!("Playbook action failed: {:?}", report.failures));
            }
            if report.actions_run == 0 {
                return Err("Playbook executed no actions".into());
            }
            let track = executor
                .0
                .into_inner()
                .map_err(|_| "Capture lock poisoned")?;
            let mut receipt = output(x, &track)?;
            receipt["actions_run"] = json!(report.actions_run);
            receipt["triggers_fired"] = json!(report.triggers_fired);
            Ok(receipt)
        }
        "hotkey_macros" => {
            let mut track = source(x)?;
            let stroke = crate::hotkey_macros::KeyStroke::parse(field(x, "stroke")?)?.to_string();
            let bindings = x
                .get("bindings")
                .and_then(Value::as_object)
                .ok_or("Missing bindings")?;
            let action = bindings.get(&stroke).ok_or("Unbound stroke")?;
            let op = crate::hotkey_macros::Operation::from_json(action)?;
            match op {
                crate::hotkey_macros::Operation::ToggleSourceMute => track.samples.fill(0.0),
                _ => return Err("Action is not a WAV edit".into()),
            }
            let mut receipt = output(x, &track)?;
            receipt["dispatched"] = json!(op.to_json());
            Ok(receipt)
        }
        "proxy_smartrender" => {
            let track = source(x)?;
            let rate = |key| u32::try_from(integer(x, key)?).map_err(|_| format!("Invalid {key}"));
            let source_rate = crate::proxy_smartrender::FrameRate::new(
                rate("source_rate")?,
                rate("source_den")?,
            )?;
            let proxy_rate =
                crate::proxy_smartrender::FrameRate::new(rate("proxy_rate")?, rate("proxy_den")?)?;
            let requested = integer(x, "frame")?;
            let mapped = source_rate.containing_frame(&proxy_rate, requested)?;
            let start = frame_to_sample(
                mapped,
                integer(x, "source_rate")?,
                integer(x, "source_den")?,
                track.sample_rate,
            )?;
            let end = frame_to_sample(
                mapped.checked_add(1).ok_or("Frame overflow")?,
                integer(x, "source_rate")?,
                integer(x, "source_den")?,
                track.sample_rate,
            )?
            .min(track.frames());
            let segment = cut(&track, start, end)?;
            let mut receipt = output(x, &segment)?;
            receipt["frame"] = json!(mapped);
            receipt["source_frames"] = json!(track.frames());
            Ok(receipt)
        }
        "media_organizer" => {
            let track = source(x)?;
            let path = x
                .get("source_path")
                .and_then(Value::as_str)
                .or_else(|| x.get("source").and_then(Value::as_str))
                .ok_or("Missing source_path")?;
            let tags = crate::media_organizer::auto_tag(Path::new(path));
            let mut receipt = output(x, &track)?;
            add_wave_tags(Path::new(field(x, "output")?), &tags)?;
            receipt["title"] = json!(tags.title);
            receipt["artist"] = json!(tags.artist);
            receipt["album"] = json!(tags.album);
            receipt["track"] = json!(tags.track);
            Ok(receipt)
        }
        _ => Err(format!("Unknown edit operation {name}")),
    }
}
