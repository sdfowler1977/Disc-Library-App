// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Labeled application tracks. Studio and audio-only recording use the same
//! session provider. Each output has its own writer, lifetime and failure.
mod destination;
mod encoding;
mod source;
use destination::Destination;
#[cfg(windows)]
use disc_os_ffi::audio_sessions::MuteGuard;
#[cfg(target_os = "linux")]
use disc_os_ffi::pipewire_audio::MuteGuard;
use disc_os_ffi::stop_signal::{reraise_stop, stop_requested, StopSignalGuard};
use encoding::{
    aac_bitrate_bounds, default_aac_bitrate_kbps, validate_format_compatibility, Encoder,
    AAC_GLOBAL_MAX_KBPS, AAC_GLOBAL_MIN_KBPS,
};
use serde_json::{json, Value};
pub(crate) use source::AppStream;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

type R<T> = Result<T, String>;
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn text<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() && !s.contains('\0') => Ok(Some(s.trim())),
        Some(Value::String(_)) => Err(format!("The {key} must not be blank or contain NUL.")),
        _ => Err(format!("The {key} must be text.")),
    }
}
fn toggle(input: &Value, key: &str, default: bool) -> R<bool> {
    input.get(key).map_or(Ok(default), |v| {
        v.as_bool()
            .ok_or_else(|| format!("{key} must be a truth value."))
    })
}
fn number(input: &Value, key: &str, default: u64) -> R<u64> {
    input.get(key).map_or(Ok(default), |v| {
        v.as_u64()
            .ok_or_else(|| format!("{key} must be a whole number."))
    })
}

fn duration(input: &Value) -> R<Option<Duration>> {
    input
        .get("duration_ms")
        .map(|v| {
            let ms = v
                .as_u64()
                .ok_or("duration_ms must be a whole number of milliseconds.")?;
            if ms == 0 {
                return Err("duration_ms must be at least 1; omit it to record until stop.".into());
            }
            Ok(Duration::from_millis(ms))
        })
        .transpose()
}

struct Request {
    label: String,
    format: String,
    depth: u16,
    bitrate: Option<u32>,
    mute: bool,
    duration: Option<Duration>,
    path: PathBuf,
    replace: bool,
}
impl Request {
    fn parse(input: &Value) -> R<Self> {
        let capture_format = source::validate(input)?;
        let format = text(input, "format")?.unwrap_or("wav").to_ascii_lowercase();
        if !matches!(format.as_str(), "wav" | "flac" | "aac") {
            return Err("Unsupported per-app audio format. Choose wav, flac or aac.".into());
        }
        let path =
            Path::new(text(input, "output")?.ok_or("The start action needs an output path.")?)
                .to_path_buf();
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(&format))
        {
            return Err(format!("The output path must end in .{format}."));
        }
        let source = text(input, "audio_source").map_err(|_| "The audio source must be text.")?;
        match source.unwrap_or("system_loopback").to_ascii_lowercase().as_str() {
            "per_application" => {},
            "system_loopback" => return Err("The capture audio source is system loopback. Select per_application for application audio.".into()),
            _ => return Err("Unsupported capture audio source. Choose system_loopback or per_application.".into())
        }
        let depth = number(input, "bit_depth", 16)?;
        if !matches!(depth, 16 | 24 | 32) {
            return Err("bit_depth must be 16, 24 or 32.".into());
        }
        let explicit_bitrate = match input.get("bitrate_kbps") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let kbps = v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or("bitrate_kbps must be a whole number.")?;
                if !(AAC_GLOBAL_MIN_KBPS..=AAC_GLOBAL_MAX_KBPS).contains(&kbps) {
                    return Err(format!(
                        "bitrate_kbps must be between {AAC_GLOBAL_MIN_KBPS} and {AAC_GLOBAL_MAX_KBPS} kbps."
                    ));
                }
                Some(kbps)
            }
        };
        if let (Some(rate), Some(ch)) = (capture_format.sample_rate, capture_format.channels) {
            validate_format_compatibility(&format, rate, ch, depth as u16)?;
            if format == "aac" {
                if let Some(kbps) = explicit_bitrate {
                    let (min_kbps, max_kbps) = aac_bitrate_bounds(rate, ch);
                    if !(min_kbps..=max_kbps).contains(&kbps) {
                        return Err(format!(
                            "bitrate_kbps must be between {min_kbps} and {max_kbps} kbps for {rate} Hz {ch}-channel AAC-LC (6144 bits per channel per block)."
                        ));
                    }
                }
            }
        } else if let Some(rate) = capture_format.sample_rate {
            validate_format_compatibility(&format, rate, 1, depth as u16)?;
        } else if let Some(ch) = capture_format.channels {
            validate_format_compatibility(&format, 48_000, ch, depth as u16)?;
        }
        let label = text(input, "label")?.unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
        });
        if label.trim().is_empty() || label.chars().any(char::is_control) {
            return Err("Invalid track label.".into());
        }
        Ok(Self {
            label: label.into(),
            format,
            depth: depth as u16,
            bitrate: explicit_bitrate,
            mute: toggle(input, "mute_speakers", true)?,
            duration: duration(input)?,
            path,
            replace: toggle(input, "overwrite", false)?,
        })
    }

    fn effective_bitrate(&self, sample_rate: u32, channels: u16) -> u32 {
        self.bitrate
            .unwrap_or_else(|| default_aac_bitrate_kbps(sample_rate, channels))
    }
}

// The endpoint and signal dispositions are process resources. Keep the
// original guards alive across arbitrary stop order and failed starts.
static MUTE: Mutex<Option<(MuteGuard, bool, usize)>> = Mutex::new(None);
static SIGNAL: Mutex<Option<(StopSignalGuard, usize)>> = Mutex::new(None);

struct Signals;
impl Signals {
    fn acquire() -> Self {
        let mut slot = lock(&SIGNAL);
        slot.get_or_insert_with(|| (StopSignalGuard::install(), 0))
            .1 += 1;
        Self
    }
}
impl Drop for Signals {
    fn drop(&mut self) {
        let mut slot = lock(&SIGNAL);
        if let Some((_, count)) = slot.as_mut() {
            *count -= 1;
            if *count == 0 {
                *slot = None;
                drop(slot);
                if stop_requested() {
                    reraise_stop();
                }
            }
        }
    }
}
struct Speakers {
    enabled: bool,
    previous: bool,
}
impl Speakers {
    fn acquire(enabled: bool) -> R<Self> {
        if !enabled {
            return Ok(Self {
                enabled,
                previous: false,
            });
        }
        let mut slot = lock(&MUTE);
        let previous = if let Some((_, previous, count)) = slot.as_mut() {
            *count += 1;
            *previous
        } else {
            let (guard, prior) = MuteGuard::mute_default_speakers()?;
            *slot = Some((guard, prior, 1));
            prior
        };
        Ok(Self { enabled, previous })
    }
    fn release(&mut self) -> R<bool> {
        let mut slot = lock(&MUTE);
        if std::mem::take(&mut self.enabled) {
            if let Some((guard, _, count)) = slot.as_mut() {
                *count -= 1;
                if *count == 0 {
                    let result = guard.try_restore();
                    *slot = None;
                    result?;
                }
            }
        }
        Ok(slot.is_some())
    }
}
impl Drop for Speakers {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

struct Track {
    path: PathBuf,
    stop: AtomicBool,
    status: Mutex<Value>,
    finished: Mutex<Option<R<Value>>>,
    changed: Condvar,
}
static TRACKS: Mutex<BTreeMap<String, Arc<Track>>> = Mutex::new(BTreeMap::new());
impl Track {
    fn wait(&self) -> R<Value> {
        let mut result = lock(&self.finished);
        while result.is_none() {
            result = self.changed.wait(result).unwrap_or_else(|p| p.into_inner());
        }
        result.as_ref().unwrap().clone()
    }
}
fn take_result(label: &str, track: &Arc<Track>) -> R<Value> {
    let result = track.wait();
    let mut tracks = lock(&TRACKS);
    if tracks
        .get(label)
        .is_some_and(|current| Arc::ptr_eq(current, track))
    {
        tracks.remove(label);
    }
    result
}

fn record(
    mut stream: AppStream,
    mut encoder: Encoder,
    destination: Destination,
    mut speakers: Speakers,
    track: &Track,
    duration: Option<Duration>,
) -> R<Value> {
    let start = Instant::now();
    let sample_rate = stream.sample_rate();
    let channels = usize::from(stream.channels().max(1));
    let mut frames = 0u64;
    loop {
        let samples = stream.read()?;
        if !samples.is_empty() {
            encoder.write(&samples)?;
            frames = frames
                .checked_add((samples.len() / channels) as u64)
                .ok_or("Recording frame count overflow")?;
        }
        let elapsed = start.elapsed();
        {
            let mut status = lock(&track.status);
            status["pid"] = json!(stream.pid());
            status["attached"] = json!(stream.attached());
            status["frames_captured"] = json!(frames);
            status["elapsed_ms"] = json!(elapsed.as_millis());
        }
        if stop_requested()
            || track.stop.load(Ordering::Acquire)
            || duration.is_some_and(|d| elapsed >= d)
        {
            break;
        }
        let quantum = Duration::from_millis(10);
        std::thread::sleep(duration.map_or(quantum, |d| d.saturating_sub(elapsed).min(quantum)));
    }
    drop(stream);
    let restoration = speakers.release();
    let bytes = destination.publish(encoder.finish()?)?;
    let still_muted = restoration.map_err(|e| {
        format!(
            "Recording saved to {} but speaker restoration failed: {e}",
            track.path.display()
        )
    })?;
    let mut report = lock(&track.status).clone();
    report["status"] = json!("stopped");
    report["recording"] = json!(false);
    report["frames"] = json!(frames);
    report["bytes"] = json!(bytes);
    report["duration_seconds"] = json!(frames as f64 / f64::from(sample_rate));
    report["interrupted"] = json!(stop_requested());
    report["restored_mute"] = json!(still_muted || speakers.previous);
    report["mute_held_by_other_track"] = json!(still_muted);
    Ok(report)
}

fn start(input: &Value) -> R<Value> {
    let request = Request::parse(input)?;
    // Reserve a private sibling before opening any audio device. Preflight
    // also runs for compressed audio and explicitly authorized replacement.
    let (destination, file) = Destination::prepare(&request.path, request.replace)?;
    let label = request.label.clone();
    let signals = Signals::acquire();
    let stream = AppStream::open(input)?;
    let sample_rate = stream.sample_rate();
    let channels = stream.channels();
    let channel_map = stream.channel_map().to_vec();
    let channel_layout = stream.channel_layout();
    let bitrate = request.effective_bitrate(sample_rate, channels);
    let encoder = Encoder::new(
        file,
        &request.format,
        sample_rate,
        channels,
        &channel_map,
        request.depth,
        bitrate,
    )?;
    let mut tracks = lock(&TRACKS);
    if tracks.contains_key(&label) {
        return Err(format!("Track {label:?} already exists; stop it first."));
    }
    if tracks.values().any(|t| t.path == destination.path) {
        return Err("A recording already owns this output.".into());
    }
    let speakers = Speakers::acquire(request.mute)?;
    let mut initial = json!({
        "status": "recording",
        "recording": true,
        "pid": stream.pid(),
        "label": label,
        "mode": stream.mode(),
        "output": request.path,
        "format": request.format,
        "sample_rate": sample_rate,
        "channels": channels,
        "channel_layout": channel_layout,
        "channel_map": channel_map,
        "muted_speakers": request.mute,
        "previous_mute": speakers.previous,
        "frames_captured": 0,
        "attached": true,
        "queue_limit_samples": stream.sample_limit()
    });
    if request.format == "aac" {
        initial["bitrate_kbps"] = json!(bitrate);
    } else {
        initial["bit_depth"] = json!(request.depth);
    }
    let track = Arc::new(Track {
        path: destination.path.clone(),
        stop: AtomicBool::new(false),
        status: Mutex::new(initial.clone()),
        finished: Mutex::new(None),
        changed: Condvar::new(),
    });
    let worker = Arc::clone(&track);
    std::thread::Builder::new()
        .name("application recording".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                record(
                    stream,
                    encoder,
                    destination,
                    speakers,
                    &worker,
                    request.duration,
                )
            }))
            .unwrap_or_else(|_| Err("The application audio worker stopped unexpectedly.".into()));
            // Restore the prior signal disposition and re-raise any captured
            // interrupt before waking callers waiting on `finished`, so a
            // one-shot process with default disposition exits on that signal
            // after finalizing rather than racing out with status 0.
            drop(signals);
            *lock(&worker.finished) = Some(result);
            worker.changed.notify_all();
        })
        .map_err(|e| format!("Cannot start application recording: {e}"))?;
    tracks.insert(label.clone(), track.clone());
    drop(tracks);
    if request.duration.is_some() {
        take_result(&label, &track)
    } else {
        Ok(initial)
    }
}

pub(crate) fn wait_for_console(label: &str) -> R<Value> {
    let track = lock(&TRACKS)
        .get(label)
        .cloned()
        .ok_or("Recording already ended")?;
    take_result(label, &track)
}

/// Finish and publish all remaining tracks on window close or server exit.
/// Dropping the static registry at process exit would strand the mute guard.
pub(crate) fn shutdown() -> R<()> {
    inspect(None, true, true).map(|_| ())
}

fn inspect(label: Option<&str>, stop: bool, closing: bool) -> R<Value> {
    let selected: Vec<_> = lock(&TRACKS)
        .iter()
        .filter(|(k, _)| label.is_none_or(|l| l == k.as_str()))
        .map(|(k, t)| (k.clone(), Arc::clone(t)))
        .collect();
    if selected.is_empty() {
        if stop && !closing {
            return Err("No per-app audio recording is active for this selection.".into());
        }
        return Ok(json!({"status":"idle","recording":false}));
    }
    if stop {
        for (_, track) in &selected {
            track.stop.store(true, Ordering::Release);
        }
    }
    let mut reports = Vec::new();
    let mut errors = Vec::new();
    for (name, track) in selected {
        if stop || lock(&track.finished).is_some() {
            match take_result(&name, &track) {
                Ok(value) => reports.push(value),
                Err(e) => errors.push(format!("{name}: {e}")),
            }
        } else {
            reports.push(lock(&track.status).clone());
        }
    }
    if !errors.is_empty() {
        return Err(errors.join(", "));
    }
    if reports.len() == 1 {
        return Ok(reports.remove(0));
    }
    let active = reports.iter().any(|r| r["recording"] == true);
    Ok(json!({"status":if active{"recording"}else{"stopped"},"recording":active,"tracks":reports}))
}

pub(crate) fn validate_request(input: &Value) -> R<()> {
    match text(input, "action")?
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "start" => Request::parse(input).map(|_| ()),
        "list_sessions" | "stop" | "status" => Ok(()),
        _ => Err("Choose list_sessions, start, stop or status.".into()),
    }
}

pub fn operation(input: &Value) -> R<Value> {
    match text(input, "action")?
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "list_sessions" => source::list_sessions(),
        "start" => start(input),
        "stop" => inspect(text(input, "label")?, true, false),
        "status" => inspect(text(input, "label")?, false, false),
        _ => Err("Choose list_sessions, start, stop or status.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duration_uses_elapsed_time_for_the_full_positive_integer_range() {
        for millis in [1, 3_600_001, u64::MAX] {
            assert_eq!(
                duration(&json!({"duration_ms":millis}))
                    .unwrap()
                    .unwrap()
                    .as_millis(),
                u128::from(millis)
            );
        }
        assert!(duration(&json!({"duration_ms":0})).is_err());
    }

    #[test]
    fn sample_rate_limits_follow_container_and_codec_specs() {
        // WAV allows sample rates above FLAC's 655,350 Hz ceiling up to 32-bit byte-rate limit.
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "wav",
            "output": "dxd.wav",
            "bit_depth": 24,
            "sample_rate": 768_000,
            "channels": 6,
        }))
        .is_ok());
        // WAV rejects rates whose byte rate overflows the 32-bit RIFF/RF64 fmt header.
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "wav",
            "output": "overflow.wav",
            "bit_depth": 32,
            "sample_rate": 700_000_000,
            "channels": 2,
        }))
        .is_err());
        // FLAC keeps its RFC 9639 655,350 Hz maximum.
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "flac",
            "output": "max.flac",
            "sample_rate": 655_350,
        }))
        .is_ok());
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "flac",
            "output": "over.flac",
            "sample_rate": 655_351,
        }))
        .is_err());
        // AAC keeps its ISO/IEC 14496-3 ADTS sample-rate table.
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "aac",
            "output": "hi.aac",
            "sample_rate": 96_000,
        }))
        .is_ok());
        assert!(validate_request(&json!({
            "action": "start",
            "pid": 42,
            "audio_source": "per_application",
            "format": "aac",
            "output": "over.aac",
            "sample_rate": 192_000,
        }))
        .is_err());
    }
}
