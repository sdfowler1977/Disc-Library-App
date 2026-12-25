//! Per-application audio capture and speaker mute while recording.
//!
//! This operation enumerates the processes that are producing audio on the
//! system session API (PipeWire on Linux), captures one target process's
//! audio output per-node, and - unless asked not to - mutes the default
//! speakers for the duration of the recording so the captured program does
//! not also play through the monitors. The previous mute state is always
//! restored when the recording stops, fails, or is interrupted.
//!
//! The capture itself lives in [`disc_os_ffi::pipewire_audio`], which opens
//! an input stream linked to the target process's output node. Captured PCM
//! is encoded to a real file as WAV, FLAC, or AAC-LC.
//!
//! # Actions
//!
//! - `list_sessions` enumerates the audio-producing processes.
//! - `start` begins recording one process. The `mode` field chooses whether
//!   the recording covers that process alone (`exclude_tree`) or its whole
//!   process tree (`include_tree`). When `duration_ms` is given the
//!   recording is self-contained: it blocks for that long, then writes the
//!   file and restores the speakers. Otherwise the recording stays active
//!   until `stop` ends it.
//! - `stop` ends the active recording and writes its file.
//! - `status` reports the active recording, or that none is running.
//!
//! # Interrupts
//!
//! An interrupt signal - SIGINT or SIGTERM on Unix, Ctrl+C or Ctrl+Break on
//! Windows - ends a running recording early: the capture stops, the file is
//! written with what was captured, the speakers are restored, and the
//! recording reports `interrupted` so the result says the recording was cut
//! short rather than run to its end. The process then ends the way it would
//! have ended on that signal.
//!
//! # Capture audio source
//!
//! The saved `capture.audio_source` preference - filled into the request
//! when the request omits it - names where recorded audio comes from. Only
//! `per_application` records here; the standing `system_loopback` default
//! belongs to the product's system-mix recording and is refused with an
//! explanation so it stays untouched.
//!
//! # Strict input
//!
//! Every request is validated, never clamped: an unknown field, a wrong type,
//! a non-positive `pid`, or an out-of-range `duration_ms` is refused with an
//! explanation rather than silently corrected.

use disc_os_ffi::pipewire_audio::{enumerate_sessions, MuteGuard, PerAppCapture};
use disc_os_ffi::stop_signal::{reraise_stop, stop_requested, StopSignalGuard};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

/// The longest single recording `duration_ms` may name: one hour.
const MAX_DURATION_MS: u64 = 3_600_000;

/// The container and codec a recording is written in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AudioFormat {
    Wav,
    Flac,
    Aac,
}

impl AudioFormat {
    fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "aac" => Ok(Self::Aac),
            other => Err(format!(
                "Unsupported per-app audio format {other:?}; expected wav, flac or aac."
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Aac => "aac",
        }
    }
}

/// Whether a recording covers the target process alone or its whole process
/// tree.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProcessTreeMode {
    Include,
    Exclude,
}

impl ProcessTreeMode {
    fn name(self) -> &'static str {
        match self {
            Self::Include => "include_tree",
            Self::Exclude => "exclude_tree",
        }
    }
}

/// Where the recorded audio comes from: the whole system mix - the product's
/// standing default - or one application's output nodes. Per-app recording
/// proceeds only under [`AudioSource::PerApplication`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum AudioSource {
    SystemLoopback,
    PerApplication,
}

impl AudioSource {
    fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "system_loopback" => Ok(Self::SystemLoopback),
            "per_application" => Ok(Self::PerApplication),
            other => Err(format!(
                "Unsupported capture audio source {other:?}; expected system_loopback or per_application."
            )),
        }
    }
}

/// A recording left active by `start` without a `duration_ms`, waiting for
/// `stop` to finalize it.
struct ActiveRecording {
    capture: PerAppCapture,
    mute_guard: Option<MuteGuard>,
    previous_mute: bool,
    sample_rate: u32,
    channels: u16,
    format: AudioFormat,
    output: PathBuf,
    pid: u32,
    mode: ProcessTreeMode,
    muted: bool,
    started: Instant,
    stop_guard: StopSignalGuard,
}

/// The one recording this process can hold active at a time. A `static`
/// because the CLI and the served MCP surface each dispatch operations as
/// plain function calls; the mutex makes the hand-off between `start`,
/// `status` and `stop` safe from any thread the server runs them on.
static RECORDING: Mutex<Option<ActiveRecording>> = Mutex::new(None);

fn lock_recording() -> MutexGuard<'static, Option<ActiveRecording>> {
    RECORDING.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The report of the recording an interrupt ended. The watcher that ends the
/// recording has no caller to hand its result to, so the report waits here
/// until the next `status` or `stop` delivers it.
static INTERRUPTED: Mutex<Option<Value>> = Mutex::new(None);

fn lock_interrupted() -> MutexGuard<'static, Option<Value>> {
    INTERRUPTED.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Watch the process-wide interrupt flag while a recording is active. When
/// an interrupt arrives the watcher ends the recording - the capture, the
/// output file and the speakers are all finalized - and re-raises the signal
/// so the process ends the way the application would have ended it.
fn spawn_stop_watcher() {
    std::thread::spawn(|| {
        loop {
            if stop_requested() {
                break;
            }
            if lock_recording().is_none() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if let Some(recording) = lock_recording().take() {
            let value = finalize(
                recording.pid,
                &recording.capture,
                recording.mute_guard.as_ref(),
                &recording.output,
                recording.format,
                recording.sample_rate,
                recording.channels,
                recording.mode,
                recording.muted,
                recording.previous_mute,
                true,
            );
            if let Ok(value) = value {
                *lock_interrupted() = Some(value);
            }
        }
        reraise_stop();
    });
}

/// Run one per-app audio request. The input has already passed the
/// dispatch-level field checks; this validates types and ranges and carries
/// out the named action.
pub fn operation(input: &Value) -> R<Value> {
    let action = match input.get("action") {
        None | Some(Value::Null) => {
            return Err(
                "The per-app audio operation needs an action: list_sessions, start, stop or status."
                    .into(),
            );
        }
        Some(Value::String(text)) => text.trim().to_ascii_lowercase(),
        Some(_) => return Err("The per-app audio action must be text.".into()),
    };
    match action.as_str() {
        "list_sessions" => list_sessions(),
        "start" => start(input),
        "stop" => stop(),
        "status" => status(),
        other => Err(format!("The per-app audio operation has no {other} action.")),
    }
}

/// Enumerate the audio-producing processes the session API reports.
fn list_sessions() -> R<Value> {
    let sessions = enumerate_sessions()?;
    let entries: Vec<Value> = sessions
        .iter()
        .map(|session| {
            json!({
                "pid": session.pid,
                "name": session.name,
                "node_id": session.node_id,
                "detail": session.detail,
            })
        })
        .collect();
    Ok(json!({
        "status": "ok",
        "count": entries.len(),
        "sessions": entries,
    }))
}

/// Begin a recording of one process. With `duration_ms` the recording is
/// self-contained and blocks until it has run; otherwise it stays active for
/// a later `stop`.
fn start(input: &Value) -> R<Value> {
    let pid = require_pid(input)?;
    let audio_source = optional_audio_source(input)?;
    let mode = optional_mode(input)?;
    let format = optional_format(input)?;
    let output = require_output(input, format)?;
    let mute_speakers = optional_mute_speakers(input)?;
    let duration_ms = optional_duration_ms(input)?;

    // Only the per_application source records here: the standing system
    // loopback default belongs to the product's system-mix recording and
    // stays untouched, so this operation names its source explicitly.
    if audio_source == AudioSource::SystemLoopback {
        return Err(
            "The capture audio source is system loopback. Per-app audio recording needs the \
             per_application source: set capture.audio_source to per_application or pass \
             audio_source per_application in this request."
                .into(),
        );
    }

    // include_tree follows the process tree down from the target; the tree
    // is read from the kernel's process table, never from an external program.
    let targets = match mode {
        ProcessTreeMode::Include => process_tree(pid),
        ProcessTreeMode::Exclude => vec![pid],
    };

    let (mute_guard, previous_mute) = begin_mute(mute_speakers)?;
    let started = if targets.len() == 1 {
        PerAppCapture::start(targets[0])
    } else {
        PerAppCapture::start_multi(&targets)
    };
    let (capture, sample_rate, channels) = match started {
        Ok(started) => started,
        Err(error) => {
            // Dropping the guard restores the speakers even on failure.
            drop(mute_guard);
            return Err(error);
        }
    };

    // The interrupt guard owns the process-wide signal handler for the
    // recording. An interrupt sets the shared flag; the recording path polls
    // it, finalizes what was captured, and re-raises the signal so the
    // process ends the way it would have ended on that signal.
    let stop_guard = StopSignalGuard::install();

    if let Some(duration_ms) = duration_ms {
        // Wait for the requested duration, polling the interrupt flag so an
        // interrupt ends the recording early instead of running it out.
        let deadline = Instant::now() + Duration::from_millis(duration_ms);
        loop {
            if stop_requested() {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(50)));
        }
        let interrupted = stop_requested();
        let result = finalize(
            pid,
            &capture,
            mute_guard.as_ref(),
            &output,
            format,
            sample_rate,
            channels,
            mode,
            mute_speakers,
            previous_mute,
            interrupted,
        );
        drop(capture);
        drop(mute_guard);
        // Restore the signal dispositions before the signal is re-raised, so
        // the process ends the way the application would have ended it.
        drop(stop_guard);
        reraise_stop();
        return result;
    }

    let output_display = output.display().to_string();
    let mut slot = lock_recording();
    if slot.is_some() {
        drop(capture);
        drop(mute_guard);
        return Err("A per-app audio recording is already active; stop it first.".into());
    }
    *slot = Some(ActiveRecording {
        capture,
        mute_guard,
        previous_mute,
        sample_rate,
        channels,
        format,
        output,
        pid,
        mode,
        muted: mute_speakers,
        started: Instant::now(),
        stop_guard,
    });
    drop(slot);
    spawn_stop_watcher();
    Ok(json!({
        "status": "recording",
        "pid": pid,
        "mode": mode.name(),
        "output": output_display,
        "format": format.name(),
        "sample_rate": sample_rate,
        "channels": channels,
        "muted_speakers": mute_speakers,
        "previous_mute": previous_mute,
    }))
}

/// End the active recording, write its file, and restore the speakers.
fn stop() -> R<Value> {
    let recording = {
        let mut slot = lock_recording();
        match slot.take() {
            Some(recording) => recording,
            None => {
                // An interrupt may have already ended the recording; report
                // what it wrote before claiming none ever ran.
                if let Some(value) = lock_interrupted().take() {
                    return Ok(value);
                }
                return Err("No per-app audio recording is active.".to_string());
            }
        }
    };
    let ActiveRecording {
        capture,
        mute_guard,
        previous_mute,
        sample_rate,
        channels,
        format,
        output,
        pid,
        mode,
        muted,
        started: _,
        stop_guard,
    } = recording;
    let interrupted = stop_requested();
    let result = finalize(
        pid,
        &capture,
        mute_guard.as_ref(),
        &output,
        format,
        sample_rate,
        channels,
        mode,
        muted,
        previous_mute,
        interrupted,
    );
    drop(capture);
    drop(mute_guard);
    drop(stop_guard);
    result
}

/// Report the active recording, or that none is running.
fn status() -> R<Value> {
    let slot = lock_recording();
    if let Some(recording) = slot.as_ref() {
        return Ok(json!({
            "status": "recording",
            "recording": true,
            "pid": recording.pid,
            "mode": recording.mode.name(),
            "output": recording.output.display().to_string(),
            "format": recording.format.name(),
            "sample_rate": recording.sample_rate,
            "channels": recording.channels,
            "frames_captured": recording.capture.frames_captured(),
            "elapsed_ms": recording.started.elapsed().as_millis(),
            "muted_speakers": recording.muted,
            "previous_mute": recording.previous_mute,
        }));
    }
    drop(slot);
    // An interrupt may have already ended the recording; report what it
    // wrote until this report consumes it.
    if let Some(value) = lock_interrupted().take() {
        return Ok(value);
    }
    Ok(json!({
        "status": "idle",
        "recording": false,
    }))
}

/// Mute the default speakers unless the request opts out. Returns the guard
/// (whose `Drop` restores the previous mute state) and that previous state.
fn begin_mute(mute_speakers: bool) -> R<(Option<MuteGuard>, bool)> {
    if !mute_speakers {
        return Ok((None, false));
    }
    let (guard, previous_mute) = MuteGuard::mute_default_speakers()?;
    Ok((Some(guard), previous_mute))
}

/// Drain the capture, encode it to the output file, and restore the speakers.
/// The guard is restored here on success and by its `Drop` on every failure
/// path, so the previous mute state always comes back.
fn finalize(
    pid: u32,
    capture: &PerAppCapture,
    mute_guard: Option<&MuteGuard>,
    output: &Path,
    format: AudioFormat,
    sample_rate: u32,
    channels: u16,
    mode: ProcessTreeMode,
    muted: bool,
    previous_mute: bool,
    interrupted: bool,
) -> R<Value> {
    let channel_count = usize::from(channels).max(1);
    let samples = capture.drain_samples();
    let frames = samples.len() / channel_count;
    let bytes = encode(output, format, sample_rate, channel_count, &samples)?;
    if let Some(guard) = mute_guard {
        guard.restore();
    }
    let duration_seconds = if sample_rate > 0 {
        (frames as f64 / sample_rate as f64 * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    Ok(json!({
        "status": "stopped",
        "pid": pid,
        "mode": mode.name(),
        "output": output.display().to_string(),
        "format": format.name(),
        "sample_rate": sample_rate,
        "channels": channels,
        "frames": frames,
        "duration_seconds": duration_seconds,
        "bytes": bytes,
        "muted_speakers": muted,
        "previous_mute": previous_mute,
        "restored_mute": previous_mute,
        "interrupted": interrupted,
    }))
}

/// Write the captured samples to `output` in the chosen format and report the
/// file size.
fn encode(
    output: &Path,
    format: AudioFormat,
    sample_rate: u32,
    channels: usize,
    samples: &[f32],
) -> R<u64> {
    match format {
        AudioFormat::Wav => {
            let track =
                crate::audio_mastering::Soundtrack::new(sample_rate, channels, samples.to_vec());
            crate::audio_mastering::write_wave(output, &track, crate::audio_mastering::WaveFormat::Pcm16)
                .map_err(|error| format!("The WAV recording could not be written: {error}"))?;
        }
        AudioFormat::Flac => {
            crate::container_recording::write_flac_file(output, sample_rate, channels, 16, samples)
                .map_err(|error| format!("The FLAC recording could not be written: {error}"))?;
        }
        AudioFormat::Aac => write_aac(output, sample_rate, channels, samples)?,
    }
    std::fs::metadata(output)
        .map(|meta| meta.len())
        .map_err(|error| {
            format!("The recording was written but could not be inspected: {error}")
        })
}

/// Encode the samples as an AAC-LC elementary stream wrapped in ADTS frames,
/// the form a bare `.aac` file takes.
fn write_aac(output: &Path, sample_rate: u32, channels: usize, samples: &[f32]) -> R<()> {
    use crate::media_pipeline::aac::AacEncoder;
    let channel_count = channels.max(1);
    let pcm: Vec<i16> = samples
        .iter()
        .map(|&sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    // The encoder consumes whole 1024-sample frames; pad the tail so the last
    // partial frame is not dropped and the duration stays honest.
    let stride = 1024usize.saturating_mul(channel_count);
    let mut pcm = pcm;
    if !pcm.is_empty() && stride > 0 && pcm.len() % stride != 0 {
        let pad = stride - pcm.len() % stride;
        pcm.resize(pcm.len() + pad, 0);
    }
    let encoder = AacEncoder::new(sample_rate, channel_count as u16, 192);
    let frames = encoder.encode_pcm(&pcm, 0);
    let mut document: Vec<u8> = Vec::new();
    for frame in &frames {
        document.extend_from_slice(&adts_header(sample_rate, channel_count as u8, frame.data.len()));
        document.extend_from_slice(&frame.data);
    }
    std::fs::write(output, document)
        .map_err(|error| format!("The AAC recording could not be written: {error}"))
}

/// The seven-byte ADTS header for one raw AAC frame with protection_absent.
fn adts_header(sample_rate: u32, channels: u8, raw_len: usize) -> [u8; 7] {
    let sampling_frequency_index = match sample_rate {
        96000 => 0u8,
        88200 => 1,
        64000 => 2,
        48000 => 3,
        44100 => 4,
        32000 => 5,
        24000 => 6,
        22050 => 7,
        16000 => 8,
        12000 => 9,
        11025 => 10,
        8000 => 11,
        _ => 3,
    };
    let frame_length = (raw_len + 7) as u32;
    let channel_configuration = u16::from(channels);
    let mut header = [0u8; 7];
    header[0] = 0xFF;
    header[1] = 0xF1;
    header[2] = (1u8 << 6)
        | ((sampling_frequency_index & 0x0F) << 2)
        | (((channel_configuration >> 2) & 0x01) as u8);
    header[3] = ((((channel_configuration as u32) & 0x03) << 6) | ((frame_length >> 11) & 0x03)) as u8;
    header[4] = ((frame_length >> 3) & 0xFF) as u8;
    header[5] = (((frame_length & 0x07) << 5) | 0x1F) as u8;
    header[6] = 0xFC;
    header
}

/// The target process id: a whole number in `1..=u32::MAX`, never clamped.
fn require_pid(input: &Value) -> R<u32> {
    match input.get("pid") {
        None | Some(Value::Null) => Err("The per-app audio start action needs a pid.".into()),
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                "The pid must be a whole number between 1 and 4294967295.".to_string()
            }),
        Some(_) => Err("The pid must be a whole number.".into()),
    }
}

/// The output format, defaulting to WAV when the request omits it.
fn optional_format(input: &Value) -> R<AudioFormat> {
    match input.get("format") {
        None | Some(Value::Null) => Ok(AudioFormat::Wav),
        Some(Value::String(text)) => AudioFormat::parse(text),
        Some(_) => Err("The format must be text.".into()),
    }
}

/// The capture audio source, defaulting to the standing `system_loopback`
/// when the request omits it. Only `per_application` lets the recording run.
fn optional_audio_source(input: &Value) -> R<AudioSource> {
    match input.get("audio_source") {
        None | Some(Value::Null) => Ok(AudioSource::SystemLoopback),
        Some(Value::String(text)) => AudioSource::parse(text),
        Some(_) => Err("The audio source must be text.".into()),
    }
}

/// The process-tree mode, defaulting to `exclude_tree` when the request
/// omits it: the recording covers the target process alone unless the
/// caller - or the saved capture preferences - asks for the whole tree.
fn optional_mode(input: &Value) -> R<ProcessTreeMode> {
    match input.get("mode") {
        None | Some(Value::Null) => Ok(ProcessTreeMode::Exclude),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "include_tree" => Ok(ProcessTreeMode::Include),
            "exclude_tree" => Ok(ProcessTreeMode::Exclude),
            other => Err(format!(
                "Unsupported per-app audio mode {other:?}; expected include_tree or exclude_tree."
            )),
        },
        Some(_) => Err("The mode must be text.".into()),
    }
}

/// Whether to mute the speakers while recording, defaulting to yes.
fn optional_mute_speakers(input: &Value) -> R<bool> {
    match input.get("mute_speakers") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err("mute_speakers must be a truth value.".into()),
    }
}

/// The self-contained recording length in milliseconds, when the request
/// names one. Omitting it records until `stop`.
fn optional_duration_ms(input: &Value) -> R<Option<u64>> {
    match input.get("duration_ms") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let value = number.as_u64().ok_or_else(|| {
                "duration_ms must be a whole number of milliseconds.".to_string()
            })?;
            if value == 0 {
                return Err(
                    "duration_ms must be at least 1; omit it to record until stop.".into(),
                );
            }
            if value > MAX_DURATION_MS {
                return Err(format!("duration_ms must not exceed {MAX_DURATION_MS}."));
            }
            Ok(Some(value))
        }
        Some(_) => Err("duration_ms must be a whole number of milliseconds.".into()),
    }
}

/// Every process id in the target's process tree, the target first.
///
/// The tree is read straight from the kernel's process table - each entry's
/// parent id lives in `/proc/<pid>/stat` - and no external program runs. A
/// target with no children is its own tree.
#[cfg(target_os = "linux")]
fn process_tree(root: u32) -> Vec<u32> {
    let mut children: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return vec![root];
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let stat_path = std::path::Path::new("/proc").join(&name).join("stat");
        let Ok(stat) = std::fs::read_to_string(stat_path) else {
            continue;
        };
        // The stat line is `pid (comm) state ppid ...`; the command name may
        // itself contain spaces and parentheses, so the last ')' anchors the
        // fields that follow it.
        let Some((_, fields)) = stat.rsplit_once(')') else {
            continue;
        };
        let mut words = fields.split_whitespace();
        let _state = words.next();
        let Some(ppid) = words.next().and_then(|word| word.parse::<u32>().ok()) else {
            continue;
        };
        children.entry(ppid).or_default().push(pid);
    }
    let mut tree = vec![root];
    let mut frontier = vec![root];
    let mut seen = std::collections::BTreeSet::from([root]);
    while let Some(parent) = frontier.pop() {
        if let Some(kids) = children.get(&parent) {
            for &kid in kids {
                if seen.insert(kid) {
                    tree.push(kid);
                    frontier.push(kid);
                }
            }
        }
    }
    tree
}

/// The target's process tree outside Linux: without the kernel's process
/// table the tree cannot be walked, so only the target itself is named.
#[cfg(not(target_os = "linux"))]
fn process_tree(root: u32) -> Vec<u32> {
    vec![root]
}

/// The output file path, which must carry the extension the format writes.
fn require_output(input: &Value, format: AudioFormat) -> R<PathBuf> {
    let raw = match input.get("output") {
        None | Some(Value::Null) => {
            return Err("The per-app audio start action needs an output path.".into());
        }
        Some(Value::String(text)) if !text.trim().is_empty() => text.trim(),
        Some(Value::String(_)) => return Err("The output path must not be blank.".into()),
        Some(_) => return Err("The output path must be text.".into()),
    };
    let path = PathBuf::from(raw);
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    if !extension.eq_ignore_ascii_case(format.name()) {
        return Err(format!(
            "The output path must end in .{} for the {} format.",
            format.name(),
            format.name().to_uppercase()
        ));
    }
    Ok(path)
}