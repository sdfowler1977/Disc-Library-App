//! capture-live-loudness: the live loudness filter on real media, end to end.
//!
//! A real H.264 + AAC tone recording is bound into a studio scene, captured
//! through the served RPC surface, and the recording is measured back with
//! the library's own loudness measurement. The ordinary proof shows a quiet
//! source normalized toward its target while the meters read the input and
//! output levels and the channel layout survives. The scoped-failure proof
//! shows a malformed loudness setting refused over RPC without disturbing the
//! capture that follows, and that a bypassed filter lets real audio through
//! at its original level.
//!
//! Every knob here is set through the runtime settings surface - the same
//! `audio.source_filters_json` the command line and the Settings tab write -
//! so the proofs exercise the shipped configuration path, not a test hook.

#![allow(dead_code)]

use disc_library::audio_waveform_editor::{self, AudioBuffer};
use disc_library::disc_mastering::aac_dec::{self, DecodedMp4Audio};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

// Test references and timing budgets are listed in docs/live-loudness.md.
// A 5 s input covers 3 s of capture plus 2 s of setup. The meter must
// allow the same 120 s as the Studio RPC for decoder startup and reporting.
// Poll once per half block (200 ms), or quarter block (100 ms) for updates.
const RPC_TIMEOUT: Duration = Duration::from_secs(120);
const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: usize = 2;
const TONE_HZ: f64 = 1_000.0;
/// A quiet source tone: about -30 LUFS, well under the -23 target, so the
/// filter has real work to do and the proof can see it.
const QUIET_AMPLITUDE: f64 = 1_000.0;
const TARGET_LUFS: f64 = -23.0;
const CEILING_DBTP: f64 = -1.0;
const RESPONSE_MS: f64 = 400.0;
/// How long the source media runs; the capture stops well inside it.
const MEDIA_SECONDS: u64 = 5;
/// How long the capture runs before it is stopped.
const CAPTURE_SECONDS: u64 = 3;

// ---------------------------------------------------------------------------
// The scratch folder and the served RPC surface.
// ---------------------------------------------------------------------------

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the build directory, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp"));
        let path = base
            .join("capture-live-loudness-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> Scratch {
    Scratch::new(label)
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        // The MCP door is a saved setting: line index 9 of the queue config.
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg"))
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(RPC_TIMEOUT)).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }

    /// The error text of a refused call.
    fn error_text(&self, name: &str, arguments: Value) -> String {
        let result = self.call(name, arguments);
        assert_eq!(
            result["isError"], true,
            "RPC {name} must be refused: {result}"
        );
        result["content"]
            .as_array()
            .and_then(|parts| parts.first())
            .and_then(|part| part["text"].as_str())
            .unwrap_or_default()
            .to_string()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The real media and the measurement read-back.
// ---------------------------------------------------------------------------

/// A real H.264 + AAC recording: the product's own encoder writes a tone at
/// the given amplitude, so the source is real material the capture ingests.
fn write_tone_mp4(path: &Path, amplitude: f64, seconds: u64) -> PathBuf {
    use disc_library::media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        compute::ComputeTopology,
        h264::RealH264Encoder,
        mp4::{AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };

    let width = 64usize;
    let height = 64usize;
    let fps = 25u32;
    let frames = (u64::from(fps) * seconds) as usize;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut video = RealH264Encoder::new(width, height, fps, 256);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("create tone MP4");
    writer.set_video_config(video.avcc_record());

    let y = vec![0u8; width * height];
    let uv = vec![128u8; (width * height) / 4];
    for idx in 0..frames {
        let pts_us = (idx as u64) * 40_000;
        let (coded, _) = video.encode_yuv420p(&topology, &y, &uv, &uv, pts_us, idx == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write video sample");
    }

    let aac = AacEncoder::new(SAMPLE_RATE, 2, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Tone",
        *b"eng",
        SAMPLE_RATE,
        2,
        aac.audio_specific_config(),
    ));
    let mut stream = AacPcmStream::new(aac);
    let total_samples = SAMPLE_RATE as usize * seconds as usize;
    let mut pcm = Vec::with_capacity(total_samples * 2);
    for n in 0..total_samples {
        let t = (n as f64) / f64::from(SAMPLE_RATE);
        let sample = ((2.0 * std::f64::consts::PI * TONE_HZ * t).sin() * amplitude).round() as i16;
        pcm.push(sample);
        pcm.push(sample);
    }
    for coded in stream.push(&pcm) {
        writer.set_audio_frame_samples(audio_id, coded.samples_per_channel as u32);
        writer
            .write_audio_sample(audio_id, &coded.data)
            .expect("write AAC frame");
    }
    for coded in stream.finish() {
        writer.set_audio_frame_samples(audio_id, coded.samples_per_channel as u32);
        writer
            .write_audio_sample(audio_id, &coded.data)
            .expect("write trailing AAC frame");
    }
    writer.finish().expect("finalize tone MP4");
    path.to_path_buf()
}

struct RecordedMeasurement {
    picture_seconds: f64,
    sound_seconds: f64,
    integrated_lufs: Option<f64>,
    true_peak_dbtp: f64,
    channels: usize,
}

/// Measure a real recording the way the product measures sound: the AAC
/// soundtrack is decoded and the track durations, integrated loudness, true
/// peak and channel count are read back through the library's own measurement.
fn measure_recording(path: &Path) -> RecordedMeasurement {
    let tracks = disc_library::media_pipeline::mp4::read_tracks(path).unwrap();
    let duration = |video| {
        let t = tracks
            .iter()
            .find(|t| if video { t.is_video() } else { t.is_audio() })
            .unwrap();
        t.duration_ticks as f64 / t.timescale as f64
    };
    let (picture, sound) = (duration(true), duration(false));
    // The 25 Hz source contributes 40 ms per picture. AAC-LC at 48 kHz
    // contributes up to 1024 / 48000 s of final packet padding.
    assert!(
        (picture - sound).abs() <= 1.0 / 25.0 + 1024.0 / f64::from(SAMPLE_RATE),
        "picture {picture}s, sound {sound}s"
    );
    let media = aac_dec::decode_mp4_media(path)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()));
    let audio = media.audio.expect("the recording carries a soundtrack");
    let DecodedMp4Audio::Pcm(pcm) = audio else {
        panic!("the decoded soundtrack is not PCM: {audio:?}");
    };
    let buffer = AudioBuffer::from_f32(&pcm.samples, pcm.channels, pcm.sample_rate)
        .expect("the decoded samples form a buffer");
    let report = audio_waveform_editor::measure(&buffer).expect("the soundtrack measures");
    assert!(report.frames > 0, "the soundtrack holds frames to measure");
    eprintln!(
        "{:?} picture={picture:.3}s audio={sound:.3}s channels={} integrated={:?} LUFS peak={:.2} dBTP",
        path.file_name().unwrap(), pcm.channels, report.integrated_lufs, report.true_peak_dbfs
    );
    RecordedMeasurement {
        picture_seconds: picture,
        sound_seconds: sound,
        integrated_lufs: report.integrated_lufs,
        true_peak_dbtp: report.true_peak_dbfs,
        channels: pcm.channels,
    }
}

/// The per-source filter chain the runtime settings carry for one media
/// source, keyed by the source id - the bound file path - exactly as the
/// command line and the Settings tab would write it.
fn source_filter_json(media_path: &Path, target_lufs: f64, bypass: bool) -> String {
    json!({(media_path.to_string_lossy()): {
        "loudness_enabled": true,
        "loudness_target_lufs": target_lufs,
        "loudness_ceiling_dbtp": CEILING_DBTP,
        "loudness_response_ms": RESPONSE_MS,
        "loudness_bypass": bypass
    }})
    .to_string()
}

/// Detach the operating system's audio buses - the microphone and the desktop
/// loopback - so the recording holds only the scene source. On a headless host
/// those buses carry the machine's own noise floor, which the mix sums on top
/// of the filtered source and the read-back would then measure louder than the
/// source alone. This is the same device-label path the Settings tab and the
/// command line write: a `Disabled` label closes the bus at capture start.
fn isolate_os_audio_buses(server: &Serve) {
    for (key, value) in [
        // Exercise only the primary program recording with software encoding.
        // Keep monitoring silent and avoid a second encode for replay or speech.
        ("cap.pro.encoder", "software"),
        ("speech_boost.enabled", "false"),
        ("output.replay_buffer_enabled", "false"),
        ("audio.monitoring_device", "Disabled"),
        ("audio.mic_device_1", "Disabled"),
        ("audio.desktop_device_1", "Disabled"),
        ("audio.desktop_device_2", "Disabled"),
    ] {
        let set = server.call("settings_set", json!({"key": key, "value": value}));
        assert_eq!(
            set["isError"], false,
            "detaching the OS audio bus {key}: {set}"
        );
    }
}

/// Find `source_label`'s row in `studio_status["audio_tracks"]` and assert
/// that `audio_tracks[].track`, `source_tracks[].track`, and
/// `loudness_meters[<track>]` all address the exact same mixer track ID.
fn source_row_and_verify_track_id(status: &Value, source_label: &str) -> (u64, Value) {
    let tracks = status["audio_tracks"]
        .as_array()
        .expect("studio_status lists audio_tracks");
    let row = tracks
        .iter()
        .find(|t| t["label"].as_str() == Some(source_label))
        .unwrap_or_else(|| panic!("source {source_label:?} missing from audio_tracks: {status}"));
    let row_id = row["track"]
        .as_u64()
        .expect("audio_tracks row carries a numeric mixer track ID");
    let source_tracks = status["source_tracks"]
        .as_array()
        .expect("studio_status lists source_tracks");
    let source_entry = source_tracks
        .iter()
        .find(|entry| entry["source"].as_str() == Some(source_label))
        .unwrap_or_else(|| panic!("source {source_label:?} missing from source_tracks: {status}"));
    assert_eq!(
        source_entry["track"].as_u64(),
        Some(row_id),
        "source_tracks track ID must equal audio_tracks row ID: {status}"
    );
    if !row["loudness"].is_null() {
        let meter_key = row_id.to_string();
        let meter = &status["loudness_meters"][&meter_key];
        assert!(
            meter.is_object(),
            "loudness_meters[{meter_key:?}] must exist for source row track {row_id}: {status}"
        );
        assert_eq!(
            meter["output_lufs"], row["loudness"]["output_lufs"],
            "loudness_meters[{meter_key:?}] must match audio_tracks row {row_id}: {status}"
        );
        assert_eq!(
            meter["input_lufs"], row["loudness"]["input_lufs"],
            "loudness_meters[{meter_key:?}] input_lufs must match audio_tracks row {row_id}: {status}"
        );
        assert_eq!(
            meter["target_lufs"], row["loudness"]["target_lufs"],
            "loudness_meters[{meter_key:?}] target_lufs must match audio_tracks row {row_id}: {status}"
        );
        assert_eq!(
            meter["bypass"], row["loudness"]["bypass"],
            "loudness_meters[{meter_key:?}] bypass must match audio_tracks row {row_id}: {status}"
        );
    }
    (row_id, row.clone())
}

/// Poll the served studio status until the loudness meter for `source_label`
/// (read under its own `audio_tracks` row ID and cross-checked against
/// `loudness_meters[<row_id>]` and `source_tracks`) reports an output within
/// `tolerance` of `target`, or time out. Also returns the earliest compositor
/// `pts_ms` observed once recording frames begin.
fn poll_loudness_meter(
    server: &Serve,
    source_label: &str,
    target: f64,
    tolerance: f64,
    timeout: Duration,
) -> (Value, Option<u64>) {
    let deadline = Instant::now() + timeout;
    let mut first_pts_ms: Option<u64> = None;
    loop {
        let status = server.structured("studio_status", json!({}));
        if status["capture"]["frames"].as_u64().unwrap_or(0) > 0 {
            if let Some(pts_ms) = status["metrics"]["pts_ms"].as_u64() {
                first_pts_ms.get_or_insert(pts_ms);
            }
        }
        let (_row_id, row) = source_row_and_verify_track_id(&status, source_label);
        let loudness = &row["loudness"];
        if !loudness.is_null() {
            if let Some(output) = loudness["output_lufs"].as_f64() {
                if (output - target).abs() <= tolerance {
                    return (row, first_pts_ms);
                }
            }
        }
        if Instant::now() >= deadline {
            panic!(
                "the loudness meter for {source_label:?} never reached {target} within {tolerance}; last status: {status}"
            );
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Poll the served studio status until the loudness meter for `source_label`
/// (read under its own `audio_tracks` row ID) reports any reading at all.
fn poll_loudness_reading(server: &Serve, source_label: &str, timeout: Duration) -> Value {
    let deadline = Instant::now() + timeout;
    let mut last = String::from("no status yet");
    loop {
        let status = server.structured("studio_status", json!({}));
        let (_row_id, row) = source_row_and_verify_track_id(&status, source_label);
        let loudness = &row["loudness"];
        if !loudness.is_null() {
            last = row.to_string();
            if loudness["output_lufs"].as_f64().is_some() {
                return row;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the loudness meter for {source_label:?} never reported a reading; last: {last}"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Poll the served studio status until the running capture's compositor
/// timeline (`metrics.pts_ms` measured from the first observed recorded frame)
/// advances by at least `target_ms` milliseconds, or time out.
fn wait_for_recorded_duration(
    server: &Serve,
    mut first_pts_ms: Option<u64>,
    target_ms: u64,
    timeout: Duration,
) -> u64 {
    let deadline = Instant::now() + timeout;
    loop {
        let status = server.structured("studio_status", json!({}));
        let capture = &status["capture"];
        assert_eq!(
            capture["running"],
            json!(true),
            "capture stopped before reaching {target_ms} ms: {capture}"
        );
        let frames = capture["frames"].as_u64().unwrap_or(0);
        let pts_ms = status["metrics"]["pts_ms"].as_u64();
        let elapsed_ms = if frames > 0 {
            match pts_ms {
                Some(pts) => {
                    let origin = *first_pts_ms.get_or_insert(pts);
                    pts.saturating_sub(origin)
                }
                None => 0,
            }
        } else {
            0
        };
        if elapsed_ms >= target_ms {
            return elapsed_ms;
        }
        assert!(
            Instant::now() < deadline,
            "capture never reached {target_ms} ms (elapsed={elapsed_ms} ms, first_pts_ms={first_pts_ms:?}, pts_ms={pts_ms:?}): {capture}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Build a scene, bind the media file into it, and return the scene name.
fn bind_media_scene(server: &Serve, scene: &str, media_path: &Path) -> String {
    let created = server.structured(
        "scene_new",
        json!({"name": scene, "width": WIDTH, "height": HEIGHT}),
    );
    assert_eq!(created["name"], json!(scene), "scene_new: {created}");
    let switched = server.structured(
        "source_switch",
        json!({"kind": "media", "id": media_path.to_string_lossy(), "layer": "loudness-source", "scene": scene}),
    );
    let layers = switched["layers"]
        .as_array()
        .expect("the scene lists its layers");
    let bound = layers.iter().any(|layer| {
        layer["kind"] == json!("media")
            && layer["source"] == json!(media_path.to_string_lossy().to_string())
    });
    assert!(
        bound,
        "the media source must be bound into the scene: {switched}"
    );
    scene.to_string()
}

// ---------------------------------------------------------------------------
// The ordinary proof: a quiet real source, normalized to its target.
// ---------------------------------------------------------------------------

#[test]
fn live_loudness_filter_normalizes_a_quiet_real_source_to_its_target() {
    let dir = scratch("normal-success");
    let media = write_tone_mp4(&dir.join("quiet-tone.mp4"), QUIET_AMPLITUDE, MEDIA_SECONDS);
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let filters = source_filter_json(&media, TARGET_LUFS, false);
    let write = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            &format!("audio.source_filters_json={filters}"),
        ])
        .output()
        .unwrap();
    assert!(
        write.status.success(),
        "{}",
        String::from_utf8_lossy(&write.stderr)
    );
    let server = Serve::start_in(&data);
    isolate_os_audio_buses(&server);
    let read = server.structured("settings_get", json!({"key": "audio.source_filters_json"}));
    assert_eq!(read["value"], filters);

    let scene = bind_media_scene(&server, "loudness-normal", &media);
    let started = server.structured(
        "capture_start",
        json!({"scene": scene, "name": "live_loudness_take"}),
    );
    assert_eq!(started["running"], json!(true), "capture_start: {started}");

    // The meters read the input and the output while the capture runs: the
    // quiet source is measured under its own mixer track ID (track 4), and
    // the output holds the target.
    let source_label = media.to_string_lossy().to_string();
    let (meter, first_pts_ms) =
        poll_loudness_meter(&server, &source_label, TARGET_LUFS, 1.0, RPC_TIMEOUT);
    assert_eq!(
        meter["track"], 4,
        "first scene source must carry mixer track ID 4: {meter}"
    );
    let loudness = &meter["loudness"];
    assert_eq!(loudness["target_lufs"], TARGET_LUFS);
    assert_eq!(loudness["active"], true);
    eprintln!("Live source {loudness}");
    let input = loudness["input_lufs"]
        .as_f64()
        .expect("the input loudness is reported");
    let output = loudness["output_lufs"]
        .as_f64()
        .expect("the output loudness is reported");
    let input_peak = loudness["input_peak_dbtp"]
        .as_f64()
        .expect("the input peak is reported");
    let output_peak = loudness["output_peak_dbtp"]
        .as_f64()
        .expect("the output peak is reported");
    assert!(
        input < -27.0,
        "the source should be quiet, got {input} LUFS"
    );
    assert!(
        (output - TARGET_LUFS).abs() <= 1.0,
        "the output should hold the {TARGET_LUFS} LUFS target, got {output}"
    );
    assert!(
        input_peak < -20.0,
        "the quiet source peak should be low, got {input_peak}"
    );
    assert!(
        output_peak < CEILING_DBTP + 1.0,
        "the output peak should stay under the ceiling, got {output_peak}"
    );

    // Let the capture run until its full three-second duration is recorded
    // (plus one 25 Hz source picture period, 40 ms, so the final encoded frame
    // and AAC packet cover the full 3.0 s), then stop it.
    let target_ms = CAPTURE_SECONDS * 1000 + 1_000 / 25;
    wait_for_recorded_duration(&server, first_pts_ms, target_ms, RPC_TIMEOUT);
    let stopped = server.structured("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true), "capture_stop: {stopped}");
    let recorded = PathBuf::from(stopped["output"].as_str().expect("the recording path"));
    assert!(
        recorded.is_file(),
        "the recording must exist at {}",
        recorded.display()
    );

    // The recording is real material and it carries the normalized sound:
    // the full three-second take and stereo layout survive, the loudness holds
    // the target, and the recording is clearly louder than the quiet source.
    let recorded_metrics = measure_recording(&recorded);
    let source_metrics = measure_recording(&media);
    assert!(
        recorded_metrics.picture_seconds >= CAPTURE_SECONDS as f64,
        "recorded video duration {:.3}s must cover at least the {CAPTURE_SECONDS}s capture",
        recorded_metrics.picture_seconds
    );
    assert!(
        recorded_metrics.sound_seconds >= CAPTURE_SECONDS as f64,
        "recorded audio duration {:.3}s must cover at least the {CAPTURE_SECONDS}s capture",
        recorded_metrics.sound_seconds
    );
    assert_eq!(
        recorded_metrics.channels, CHANNELS,
        "the stereo layout survives the capture"
    );
    let recorded_lufs = recorded_metrics
        .integrated_lufs
        .expect("the recording measures a level");
    let source_lufs = source_metrics
        .integrated_lufs
        .expect("the source measures a level");
    let recorded_peak = recorded_metrics.true_peak_dbtp;
    assert!(
        (recorded_lufs - TARGET_LUFS).abs() <= 2.0,
        "the recording should hold the {TARGET_LUFS} LUFS target, got {recorded_lufs}"
    );
    assert!(
        recorded_lufs > source_lufs + 4.0,
        "the recording ({recorded_lufs}) must be clearly louder than the source ({source_lufs})"
    );
    assert!(
        recorded_peak < CEILING_DBTP + 1.0,
        "the recording peak {recorded_peak} dBTP should stay under the ceiling"
    );
}

#[test]
fn live_loudness_rpc_applies_explicit_annex_three_positions_to_real_media() {
    let dir = scratch("advanced-layout");
    let media = write_tone_mp4(&dir.join("quiet-tone.mp4"), QUIET_AMPLITUDE, MEDIA_SECONDS);
    let data = dir.join("data");
    let server = Serve::start_in(&data);
    isolate_os_audio_buses(&server);

    let mut filters: Value = serde_json::from_str(&source_filter_json(&media, TARGET_LUFS, true))
        .expect("the source filter JSON parses");
    let source = media.to_string_lossy().to_string();
    filters[&source]["loudness_channel_positions"] = json!([
        {"azimuth_degrees": -90.0, "elevation_degrees": 0.0},
        {"azimuth_degrees": 90.0, "elevation_degrees": 0.0}
    ]);
    let set = server.call(
        "settings_set",
        json!({"key": "audio.source_filters_json", "value": filters.to_string()}),
    );
    assert_eq!(
        set["isError"], false,
        "advanced positions are accepted: {set}"
    );

    let scene = bind_media_scene(&server, "annex-three", &media);
    let started = server.structured(
        "capture_start",
        json!({"scene": scene, "name": "annex_three_take"}),
    );
    assert_eq!(started["running"], json!(true), "capture_start: {started}");
    let meter = poll_loudness_reading(&server, &source, RPC_TIMEOUT);
    assert_eq!(
        meter["track"], 4,
        "first scene source must carry mixer track ID 4: {meter}"
    );
    assert_eq!(meter["loudness"]["bypass"], true);
    let input = meter["loudness"]["input_lufs"]
        .as_f64()
        .expect("position-weighted input is reported");
    let output = meter["loudness"]["output_lufs"]
        .as_f64()
        .expect("position-weighted output is reported");
    assert_eq!(
        input, output,
        "bypass keeps the rendered programme unchanged"
    );

    let stopped = server.structured("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true), "capture_stop: {stopped}");
    let recorded = PathBuf::from(stopped["output"].as_str().expect("the recording path"));
    let source_metrics = measure_recording(&media);
    let recorded_metrics = measure_recording(&recorded);
    assert_eq!(source_metrics.channels, CHANNELS);
    assert_eq!(recorded_metrics.channels, CHANNELS);
    let expected_position_delta = 10.0 * 1.41f64.log10();
    let source_lufs = source_metrics
        .integrated_lufs
        .expect("the real source measures");
    let meter_delta = input - source_lufs;
    assert!(
        (meter_delta - expected_position_delta).abs() < 0.7,
        "Annex 3 side positions should add {expected_position_delta:.2} LU; meter delta was {meter_delta:.2}"
    );
    assert!(
        (recorded_metrics
            .integrated_lufs
            .expect("the real recording measures")
            - source_lufs)
            .abs()
            < 0.8,
        "bypass must preserve the actual media level"
    );
}

// ---------------------------------------------------------------------------
// The scoped-failure proof: a bad setting is refused without disturbing the
// capture, and a bypassed filter lets real audio through untouched.
// ---------------------------------------------------------------------------

#[test]
fn live_loudness_bad_setting_is_refused_without_disturbing_the_capture() {
    let dir = scratch("scoped-failure");
    let media = write_tone_mp4(&dir.join("quiet-tone.mp4"), QUIET_AMPLITUDE, MEDIA_SECONDS);
    let data = dir.join("data");
    let server = Serve::start_in(&data);
    isolate_os_audio_buses(&server);

    // Positive dBTP exceeds the digital output range.
    let bad = json!({(media.to_string_lossy()): {
        "loudness_enabled": true, "loudness_ceiling_dbtp": 1.0
    }})
    .to_string();
    let refused = server.error_text(
        "settings_set",
        json!({"key": "audio.source_filters_json", "value": bad}),
    );
    assert!(
        refused.contains("loudness_ceiling_dbtp"),
        "the refusal must name the bad setting, got: {refused}"
    );

    // The refusal leaves the setting at its default: nothing was written.
    let read_back = server.structured("settings_get", json!({"key": "audio.source_filters_json"}));
    assert_eq!(
        read_back["value"],
        json!(String::new()),
        "the refused setting must not stick: {read_back}"
    );

    // The capture that follows is undisturbed: a valid bypassed filter is
    // accepted, the capture runs, and the meters show the source passing
    // through at its original level.
    let filters = source_filter_json(&media, TARGET_LUFS, true);
    let set = server.call(
        "settings_set",
        json!({"key": "audio.source_filters_json", "value": filters}),
    );
    assert_eq!(
        set["isError"], false,
        "the bypass filter must be accepted: {set}"
    );

    let scene = bind_media_scene(&server, "loudness-bypass", &media);
    let started = server.structured(
        "capture_start",
        json!({"scene": scene, "name": "live_loudness_bypass_take"}),
    );
    assert_eq!(started["running"], json!(true), "capture_start: {started}");

    let source_label = media.to_string_lossy().to_string();
    let meter = poll_loudness_reading(&server, &source_label, RPC_TIMEOUT);
    assert_eq!(
        meter["track"], 4,
        "first scene source must carry mixer track ID 4: {meter}"
    );
    assert_eq!(meter["loudness"]["bypass"], true);
    assert_eq!(meter["loudness"]["active"], false);
    let loudness = &meter["loudness"];
    let input = loudness["input_lufs"]
        .as_f64()
        .expect("the input loudness is reported");
    let output = loudness["output_lufs"]
        .as_f64()
        .expect("the output loudness is reported");
    assert_eq!(
        input, output,
        "a bypassed filter passes the level through: {input} vs {output}"
    );
    assert!(
        input < -27.0,
        "the source should still be quiet, got {input}"
    );

    // Update the target during capture. A rejected edit must leave this
    // live source bypassed at the new target, with the server still usable.
    let updated = source_filter_json(&media, -18.0, true);
    server.structured(
        "settings_set",
        json!({"key":"audio.source_filters_json","value":updated}),
    );
    let rejected = server.error_text(
        "settings_set",
        json!({
            "key":"audio.source_filters_json","value":r#"{"mic":{"loudness_response_ms":-1}}"#
        }),
    );
    assert!(rejected.contains("loudness_response_ms"), "{rejected}");
    let deadline = Instant::now() + RPC_TIMEOUT;
    loop {
        let status = server.structured("studio_status", json!({}));
        let (row_id, row) = source_row_and_verify_track_id(&status, &source_label);
        assert_eq!(
            row_id, 4,
            "scene source must remain on mixer track 4: {status}"
        );
        let source = &status["loudness_meters"][row_id.to_string()];
        if source["target_lufs"] == -18.0 {
            assert_eq!(row["loudness"]["target_lufs"], -18.0);
            assert_eq!(source["bypass"], true);
            assert_eq!(source["input_lufs"], source["output_lufs"]);
            break;
        }
        assert!(Instant::now() < deadline, "live update missing: {source}");
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_secs(1));
    let stopped = server.structured("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true), "capture_stop: {stopped}");
    let recorded = PathBuf::from(stopped["output"].as_str().expect("the recording path"));
    assert!(
        recorded.is_file(),
        "the recording must exist at {}",
        recorded.display()
    );

    // The recording carries the source at its original level: the failed
    // setting never reached the audio, and the bypass kept it untouched.
    let recorded_metrics = measure_recording(&recorded);
    let source_metrics = measure_recording(&media);
    assert_eq!(
        recorded_metrics.channels, CHANNELS,
        "the stereo layout survives the capture"
    );
    let recorded_lufs = recorded_metrics
        .integrated_lufs
        .expect("the recording measures a level");
    let source_lufs = source_metrics
        .integrated_lufs
        .expect("the source measures a level");
    assert!(
        (recorded_lufs - source_lufs).abs() <= 2.0,
        "a bypassed recording ({recorded_lufs}) must hold the source level ({source_lufs})"
    );
    assert!(
        recorded_lufs < -27.0,
        "the bypassed recording must stay quiet, got {recorded_lufs}"
    );
}

#[test]
fn live_loudness_reports_sub_gate_momentary_while_recording_integrated_stays_gated() {
    let dir = scratch("ungated-momentary");
    let media = write_tone_mp4(&dir.join("quiet-tone.mp4"), QUIET_AMPLITUDE, MEDIA_SECONDS);
    let data = dir.join("data");
    let server = Serve::start_in(&data);
    isolate_os_audio_buses(&server);
    // Record lossless 16-bit PCM in MKV with mic noise-gate effects off so the
    // ~-75.3 LUFS signal survives into the recorded take as nonzero PCM rather
    // than being zeroed by the default mic noise gate or the lossy AAC-LC MDCT floor.
    for (key, value) in [
        ("cap.pro.mic_effects", "false"),
        ("output.container", "mkv"),
        ("output.audio_encoder", "pcm"),
        ("audio.bit_depth", "16"),
    ] {
        let set = server.call("settings_set", json!({"key": key, "value": value}));
        assert_eq!(set["isError"], false, "setting {key}={value}: {set}");
    }

    // Attenuate the ~-30.3 LUFS source by 45 dB in the source filter chain so
    // the signal entering the live loudness meter sits around -75.3 LUFS (below
    // the BS.1770-6 -70 LUFS integrated gate). EBU Tech 3341 §2.2 momentary
    // metering must still report a finite reading, while the recorded take's
    // nonzero decoded PCM remains gated (None) under BS.1770-6 integrated.
    let mut filters: Value = serde_json::from_str(&source_filter_json(&media, TARGET_LUFS, true))
        .expect("the source filter JSON parses");
    let source = media.to_string_lossy().to_string();
    filters[&source]["gain_db"] = json!(-45.0);
    let set = server.call(
        "settings_set",
        json!({"key": "audio.source_filters_json", "value": filters.to_string()}),
    );
    assert_eq!(
        set["isError"], false,
        "sub-gate gain filter accepted: {set}"
    );

    let scene = bind_media_scene(&server, "ungated-momentary", &media);
    let started = server.structured(
        "capture_start",
        json!({"scene": scene, "name": "ungated_momentary_take"}),
    );
    assert_eq!(started["running"], json!(true), "capture_start: {started}");

    let meter = poll_loudness_reading(&server, &source, RPC_TIMEOUT);
    assert_eq!(
        meter["track"], 4,
        "first scene source must carry mixer track ID 4: {meter}"
    );
    let loudness = &meter["loudness"];
    let input = loudness["input_lufs"]
        .as_f64()
        .expect("ungated momentary input_lufs must report below -70 LUFS");
    let output = loudness["output_lufs"]
        .as_f64()
        .expect("ungated momentary output_lufs must report below -70 LUFS");
    assert_eq!(
        input, output,
        "bypass keeps sub-gate input and output equal"
    );
    assert!(
        input < -70.0 && input.is_finite(),
        "expected finite sub--70 LUFS momentary reading, got {input}"
    );
    assert!(
        (input - (-75.3)).abs() < 2.0,
        "expected ~-75.3 LUFS after -45 dB gain on -30.3 LUFS source, got {input}"
    );

    // Wait briefly so the recorded MKV carries at least one full 400 ms BS.1770
    // gating window of nonzero PCM samples, then stop and decode the MKV PCM.
    std::thread::sleep(Duration::from_millis(600));
    let stopped = server.structured("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true), "capture_stop: {stopped}");
    let recorded = PathBuf::from(stopped["output"].as_str().expect("the recording path"));
    assert_eq!(
        recorded.extension().and_then(|e| e.to_str()),
        Some("mkv"),
        "expected lossless PCM MKV take, got {}",
        recorded.display()
    );

    let mkv = disc_library::media_pipeline::mkv::read_mkv_media(&recorded)
        .unwrap_or_else(|e| panic!("demux {}: {e}", recorded.display()));
    let audio_track = mkv
        .tracks
        .iter()
        .find(|t| t.track_type == 2)
        .expect("MKV recording carries a PCM audio track");
    assert_eq!(audio_track.codec_id, "A_PCM/INT/LIT");
    assert_eq!(audio_track.channels as usize, CHANNELS);
    let sample_rate = audio_track.sample_rate;
    assert_eq!(sample_rate, SAMPLE_RATE);

    let pcm_samples: Vec<f32> = mkv
        .blocks
        .iter()
        .filter(|b| b.track_number == audio_track.track_number)
        .flat_map(|b| b.data.chunks_exact(2))
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect();
    assert!(
        pcm_samples.len() >= (SAMPLE_RATE as usize * CHANNELS) / 2,
        "recorded PCM must cover at least one 400 ms BS.1770 gating window, got {} samples",
        pcm_samples.len()
    );
    let max_abs = pcm_samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        max_abs > 1e-4,
        "decoded PCM take must contain real nonzero sub-gate signal, got max_abs={max_abs}"
    );

    let buffer = AudioBuffer::from_f32(&pcm_samples, CHANNELS, sample_rate)
        .expect("decoded PCM samples form a valid AudioBuffer");
    let report = audio_waveform_editor::measure(&buffer).expect("measure decoded PCM take");
    assert!(
        report.true_peak_dbfs > -90.0 && report.true_peak_dbfs < -70.0,
        "decoded PCM take must have real sub-gate true peak (not -120 dBTP silence), got {:.2} dBTP",
        report.true_peak_dbfs
    );
    assert!(
        report.integrated_lufs.is_none(),
        "BS.1770-6 integrated loudness of nonzero ~-75.3 LUFS decoded PCM must remain gated to None, got {:?}",
        report.integrated_lufs
    );
}

#[test]
fn live_loudness_mixer_track_ids_match_with_and_without_application_inputs() {
    let dir = scratch("mixer-track-ids");
    let media = write_tone_mp4(&dir.join("quiet-tone.mp4"), QUIET_AMPLITUDE, MEDIA_SECONDS);
    let data = dir.join("data");
    let server = Serve::start_in(&data);
    isolate_os_audio_buses(&server);

    let source = media.to_string_lossy().to_string();
    let filters = source_filter_json(&media, TARGET_LUFS, false);
    let set = server.call(
        "settings_set",
        json!({"key": "audio.source_filters_json", "value": filters}),
    );
    assert_eq!(set["isError"], false, "enable loudness filter: {set}");

    // 1. Without application inputs: Track 1 = Program Mix, Track 2 = Microphone,
    //    Track 3 = Desktop, Track 4 = scene media source.
    let scene = bind_media_scene(&server, "track-id-check", &media);
    let started = server.structured(
        "capture_start",
        json!({"scene": scene, "name": "track_id_no_apps"}),
    );
    assert_eq!(started["running"], json!(true), "capture_start: {started}");

    let meter = poll_loudness_reading(&server, &source, RPC_TIMEOUT);
    let row_id = meter["track"].as_u64().expect("row track ID");
    assert_eq!(
        row_id, 4,
        "scene source without app inputs must be track 4: {meter}"
    );

    // Muting track 2 (Microphone) and adjusting gain/solo on row_id (track 4)
    // must each target their own mixer track ID.
    server.structured("audio_mute", json!({"track": 2, "mute": true}));
    server.structured("audio_gain", json!({"track": row_id, "gain_db": -3.0}));
    server.structured("audio_solo", json!({"track": row_id, "solo": true}));

    let status = server.structured("studio_status", json!({}));
    let (verified_id, verified_row) = source_row_and_verify_track_id(&status, &source);
    assert_eq!(verified_id, 4);
    assert_eq!(verified_row["gain_db"], -3.0);
    assert_eq!(verified_row["solo"], true);
    assert_eq!(verified_row["muted"], false);
    let tracks = status["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks[0]["track"], 1);
    assert_eq!(tracks[0]["label"], "Program Mix");
    assert_eq!(tracks[1]["track"], 2);
    assert_eq!(tracks[1]["label"], "Microphone");
    assert_eq!(tracks[1]["muted"], true);
    assert_eq!(tracks[1]["solo"], false);
    assert!(tracks[1]["loudness"].is_null());
    assert!(status["loudness_meters"].get("2").is_none());
    assert_eq!(tracks[2]["track"], 3);
    assert_eq!(tracks[2]["label"], "Desktop");
    assert!(tracks[2]["loudness"].is_null());
    assert_eq!(
        status["source_tracks"],
        json!([
            {"track": 2, "source": "Microphone"},
            {"track": 3, "source": "Desktop"},
            {"track": 4, "source": source},
        ])
    );

    let stopped = server.structured("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true), "capture_stop: {stopped}");

    // 2. With 2 application inputs configured: Track 1 = Program Mix,
    //    Track 2 = Microphone, Track 3 = Game, Track 4 = Music, Track 5 = scene source.
    let apps = json!([
        {"label": "Game", "window": "Game:Audio:Player", "gain_db": -6.0},
        {"label": "Music", "window": "Music:Audio:Player", "mute": true}
    ])
    .to_string();
    let set_apps = server.call(
        "settings_set",
        json!({"key": "capture.app_audio_inputs", "value": apps}),
    );
    assert_eq!(set_apps["isError"], false, "set app inputs: {set_apps}");

    let status_apps = server.structured("studio_status", json!({}));
    let (app_source_id, app_source_row) = source_row_and_verify_track_id(&status_apps, &source);
    assert_eq!(
        app_source_id, 5,
        "scene source with 2 application inputs must sit at track 3 + 2 = 5: {status_apps}"
    );
    assert_eq!(app_source_row["gain_db"], -3.0);
    assert_eq!(app_source_row["solo"], true);
    let tracks_apps = status_apps["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks_apps.len(), 5, "{status_apps}");
    assert_eq!(tracks_apps[0]["track"], 1);
    assert_eq!(tracks_apps[0]["label"], "Program Mix");
    assert_eq!(tracks_apps[1]["track"], 2);
    assert_eq!(tracks_apps[1]["label"], "Microphone");
    assert_eq!(tracks_apps[1]["muted"], true);
    assert_eq!(tracks_apps[2]["track"], 3);
    assert_eq!(tracks_apps[2]["label"], "Game");
    assert_eq!(tracks_apps[2]["gain_db"], -6.0);
    assert_eq!(tracks_apps[3]["track"], 4);
    assert_eq!(tracks_apps[3]["label"], "Music");
    assert_eq!(tracks_apps[3]["muted"], true);
    assert_eq!(
        status_apps["source_tracks"],
        json!([
            {"track": 2, "source": "Microphone"},
            {"track": 3, "source": "Game"},
            {"track": 4, "source": "Music"},
            {"track": 5, "source": source},
        ])
    );

    // Mixer controls addressed to track 3 (Game) and track 5 (scene source)
    // mutate those exact rows and leave track 2 (Microphone) untouched.
    server.structured("audio_mute", json!({"track": 3, "mute": true}));
    server.structured("audio_solo", json!({"track": 5, "solo": false}));
    server.structured("audio_gain", json!({"track": 5, "gain_db": -1.5}));
    let status_after = server.structured("studio_status", json!({}));
    let tracks_after = status_after["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks_after[1]["muted"], true);
    assert_eq!(tracks_after[1]["gain_db"], 0.0);
    assert_eq!(tracks_after[2]["muted"], true);
    assert_eq!(tracks_after[4]["solo"], false);
    assert_eq!(tracks_after[4]["gain_db"], -1.5);

    // 3. Clearing application inputs shifts the scene source back to track 4
    //    with its updated fader state intact.
    let clear_apps = server.call(
        "settings_set",
        json!({"key": "capture.app_audio_inputs", "value": "[]"}),
    );
    assert_eq!(
        clear_apps["isError"], false,
        "clear app inputs: {clear_apps}"
    );
    let status_restored = server.structured("studio_status", json!({}));
    let (restored_id, restored_row) = source_row_and_verify_track_id(&status_restored, &source);
    assert_eq!(restored_id, 4);
    assert_eq!(restored_row["gain_db"], -1.5);
    assert_eq!(restored_row["solo"], false);
    let tracks_restored = status_restored["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks_restored[1]["label"], "Microphone");
    assert_eq!(tracks_restored[1]["muted"], true);
    assert_eq!(tracks_restored[2]["label"], "Desktop");
}
