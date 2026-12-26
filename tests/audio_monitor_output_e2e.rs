//! End-to-end coverage for per-track audio monitoring output: the shipped
//! module compiled white-box under `#[path]`, the command line operation, the
//! saved settings and environment overrides, the strict input refusals, the
//! real wave files the renders write, and the real device a live session
//! drives.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "../src/audio_monitor.rs"]
mod audio_monitor;

use audio_monitor::{Bus, MonitorConfig, MonitorMode, TrackConfig, TrackSource};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
static LIVE_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A fresh folder in the test output directory, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_BIN_EXE_disc-library"))
            .parent()
            .expect("the test binary has a parent directory")
            .join("audio-monitor-output-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    /// The data home the CLI runs against.
    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }

    /// A path inside the scratch folder for a render output or a fixture.
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in [
        "DISC_LIBRARY_AUDIO_MONITORING_DEVICE",
        "DISC_LIBRARY_AUDIO_MONITORING_VOLUME_DB",
        "DISC_LIBRARY_AUDIO_MONITORING_BUFFER_MS",
        "DISC_LIBRARY_AUDIO_MONITORING_DEFAULT_MODE",
    ] {
        command.env_remove(name);
    }
    command
}

fn run_cli(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut command = command(data, args);
    for (name, value) in envs {
        command.env(name, value);
    }
    command.output().expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// The power of one frequency in a rendered mix, via the Goertzel algorithm.
/// A tone sitting on the analysis frequency rises far above any other.
fn tone_power(samples: &[i16], frequency_hz: f64, sample_rate: u32) -> f64 {
    let frames = samples.len() as f64;
    if frames == 0.0 {
        return 0.0;
    }
    let coefficient =
        2.0 * (2.0 * std::f64::consts::PI * frequency_hz / f64::from(sample_rate)).cos();
    let (mut q1, mut q2) = (0.0, 0.0);
    for &sample in samples {
        let q0 = coefficient * q1 - q2 + f64::from(sample) / 32768.0;
        q2 = q1;
        q1 = q0;
    }
    (q1 * q1 + q2 * q2 - coefficient * q1 * q2) / frames
}

/// The first channel of an interleaved render. Duplicating every sample to
/// the channel count halves the frequency the buffer's DFT sees, so the
/// analysis reads one channel, not the interleaved pair.
fn first_channel(samples: &[i16], channels: u32) -> Vec<i16> {
    samples.iter().step_by(channels.max(1) as usize).copied().collect()
}

/// Write a real wave file carrying one sine tone: the fixture a file-sourced
/// track reads from.
fn write_tone_fixture(path: &Path, frequency_hz: f64, frames: usize, sample_rate: u32) {
    let step = 2.0 * std::f64::consts::PI * frequency_hz / f64::from(sample_rate);
    let samples = (0..frames)
        .map(|frame| ((step * frame as f64).sin() * 0.5 * 32767.0).round() as i16)
        .collect();
    audio_monitor
        ::write_wave_pcm16(
            path,
            &audio_monitor::WavePcm16 {
                sample_rate,
                channels: 1,
                samples,
            },
            false,
        )
        .expect("the fixture is written");
}

/// One sine at the amplitude the monitor writes its tones at (0.5, the
/// module's reference amplitude), frame `n` of a render at `sample_rate`.
fn tone(frequency_hz: f64, sample_rate: u32, n: usize) -> f64 {
    (2.0 * std::f64::consts::PI * frequency_hz / f64::from(sample_rate) * n as f64).sin() * 0.5
}

/// The samples a render must carry: each contributing tone at its gain, the
/// master level on the monitor bus only, clamped and rounded exactly as the
/// module does it. Computed here independently of the module.
fn expected_samples(contributions: &[f64], master: f64) -> Vec<i16> {
    contributions
        .iter()
        .map(|&sum| ((sum * master) * 32767.0).clamp(-32768.0, 32767.0).round() as i16)
        .collect()
}

/// A one-track monitor configuration at `frequency_hz`, mono at the default
/// rate, for the byte-exact render checks.
fn tone_config(frequency_hz: f64, gain_db: f64, volume_db: f64, muted: bool) -> MonitorConfig {
    MonitorConfig {
        channels: 1,
        volume_db,
        muted,
        tracks: vec![TrackConfig {
            track: 1,
            mode: MonitorMode::MonitorOnly,
            gain_db,
            muted: false,
            source: TrackSource::Tone { frequency_hz },
        }],
        ..MonitorConfig::default()
    }
}

fn frame_count(duration_ms: u64) -> usize {
    (u64::from(audio_monitor::DEFAULT_SAMPLE_RATE) * duration_ms / 1000) as usize
}

#[test]
fn wave_codec_round_trips_a_real_file_and_refuses_a_foreign_one() {
    let scratch = Scratch::new("wave-codec");
    let path = scratch.file("pattern.wav");
    let samples: Vec<i16> = (0..1000i32)
        .map(|index| ((index * 7) % 512 - 256) as i16)
        .collect();
    audio_monitor
        ::write_wave_pcm16(
            &path,
            &audio_monitor::WavePcm16 {
                sample_rate: 44_100,
                channels: 1,
                samples: samples.clone(),
            },
            false,
        )
        .expect("the wave file is written");
    let read_back = audio_monitor::read_wave_pcm16(&path).expect("the wave file is read back");
    assert_eq!(read_back.sample_rate, 44_100);
    assert_eq!(read_back.channels, 1);
    assert_eq!(read_back.samples, samples);

    // The file is a real RIFF/WAVE container with honest sizes.
    let bytes = fs::read(&path).expect("the written file is read");
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        36 + (samples.len() * 2) as u32
    );
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]), 16);
    assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 1);
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1);
    assert_eq!(u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]), 44_100);
    assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16);
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
        (samples.len() * 2) as u32
    );
    assert_eq!(bytes.len(), 44 + samples.len() * 2);

    // A foreign file is refused by name.
    let foreign = scratch.file("foreign.txt");
    fs::write(&foreign, b"not a wave file").expect("the foreign file is written");
    let error = audio_monitor::read_wave_pcm16(&foreign).expect_err("the foreign file is refused");
    assert_eq!(error, "The file is not a wave file");

    // A .wav extension is required on the write side.
    let wrong = scratch.file("output.bin");
    let error = audio_monitor
        ::write_wave_pcm16(
            &wrong,
            &audio_monitor::WavePcm16 {
                sample_rate: 48_000,
                channels: 1,
                samples: vec![0],
            },
            false,
        )
        .expect_err("the wrong extension is refused");
    assert_eq!(error, "Wave output requires a .wav destination");
}

#[test]
fn render_monitor_writes_the_expected_bytes() {
    let scratch = Scratch::new("render-bytes");
    let config = tone_config(440.0, 0.0, 0.0, false);
    let output = scratch.file("monitor.wav");
    let receipt = audio_monitor
        ::render_monitor(&config, Bus::Monitor, &output, 100, false)
        .expect("the render writes a real file");

    assert_eq!(receipt["action"], "render_monitor");
    assert_eq!(receipt["bus"], "monitor");
    assert_eq!(receipt["frames"], frame_count(100) as u64);
    assert_eq!(receipt["duration_ms"], 100);
    assert_eq!(receipt["sample_rate"], audio_monitor::DEFAULT_SAMPLE_RATE);
    assert_eq!(receipt["channels"], 1);
    assert_eq!(receipt["verified"], true);
    let bytes_on_disk = fs::metadata(&output).expect("the output exists").len();
    assert_eq!(receipt["bytes"], bytes_on_disk);
    assert_eq!(receipt["master_volume_db"], 0.0);
    assert_eq!(receipt["master_muted"], false);

    let track = &receipt["tracks"][0];
    assert_eq!(track["track"], 1);
    assert_eq!(track["mode"], "monitor_only");
    assert_eq!(track["contributing"], true);
    let peak = track["peak"].as_f64().expect("the track reports a peak");
    assert!(peak > 0.49 && peak <= 0.5, "the tone rides at half scale: {peak}");
    assert!((track["peak_db"].as_f64().unwrap() - 20.0 * peak.log10()).abs() < 1e-9);

    // Every sample the module wrote matches the independently computed tone.
    let frames = frame_count(100);
    let expected = expected_samples(
        &(0..frames)
            .map(|n| tone(440.0, audio_monitor::DEFAULT_SAMPLE_RATE, n))
            .collect::<Vec<_>>(),
        1.0,
    );
    let read_back = audio_monitor::read_wave_pcm16(&output).expect("the render reads back");
    assert_eq!(read_back.sample_rate, audio_monitor::DEFAULT_SAMPLE_RATE);
    assert_eq!(read_back.channels, 1);
    assert_eq!(read_back.samples, expected);

    // A track gain scales the whole render exactly, master untouched.
    let gain = 10f64.powf(-6.0 / 20.0);
    let gain_config = tone_config(440.0, -6.0, 0.0, false);
    let gain_output = scratch.file("gain.wav");
    let gain_receipt = audio_monitor
        ::render_monitor(&gain_config, Bus::Monitor, &gain_output, 100, false)
        .expect("the gained render writes");
    let expected_gain = expected_samples(
        &(0..frames)
            .map(|n| tone(440.0, audio_monitor::DEFAULT_SAMPLE_RATE, n) * gain)
            .collect::<Vec<_>>(),
        1.0,
    );
    let gain_read_back =
        audio_monitor::read_wave_pcm16(&gain_output).expect("the gained render reads back");
    assert_eq!(gain_read_back.samples, expected_gain);
    let unit_peak = track["peak"].as_f64().unwrap();
    let gained_peak = gain_receipt["tracks"][0]["peak"].as_f64().unwrap();
    assert!((gained_peak - unit_peak * gain).abs() < 1e-12);
}

#[test]
fn bus_routing_and_the_master_level_are_byte_exact() {
    let scratch = Scratch::new("bus-routing");
    let config = MonitorConfig {
        channels: 1,
        volume_db: -12.0,
        tracks: vec![
            TrackConfig {
                track: 1,
                mode: MonitorMode::MonitorOnly,
                gain_db: 0.0,
                muted: false,
                source: TrackSource::Tone { frequency_hz: 440.0 },
            },
            TrackConfig {
                track: 2,
                mode: MonitorMode::Off,
                gain_db: 0.0,
                muted: false,
                source: TrackSource::Tone { frequency_hz: 1000.0 },
            },
            TrackConfig {
                track: 3,
                mode: MonitorMode::MonitorAndOutput,
                gain_db: 0.0,
                muted: false,
                source: TrackSource::Tone { frequency_hz: 880.0 },
            },
        ],
        ..MonitorConfig::default()
    };
    let monitor_path = scratch.file("monitor.wav");
    let program_path = scratch.file("program.wav");
    let monitor = audio_monitor
        ::render_monitor(&config, Bus::Monitor, &monitor_path, 100, false)
        .expect("the monitor render writes");
    let program = audio_monitor
        ::render_monitor(&config, Bus::Program, &program_path, 100, false)
        .expect("the program render writes");

    // The monitor bus carries the monitored tracks; the program carries the
    // ones that are not monitor only.
    let m = &monitor["tracks"];
    let p = &program["tracks"];
    assert_eq!(
        (
            m[0]["contributing"].as_bool().unwrap(),
            m[1]["contributing"].as_bool().unwrap(),
            m[2]["contributing"].as_bool().unwrap()
        ),
        (true, false, true)
    );
    assert_eq!(
        (
            p[0]["contributing"].as_bool().unwrap(),
            p[1]["contributing"].as_bool().unwrap(),
            p[2]["contributing"].as_bool().unwrap()
        ),
        (false, true, true)
    );
    assert_eq!(monitor["master_volume_db"], -12.0);
    assert_eq!(program["master_muted"], false);

    // Both files match the independently computed mixes, byte for byte: the
    // monitor bus at the master level, the program bus without it.
    let frames = frame_count(100);
    let master = 10f64.powf(-12.0 / 20.0);
    let sums = |pick: fn(f64) -> bool| -> Vec<f64> {
        (0..frames)
            .map(|n| {
                [440.0, 1000.0, 880.0]
                    .iter()
                    .filter(|&&f| pick(f))
                    .map(|&f| tone(f, audio_monitor::DEFAULT_SAMPLE_RATE, n))
                    .sum()
            })
            .collect()
    };
    let expected_monitor = expected_samples(&sums(|f| f == 440.0 || f == 880.0), master);
    let expected_program = expected_samples(&sums(|f| f == 1000.0 || f == 880.0), 1.0);
    assert_eq!(
        audio_monitor::read_wave_pcm16(&monitor_path).unwrap().samples,
        expected_monitor
    );
    assert_eq!(
        audio_monitor::read_wave_pcm16(&program_path).unwrap().samples,
        expected_program
    );

    // The muted master silences the monitor bus and leaves the program alone.
    let mut muted_config = config.clone();
    muted_config.muted = true;
    let muted_monitor = scratch.file("muted.wav");
    let muted_receipt = audio_monitor
        ::render_monitor(&muted_config, Bus::Monitor, &muted_monitor, 100, false)
        .expect("the muted monitor render writes");
    assert_eq!(muted_receipt["master_muted"], true);
    assert!(
        audio_monitor::read_wave_pcm16(&muted_monitor)
            .unwrap()
            .samples
            .iter()
            .all(|&sample| sample == 0),
        "the muted monitor bus is silence"
    );
    let program_muted = scratch.file("program-muted.wav");
    audio_monitor
        ::render_monitor(&muted_config, Bus::Program, &program_muted, 100, false)
        .expect("the muted program render writes");
    assert_eq!(
        audio_monitor::read_wave_pcm16(&program_muted).unwrap().samples,
        audio_monitor::read_wave_pcm16(&program_path).unwrap().samples,
        "the program bus ignores the master mute"
    );
}

#[test]
fn cli_renders_and_frequency_analysis_finds_each_tone() {
    let scratch = Scratch::new("cli-renders");
    let data = scratch.data();
    let monitor_path = scratch.file("cli-monitor.wav");
    let program_path = scratch.file("cli-program.wav");
    let tracks = json!([
        {"track": 1, "mode": "monitor_only", "source": {"tone_hz": 440.0}},
        {"track": 2, "mode": "off", "source": {"tone_hz": 1000.0}}
    ]);
    let monitor_receipt = cli_ok(
        &data,
        &[
            "--audio-monitor",
            &json!({
                "action": "render_monitor",
                "output": monitor_path.display().to_string(),
                "bus": "monitor",
                "tracks": tracks,
                "duration_ms": 100
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(monitor_receipt["bus"], "monitor");
    assert_eq!(monitor_receipt["verified"], true);
    assert_eq!(monitor_receipt["tracks"][0]["contributing"], true);
    assert_eq!(monitor_receipt["tracks"][1]["contributing"], false);

    let program_receipt = cli_ok(
        &data,
        &[
            "--audio-monitor",
            &json!({
                "action": "render_monitor",
                "output": program_path.display().to_string(),
                "bus": "program",
                "tracks": tracks,
                "duration_ms": 100
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(program_receipt["bus"], "program");
    assert_eq!(program_receipt["verified"], true);
    assert_eq!(program_receipt["tracks"][0]["contributing"], false);
    assert_eq!(program_receipt["tracks"][1]["contributing"], true);

    // The monitor file carries 440 Hz and not 1000 Hz; the program file the
    // other way round. Both tones sit on exact analysis bins, so an absent
    // tone measures near zero.
    let monitor_wave = audio_monitor::read_wave_pcm16(&monitor_path)
        .expect("the CLI monitor render reads back");
    let monitor_samples = first_channel(&monitor_wave.samples, monitor_wave.channels);
    let p440 = tone_power(&monitor_samples, 440.0, 48_000);
    let p1000 = tone_power(&monitor_samples, 1000.0, 48_000);
    let p2200 = tone_power(&monitor_samples, 2200.0, 48_000);
    assert!(
        p440 > 100.0 * p1000 && p440 > 100.0 * p2200,
        "the monitor bus carries 440 Hz and nothing else: 440={p440}, 1000={p1000}, 2200={p2200}"
    );
    let program_wave = audio_monitor::read_wave_pcm16(&program_path)
        .expect("the CLI program render reads back");
    let program_samples = first_channel(&program_wave.samples, program_wave.channels);
    let q440 = tone_power(&program_samples, 440.0, 48_000);
    let q1000 = tone_power(&program_samples, 1000.0, 48_000);
    let q2200 = tone_power(&program_samples, 2200.0, 48_000);
    assert!(
        q1000 > 100.0 * q440 && q1000 > 100.0 * q2200,
        "the program bus carries 1000 Hz and nothing else: 440={q440}, 1000={q1000}, 2200={q2200}"
    );
}

#[test]
fn file_sourced_tracks_fold_a_real_wave() {
    let scratch = Scratch::new("file-source");
    let fixture = scratch.file("fixture.wav");
    write_tone_fixture(&fixture, 440.0, 4800, 48_000);
    let data = scratch.data();
    let output = scratch.file("render.wav");
    let receipt = cli_ok(
        &data,
        &[
            "--audio-monitor",
            &json!({
                "action": "render_monitor",
                "output": output.display().to_string(),
                "default_mode": "monitor_only",
                "duration_ms": 100,
                "tracks": [{"track": 5, "source": {"file": fixture.display().to_string()}}]
            })
            .to_string(),
        ],
        &[],
    );
    let track = &receipt["tracks"][0];
    assert_eq!(track["track"], 5);
    assert_eq!(track["mode"], "monitor_only");
    assert_eq!(track["contributing"], true);
    let peak = track["peak"].as_f64().expect("the fixture track reports a peak");
    assert!(
        peak > 0.49 && peak <= 0.501,
        "the fixture tone rides at half scale: {peak}"
    );
    assert_eq!(receipt["verified"], true);

    // The render carries the fixture's frequency, and the receipt round-trips
    // the source so a persisted routing replays unchanged.
    let wave = audio_monitor::read_wave_pcm16(&output).expect("the file-sourced render reads back");
    let samples = first_channel(&wave.samples, wave.channels);
    let p440 = tone_power(&samples, 440.0, 48_000);
    let p2200 = tone_power(&samples, 2200.0, 48_000);
    assert!(p440 > 100.0 * p2200, "the render carries 440 Hz: {p440} vs {p2200}");
    let status = cli_ok(
        &data,
        &[
            "--audio-monitor",
            &json!({
                "action": "status",
                "tracks": [{"track": 5, "source": {"file": fixture.display().to_string()}}]
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(
        status["tracks"][0]["source"],
        json!({"file": fixture.display().to_string()})
    );
}

#[test]
fn strict_inputs_are_refused() {
    let scratch = Scratch::new("strict-inputs");
    let data = scratch.data();
    let cases: Vec<(String, &str)> = vec![
        (
            json!({"action": "status", "bogus": 1}).to_string(),
            "Unknown audio_monitor field",
        ),
        (
            json!({"action": "explode"}).to_string(),
            "Unknown audio monitor action explode",
        ),
        (
            json!({"action": "set_track_mode", "track": 1, "mode": "quantum"}).to_string(),
            "The audio monitor mode \"quantum\" is not recognised",
        ),
        (
            json!({"action": "set_volume", "volume_db": -200.0}).to_string(),
            "must sit between -96 and 24 dB",
        ),
        (
            json!({"action": "render_monitor", "output": "x.wav"}).to_string(),
            "The audio monitor render names no tracks",
        ),
        (
            json!({"action": "render_monitor", "output": "x.wav", "bus": "sidecar", "tracks": [{"track": 1}]}).to_string(),
            "The audio monitor bus \"sidecar\" is not recognised",
        ),
        (
            json!({"action": "start", "sample_rate": 4000}).to_string(),
            "sample rate must sit between 8000 and 192000",
        ),
        (
            json!({"action": "status", "tracks": [{"track": 1}, {"track": 1}]}).to_string(),
            "Audio monitor track 1 is configured twice",
        ),
        (
            json!({"action": "status", "tracks": [{"mode": "off"}]}).to_string(),
            "names no track number",
        ),
        (
            json!({"action": "status", "tracks": [{"track": 1, "source": {"noise": true}}]}).to_string(),
            "names neither a tone, a file, nor silence",
        ),
        (
            json!({"action": "status", "tracks": [{"track": 1, "source": {"tone_hz": 0}}]}).to_string(),
            "tone must be a positive frequency",
        ),
        (
            json!({"action": "status", "channels": 9}).to_string(),
            "channel count must sit between 1 and 8",
        ),
    ];
    for (input, expected) in cases {
        let failed = cli_fails(&data, &["--audio-monitor", &input], &[]);
        assert!(
            failed.contains(expected),
            "the refusal for {input} says {expected:?}: {failed}"
        );
    }
}

#[test]
fn render_output_safety_refuses_clobber_traversal_and_symlinks() {
    let scratch = Scratch::new("output-safety");
    let data = scratch.data();
    let tracks = json!([{"track": 1, "mode": "monitor_only", "source": {"tone_hz": 440.0}}]);
    let render_input = |output: String, overwrite: Option<bool>| -> String {
        let mut body = json!({
            "action": "render_monitor",
            "output": output,
            "bus": "monitor",
            "tracks": tracks,
            "duration_ms": 100
        });
        if let Some(overwrite) = overwrite {
            body["overwrite"] = json!(overwrite);
        }
        body.to_string()
    };

    let out = scratch.file("render.wav");
    let first = cli_ok(
        &data,
        &["--audio-monitor", &render_input(out.display().to_string(), None)],
        &[],
    );
    assert_eq!(first["verified"], true, "{first}");

    let second = cli_fails(
        &data,
        &["--audio-monitor", &render_input(out.display().to_string(), None)],
        &[],
    );
    assert!(
        second.contains("pass overwrite to replace it"),
        "the second render refuses to clobber: {second}"
    );

    let replaced = cli_ok(
        &data,
        &["--audio-monitor", &render_input(out.display().to_string(), Some(true))],
        &[],
    );
    assert_eq!(replaced["verified"], true, "{replaced}");

    let climbing = data.join("..").join("render.wav");
    let refused = cli_fails(
        &data,
        &["--audio-monitor", &render_input(climbing.display().to_string(), None)],
        &[],
    );
    assert!(
        refused.contains("climbs above its own directory"),
        "the traversal is refused: {refused}"
    );

    #[cfg(unix)]
    {
        let link = data.join("link.wav");
        std::os::unix::fs::symlink(data.join("elsewhere.wav"), &link)
            .expect("the symlink is created");
        let refused = cli_fails(
            &data,
            &["--audio-monitor", &render_input(link.display().to_string(), None)],
            &[],
        );
        assert!(
            refused.contains("is already a symlink"),
            "the symlink target is refused: {refused}"
        );
        let through = cli_ok(
            &data,
            &["--audio-monitor", &render_input(link.display().to_string(), Some(true))],
            &[],
        );
        assert_eq!(through["verified"], true, "{through}");
        assert!(
            data.join("elsewhere.wav").is_file(),
            "the explicit overwrite writes through the symlink"
        );
    }
}

#[test]
fn action_then_body_spelling_and_single_action() {
    let scratch = Scratch::new("action-spelling");
    let data = scratch.data();
    let receipt = cli_ok(
        &data,
        &["--audio-monitor", "set_track_mode", r#"{"track":3,"mode":"monitor_and_output"}"#],
        &[],
    );
    assert_eq!(receipt["action"], "set_track_mode");
    assert_eq!(receipt["track"], 3);
    assert_eq!(receipt["mode"], "monitor_and_output");
    let tracks = receipt["tracks"].as_array().expect("the routing table");
    assert!(
        tracks
            .iter()
            .any(|t| t["track"] == 3 && t["mode"] == "monitor_and_output"),
        "the routing table carries the change: {tracks:?}"
    );

    // Matching repeated action succeeds; disagreeing actions are refused.
    let same = cli_ok(&data, &["--audio-monitor", "status", r#"{"action":"status"}"#], &[]);
    assert_eq!(same["action"], "status");
    let failed = cli_fails(&data, &["--audio-monitor", "status", r#"{"action":"stop"}"#], &[]);
    assert!(
        failed.contains("The action is supplied twice and the two disagree"),
        "{failed}"
    );

    // A bare call answers the default status.
    let bare = cli_ok(&data, &["--audio-monitor"], &[]);
    assert_eq!(bare["action"], "status");
}

#[test]
fn settings_persist_and_read_back() {
    let scratch = Scratch::new("persistence");
    let data = scratch.data();
    let receipt = cli_ok(
        &data,
        &["--audio-monitor", "set_track_mode", r#"{"track":2,"mode":"monitor_only"}"#],
        &[],
    );
    assert_eq!(receipt["action"], "set_track_mode");
    let level = cli_ok(
        &data,
        &["--audio-monitor", "set_volume", r#"{"volume_db":-6.5}"#],
        &[],
    );
    assert_eq!(level["volume_db"], -6.5);
    assert_eq!(level["muted"], false);

    // studio.json carries the saved block under overrides.
    let saved = saved_audio_monitor(&data);
    assert_eq!(saved["volume_db"], -6.5);
    assert_eq!(saved["muted"], false);
    let tracks = saved["tracks"].as_array().expect("the saved routing");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["track"], 2);
    assert_eq!(tracks[0]["mode"], "monitor_only");
    assert_eq!(tracks[0]["source"], json!({"silence": true}));

    // A fresh call with no fields reads the saved routing back.
    let status = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status["volume_db"], -6.5);
    let status_tracks = status["tracks"].as_array().expect("the status routing");
    assert_eq!(status_tracks.len(), 1);
    assert_eq!(status_tracks[0]["track"], 2);
    assert_eq!(status_tracks[0]["mode"], "monitor_only");

    // An explicit request outranks the saved block, and persists over it.
    let override_level = cli_ok(
        &data,
        &["--audio-monitor", "set_volume", r#"{"volume_db":-1.5,"muted":true}"#],
        &[],
    );
    assert_eq!(override_level["volume_db"], -1.5);
    assert_eq!(override_level["muted"], true);
    let saved = saved_audio_monitor(&data);
    assert_eq!(saved["volume_db"], -1.5);
    assert_eq!(saved["muted"], true);
}

/// Read the saved `audio_monitor` block out of the scratch studio.json.
fn saved_audio_monitor(data: &Path) -> Value {
    let document: Value = serde_json::from_str(
        &fs::read_to_string(data.join("studio.json")).expect("studio.json exists"),
    )
    .expect("studio.json is JSON");
    let text = document["overrides"]["audio_monitor"]
        .as_str()
        .expect("the saved audio_monitor block");
    serde_json::from_str(text).expect("the saved block is JSON")
}

#[test]
fn saved_defaults_reject_request_and_unknown_fields() {
    let scratch = Scratch::new("saved-defaults");
    let data = scratch.data();
    cli_ok(
        &data,
        &["--audio-monitor", "set_track_mode", r#"{"track":1,"mode":"off"}"#],
        &[],
    );
    let path = data.join("studio.json");
    let mut document: Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("studio.json exists"))
            .expect("studio.json is JSON");
    if document.get("overrides").and_then(Value::as_object).is_none() {
        document["overrides"] = json!({});
    }

    // A saved request field is refused.
    document["overrides"]["audio_monitor"] = json!(r#"{"action":"status","volume_db":-3.0}"#);
    fs::write(&path, document.to_string()).expect("the edited studio.json is written");
    let failed = cli_fails(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert!(
        failed.contains("Provide action with the operation, not as a saved default"),
        "{failed}"
    );

    // An unknown saved field is refused.
    document["overrides"]["audio_monitor"] = json!(r#"{"bogus":1}"#);
    fs::write(&path, document.to_string()).expect("the edited studio.json is written");
    let failed = cli_fails(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert!(failed.contains("Unknown audio_monitor field"), "{failed}");
}

#[test]
fn environment_and_settings_configure_the_monitor_at_runtime() {
    let scratch = Scratch::new("runtime-config");
    let data = scratch.data();

    // The settings registry key feeds the monitor.
    cli_ok(&data, &["--settings-set", "audio.monitoring_volume_db=-3.5"], &[]);
    let status = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status["volume_db"], -3.5);

    // The environment override beats the saved settings.
    let status = cli_ok(
        &data,
        &["--audio-monitor", r#"{"action":"status"}"#],
        &[("DISC_LIBRARY_AUDIO_MONITORING_VOLUME_DB", "-4.5")],
    );
    assert_eq!(status["volume_db"], -4.5);

    // An explicit request beats the environment override.
    let level = cli_ok(
        &data,
        &["--audio-monitor", "set_volume", r#"{"volume_db":-1.0}"#],
        &[("DISC_LIBRARY_AUDIO_MONITORING_VOLUME_DB", "-4.5")],
    );
    assert_eq!(level["volume_db"], -1.0);

    // The default mode setting feeds the monitor too.
    cli_ok(
        &data,
        &["--settings-set", "audio.monitoring_default_mode=monitor_only"],
        &[],
    );
    let status = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status["default_mode"], "monitor_only");
}

#[test]
fn devices_receipt_lists_real_devices() {
    let scratch = Scratch::new("devices");
    let data = scratch.data();
    let receipt = cli_ok(&data, &["--audio-monitor", r#"{"action":"devices"}"#], &[]);
    assert_eq!(receipt["action"], "devices");
    let backend = receipt["backend"].as_str().expect("the backend");
    assert!(
        ["alsa", "wasapi", "none"].contains(&backend),
        "the backend is named: {backend}"
    );
    let devices = receipt["devices"].as_array().expect("the device list");
    assert!(
        !devices.is_empty(),
        "this machine publishes at least one output device"
    );
    let ids: Vec<String> = devices
        .iter()
        .map(|device| device["id"].as_str().expect("the device id").to_owned())
        .collect();
    for device in devices {
        assert!(device["name"].as_str().is_some_and(|name| !name.is_empty()));
        assert!(device["is_default"].is_boolean());
    }
    if let Some(default) = receipt["default"].as_str() {
        assert!(
            ids.iter().any(|id| id == default),
            "the default {default} appears in the list"
        );
    }
}

#[test]
fn live_session_writes_real_frames_to_the_device() {
    let scratch = Scratch::new("live-session");
    let data = scratch.data();

    // The command line opens the real device and plays the monitor mix.
    let start = cli_ok(
        &data,
        &[
            "--audio-monitor",
            "start",
            r#"{"duration_ms":120,"tracks":[{"track":1,"mode":"monitor_only","source":{"tone_hz":440}}]}"#,
        ],
        &[],
    );
    assert_eq!(start["running"], true);
    assert_eq!(start["live"], true);
    assert_eq!(start["sample_format"], "pcm_s16");
    assert_ne!(start["state"], "closed");
    let frames = start["frames_written"].as_u64().expect("the frame count");
    assert!(
        frames > 0 && frames <= 5760,
        "the device accepted real frames: {frames}"
    );

    // A second call in a fresh process finds no session of its own.
    let stop = cli_ok(&data, &["--audio-monitor", r#"{"action":"stop"}"#], &[]);
    assert_eq!(stop["running"], false);
    assert_eq!(stop["state"], "closed");
    assert!(
        stop["message"]
            .as_str()
            .is_some_and(|message| message.contains("No monitoring session")),
        "the fresh process reports no session: {stop}"
    );

    // Inside one process the session carries level changes and stops cleanly.
    let _live_guard = LIVE_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let running = audio_monitor
        ::operation(&json!({
            "action": "start",
            "duration_ms": 120,
            "tracks": [{"track": 1, "mode": "monitor_only", "source": {"tone_hz": 440}}]
        }))
        .expect("the in-process session starts");
    assert_eq!(running["running"], true);
    assert!(running["frames_written"].as_u64().unwrap() > 0);
    let level = audio_monitor
        ::operation(&json!({"action": "set_volume", "volume_db": -3.0}))
        .expect("the level change applies");
    assert_eq!(level["volume_db"], -3.0);
    let status = audio_monitor
        ::operation(&json!({"action": "status"}))
        .expect("the status reads the live engine");
    assert_eq!(status["running"], true);
    assert_eq!(status["volume_db"], -3.0);
    let stopped = audio_monitor
        ::operation(&json!({"action": "stop"}))
        .expect("the session stops");
    assert_eq!(stopped["running"], false);
    assert_eq!(stopped["state"], "stopped");
    assert!(stopped["frames_written"].as_u64().unwrap() > 0);
}

#[test]
fn module_strict_parsing_rejects_malformed_inputs() {
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"action": "status", "volume_db": "loud"}),
            "volume_db must be a number",
        ),
        (
            json!({"action": "status", "muted": "yes"}),
            "muted must be true or false",
        ),
        (
            json!({"action": "status", "sample_rate": 240}),
            "sample rate must sit between 8000 and 192000",
        ),
        (
            json!({"action": "status", "buffer_ms": 0}),
            "buffer must sit between 1 and 4000 milliseconds",
        ),
        (
            json!({"action": "set_track_mode", "track": 1}),
            "names no mode",
        ),
        (
            json!({"action": "render_monitor", "output": "x.wav"}),
            "render names no tracks",
        ),
        (
            json!({"action": "render_monitor", "output": "x.wav", "bus": "sidecar", "tracks": [{"track": 1}]}),
            "bus \"sidecar\" is not recognised",
        ),
        (
            json!({"action": "bogus"}),
            "action \"bogus\" is not recognised",
        ),
        (
            json!({"action": "start", "duration_ms": 5}),
            "playback must sit between 10 and 60000 milliseconds",
        ),
        (
            json!({"action": "set_volume"}),
            "names neither a level nor a mute",
        ),
    ];
    for (input, expected) in cases {
        let error = audio_monitor::operation(&input).expect_err("the malformed input is refused");
        assert!(
            error.contains(expected),
            "the refusal for {input} says {expected:?}: {error}"
        );
    }

    // The default action is the status.
    let status = audio_monitor::operation(&json!({})).expect("a bare call answers");
    assert_eq!(status["action"], "status");
}

#[test]
fn help_names_the_monitoring_settings() {
    let scratch = Scratch::new("help");
    let data = scratch.data();
    let output = run_cli(&data, &["--help"], &[]);
    assert!(output.status.success(), "the help answers");
    let text = String::from_utf8(output.stdout).expect("the help is UTF-8");
    for key in [
        "audio.monitoring_device",
        "audio.monitoring_volume_db",
        "audio.monitoring_buffer_ms",
        "audio.monitoring_default_mode",
    ] {
        assert!(text.contains(key), "the help names {key}");
    }
}

#[test]
fn served_tools_list_and_call_drive_the_monitor() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let scratch = Scratch::new("serve");
    let data = scratch.data();
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(data.join("settings"), settings.join("\n")).expect("the settings file is written");

    let port = TcpListener::bind("127.0.0.1:0")
        .expect("an ephemeral port is reserved")
        .local_addr()
        .expect("the port is known")
        .port();
    let mut server = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .expect("the serve process starts");
    let mut banner = String::new();
    BufReader::new(server.stdout.take().expect("the serve stdout"))
        .read_line(&mut banner)
        .expect("the serve banner is read");
    assert!(banner.contains("/mcp"), "{banner}");
    let key_path = data.join("server.key");
    let deadline = Instant::now() + Duration::from_secs(30);
    let key = loop {
        match fs::read_to_string(&key_path) {
            Ok(key) if !key.trim().is_empty() => break key,
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
            _ => panic!("the bearer key never appeared"),
        }
    };

    let post = |body: &str| -> Value {
        let mut stream =
            TcpStream::connect(("127.0.0.1", port)).expect("the serve port accepts a connection");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .expect("the request is written");
        let mut response = String::new();
        stream.read_to_string(&mut response).expect("the response is read");
        serde_json::from_str(response.split_once("\r\n\r\n").expect("the response has a body").1)
            .expect("the response is JSON")
    };

    let listed =
        post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}).to_string());
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("the tool catalogue is a list");
    let entry = tools
        .iter()
        .find(|tool| tool["name"] == json!("audio_monitor"))
        .expect("audio_monitor is served");
    let schema = &entry["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false), "{entry}");
    let action_enum = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum is a list");
    for action in [
        "devices",
        "start",
        "stop",
        "set_track_mode",
        "set_volume",
        "status",
        "render_monitor",
    ] {
        assert!(
            action_enum.iter().any(|value| value == &json!(action)),
            "the served action enum omits {action}: {action_enum:?}"
        );
    }
    assert_eq!(
        schema["properties"]["tracks"]["items"]["additionalProperties"],
        json!(false),
        "{entry}"
    );
    assert_eq!(
        schema["properties"]["tracks"]["items"]["required"],
        json!(["track"]),
        "{entry}"
    );

    let called = post(&json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"audio_monitor","arguments":{"input":{"action":"devices"}}}}).to_string());
    assert_eq!(called["result"]["isError"], json!(false), "{called}");
    let receipt = &called["result"]["structuredContent"];
    assert_eq!(receipt["action"], json!("devices"), "{receipt}");
    assert!(receipt["devices"].is_array(), "{receipt}");

    let refused = post(&json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"audio_monitor","arguments":{"input":{"action":"not-an-action"}}}}).to_string());
    assert_eq!(refused["result"]["isError"], json!(true), "{refused}");

    let mixed = post(&json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"audio_monitor","arguments":{"input":{"action":"status"},"device":"x"}}}).to_string());
    assert_eq!(mixed["result"]["isError"], json!(true), "{mixed}");

    let null_input = post(&json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"audio_monitor","arguments":{"input":null}}}).to_string());
    assert_eq!(null_input["result"]["isError"], json!(true), "{null_input}");

    // A live start can override both saved controls. Neither a partial edit
    // nor a rejected request may restore the other control's stale default.
    let call = |input: Value| {
        let reply = post(&json!({
            "jsonrpc":"2.0", "id":6, "method":"tools/call",
            "params":{"name":"audio_monitor", "arguments":{"input":input}}
        }).to_string());
        reply["result"].clone()
    };
    let saved = call(json!({"action":"set_volume", "volume_db":-6.0, "muted":false}));
    let start = call(json!({
        "action":"start", "duration_ms":1500, "buffer_ms":4000,
        "volume_db":-31.0, "muted":true
    }));
    let trim = call(json!({"action":"set_volume", "volume_db":-12.0}));
    let invalid = call(json!({"action":"set_volume", "volume_db":200}));
    let status = call(json!({"action":"status"}));
    let before = Instant::now();
    let stop = call(json!({"action":"stop"}));
    let elapsed = before.elapsed();
    let restart = call(json!({"action":"start", "duration_ms":50, "volume_db":-24.0}));
    let unmute = call(json!({"action":"set_volume", "muted":false}));
    let current = call(json!({"action":"set_volume"}));
    let end = call(json!({"action":"stop"}));
    server.kill().expect("the serve process is stopped");
    let _ = server.wait();

    for result in [&saved, &start, &trim, &status, &stop, &restart, &unmute, &current, &end] {
        assert_eq!(result["isError"], false, "{result}");
    }
    assert_eq!(start["structuredContent"]["running"], true);
    assert_eq!(trim["structuredContent"]["muted"], true);
    assert_eq!(invalid["isError"], true);
    assert_eq!(status["structuredContent"]["running"], true);
    assert_eq!(status["structuredContent"]["volume_db"], -12.0);
    assert_eq!(status["structuredContent"]["muted"], true);
    assert_eq!(stop["structuredContent"]["state"], "stopped");
    assert!(elapsed < Duration::from_secs(1), "stop took {elapsed:?}");
    assert_eq!(restart["structuredContent"]["muted"], true);
    assert_eq!(unmute["structuredContent"]["volume_db"], -24.0);
    assert_eq!(unmute["structuredContent"]["muted"], false);
    assert_eq!(current["structuredContent"], unmute["structuredContent"]);
    assert_eq!(saved_audio_monitor(&data)["volume_db"], -24.0);
    assert_eq!(saved_audio_monitor(&data)["muted"], false);
}

#[test]
fn stereo_antiphase_wav_preserves_channels_and_does_not_collapse_or_loop() {
    let scratch = Scratch::new("stereo-antiphase");
    let wav_path = scratch.file("antiphase_48k.wav");
    let frames = 4_800usize; // 100 ms @ 48 kHz
    let mut stereo_samples = Vec::with_capacity(frames * 2);
    for n in 0..frames {
        let s = ((2.0 * std::f64::consts::PI * 440.0 * n as f64 / 48_000.0).sin() * 0.5 * 32767.0)
            .round() as i16;
        stereo_samples.push(s);
        stereo_samples.push(s.saturating_neg());
    }
    audio_monitor::write_wave_pcm16(
        &wav_path,
        &audio_monitor::WavePcm16 {
            sample_rate: 48_000,
            channels: 2,
            samples: stereo_samples,
        },
        false,
    )
    .expect("write stereo antiphase fixture");

    let config = MonitorConfig {
        sample_rate: 48_000,
        channels: 2,
        tracks: vec![TrackConfig {
            track: 1,
            mode: MonitorMode::MonitorOnly,
            gain_db: 0.0,
            muted: false,
            source: TrackSource::File {
                path: wav_path.clone(),
            },
        }],
        ..MonitorConfig::default()
    };
    let out = scratch.file("out_stereo.wav");
    let receipt =
        audio_monitor::render_monitor(&config, Bus::Monitor, &out, 100, false).expect("render");
    let peak = receipt["tracks"][0]["peak"].as_f64().unwrap();
    assert!(
        peak > 0.45,
        "anti-phase stereo WAV must preserve full L/R amplitude, got peak={peak}"
    );
    let wave = audio_monitor::read_wave_pcm16(&out).expect("read back stereo render");
    assert_eq!(wave.channels, 2);
    let left: Vec<i16> = wave.samples.iter().step_by(2).copied().collect();
    let right: Vec<i16> = wave.samples.iter().skip(1).step_by(2).copied().collect();
    let pl = tone_power(&left, 440.0, 48_000);
    let pr = tone_power(&right, 440.0, 48_000);
    assert!(pl > 0.05 && pr > 0.05, "both L and R must carry 440 Hz: L={pl}, R={pr}");
    for (&l, &r) in left.iter().zip(right.iter()) {
        assert!(
            (i32::from(l) + i32::from(r)).abs() <= 1,
            "L and R must remain anti-phase: L={l}, R={r}"
        );
    }

    // Resampling 44.1 kHz stereo anti-phase WAV -> 48 kHz stereo also preserves separation.
    let wav_44k = scratch.file("antiphase_44k.wav");
    let frames_44k = 4_410usize;
    let mut s44 = Vec::with_capacity(frames_44k * 2);
    for n in 0..frames_44k {
        let s = ((2.0 * std::f64::consts::PI * 440.0 * n as f64 / 44_100.0).sin() * 0.5 * 32767.0)
            .round() as i16;
        s44.push(s);
        s44.push(s.saturating_neg());
    }
    audio_monitor::write_wave_pcm16(
        &wav_44k,
        &audio_monitor::WavePcm16 {
            sample_rate: 44_100,
            channels: 2,
            samples: s44,
        },
        false,
    )
    .expect("write 44.1 kHz stereo fixture");
    let out_48k = scratch.file("out_resampled.wav");
    let mut cfg44 = config.clone();
    cfg44.tracks[0].source = TrackSource::File { path: wav_44k };
    let r44 = audio_monitor::render_monitor(&cfg44, Bus::Monitor, &out_48k, 100, false)
        .expect("render resampled");
    assert!(
        r44["tracks"][0]["peak"].as_f64().unwrap() > 0.40,
        "resampled anti-phase stereo must preserve channel energy"
    );

    // Short file (20 ms) rendered for 100 ms must zero-pad the tail rather than silently looping.
    let short_wav = scratch.file("short_20ms.wav");
    write_tone_fixture(&short_wav, 440.0, 960, 48_000);
    let out_short = scratch.file("out_short.wav");
    let mut cfg_short = config;
    cfg_short.tracks[0].source = TrackSource::File { path: short_wav };
    audio_monitor::render_monitor(&cfg_short, Bus::Monitor, &out_short, 100, false)
        .expect("render short file");
    let short_back = audio_monitor::read_wave_pcm16(&out_short).expect("read short render");
    let tail = &short_back.samples[2400 * 2..]; // after 50 ms
    assert!(
        tail.iter().all(|&s| s == 0),
        "short file must zero-pad past EOF instead of silently looping"
    );
}

#[test]
fn settings_precedence_and_registry_validation_align_with_audio_monitor() {
    let scratch = Scratch::new("settings-align");
    let data = scratch.data();

    // P2-1: set_volume must NOT be shadowed by an earlier audio.monitoring_volume_db setting.
    cli_ok(&data, &["--settings-set", "audio.monitoring_volume_db=-2.0"], &[]);
    let set_v = cli_ok(
        &data,
        &["--audio-monitor", "set_volume", r#"{"volume_db":-10.0}"#],
        &[],
    );
    assert_eq!(set_v["volume_db"], -10.0);
    let status = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(
        status["volume_db"], -10.0,
        "persisted set_volume must not be reverted by audio.monitoring_volume_db"
    );

    // P2-2: Positive cue headroom up to +24 dB is accepted; out-of-range volume/buffer/mode are refused.
    cli_ok(&data, &["--settings-set", "audio.monitoring_volume_db=6.0"], &[]);
    let status_hot = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status_hot["volume_db"], 6.0);
    cli_fails(&data, &["--settings-set", "audio.monitoring_volume_db=25.0"], &[]);
    cli_fails(&data, &["--settings-set", "audio.monitoring_volume_db=-97.0"], &[]);

    cli_fails(&data, &["--settings-set", "audio.monitoring_default_mode=garbage"], &[]);
    cli_ok(&data, &["--settings-set", "audio.monitoring_default_mode=monitor_and_output"], &[]);
    let status_mode = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status_mode["default_mode"], "monitor_and_output");

    cli_fails(&data, &["--settings-set", "audio.monitoring_buffer_ms=5000"], &[]);
    cli_ok(&data, &["--settings-set", "audio.monitoring_buffer_ms=4000"], &[]);
    let status_buf = cli_ok(&data, &["--audio-monitor", r#"{"action":"status"}"#], &[]);
    assert_eq!(status_buf["buffer_ms"], 4000);
}

#[test]
fn strict_nested_tracks_source_and_malformed_wav_chunk_are_rejected() {
    let scratch = Scratch::new("strict-nested");
    let data = scratch.data();

    // Non-array tracks must fail.
    let err = cli_fails(
        &data,
        &["--audio-monitor", r#"{"action":"status","tracks":"not-an-array"}"#],
        &[],
    );
    assert!(err.contains("tracks must be an array"), "{err}");

    // Unknown track key must fail.
    let err = cli_fails(
        &data,
        &["--audio-monitor", r#"{"action":"status","tracks":[{"track":1,"bogus":123}]}"#],
        &[],
    );
    assert!(err.contains("Unknown audio monitor track 0 field \"bogus\""), "{err}");

    // Unknown source key alongside valid key must fail.
    let err = cli_fails(
        &data,
        &[
            "--audio-monitor",
            r#"{"action":"status","tracks":[{"track":1,"source":{"tone_hz":440,"bogus":true}}]}"#,
        ],
        &[],
    );
    assert!(err.contains("Unknown audio monitor track 1 source field \"bogus\""), "{err}");

    // Conflicting tone_hz + file must fail.
    let err = cli_fails(
        &data,
        &[
            "--audio-monitor",
            r#"{"action":"status","tracks":[{"track":1,"source":{"tone_hz":440,"file":"/tmp/nope.wav"}}]}"#,
        ],
        &[],
    );
    assert!(err.contains("must specify only one of tone_hz, file, or silence"), "{err}");

    // Untrusted 4 GiB WAV chunk size in a 20-byte file must fail safely without OOM.
    let mut bad_wav = Vec::new();
    bad_wav.extend_from_slice(b"RIFF");
    bad_wav.extend_from_slice(&12u32.to_le_bytes());
    bad_wav.extend_from_slice(b"WAVE");
    bad_wav.extend_from_slice(b"fmt ");
    bad_wav.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    let err = audio_monitor::read_wave_pcm16_bytes(&bad_wav)
        .expect_err("4 GiB chunk in 20-byte WAV must be rejected before allocation");
    assert!(err.contains("truncated"), "{err}");
}

#[test]
fn mono_and_multichannel_frame_accounting_and_continuous_live_pump() {
    use std::sync::{Arc, Mutex};
    let _live_guard = LIVE_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());

    struct MockPcm {
        rate: u32,
        channels: u32,
        frames: u64,
        written: Arc<Mutex<Vec<i16>>>,
        stopped: bool,
    }
    impl audio_monitor::PcmOutput for MockPcm {
        fn write_i16_interleaved(&mut self, samples: &[i16]) -> Result<u64, String> {
            let ch = self.channels as usize;
            if samples.len() % ch != 0 {
                return Err("unaligned".into());
            }
            let f = (samples.len() / ch) as u64;
            self.frames += f;
            self.written.lock().unwrap().extend_from_slice(samples);
            Ok(f)
        }
        fn drain(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stop(&mut self) -> Result<(), String> {
            self.stopped = true;
            Ok(())
        }
        fn state(&self) -> &'static str {
            if self.stopped { "stopped" } else { "running" }
        }
        fn frames_written(&self) -> u64 {
            self.frames
        }
        fn underruns(&self) -> u64 {
            0
        }
        fn sample_rate(&self) -> u32 {
            self.rate
        }
        fn channels(&self) -> u32 {
            self.channels
        }
        fn is_float(&self) -> bool {
            false
        }
    }

    // 1. Verify exact frame accounting across 1ch (mono), 2ch (stereo), 6ch (5.1), 8ch (7.1).
    for channels in [1u32, 2, 6, 8] {
        let written = Arc::new(Mutex::new(Vec::new()));
        let mock = Box::new(MockPcm {
            rate: 48_000,
            channels,
            frames: 0,
            written: Arc::clone(&written),
            stopped: false,
        });
        let config = MonitorConfig {
            sample_rate: 48_000,
            channels,
            buffer_ms: 20,
            tracks: vec![TrackConfig {
                track: 1,
                mode: MonitorMode::MonitorOnly,
                gain_db: 0.0,
                muted: false,
                source: TrackSource::Tone { frequency_hz: 440.0 },
            }],
            ..MonitorConfig::default()
        };
        let mut engine = audio_monitor::MonitorEngine::new(config);
        let start = engine.start_with_stream(mock, 100).expect("start mock stream");
        assert_eq!(
            start["frames_written"], 4800,
            "channels={channels} must report exact 4800 frames for 100ms @ 48kHz"
        );
        // Let background pump run briefly to confirm continuous feeding without starvation.
        std::thread::sleep(std::time::Duration::from_millis(60));
        let pushed: Vec<i16> = vec![12_000; 480 * channels as usize];
        assert!(
            audio_monitor::push_live_monitor_pcm(48_000, channels, &pushed),
            "push_live_monitor_pcm must deliver live chunks while running"
        );
        std::thread::sleep(std::time::Duration::from_millis(35));
        let stopped = engine.stop();
        assert_eq!(stopped["running"], false);
        assert_eq!(stopped["state"], "stopped");
        let total_frames = stopped["frames_written"].as_u64().unwrap();
        assert!(
            total_frames > 4800,
            "continuous pump must keep writing frames after initial burst (got {total_frames})"
        );
        assert!(
            written.lock().unwrap().iter().any(|&s| s == 12_000),
            "pushed live PCM samples must reach the output stream"
        );
    }

    // 2. Live CLI mono start must write exact 4800 frames (not truncated to 2400).
    let scratch = Scratch::new("cli-mono-start");
    let data = scratch.data();
    let mono_start = cli_ok(
        &data,
        &[
            "--audio-monitor",
            "start",
            r#"{"channels":1,"sample_rate":48000,"duration_ms":100,"tracks":[{"track":1,"mode":"monitor_only","source":{"tone_hz":440}}]}"#,
        ],
        &[],
    );
    assert_eq!(
        mono_start["frames_written"], 4800,
        "ALSA mono 100ms @ 48kHz must write exact 4800 frames, not 2400: {mono_start}"
    );
}

#[test]
fn live_set_track_mode_returns_sorted_live_session_tracks() {
    let _live_guard = LIVE_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let _ = audio_monitor::operation(&json!({
        "action": "start",
        "duration_ms": 50,
        "tracks": [
            {"track": 3, "mode": "monitor_only", "source": {"tone_hz": 880.0}},
            {"track": 1, "mode": "off", "source": {"tone_hz": 440.0}}
        ]
    }))
    .expect("start live session");

    let updated = audio_monitor::operation(&json!({
        "action": "set_track_mode",
        "track": 2,
        "mode": "monitor_and_output"
    }))
    .expect("live set_track_mode");
    let tracks = updated["tracks"].as_array().expect("tracks array");
    let ids: Vec<u64> = tracks.iter().map(|t| t["track"].as_u64().unwrap()).collect();
    assert_eq!(
        ids,
        vec![1, 2, 3],
        "live set_track_mode must return sorted live tracks including newly added track 2: {tracks:?}"
    );
    assert_eq!(tracks[1]["mode"], "monitor_and_output");
    let rev_before = audio_monitor::routing_revision();
    let snap = audio_monitor::live_routing_snapshot();
    assert_eq!(snap.track_modes.get(&2), Some(&MonitorMode::MonitorAndOutput));
    assert!(snap.running);
    let _ = audio_monitor::operation(&json!({"action": "stop"})).expect("stop live session");
    assert!(audio_monitor::routing_revision() > rev_before);

    // Sync routing from config + scoped refusal when device is disabled.
    let mut disabled_cfg = MonitorConfig::default();
    disabled_cfg.device = "disabled".into();
    disabled_cfg.tracks.push(TrackConfig {
        track: 4,
        mode: MonitorMode::MonitorOnly,
        gain_db: 0.0,
        muted: false,
        source: TrackSource::Silence,
    });
    audio_monitor::sync_routing_from_config(&disabled_cfg);
    assert_eq!(
        audio_monitor::live_routing_snapshot().track_modes.get(&4),
        Some(&MonitorMode::MonitorOnly)
    );
    audio_monitor::set_live_track_mode(4, MonitorMode::Off);
    assert_eq!(
        audio_monitor::live_routing_snapshot().track_modes.get(&4),
        Some(&MonitorMode::Off)
    );
    assert!(audio_monitor::ensure_live_started(disabled_cfg).is_err());
}

#[test]
fn start_with_long_duration_burst_streams_in_chunks_without_5s_timeout() {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    let _live_guard = LIVE_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());

    struct ChunkTrackingPcm {
        rate: u32,
        channels: u32,
        frames: u64,
        per_chunk_delay: Duration,
        chunk_frame_counts: Arc<Mutex<Vec<usize>>>,
        stopped: bool,
    }
    impl audio_monitor::PcmOutput for ChunkTrackingPcm {
        fn write_i16_interleaved(&mut self, samples: &[i16]) -> Result<u64, String> {
            let ch = self.channels as usize;
            if samples.len() % ch != 0 {
                return Err("unaligned".into());
            }
            let f = samples.len() / ch;
            if !self.per_chunk_delay.is_zero() {
                std::thread::sleep(self.per_chunk_delay);
            }
            self.frames += f as u64;
            self.chunk_frame_counts.lock().unwrap().push(f);
            Ok(f as u64)
        }
        fn drain(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stop(&mut self) -> Result<(), String> {
            self.stopped = true;
            Ok(())
        }
        fn state(&self) -> &'static str {
            if self.stopped { "stopped" } else { "running" }
        }
        fn frames_written(&self) -> u64 {
            self.frames
        }
        fn underruns(&self) -> u64 {
            0
        }
        fn sample_rate(&self) -> u32 {
            self.rate
        }
        fn channels(&self) -> u32 {
            self.channels
        }
        fn is_float(&self) -> bool {
            false
        }
    }

    // Verify proportional deadline helper scales past 5 s for long bursts.
    assert!(
        audio_monitor::sync_write_wait_budget(48_000 * 6, 48_000) >= Duration::from_secs(17),
        "6s pending frames budget must exceed 5s"
    );
    assert!(
        audio_monitor::sync_write_wait_budget(48_000 * 60, 48_000) >= Duration::from_secs(125),
        "60s pending frames budget must scale proportionally"
    );

    // 1. Paced 6 000 ms burst whose real wall-clock write exceeds the old 5.0 s
    //    fixed deadline (30 chunks * 185 ms ~= 5.55 s): must succeed cleanly.
    let paced_chunks = Arc::new(Mutex::new(Vec::new()));
    let paced_mock = Box::new(ChunkTrackingPcm {
        rate: 48_000,
        channels: 2,
        frames: 0,
        per_chunk_delay: Duration::from_millis(185),
        chunk_frame_counts: Arc::clone(&paced_chunks),
        stopped: false,
    });
    let config = MonitorConfig {
        sample_rate: 48_000,
        channels: 2,
        buffer_ms: 40,
        tracks: vec![TrackConfig {
            track: 1,
            mode: MonitorMode::MonitorOnly,
            gain_db: 0.0,
            muted: false,
            source: TrackSource::Tone { frequency_hz: 440.0 },
        }],
        ..MonitorConfig::default()
    };
    let mut engine = audio_monitor::MonitorEngine::new(config.clone());
    let t0 = Instant::now();
    let start_6s = engine
        .start_with_stream(paced_mock, 6_000)
        .expect("6000 ms paced burst exceeding 5s wall-clock must NOT time out");
    let elapsed = t0.elapsed();
    let _ = engine.stop();
    assert!(
        elapsed >= Duration::from_secs(5),
        "test must genuinely exceed the old 5s timeout window (elapsed={elapsed:?})"
    );
    assert_eq!(start_6s["frames_written"], 48_000 * 6);
    {
        let counts = paced_chunks.lock().unwrap();
        assert!(
            counts.len() >= 30,
            "6000 ms burst must stream in bounded chunks, got {} writes",
            counts.len()
        );
        assert!(
            counts.iter().all(|&f| f <= 9_600),
            "every streamed chunk must stay within 200 ms (9600 frames @ 48 kHz)"
        );
    }

    // 2. Full maximum 60 000 ms burst streams cleanly in bounded chunks with
    //    exact frame accounting (2 880 000 frames @ 48 kHz).
    let full_chunks = Arc::new(Mutex::new(Vec::new()));
    let full_mock = Box::new(ChunkTrackingPcm {
        rate: 48_000,
        channels: 2,
        frames: 0,
        per_chunk_delay: Duration::ZERO,
        chunk_frame_counts: Arc::clone(&full_chunks),
        stopped: false,
    });
    let mut engine_60s = audio_monitor::MonitorEngine::new(config);
    let start_60s = engine_60s
        .start_with_stream(full_mock, 60_000)
        .expect("60000 ms maximum burst must succeed cleanly");
    let _ = engine_60s.stop();
    assert_eq!(start_60s["frames_written"], 48_000 * 60);
    {
        let counts = full_chunks.lock().unwrap();
        assert!(
            counts.len() >= 300,
            "60000 ms burst must stream in >= 300 bounded chunks, got {}",
            counts.len()
        );
        assert!(
            counts.iter().all(|&f| f <= 9_600),
            "every streamed chunk in 60s burst must stay <= 200 ms"
        );
    }
}

#[test]
fn invalid_audio_monitor_defaults_are_rejected_on_write_across_cli_and_mcp() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    // White-box validation helpers cover both whole-JSON and dotted fields.
    assert!(audio_monitor::validate_defaults(json!({"bogus": 1}).as_object().unwrap()).is_err());
    assert!(audio_monitor::validate_default_field("device", json!("")).is_err());
    audio_monitor::validate_default_field("device", json!("Default")).expect("valid device");

    let scratch = Scratch::new("reject-poison-defaults");
    let data = scratch.data();

    // Seed a valid default first so we prove rejected writes never poison studio.json.
    cli_ok(
        &data,
        &[
            "--settings-set",
            r#"audio_monitor={"volume_db":-4.0,"buffer_ms":60,"default_mode":"monitor_only"}"#,
        ],
        &[],
    );
    let studio_json_path = data.join("studio.json");
    let before = fs::read_to_string(&studio_json_path).expect("studio.json exists");

    let poison_values = [
        r#"{"bogus":1}"#,
        r#"{"action":"status"}"#,
        r#"{"duration_ms":200}"#,
        r#"{"track":1,"mode":"off"}"#,
        r#"{"sample_rate":999999}"#,
        r#"{"channels":9}"#,
        r#"{"buffer_ms":5000}"#,
        r#"{"volume_db":99.0}"#,
        r#"{"volume_db":null}"#,
        r#"{"tracks":"poison"}"#,
        r#"{"tracks":[{"track":1,"bogus":true}]}"#,
    ];

    // 1. CLI `--settings-set` must reject every poison value on write without modifying studio.json.
    for bad in poison_values {
        let arg = format!("audio_monitor={bad}");
        let err = cli_fails(&data, &["--settings-set", &arg], &[]);
        assert!(!err.trim().is_empty(), "expected clear refusal for {bad}");
        assert_eq!(
            fs::read_to_string(&studio_json_path).expect("studio.json readable"),
            before,
            "rejected --settings-set {bad} must not mutate studio.json"
        );
    }
    cli_fails(&data, &["--settings-set", "audio.monitoring_device="], &[]);
    assert_eq!(
        fs::read_to_string(&studio_json_path).expect("studio.json readable"),
        before
    );

    // 2. MCP `--serve` `settings_set` must reject every poison value and accept valid ones.
    let mut legacy_settings = [""; 11];
    legacy_settings[9] = "true";
    fs::write(data.join("settings"), legacy_settings.join("\n"))
        .expect("write legacy settings");
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("ephemeral port")
        .local_addr()
        .expect("local addr")
        .port();
    let mut server = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .expect("start serve");
    let mut banner = String::new();
    BufReader::new(server.stdout.take().expect("serve stdout"))
        .read_line(&mut banner)
        .expect("read banner");
    let key_path = data.join("server.key");
    let deadline = Instant::now() + Duration::from_secs(30);
    let key = loop {
        match fs::read_to_string(&key_path) {
            Ok(key) if !key.trim().is_empty() => break key.trim().to_owned(),
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
            _ => panic!("the serve key never appeared"),
        }
    };
    let post = |body: &str| -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect serve");
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).expect("write request");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).expect("read response");
        let (_, json_body) = raw.split_once("\r\n\r\n").expect("http headers");
        serde_json::from_str(json_body).expect("json body")
    };

    for (idx, bad) in poison_values.iter().enumerate() {
        let resp = post(
            &json!({
                "jsonrpc": "2.0",
                "id": 100 + idx,
                "method": "tools/call",
                "params": {
                    "name": "settings_set",
                    "arguments": {"key": "audio_monitor", "value": bad}
                }
            })
            .to_string(),
        );
        assert_eq!(
            resp["result"]["isError"],
            json!(true),
            "MCP settings_set must refuse poison audio_monitor={bad}: {resp}"
        );
        assert_eq!(
            fs::read_to_string(&studio_json_path).expect("studio.json readable"),
            before,
            "MCP settings_set must not mutate studio.json on rejected {bad}"
        );
    }

    // Valid MCP settings_set write succeeds and is immediately visible to audio_monitor status.
    let valid_resp = post(
        &json!({
            "jsonrpc": "2.0",
            "id": 200,
            "method": "tools/call",
            "params": {
                "name": "settings_set",
                "arguments": {
                    "key": "audio_monitor",
                    "value": r#"{"volume_db":-8.5,"buffer_ms":80,"default_mode":"monitor_and_output"}"#
                }
            }
        })
        .to_string(),
    );
    assert_ne!(valid_resp["result"]["isError"], json!(true), "{valid_resp}");
    let status_resp = post(
        &json!({
            "jsonrpc": "2.0",
            "id": 201,
            "method": "tools/call",
            "params": {
                "name": "audio_monitor",
                "arguments": {"action": "status"}
            }
        })
        .to_string(),
    );
    assert_ne!(status_resp["result"]["isError"], json!(true), "{status_resp}");
    let status_text = status_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("status text");
    let status_json: Value = serde_json::from_str(status_text).expect("status json");
    assert_eq!(status_json["volume_db"], json!(-8.5));
    assert_eq!(status_json["buffer_ms"], json!(80));
    assert_eq!(status_json["default_mode"], json!("monitor_and_output"));

    server.kill().expect("stop serve");
    let _ = server.wait();
}

#[test]
fn monitor_engine_stop_stops_immediately_without_draining_buffer() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let _live_guard = LIVE_TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner());

    struct SlowDrainPcm {
        rate: u32,
        channels: u32,
        frames: u64,
        fail_writes: bool,
        fail_stop: bool,
        live_write: Option<std::sync::mpsc::SyncSender<u64>>,
        #[allow(dead_code)]
        drain_called: Arc<AtomicBool>,
        stop_called: Arc<AtomicBool>,
        stopped: bool,
    }
    impl audio_monitor::PcmOutput for SlowDrainPcm {
        fn write_i16_interleaved(&mut self, samples: &[i16]) -> Result<u64, String> {
            if self.fail_writes {
                return Err("simulated device write error".into());
            }
            let ch = self.channels.max(1) as usize;
            let f = (samples.len() / ch) as u64;
            if let Some(tx) = &self.live_write {
                if samples.first() == Some(&12_000) {
                    let _ = tx.try_send(f);
                    std::thread::sleep(Duration::from_secs_f64(f as f64 / self.rate as f64));
                }
            }
            self.frames += f;
            Ok(f)
        }
        fn drain(&mut self) -> Result<(), String> {
            self.drain_called.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(4_000));
            Ok(())
        }
        fn stop(&mut self) -> Result<(), String> {
            self.stop_called.store(true, Ordering::SeqCst);
            if self.fail_stop {
                return Err("device refused stop".into());
            }
            self.stopped = true;
            Ok(())
        }
        fn state(&self) -> &'static str {
            if self.stopped { "stopped" } else { "running" }
        }
        fn frames_written(&self) -> u64 {
            self.frames
        }
        fn underruns(&self) -> u64 {
            0
        }
        fn sample_rate(&self) -> u32 {
            self.rate
        }
        fn channels(&self) -> u32 {
            self.channels
        }
        fn is_float(&self) -> bool {
            false
        }
    }

    let config = MonitorConfig {
        sample_rate: 48_000,
        channels: 2,
        buffer_ms: 4_000,
        tracks: vec![TrackConfig {
            track: 1,
            mode: MonitorMode::MonitorOnly,
            gain_db: 0.0,
            muted: false,
            source: TrackSource::Tone { frequency_hz: 440.0 },
        }],
        ..MonitorConfig::default()
    };

    // 1. Normal stop path: MonitorEngine::stop() must call stream.stop()
    //    immediately and NEVER call stream.drain().
    let drain_called = Arc::new(AtomicBool::new(false));
    let stop_called = Arc::new(AtomicBool::new(false));
    let mock = Box::new(SlowDrainPcm {
        rate: 48_000,
        channels: 2,
        frames: 0,
        fail_writes: false,
        fail_stop: false,
        live_write: None,
        drain_called: Arc::clone(&drain_called),
        stop_called: Arc::clone(&stop_called),
        stopped: false,
    });
    let mut engine = audio_monitor::MonitorEngine::new(config.clone());
    let started = engine
        .start_with_stream(mock, 200)
        .expect("start_with_stream succeeds");
    assert_eq!(started["running"], true);
    assert_eq!(started["frames_written"], 9_600);

    let stop_start = Instant::now();
    let stopped = engine.stop();
    let stop_elapsed = stop_start.elapsed();
    assert!(
        !drain_called.load(Ordering::SeqCst),
        "MonitorEngine::stop() must never call stream.drain()"
    );
    assert!(
        stop_called.load(Ordering::SeqCst),
        "MonitorEngine::stop() must call stream.stop()"
    );
    assert!(
        stop_elapsed < Duration::from_millis(500),
        "MonitorEngine::stop() must return immediately instead of blocking on drain (elapsed={stop_elapsed:?})"
    );
    assert_eq!(stopped["running"], false);
    assert_eq!(stopped["live"], false);
    assert_eq!(stopped["state"], "stopped");

    // 2. Error-recovery stop inside start_with_stream must also stop
    //    immediately without calling stream.drain().
    let err_drain = Arc::new(AtomicBool::new(false));
    let err_stop = Arc::new(AtomicBool::new(false));
    let failing_mock = Box::new(SlowDrainPcm {
        rate: 48_000,
        channels: 2,
        frames: 0,
        fail_writes: true,
        fail_stop: false,
        live_write: None,
        drain_called: Arc::clone(&err_drain),
        stop_called: Arc::clone(&err_stop),
        stopped: false,
    });
    let mut err_engine = audio_monitor::MonitorEngine::new(config);
    let err_t0 = Instant::now();
    let err = err_engine
        .start_with_stream(failing_mock, 100)
        .expect_err("write failure must return Err");
    let err_elapsed = err_t0.elapsed();
    assert!(err.contains("simulated device write error"), "{err}");
    assert!(
        !err_drain.load(Ordering::SeqCst),
        "error-recovery stop must never call stream.drain()"
    );
    assert!(
        err_stop.load(Ordering::SeqCst),
        "error-recovery stop must call stream.stop()"
    );
    assert!(
        err_elapsed < Duration::from_millis(500),
        "error-recovery stop must return immediately (elapsed={err_elapsed:?})"
    );

    // A large live capture block must also be interruptible while the device
    // is consuming it. A failed device stop must reach the caller after cleanup.
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let paced = Box::new(SlowDrainPcm {
        rate: 48_000,
        channels: 2,
        frames: 0,
        fail_writes: false,
        fail_stop: true,
        live_write: Some(tx),
        drain_called: Arc::clone(&drain_called),
        stop_called: Arc::clone(&stop_called),
        stopped: false,
    });
    let mut live = audio_monitor::MonitorEngine::new(MonitorConfig {
        buffer_ms: 4_000,
        ..MonitorConfig::default()
    });
    live.start_with_stream(paced, 0).unwrap();
    assert!(audio_monitor::push_live_monitor_pcm(48_000, 2, &vec![12_000; 144_000]));
    let first_frames = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let before = Instant::now();
    let error = live.stop();
    assert!(before.elapsed() < Duration::from_millis(750));
    assert!((1..=1_920).contains(&first_frames), "{first_frames}");
    assert!(!drain_called.load(Ordering::SeqCst));
    assert_eq!(error["state"], "error");
    assert_eq!(error["error"], "device refused stop");
    assert!(!live.running());
    assert_eq!(audio_monitor::live_level(), None);
    assert!(!audio_monitor::push_live_monitor_pcm(48_000, 2, &[0, 0]));

    // Real OS PCM device probe (reproducing the 4000 ms buffer / 1500 ms
    //    burst stop latency scenario): immediate stop must drop queued frames
    //    instead of blocking for the buffered duration.
    if !audio_monitor::enumerate_devices().is_empty() {
        let live_start = audio_monitor::operation(&json!({
            "action": "start",
            "buffer_ms": 4000,
            "duration_ms": 1500,
            "tracks": [{"track": 1, "mode": "monitor_only", "source": {"tone_hz": 440}}]
        }))
        .expect("real device start with 4000ms buffer succeeds");
        assert_eq!(live_start["running"], true);
        let live_stop_t0 = Instant::now();
        let live_stop = audio_monitor::operation(&json!({"action": "stop"}))
            .expect("real device stop succeeds");
        let live_stop_elapsed = live_stop_t0.elapsed();
        assert_eq!(live_stop["running"], false);
        assert_eq!(live_stop["state"], "stopped");
        assert!(
            live_stop_elapsed < Duration::from_millis(750),
            "real device MonitorEngine::stop() must stop immediately instead of draining 1500ms/4000ms buffer (elapsed={live_stop_elapsed:?})"
        );
    }
}
