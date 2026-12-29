//! The speech-boost extra audio track, end to end. Every assertion runs the
//! shipped binary over real WAV material through the CLI, the `--serve` RPC
//! and the settings registry; there are no mocks and no external programs
//! beyond the binary under test itself.
//!
//! The operation's contract is that the extra track is written *beside* the
//! source tracks it was derived from, that every knob of the derivation is a
//! runtime setting, and that the operations panel declares the whole surface.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

/// A scratch directory inside the lane's own tree, as the location rule
/// requires of every disposable file a test writes.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-speech-boost-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A real WAV file whose amplitude rises across the whole file, so its loudest
/// sample sits where a smoothing stage has fully settled.
fn ramp_tone(path: &Path, rate: u32, channels: usize, seconds: u32) {
    let frames = (rate * seconds) as usize;
    let mut samples = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        let carrier = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32;
        let amplitude = 0.02 + 0.28 * (i as f64 / frames as f64) as f32;
        for ch in 0..channels {
            let scale = if ch % 2 == 0 { 1.0 } else { 0.92 };
            let sample = (carrier * amplitude * scale * i16::MAX as f32) as i16;
            samples.push(sample);
        }
    }
    write_wav(path, rate, channels as u16, &samples);
}

/// A real WAV file whose amplitude is modulated, so the derivation sees an
/// envelope rather than a steady tone.
fn modulated_tone(path: &Path, rate: u32, channels: usize, seconds: u32) {
    let frames = (rate * seconds) as usize;
    let mut samples = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        let carrier = (2.0 * std::f64::consts::PI * 1_600.0 * t).sin() as f32;
        // A 5 Hz envelope standing in for the amplitude modulation of speech.
        let envelope = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 5.0 * t).cos();
        let amplitude = 0.08 + 0.24 * envelope as f32;
        for ch in 0..channels {
            let scale = if ch % 2 == 0 { 1.0 } else { 0.92 };
            let sample = (carrier * amplitude * scale * i16::MAX as f32) as i16;
            samples.push(sample);
        }
    }
    write_wav(path, rate, channels as u16, &samples);
}

fn write_wav(path: &Path, rate: u32, channels: u16, samples: &[i16]) {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(data_len + 36).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * u32::from(channels) * 2u32).to_le_bytes());
    bytes.extend_from_slice(&(channels * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

/// Every knob of the derivation at its neutral value, so the derivation must
/// leave the material exactly as it found it.
fn neutral(dir: &Path, source: &Path, output: &Path) -> Value {
    cli(
        dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": output,
                "boost_db": 0.0,
                "reduction_db": 0.0,
                "trim_db": 0.0,
                "rumble_cutoff_hz": 0.0,
                "hum_frequency_hz": 0.0,
                "presence_frequency_hz": 0.0,
            })
            .to_string(),
        ],
    )
}

/// The extra track is written beside the untouched original.
#[test]
fn the_extra_track_is_written_beside_the_untouched_original() {
    let dir = scratch("beside");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 2);
    let output = dir.join("boosted.mka");

    let report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": output}).to_string(),
        ],
    );

    assert_eq!(report["audio_tracks"], json!(2), "{report}");
    assert_eq!(report["detail"]["enabled"], json!(true), "{report}");
    assert_eq!(report["detail"]["original_tracks"], json!(1), "{report}");
    assert_eq!(report["detail"]["extra_track_index"], json!(1), "{report}");
    assert_eq!(
        report["detail"]["default_track_index"],
        json!(0),
        "{report}"
    );
    assert_eq!(report["detail"]["source_track"], json!(0), "{report}");
    assert_eq!(
        report["detail"]["track_name"],
        json!("Speech Boost"),
        "{report}"
    );
    assert_eq!(report["detail"]["language"], json!("eng"), "{report}");
    assert_eq!(report["sample_rate"], json!(48_000), "{report}");
    assert_eq!(report["frames"], json!(96_000), "{report}");

    // The container really carries the extra track: Matroska writes each
    // track's name, so the derivation's name is on disk.
    let bytes = fs::read(&output).unwrap();
    assert_eq!(
        &bytes[0..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "not a Matroska file"
    );
    assert!(
        bytes.windows(12).any(|w| w == b"Speech Boost"),
        "the extra track's name is not in the container"
    );
    assert!(bytes.len() > 4096, "the container holds no signal");

    // Reload the written file via --audio-master-check and confirm the
    // physical order and default flags match the returned indices: the original
    // `und` source track remains index 0 and default, while the derived `eng`
    // "Speech Boost" track sits at extra_track_index 1 and is non-default.
    let reloaded = cli(&dir, &["--audio-master-check", output.to_str().unwrap()]);
    let tracks = reloaded["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 2, "{reloaded}");
    assert_eq!(tracks[0]["index"], json!(0), "{reloaded}");
    assert_eq!(tracks[0]["default"], json!(true), "{reloaded}");
    assert_eq!(tracks[0]["language"], json!("und"), "{reloaded}");
    assert_ne!(tracks[0]["name"], json!("Speech Boost"), "{reloaded}");
    assert_eq!(tracks[1]["index"], json!(1), "{reloaded}");
    assert_eq!(tracks[1]["default"], json!(false), "{reloaded}");
    assert_eq!(tracks[1]["language"], json!("eng"), "{reloaded}");
    assert_eq!(tracks[1]["name"], json!("Speech Boost"), "{reloaded}");

    fs::remove_dir_all(&dir).unwrap();
}

/// Loud speech material lifted with the default boost_db=6 must stay below
/// full scale without clipping on FLAC/Matroska write and reload, while the
/// limiter ceiling and bypass remain runtime-configurable.
#[test]
fn default_lift_preserves_peaks_without_clipping_on_loud_speech() {
    let dir = scratch("headroom");
    let source = dir.join("loud-speech.wav");
    let rate = 44_100u32;
    let frames = (rate * 2) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        let env = 0.25 + 0.75 * (2.0 * std::f64::consts::PI * 4.5 * t).sin().abs();
        let voice = 0.55 * (2.0 * std::f64::consts::PI * 1_100.0 * t).sin()
            + 0.45 * (2.0 * std::f64::consts::PI * 1_850.0 * t).sin();
        let s = (voice * env * 0.78 * f64::from(i16::MAX)) as i16;
        samples.push(s);
        samples.push(s);
    }
    write_wav(&source, rate, 2, &samples);

    let output = dir.join("boosted-headroom.mka");
    let report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": output}).to_string(),
        ],
    );
    assert_eq!(report["detail"]["limit"], json!(true), "{report}");
    assert_eq!(report["detail"]["ceiling_db"], json!(-1.0), "{report}");
    assert_eq!(report["detail"]["limited"], json!(true), "{report}");
    let peak_after = report["detail"]["peak_after_db"].as_f64().unwrap();
    let tp_after = report["detail"]["true_peak_after_dbtp"].as_f64().unwrap();
    assert!(
        peak_after <= -1.0 + 1e-2,
        "derived sample peak exceeded ceiling: {report}"
    );
    assert!(
        tp_after <= -1.0 + 1e-2,
        "derived true peak exceeded ceiling: {report}"
    );

    // Reload the written Matroska/FLAC container and verify the extra track is
    // non-default at index 1 and stays strictly unclipped below 0 dBTP.
    let reloaded = cli(&dir, &["--audio-master-check", output.to_str().unwrap()]);
    let tracks = reloaded["audio_tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 2, "{reloaded}");
    assert_eq!(tracks[0]["default"], json!(true), "{reloaded}");
    assert_eq!(tracks[1]["default"], json!(false), "{reloaded}");
    assert_eq!(tracks[1]["name"], json!("Speech Boost"), "{reloaded}");
    let reloaded_peak = tracks[1]["loudness"]["sample_peak"].as_f64().unwrap();
    let reloaded_tp = tracks[1]["loudness"]["max_true_peak"].as_f64().unwrap();
    assert!(
        reloaded_peak <= -0.95,
        "reloaded FLAC sample peak clipped: {reloaded}"
    );
    assert!(
        reloaded_tp <= -0.9,
        "reloaded FLAC true peak clipped: {reloaded}"
    );

    // Custom ceiling and limiter bypass remain runtime-configurable.
    let custom_out = dir.join("boosted-ceiling-3.mka");
    let custom = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": custom_out,
                "ceiling_db": -3.0,
            })
            .to_string(),
        ],
    );
    assert!(
        custom["detail"]["true_peak_after_dbtp"].as_f64().unwrap() <= -3.0 + 1e-2,
        "{custom}"
    );

    let unlimited_out = dir.join("boosted-unlimited.mka");
    let unlimited = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": unlimited_out,
                "limit": false,
            })
            .to_string(),
        ],
    );
    assert_eq!(unlimited["detail"]["limited"], json!(false), "{unlimited}");
    assert!(
        unlimited["detail"]["peak_after_db"].as_f64().unwrap() > 0.0,
        "bypassing limiter must preserve raw boost capability: {unlimited}"
    );

    fs::remove_dir_all(&dir).unwrap();
}

/// Large hum_harmonics and tiny analysis_ms complete cleanly in linear time
/// without artificial hardcoded caps or quadratic blow-up.
#[test]
fn large_hum_harmonics_and_tiny_analysis_window_stay_bounded() {
    let dir = scratch("bounded-work");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 1);

    let hum_out = dir.join("hum-many.mka");
    let hum_report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": hum_out,
                "hum_frequency_hz": 60.0,
                "hum_harmonics": 50_000_000,
            })
            .to_string(),
        ],
    );
    assert_eq!(hum_report["audio_tracks"], json!(2), "{hum_report}");

    let tiny_out = dir.join("tiny-analysis.mka");
    let tiny_report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": tiny_out,
                "analysis_ms": 0.0001,
                "modulation_window_ms": 120.0,
            })
            .to_string(),
        ],
    );
    assert_eq!(tiny_report["audio_tracks"], json!(2), "{tiny_report}");

    fs::remove_dir_all(&dir).unwrap();
}

/// Turning the extra track off writes the source tracks and nothing else.
#[test]
fn disabling_the_extra_track_writes_only_the_original() {
    let dir = scratch("disabled");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 2);
    let output = dir.join("plain.mka");

    let report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": output, "enabled": false}).to_string(),
        ],
    );

    assert_eq!(report["audio_tracks"], json!(1), "{report}");
    assert_eq!(report["detail"]["enabled"], json!(false), "{report}");
    assert!(report["detail"]["extra_track_index"].is_null(), "{report}");

    let bytes = fs::read(&output).unwrap();
    assert!(
        !bytes.windows(12).any(|w| w == b"Speech Boost"),
        "a disabled derivation still wrote its track"
    );

    fs::remove_dir_all(&dir).unwrap();
}

/// With every knob neutral the derivation is transparent: the peak of the
/// extra track is the peak of the source track to the last bit.
#[test]
fn neutral_knobs_leave_the_derivation_transparent() {
    let dir = scratch("neutral");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 2);

    let report = neutral(&dir, &source, &dir.join("neutral.mka"));
    let before = report["detail"]["peak_before_db"].as_f64().unwrap();
    let after = report["detail"]["peak_after_db"].as_f64().unwrap();
    assert!(before > -60.0, "the material is silent: {report}");
    assert_eq!(before, after, "a neutral derivation moved the peak");
    assert_eq!(report["audio_tracks"], json!(2), "{report}");

    fs::remove_dir_all(&dir).unwrap();
}

/// Pull-down acts on what is not speech. A tone that carries no speech
/// evidence is reduced across the whole track, and the reduction is visible at
/// the loudest sample because the material ramps up to it.
#[test]
fn reduction_pulls_down_what_is_not_speech() {
    let dir = scratch("reduction");
    let source = dir.join("ramp.wav");
    ramp_tone(&source, 48_000, 2, 3);

    let quiet = neutral(&dir, &source, &dir.join("quiet.mka"));
    let before = quiet["detail"]["peak_before_db"].as_f64().unwrap();
    let after = quiet["detail"]["peak_after_db"].as_f64().unwrap();
    assert_eq!(before, after, "the neutral pass moved the peak");

    let reduced = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("reduced.mka"),
                "reduction_db": 24.0,
                "boost_db": 0.0,
                "trim_db": 0.0,
            })
            .to_string(),
        ],
    );
    let reduced_after = reduced["detail"]["peak_after_db"].as_f64().unwrap();
    assert!(
        reduced_after < before - 12.0,
        "a 24 dB pull-down left the peak at {reduced_after} dBFS (source {before})"
    );
    assert_eq!(reduced["audio_tracks"], json!(2), "{reduced}");

    fs::remove_dir_all(&dir).unwrap();
}

/// Every knob is a runtime setting: a value saved once reaches an operation
/// that names nothing, and the same holds for the on/off switch.
#[test]
fn saved_settings_reach_an_operation_that_names_no_value() {
    let dir = scratch("settings");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 1);

    let described = cli(&dir, &["--settings-describe"]);
    let rows = described.as_array().unwrap();
    let keys: Vec<&str> = rows.iter().filter_map(|r| r["key"].as_str()).collect();
    for key in [
        "speech_boost.enabled",
        "speech_boost.boost_db",
        "speech_boost.band_center_hz",
        "speech_boost.band_width_hz",
        "speech_boost.reduction_db",
        "speech_boost.band_low_hz",
        "speech_boost.band_high_hz",
        "speech_boost.gate_floor_db",
        "speech_boost.gate_ceiling_db",
        "speech_boost.analysis_ms",
        "speech_boost.modulation_window_ms",
        "speech_boost.modulation_floor",
        "speech_boost.modulation_ceiling",
        "speech_boost.attack_ms",
        "speech_boost.release_ms",
        "speech_boost.rumble_cutoff_hz",
        "speech_boost.hum_frequency_hz",
        "speech_boost.hum_harmonics",
        "speech_boost.hum_resonance",
        "speech_boost.presence_frequency_hz",
        "speech_boost.presence_gain_db",
        "speech_boost.trim_db",
        "speech_boost.limit",
        "speech_boost.ceiling_db",
        "speech_boost.limiter_attack_ms",
        "speech_boost.limiter_release_ms",
        "speech_boost.limiter_lookahead_ms",
        "speech_boost.name",
        "speech_boost.language",
    ] {
        assert!(keys.contains(&key), "{key} is not a registered setting");
    }

    // A value the caller does not name is read from the registry.
    let set = cli(&dir, &["--settings-set", "speech_boost.reduction_db=20"]);
    assert_eq!(set["key"], json!("speech_boost.reduction_db"), "{set}");
    let report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": dir.join("saved.mka")}).to_string(),
        ],
    );
    assert_eq!(report["detail"]["reduction_db"], json!(20.0), "{report}");

    // The on/off switch is a setting too.
    cli(&dir, &["--settings-set", "speech_boost.enabled=false"]);
    let off = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": dir.join("saved-off.mka")}).to_string(),
        ],
    );
    assert_eq!(off["audio_tracks"], json!(1), "{off}");
    assert_eq!(off["detail"]["enabled"], json!(false), "{off}");

    // A request that names a value outranks the saved one.
    let explicit = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("saved-explicit.mka"),
                "enabled": true,
                "reduction_db": 3.0,
            })
            .to_string(),
        ],
    );
    assert_eq!(explicit["detail"]["reduction_db"], json!(3.0), "{explicit}");
    assert_eq!(explicit["audio_tracks"], json!(2), "{explicit}");

    fs::remove_dir_all(&dir).unwrap();
}

/// The closed schema refuses anything it does not publish, and the derivation
/// refuses a band or a gate that cannot exist.
#[test]
fn unknown_fields_and_impossible_bands_are_refused() {
    let dir = scratch("refused");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 1);

    let unknown = cli_error(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("u.mka"),
                "zzz_bogus": true,
            })
            .to_string(),
        ],
    );
    assert!(
        unknown.contains("zzz_bogus"),
        "the unknown field was not named: {unknown}"
    );

    let inverted_band = cli_error(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("b.mka"),
                "band_low_hz": 500.0,
                "band_high_hz": 100.0,
            })
            .to_string(),
        ],
    );
    assert!(
        inverted_band.contains("band_high_hz"),
        "the inverted band was not named: {inverted_band}"
    );

    let inverted_gate = cli_error(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("g.mka"),
                "gate_floor_db": 2.0,
                "gate_ceiling_db": -10.0,
            })
            .to_string(),
        ],
    );
    assert!(
        inverted_gate.contains("gate_ceiling_db"),
        "the inverted gate was not named: {inverted_gate}"
    );

    let over_range = cli_error(
        &dir,
        &[
            "--speech-boost",
            &json!({
                "source": source,
                "output": dir.join("r.mka"),
                "boost_db": 99.0,
            })
            .to_string(),
        ],
    );
    assert!(
        over_range.contains("boost_db"),
        "the out-of-range lift was not named: {over_range}"
    );

    // Scoped failure isolation: after the refused requests above, an ordinary
    // speech_boost invocation in the same data directory still succeeds cleanly.
    let ok_out = dir.join("after-refusals.mka");
    let ok_report = cli(
        &dir,
        &[
            "--speech-boost",
            &json!({"source": source, "output": ok_out}).to_string(),
        ],
    );
    assert_eq!(ok_report["audio_tracks"], json!(2), "{ok_report}");
    assert!(ok_out.exists());

    fs::remove_dir_all(&dir).unwrap();
}

/// The served tool carries the same closed contract and produces the same
/// derivation as the command line.
#[test]
fn the_served_tool_is_strict_and_reproduces_the_cli_result() {
    let dir = scratch("served");
    let source = dir.join("speech.wav");
    modulated_tone(&source, 48_000, 2, 1);

    let mut endpoint = serve(&dir);
    let tools = endpoint.rpc("tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "speech_boost")
        .unwrap_or_else(|| panic!("speech_boost is missing from tools/list"));
    let properties = tool["inputSchema"]["properties"].as_object().unwrap();
    for key in [
        "source",
        "output",
        "enabled",
        "boost_db",
        "band_center_hz",
        "band_width_hz",
        "reduction_db",
        "band_low_hz",
        "band_high_hz",
        "gate_floor_db",
        "gate_ceiling_db",
        "trim_db",
        "limit",
        "ceiling_db",
        "limiter_attack_ms",
        "limiter_release_ms",
        "limiter_lookahead_ms",
    ] {
        assert!(
            properties.contains_key(key),
            "the served schema does not publish {key}"
        );
    }
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema is not closed"
    );
    assert!(
        tool["inputSchema"]["properties"].get("zzz_bogus").is_none(),
        "the served schema publishes an unpublished field"
    );

    let input = json!({
        "source": source,
        "output": dir.join("served.mka"),
        "boost_db": 4.0,
        "reduction_db": 6.0,
    });
    let served = endpoint.call("speech_boost", json!({"input": input.to_string()}));
    assert_eq!(served["isError"], false, "{served}");

    // The same derivation over the command line, to a path of its own.
    let mut again = input.clone();
    again["output"] = json!(dir.join("cli.mka"));
    let expected = cli(&dir, &["--speech-boost", &again.to_string()]);
    let served_output = &served["structuredContent"];
    assert_eq!(
        served_output["audio_tracks"], expected["audio_tracks"],
        "{served}"
    );
    assert_eq!(
        served_output["detail"]["boost_db"], expected["detail"]["boost_db"],
        "{served}"
    );
    assert_eq!(
        served_output["detail"]["reduction_db"], expected["detail"]["reduction_db"],
        "{served}"
    );
    assert_eq!(
        served_output["detail"]["peak_after_db"], expected["detail"]["peak_after_db"],
        "{served}"
    );

    // The server runs until it is killed, so the test ends it and reaps it.
    let _ = endpoint.child.kill();
    endpoint.child.wait().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

/// The operations panel declares the whole surface and still verifies.
#[test]
fn the_operations_widget_carries_the_contract_with_a_valid_digest() {
    use sha2::{Digest, Sha256};

    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut document: Value = serde_json::from_str(raw).expect("the operations widget parses");
    let declared = document["content_digest"]
        .as_str()
        .expect("the widget carries a content digest")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );

    let control = &document["controls"]["speech_boost"];
    let fields = control["fields"].as_array().expect("speech_boost fields");
    let flat: Vec<&str> = fields.iter().filter_map(|f| f.as_str()).collect();
    for key in [
        "source:path",
        "output:path",
        "enabled:bool",
        "name:text",
        "language:text",
        "boost_db:float",
        "band_center_hz:float",
        "band_width_hz:float",
        "reduction_db:float",
        "band_low_hz:float",
        "band_high_hz:float",
        "gate_floor_db:float",
        "gate_ceiling_db:float",
        "analysis_ms:float",
        "modulation_window_ms:float",
        "modulation_floor:float",
        "modulation_ceiling:float",
        "attack_ms:float",
        "release_ms:float",
        "rumble_cutoff_hz:float",
        "hum_frequency_hz:float",
        "hum_harmonics:uint",
        "hum_resonance:float",
        "presence_frequency_hz:float",
        "presence_gain_db:float",
        "trim_db:float",
        "limit:bool",
        "ceiling_db:float",
        "limiter_attack_ms:float",
        "limiter_release_ms:float",
        "limiter_lookahead_ms:float",
    ] {
        assert!(flat.contains(&key), "operations.dzv3 is missing {key}");
    }
    assert_eq!(control["label"], json!("Speech boost track"), "{control}");
}

struct Endpoint {
    child: Child,
    addr: String,
    key: String,
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Endpoint {
    fn raw_body(&self, body: &str) -> Value {
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        self.raw_body(&body)["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

/// The headless server answers only when MCP is enabled, and it announces its
/// endpoint on stdout once it is listening, so the endpoint line is the
/// readiness signal.
fn serve(dir: &Path) -> Endpoint {
    fs::write(
        dir.join("settings"),
        ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
    )
    .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = process(dir)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut endpoint_line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut endpoint_line)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint_line.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    Endpoint { child, addr, key }
}
