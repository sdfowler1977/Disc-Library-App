//! Exercise the shipped command and paired server using playable movies with
//! recorded speech. Reopen the result and measure its residual alignment.
#[path = "support/lip_sync_media.rs"]
mod fixture;
#[path = "support/movie_rpc.rs"]
mod rpc;
use disc_library::media_pipeline::{h264::BaselineH264Decoder, mp4};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

const NAME: &str = "lip_sync_correction";
struct Workspace(PathBuf);
impl Workspace {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "speech-timing-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0)
            .arg("--lip-sync-correction");
        cmd
    }
    fn run(&self, request: Value) -> Value {
        parse(self.command().arg(request.to_string()).output().unwrap())
    }
    fn fail(&self, request: Value) {
        let out = self.command().arg(request.to_string()).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{request} {out:?}");
        assert!(!out.stderr.is_empty());
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn parse(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn verify_movie(input: &Path, output: &Path) {
    let before = mp4::read_tracks(input).unwrap();
    let after = mp4::read_tracks(output).unwrap();
    assert_eq!(before.len(), 4);
    assert_eq!(after.len(), before.len());
    assert_eq!(
        mp4::read_chapters(input).unwrap(),
        mp4::read_chapters(output).unwrap()
    );
    assert_eq!(
        mp4::read_mp4_title(output).unwrap().as_deref(),
        Some("Dialogue")
    );
    let mut a = File::open(input).unwrap();
    let mut b = File::open(output).unwrap();
    for (i, (left, right)) in before.iter().zip(&after).enumerate() {
        assert_eq!(left.codec, right.codec);
        assert_eq!(left.language, right.language);
        assert_eq!(left.name, right.name);
        assert_eq!(left.enabled, right.enabled);
        assert_eq!(left.duration_ticks, right.duration_ticks);
        assert_eq!(left.timescale, right.timescale);
        assert_eq!(left.composition_offsets, right.composition_offsets);
        assert_eq!(left.sample_durations, right.sample_durations);
        assert_eq!(left.channels, right.channels);
        assert_eq!(left.sample_rate, right.sample_rate);
        assert_eq!((left.width, left.height), (right.width, right.height));
        if i == 1 {
            continue;
        }
        for index in 0..left.sizes.len() {
            assert_eq!(
                mp4::read_sample(&mut a, left, index).unwrap(),
                mp4::read_sample(&mut b, right, index).unwrap()
            );
        }
    }
    let mut decoder = BaselineH264Decoder::from_avcc(&after[0].avcc_record).unwrap();
    for index in 0..after[0].sizes.len() {
        let raw = mp4::read_sample(&mut b, &after[0], index).unwrap();
        let image = decoder.decode_avcc_sample(&raw).unwrap();
        assert_eq!((image.width, image.height), (96, 80));
    }
    let pcm = after[1].read_pcm_samples_f64(&mut b).unwrap();
    assert!(pcm.iter().any(|&v| v.abs() > 0.01));
    assert!(pcm.chunks_exact(2).all(|f| (f[0] + f[1]).abs() < 0.000001));
}

#[test]
fn cli_drift_correction_reduces_measured_lag_and_retains_playback() {
    let data = Workspace::new("drift");
    let source = data.0.join("speech.mov");
    let output = data.0.join("aligned.mov");
    fixture::movie(&source, 110, 18000, 12);
    let report = data.run(
        json!({"source":source,"output":output,"window_ms":2200,"max_offset_ms":500,"workers":3}),
    );
    eprintln!("drift {report}");
    assert_eq!(report["workers"], 3);
    assert_eq!(report["frames"], 300);
    assert!((report["offset_ms"].as_f64().unwrap() - 110.).abs() < 35.);
    assert!((report["drift_ppm"].as_f64().unwrap() - 18000.).abs() < 4000.);
    verify_movie(&source, &output);
    let residual =
        data.run(json!({"source":output,"mode":"analyze","window_ms":2200,"max_offset_ms":500}));
    eprintln!("residual {residual}");
    assert!(residual["constant_ms"].as_f64().unwrap().abs() < 25.);
    assert!(residual["drift_ppm"].as_f64().unwrap().abs() < 4000.);
    assert!(residual.get("output").is_none());
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(residual["workers"].as_u64().unwrap() > 1);
    }
}

#[test]
fn cli_manual_signed_samples_defaults_and_failed_replacement() {
    let data = Workspace::new("manual");
    let source = data.0.join("speech.mov");
    let output = data.0.join("corrected.mov");
    fixture::movie(&source, -120, 0, 4);
    fs::write(&output, b"existing file").unwrap();
    for invalid in [
        json!({"source":source,"output":output}),
        json!({"source":source,"output":output,"overwrite":true,"sensitivity":1.1}),
        json!({"source":source,"output":output,"overwrite":true,"offset_mode":"manual","offset_ms":100000}),
        json!({"source":source,"output":output,"overwrite":true,"mouth_width":0.95,"mouth_x":0.6}),
        json!({"source":source,"output":output,"overwrite":true,"step_ms":0}),
        json!({"source":source,"output":output,"overwrite":true,"speech_low_hz":10000}),
        json!({"source":source,"output":output,"overwrite":true,"audio_track":2}),
        json!({"source":source,"output":output,"overwrite":true,"drift_ppn":42}),
        json!({"source":source,"output":source,"overwrite":true}),
    ] {
        data.fail(invalid);
        assert_eq!(fs::read(&output).unwrap(), b"existing file");
    }
    let measured = data.run(json!({"source":source,"mode":"analyze","output":output,"workers":1}));
    assert_eq!(fs::read(&output).unwrap(), b"existing file");
    assert!(
        (measured["constant_ms"].as_f64().unwrap() + 120.).abs() < 30.,
        "{measured}"
    );
    let result = parse(
        data.command()
            .args([
                "--source",
                source.to_str().unwrap(),
                "--output",
                output.to_str().unwrap(),
                "--mode",
                "constant",
                "--offset-mode",
                "manual",
                "--offset-ms",
                "-115",
                "--target-ms",
                "5",
                "--workers",
                "1",
                "--overwrite",
                "true",
                "--mouth-mode",
                "region",
                "--mouth-x",
                "0.25",
                "--mouth-y",
                "0.45",
                "--mouth-width",
                "0.5",
                "--mouth-height",
                "0.45",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(result["applied_offset_ms"], -120.);
    assert_eq!(result["applied_drift_ppm"], 0.);
    let mut f = File::open(&source).unwrap();
    let original = mp4::read_tracks(&source).unwrap()[1]
        .read_pcm_samples_f64(&mut f)
        .unwrap();
    let mut f = File::open(&output).unwrap();
    let changed = mp4::read_tracks(&output).unwrap()[1]
        .read_pcm_samples_f64(&mut f)
        .unwrap();
    let skip = 2 * 16000 * 120 / 1000;
    assert!(changed[..skip].iter().all(|v| *v == 0.));
    assert_eq!(changed[skip..], original[..original.len() - skip]);
    assert!(fs::read_dir(&data.0)
        .unwrap()
        .flatten()
        .all(|e| !e.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn served_rpc_missing_movie_is_local_then_automatic_correction_succeeds() {
    let data = Workspace::new("rpc");
    let source = data.0.join("speech.mov");
    let output = data.0.join("result.mov");
    fixture::movie(&source, 200, 0, 5);
    rpc::enable_mcp_settings(&data.0);
    let (_server, port, key) = rpc::start_serve(&data.0);
    let catalog = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let defaults: Value =
        serde_json::from_str(disc_library::settings_registry::LIP_SYNC_DEFAULTS).unwrap();
    for name in defaults.as_object().unwrap().keys() {
        assert!(schema["properties"].get(name).is_some(), "{name}");
    }
    fs::write(&output, b"existing").unwrap();
    let missing = json!({"source":data.0.join("missing.mp4"),"output":output,"overwrite":true});
    let err = rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"input":missing.to_string()}}),
    );
    assert_eq!(err["isError"], true, "{err}");
    assert!(err.to_string().contains("missing.mp4"));
    assert_eq!(fs::read(&output).unwrap(), b"existing");
    let budget = rpc::tool_call(port, &key, "memory_budget", json!({"action":"status"}));
    assert!(budget.is_object());
    let request =
        json!({"source":source,"output":output,"mode":"constant","overwrite":true,"workers":37});
    let report = rpc::tool_call(port, &key, NAME, request);
    assert_eq!(report["workers"], 37);
    assert!(
        (report["applied_offset_ms"].as_f64().unwrap() - 200.).abs() < 30.,
        "{report}"
    );
    verify_movie(&source, &output);
    let checked = rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":output,"mode":"analyze"}}),
    );
    assert!(
        checked["constant_ms"].as_f64().unwrap().abs() < 25.,
        "{checked}"
    );
}
