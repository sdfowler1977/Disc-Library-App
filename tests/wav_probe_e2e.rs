//! End-to-end regression tests for PCM WAV probing, including PCM WAV files
//! emitted by `--convert` and scoped error handling for corrupt or truncated
//! WAV inputs.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use disc_library::media_pipeline::{
    ac3::{generate_ac3_stream, Ac3Role},
    containers::read_wav_layout,
    profile::profile,
    source::{detect, probe, SourceKind, AUDIO_AC3, AUDIO_PCM},
};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "disc-wav-probe-e2e-{}-{stamp}-{tag}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_cli(data_dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(binary())
        .env("DISC_LIBRARY_DATA", data_dir)
        .env("SDL_AUDIODRIVER", "dummy")
        .args(args)
        .output()
        .expect("run disc-library binary");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn assert_cli_probe_reports_pcm_wav(stdout: &str, expected_codec: &str, expected_duration_s: f64) {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
        assert_eq!(json["width"], 0, "WAV has no video width: {stdout}");
        assert_eq!(json["height"], 0, "WAV has no video height: {stdout}");
        assert_eq!(json["video"], "", "WAV has no video codec: {stdout}");
        assert_eq!(
            json["audio"], expected_codec,
            "WAV probe must report exact PCM codec: {stdout}"
        );
        assert_eq!(
            json["audio_tracks"], 1,
            "WAV probe must report one audio track: {stdout}"
        );
        let duration = json["duration"]
            .as_f64()
            .expect("WAV probe JSON must include numeric duration");
        // Both sides compute `total_frames as f64 / f64::from(rate)` in IEEE 754 binary64.
        assert!(
            (duration - expected_duration_s).abs() <= f64::EPSILON * expected_duration_s.max(1.0),
            "WAV duration mismatch: got {duration}, expected {expected_duration_s} ({stdout})"
        );
    } else {
        // Direct Info debug formatting path (e.g. Linux media_pipeline::probe).
        assert!(
            stdout.contains("size: (0, 0)")
                && stdout.contains("video: 0")
                && stdout.contains(&format!("audio: {AUDIO_PCM}")),
            "unexpected --probe Info output for PCM WAV: {stdout}"
        );
        let expected_ticks = (expected_duration_s * 10_000_000.0).round() as u64;
        assert!(
            stdout.contains(&format!("ticks: {expected_ticks}")),
            "expected ticks {expected_ticks} in --probe output: {stdout}"
        );
    }
}

#[test]
fn convert_emitted_pcm_wav_is_probed_by_cli_and_pipeline() {
    let dir = work_dir("convert-wav");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Generate a real AC-3 elementary bitstream using the in-house encoder
    // (32 syncframes * 1536 samples / 48000 Hz = 1.024 s) and convert it to
    // 16-bit and 24-bit PCM WAV via `--convert`.
    let ac3_src = dir.join("source.ac3");
    fs::write(&ac3_src, generate_ac3_stream(32, Ac3Role::Main)).expect("write AC-3 source");

    let wav_16 = dir.join("converted_16.wav");
    let (ok, out, err) = run_cli(
        &data,
        &[
            "--convert",
            &ac3_src.to_string_lossy(),
            &wav_16.to_string_lossy(),
            "--bit-depth",
            "16",
        ],
    );
    assert!(ok, "--convert AC-3 -> 16-bit WAV failed: {out}\n{err}");
    assert!(wav_16.is_file(), "converted 16-bit WAV must exist");

    let layout_16 = read_wav_layout(fs::File::open(&wav_16).unwrap()).expect("read 16-bit layout");
    assert_eq!(layout_16.code, 1);
    assert_eq!(layout_16.bits, 16);
    assert!(layout_16.total_frames > 0 && layout_16.rate > 0);
    let expected_dur_16 = layout_16.total_frames as f64 / f64::from(layout_16.rate);

    // Direct in-house pipeline probe and profile checks.
    assert_eq!(detect(&wav_16).expect("detect 16-bit WAV"), SourceKind::Wav);
    let info_16 = probe(&wav_16).expect("probe 16-bit WAV");
    assert_eq!(info_16.size, (0, 0));
    assert_eq!(info_16.video, 0);
    assert_eq!(info_16.audio, AUDIO_PCM);
    assert!(info_16.ticks > 0);
    let prof_16 = profile(&wav_16).expect("profile 16-bit WAV");
    assert_eq!(prof_16.audio, "pcm_s16le");
    assert_eq!(prof_16.audio_tracks, 1);

    // Public CLI `--probe` on the `--convert`-emitted 16-bit PCM WAV.
    let (ok, probe_out_16, probe_err_16) =
        run_cli(&data, &["--probe", &wav_16.to_string_lossy()]);
    assert!(
        ok,
        "--probe rejected --convert 16-bit PCM WAV: {probe_out_16}\n{probe_err_16}"
    );
    assert_cli_probe_reports_pcm_wav(&probe_out_16, "pcm_s16le", expected_dur_16);

    // Also convert to 24-bit PCM WAV via `--convert` and probe it via `--probe`.
    let wav_24 = dir.join("converted_24.wav");
    let (ok, out, err) = run_cli(
        &data,
        &[
            "--convert",
            &wav_16.to_string_lossy(),
            &wav_24.to_string_lossy(),
            "--bit-depth",
            "24",
        ],
    );
    assert!(ok, "--convert WAV -> 24-bit WAV failed: {out}\n{err}");
    let layout_24 = read_wav_layout(fs::File::open(&wav_24).unwrap()).expect("read 24-bit layout");
    assert_eq!(layout_24.bits, 24);
    let expected_dur_24 = layout_24.total_frames as f64 / f64::from(layout_24.rate);

    let (ok, probe_out_24, probe_err_24) =
        run_cli(&data, &["--probe", &wav_24.to_string_lossy()]);
    assert!(
        ok,
        "--probe rejected --convert 24-bit PCM WAV: {probe_out_24}\n{probe_err_24}"
    );
    assert_cli_probe_reports_pcm_wav(&probe_out_24, "pcm_s24le", expected_dur_24);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn probe_rejects_corrupt_and_truncated_wav_with_scoped_errors_and_preserves_other_formats() {
    let dir = work_dir("corrupt-wav");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Produce a valid WAV via `--convert` first.
    let ac3_src = dir.join("source.ac3");
    fs::write(&ac3_src, generate_ac3_stream(8, Ac3Role::Main)).expect("write AC-3");
    let valid_wav = dir.join("valid.wav");
    let (ok, out, err) = run_cli(
        &data,
        &[
            "--convert",
            &ac3_src.to_string_lossy(),
            &valid_wav.to_string_lossy(),
            "--bit-depth",
            "16",
        ],
    );
    assert!(ok, "--convert failed: {out}\n{err}");

    // 1. Truncate the real converted WAV mid-sample-data.
    let truncated_wav = dir.join("truncated.wav");
    let mut bytes = fs::read(&valid_wav).unwrap();
    bytes.truncate(64);
    fs::write(&truncated_wav, &bytes).unwrap();
    let (ok, stdout, stderr) = run_cli(&data, &["--probe", &truncated_wav.to_string_lossy()]);
    assert!(
        !ok,
        "--probe must reject truncated WAV, got stdout: {stdout}"
    );
    assert!(
        stderr.to_ascii_lowercase().contains("truncated"),
        "expected scoped truncated-WAV error, got: {stderr}"
    );

    // 2. Corrupt WAV missing fmt chunk.
    let corrupt_wav = dir.join("corrupt.wav");
    let mut no_fmt = Vec::new();
    no_fmt.extend_from_slice(b"RIFF");
    no_fmt.extend_from_slice(&12u32.to_le_bytes());
    no_fmt.extend_from_slice(b"WAVEdata");
    no_fmt.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&corrupt_wav, &no_fmt).unwrap();
    let (ok, stdout, stderr) = run_cli(&data, &["--probe", &corrupt_wav.to_string_lossy()]);
    assert!(!ok, "--probe must reject corrupt WAV, got stdout: {stdout}");
    assert!(
        stderr.to_ascii_lowercase().contains("format"),
        "expected scoped missing-format WAV error, got: {stderr}"
    );

    // 3. Scoped-failure isolation: valid WAV and existing AC-3 format still probe cleanly.
    let (ok, _, err) = run_cli(&data, &["--probe", &valid_wav.to_string_lossy()]);
    assert!(ok, "valid WAV probe must still succeed after failures: {err}");
    let (ok, _, err) = run_cli(&data, &["--probe", &ac3_src.to_string_lossy()]);
    assert!(ok, "existing AC-3 probe must still succeed after failures: {err}");
    assert_eq!(probe(&ac3_src).expect("pipeline probe AC-3").audio, AUDIO_AC3);

    let _ = fs::remove_dir_all(&dir);
}
