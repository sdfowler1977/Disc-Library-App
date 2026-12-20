use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn scratch() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/scratch/audio-paths")
        .join(format!("{}-{stamp}", std::process::id()));
    fs::create_dir_all(&path).expect("scratch directory");
    path
}

fn wave() -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&44u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&96_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&[0, 0, 1, 0, 2, 0, 3, 0]);
    bytes
}

fn timed_wave(rate: u32, milliseconds: u32) -> Vec<u8> {
    let count = rate as usize * milliseconds as usize / 1000;
    let body = count * 2;
    let mut bytes = Vec::with_capacity(44 + body);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + body) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(body as u32).to_le_bytes());
    for index in 0..count {
        let value = ((index % 32) as i16 - 16) * 1000;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
fn audio_outputs_cannot_alias_inputs_or_one_another() {
    let dir = scratch();
    let source = dir.join("source.wav");
    let hardlink = dir.join("source-link.wav");
    let peaks = dir.join("peaks.json");
    fs::write(&source, wave()).expect("source");
    let hardlink_available = fs::hard_link(&source, &hardlink).is_ok();
    let original = fs::read(&source).expect("source bytes");
    let binary = env!("CARGO_BIN_EXE_disc-library");
    let rejected = |args: &[&str]| {
        let result = Command::new(binary)
            .args(args)
            .output()
            .expect("audio editor");
        assert!(
            !result.status.success(),
            "alias must fail before a write: {}",
            String::from_utf8_lossy(&result.stdout)
        );
    };
    if hardlink_available {
        rejected(&[
            "--audio-edit",
            source.to_str().unwrap(),
            "--out",
            hardlink.to_str().unwrap(),
        ]);
    }
    rejected(&[
        "--audio-edit",
        source.to_str().unwrap(),
        "--peaks",
        source.to_str().unwrap(),
    ]);
    rejected(&[
        "--audio-edit",
        source.to_str().unwrap(),
        "--out",
        peaks.to_str().unwrap(),
        "--peaks",
        peaks.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&source).expect("source bytes"), original);
    if hardlink_available {
        assert_eq!(fs::read(&hardlink).expect("linked bytes"), original);
    }
    assert!(!peaks.exists(), "colliding outputs must not be created");
}

#[test]
fn audio_codec_aliases_select_wav_and_m4r() {
    let dir = scratch();
    let source = dir.join("source.wav");
    fs::write(&source, wave()).expect("source");
    for (alias, filename, signature) in [
        ("wav", "alias.bin", b"RIFF".as_slice()),
        ("m4r", "alias.m4r", b"ftyp".as_slice()),
    ] {
        let output = dir.join(filename);
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args([
                "--audio-edit",
                source.to_str().unwrap(),
                "--out",
                output.to_str().unwrap(),
                "--output-format",
                alias,
            ])
            .output()
            .expect("audio editor");
        assert!(
            result.status.success(),
            "{alias}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let bytes = fs::read(output).expect("encoded output");
        let offset = if alias == "wav" { 0 } else { 4 };
        assert_eq!(&bytes[offset..offset + 4], signature);
        if alias == "m4r" {
            assert_eq!(&bytes[8..12], b"M4R ");
        }
    }
}

#[test]
fn truncated_audio_inputs_fail_before_output() {
    let dir = scratch();
    let raw = dir.join("raw.pcm");
    let source = dir.join("source.wav");
    let frames = dir.join("frames.bin");
    let output = dir.join("output.m4a");
    fs::write(&raw, [1u8]).expect("raw sample");
    fs::write(&source, wave()).expect("wave source");
    fs::write(&frames, [1u8, 2, 3]).expect("frame tail");
    for args in [
        vec![
            "--audio-edit",
            raw.to_str().unwrap(),
            "--input-format",
            "pcm16",
            "--out",
            output.to_str().unwrap(),
        ],
        vec![
            "--audio-edit",
            source.to_str().unwrap(),
            "--audio-frames",
            frames.to_str().unwrap(),
            "--out",
            output.to_str().unwrap(),
        ],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .output()
            .expect("audio editor");
        assert!(!result.status.success(), "truncated input must fail");
        assert!(!output.exists(), "no partial output should be created");
    }
}

#[test]
fn aac_ringtone_duration_matches_source_frames() {
    if Command::new("ffprobe").arg("-version").output().is_err() {
        return;
    }
    let dir = scratch();
    for (rate, milliseconds) in [(48_000u32, 1_200u32), (16_000, 400)] {
        let source = dir.join(format!("source-{rate}.wav"));
        let output = dir.join(format!("ring-{rate}.m4r"));
        fs::write(&source, timed_wave(rate, milliseconds + 200)).expect("source");
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args([
                "--audio-edit",
                source.to_str().unwrap(),
                "--out",
                output.to_str().unwrap(),
                "--ringtone",
                &milliseconds.to_string(),
                "--ringtone-start",
                "100",
            ])
            .output()
            .expect("audio editor");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
            ])
            .arg(&output)
            .output()
            .expect("probe");
        assert!(
            probe.status.success(),
            "{}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let seconds: f64 = String::from_utf8_lossy(&probe.stdout)
            .trim()
            .parse()
            .expect("duration");
        assert!(
            (seconds - f64::from(milliseconds) / 1000.0).abs() < 0.001,
            "{rate} Hz: expected {milliseconds} ms, got {seconds} s"
        );
    }
}

#[test]
fn container_ringtone_start_uses_presented_duration() {
    let dir = scratch();
    let source = dir.join("source.wav");
    let container = dir.join("source.m4r");
    let rejected = dir.join("invalid.m4r");
    fs::write(&source, timed_wave(16_000, 4_000)).expect("source");
    let binary = env!("CARGO_BIN_EXE_disc-library");
    let made = Command::new(binary)
        .args([
            "--audio-edit",
            source.to_str().unwrap(),
            "--out",
            container.to_str().unwrap(),
        ])
        .output()
        .expect("encode");
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let result = Command::new(binary)
        .args([
            "--audio-edit",
            container.to_str().unwrap(),
            "--ringtone",
            "400",
            "--ringtone-start",
            "4010",
            "--out",
            rejected.to_str().unwrap(),
        ])
        .output()
        .expect("edit");
    assert!(
        !result.status.success(),
        "a start beyond presented four seconds must fail"
    );
    assert!(!rejected.exists(), "invalid window must not create output");
}
