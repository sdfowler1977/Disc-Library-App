//! Decoder-level regression for the AAC sampling-frequency table families.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn write_tone(path: &Path, rate: u32, channels: u16) {
    let frames = (rate / 2) as usize;
    let body = frames * usize::from(channels) * 2;
    let mut bytes = Vec::with_capacity(44 + body);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + body) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    bytes.extend_from_slice(&(channels * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(body as u32).to_le_bytes());
    for frame in 0..frames {
        for channel in 0..channels {
            let hz = if channel == 0 { 440.0 } else { 660.0 };
            let sample =
                ((frame as f64 * hz * std::f64::consts::TAU / rate as f64).sin() * 12000.0) as i16;
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
    }
    fs::write(path, bytes).expect("test wave written");
}

#[test]
fn every_standard_rate_decodes_as_truthfully_labelled_mono_and_stereo() {
    if Command::new("ffmpeg").arg("-version").output().is_err()
        || Command::new("ffprobe").arg("-version").output().is_err()
    {
        return;
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "disc-library-aac-rates-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("test directory created");
    for rate in RATES {
        for channels in [1u16, 2] {
            let input = dir.join(format!("input-{rate}-{channels}.wav"));
            let output = dir.join(format!("clip-{rate}-{channels}.m4r"));
            write_tone(&input, rate, channels);
            let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
                .arg("--audio-edit")
                .arg(&input)
                .args(["--ringtone", "300", "--out"])
                .arg(&output)
                .output()
                .expect("editor launched");
            assert!(
                result.status.success(),
                "{rate} Hz {channels} ch encode: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let decoded = Command::new("ffmpeg")
                .args(["-xerror", "-v", "error", "-i"])
                .arg(&output)
                .args(["-f", "s16le", "-acodec", "pcm_s16le", "-"])
                .output()
                .expect("decoder launched");
            assert!(
                decoded.status.success(),
                "{rate} Hz {channels} ch decode: {}",
                String::from_utf8_lossy(&decoded.stderr)
            );
            assert!(
                decoded
                    .stdout
                    .chunks_exact(2)
                    .any(|pair| i16::from_le_bytes([pair[0], pair[1]]).unsigned_abs() > 100),
                "{rate} Hz {channels} ch decoded silence"
            );
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels",
                    "-of",
                    "json",
                ])
                .arg(&output)
                .output()
                .expect("probe launched");
            assert!(
                probe.status.success(),
                "{rate} Hz {channels} ch probe: {}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let value: serde_json::Value =
                serde_json::from_slice(&probe.stdout).expect("probe JSON");
            assert_eq!(value["streams"][0]["sample_rate"], rate.to_string());
            assert_eq!(value["streams"][0]["channels"], channels);
        }
    }
}
