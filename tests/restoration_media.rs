#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn call(work: &Path, operation: &str, request: Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .arg(format!("--{}", operation.replace('_', "-")))
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn wave(path: &Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + 8192 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&192_000u32.to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(8192u32 * 4).to_le_bytes());
    for index in 0..8192usize {
        let sample = (((index % 97) as i16) - 48) * 400;
        bytes.extend_from_slice(&sample.to_le_bytes());
        bytes.extend_from_slice(&(-sample).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn restoration_keeps_picture_and_writes_audio_packets() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("restoration-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(work.join("settings"), settings.join("\n")).unwrap();
    let picture = work.join("picture.m2v");
    fs::write(
        &picture,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 4,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    let sound = work.join("sound.wav");
    wave(&sound);
    let mixed = work.join("mixed.mp4");
    call(
        &work,
        "studio_audio_mixer",
        json!({"source":picture,"output":mixed,"media":true,
        "tracks":[{"source":picture},{"source":sound}]}),
    );
    let restored = work.join("restored.mp4");
    let receipt = call(
        &work,
        "audio_restoration",
        json!({"source":mixed,"output":restored,"noise_learning":"leading",
            "noise_leading_samples":2048,"denoise_method":"spectral_subtraction",
            "impulse_detector":"linear_prediction","level_measure":"loudness"}),
    );
    assert_eq!(receipt["audio_tracks"], 1);
    assert_eq!(
        receipt["detail"]["tracks"][0]["settings"]["denoise_method"],
        "spectral_subtraction"
    );
    assert_eq!(
        receipt["detail"]["tracks"][0]["settings"]["level_measure"],
        "loudness"
    );
    assert!(
        receipt["detail"]["tracks"][0]["noise_profile_bins"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(receipt["video_frames"].as_u64().unwrap() > 0);
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 32);
    assert!(receipt["audio_frames"].as_u64().unwrap() > 0);
    let reopened = work.join("reopened.mp4");
    let decoded = call(
        &work,
        "audio_restoration",
        json!({"source":restored,"output":reopened}),
    );
    assert_eq!(decoded["video_frames"], receipt["video_frames"]);
    assert_eq!(decoded["audio_frames"], receipt["audio_frames"]);
    assert_eq!(decoded["audio_tracks"], receipt["audio_tracks"]);
    let bytes = fs::read(&restored).unwrap();
    assert!(bytes.windows(4).any(|window| window == b"avc1"));
    assert!(bytes.windows(4).any(|window| window == b"mp4a"));
    assert!(bytes.len() > 1000);
    let wrong = work.join("wrong.mp4");
    let failure = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--audio-restoration")
        .arg(json!({"source":sound,"output":wrong}).to_string())
        .output()
        .unwrap();
    assert!(!failure.status.success());
    assert!(!wrong.exists());
}
