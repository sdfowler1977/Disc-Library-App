//! End-to-end picture and soundtrack edits through the product command line.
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

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("scene-media-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn command(&self, name: &str, request: Value) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args([format!("--{}", name.replace('_', "-")), request.to_string()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
    fn video(&self, name: &str, level: u8) -> PathBuf {
        let path = self.path(name);
        fs::write(
            &path,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 8,
                telecined: false,
                letterboxed: false,
                luma_level: level,
            }),
        )
        .unwrap();
        path
    }
    fn wave(&self, name: &str, phase: usize) -> PathBuf {
        let path = self.path(name);
        let rate = 48_000u32;
        let frames = 8192usize;
        let mut bytes = Vec::with_capacity(44 + frames * 4);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 4).to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
        for index in 0..frames {
            let sample = (((index + phase) % 97) as i16 - 48) * 400;
            bytes.extend_from_slice(&sample.to_le_bytes());
            bytes.extend_from_slice(&(-sample).to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        path
    }
}
fn movie(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert!(
        bytes.len() > 100 && bytes.windows(4).any(|b| b == b"avc1"),
        "Invalid movie: {}",
        path.display()
    );
}

#[test]
fn picture_and_sound_edits_write_real_media() {
    let work = Work::new();
    let first = work.video("first.m2v", 65);
    let second = work.video("second.m2v", 180);
    let sound_a = work.wave("first.wav", 0);
    let sound_b = work.wave("second.wav", 17);

    let mixed = work.path("mixed.mp4");
    let receipt = work.command("studio_audio_mixer",json!({
        "tracks":[{"source":first},{"source":sound_a,"gain_db":-6.0},{"source":sound_b,"gain_db":-9.0,"offset_seconds":0.02}],
        "output":mixed,"bitrate_kbps":600
    }));
    assert_eq!(receipt["video_frames"], 8);
    assert!(receipt["audio_frames"].as_u64().unwrap() > 8192);
    movie(&mixed);

    let transition = work.path("transition.mp4");
    let receipt = work.command(
        "scene_transitions",
        json!({
            "source":first,"second":second,"output":transition,
            "duration_seconds":0.08,"style":"cross_fade","bitrate_kbps":600
        }),
    );
    let count = receipt["video_frames"].as_u64().unwrap();
    assert!(count > 8 && count < 16);
    movie(&transition);

    let remapped = work.path("remapped.mp4");
    let receipt = work.command("time_remap",json!({
        "source":first,"output":remapped,"bitrate_kbps":600,
        "interpolation":"motion","refinements":6,"search_radius":12,"window_radius":3,
        "speed_points":[{"at_seconds":0.0,"speed":0.5},{"at_seconds":0.08,"speed":2.0},{"at_seconds":0.16,"speed":1.0}]
    }));
    assert_ne!(receipt["video_frames"], 8);
    movie(&remapped);

    let synced = work.path("synced.mp4");
    let receipt = work.command("multicam_sync",json!({
        "angles":[{"source":first,"timecode_seconds":12.0},{"source":second,"timecode_seconds":12.04}],
        "sync_method":"timecode","cuts":[{"at_seconds":0.08,"angle":1}],
        "output":synced,"bitrate_kbps":600
    }));
    assert!(receipt["video_frames"].as_u64().unwrap() >= 8);
    movie(&synced);
}
