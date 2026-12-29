#[path = "../src/media_organizer.rs"]
mod media_organizer;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
#[path = "../src/timeline_edl.rs"]
mod timeline_edl;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::json;
use std::path::Path;

fn work(name: &str) -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("{name}-{}-{stamp}", std::process::id()))
}

#[test]
fn separate_reels_survive_edl_round_trip() {
    use timeline_edl::{Clip, Rational, Timebase, Timeline, TrackKind};
    let rate = Rational::new(25, 1);
    let mut timeline = Timeline::new("Assembly", rate);
    let track = timeline.add_track(TrackKind::Video, "Picture", Timebase::new(rate));
    // The authored MPEG picture stream runs at 30000/1001. Twenty-one EDL
    // frames at 25 fps select exactly 25 decoded pictures from each reel.
    for (reel, start) in [
        ("CAMERA", Rational::from_int(0)),
        ("CAMERB", Rational::new(21, 25)),
    ] {
        timeline
            .add_clip(
                track,
                Clip::new(
                    reel,
                    reel,
                    Rational::from_int(0),
                    Rational::new(21, 25),
                    start,
                ),
            )
            .expect("reel clip");
    }
    let text = timeline.to_edl_text().expect("serialize EDL");
    let restored = Timeline::from_edl_text(&text, rate).expect("parse EDL");
    let clips = &restored
        .tracks
        .iter()
        .find(|t| t.kind == TrackKind::Video)
        .unwrap()
        .clips;
    assert_eq!(
        clips.iter().map(|c| c.reel.as_str()).collect::<Vec<_>>(),
        vec!["CAMERA", "CAMERB"]
    );
    let root = work("reels-edl");
    std::fs::create_dir_all(&root).unwrap();
    let mut reels = serde_json::Map::new();
    for (reel, luma) in [("CAMERA", 75), ("CAMERB", 160)] {
        let file = root.join(format!("{reel}.m2v"));
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 25,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        });
        std::fs::write(&file, bytes).unwrap();
        reels.insert(reel.into(), json!(file));
    }
    let output = root.join("assembly.mp4");
    let request = json!({"source_path":root.join("CAMERA.m2v"), "sources":reels,
        "output":output,"fps":25,"denominator":1,"text":text});
    let process = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .arg("--timeline-edl")
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        process.status.success(),
        "{}",
        String::from_utf8_lossy(&process.stderr)
    );
    let receipt: serde_json::Value = serde_json::from_slice(&process.stdout).unwrap();
    assert_eq!(receipt["reels"], 2);
    assert_eq!(receipt["frames"], 50);
    assert!(std::fs::metadata(output).unwrap().len() > 1024);
}

#[test]
fn folder_batch_finds_supported_regular_files() {
    let root = work("reels-folder");
    std::fs::create_dir_all(&root).unwrap();
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 2,
        telecined: false,
        letterboxed: false,
        luma_level: 90,
    });
    std::fs::write(root.join("First.mpg"), bytes).unwrap();
    std::fs::create_dir_all(root.join("nested.mp4")).unwrap();
    std::fs::write(
        root.join("Second.MPEG"),
        std::fs::read(root.join("First.mpg")).unwrap(),
    )
    .unwrap();
    let files = media_organizer::media_in_folder(&root).unwrap();
    assert_eq!(files.len(), 2);
    assert!(files[0].ends_with("First.mpg"));
    assert!(files[1].ends_with("Second.MPEG"));
}

fn wave(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + samples.len() as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8_000u32.to_le_bytes());
    bytes.extend_from_slice(&16_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(samples.len() as u32 * 2).to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

#[test]
fn organizer_batch_writes_each_file_through_cli() {
    let root = work("reels-batch");
    let sources = root.join("sources");
    let output = root.join("output");
    std::fs::create_dir_all(&sources).unwrap();
    std::fs::create_dir_all(&output).unwrap();
    let pcm: Vec<i16> = (0..800)
        .map(|n| if n % 2 == 0 { 500 } else { -500 })
        .collect();
    std::fs::write(sources.join("Alpha.wav"), wave(&pcm)).unwrap();
    std::fs::write(sources.join("Beta.wav"), wave(&pcm)).unwrap();
    let request = json!({"source_folder":sources,"output":output,"title":"Collection",
        "catalog_path":root.join("catalog.json")});
    let process = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .arg("--media-organizer")
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        process.status.success(),
        "{}",
        String::from_utf8_lossy(&process.stderr)
    );
    let receipt: serde_json::Value = serde_json::from_slice(&process.stdout).unwrap();
    assert_eq!(receipt["count"], 2);
    assert_eq!(receipt["catalog_entries"], 2);
    assert_eq!(receipt["duplicate_groups"].as_array().unwrap().len(), 1);
    assert_eq!(
        receipt["duplicate_groups"][0]["copies"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    for file in receipt["files"].as_array().unwrap() {
        let path = Path::new(file["output"].as_str().unwrap());
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
    }
}
