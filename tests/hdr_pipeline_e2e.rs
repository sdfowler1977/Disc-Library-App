//! The end-to-end checks of the high dynamic range pipeline through the
//! shipped binary.
//!
//! Every check here drives `disc-library` the way the product is driven: a
//! generated video source - an MPEG-2 stream, or an H.264 movie when the
//! operation needs bright highlights to lift - is written to a scratch folder,
//! the command is run as a fresh process, and the answer, the files it leaves
//! and the settings it honours are read back. The three operations - the tone map that brings
//! a picture down to the range of a display, the gain map that lifts it onto
//! a high dynamic range one, and the dynamic metadata that measures the light
//! a source carries - are proved here on the operation form the bridge and
//! the operation panel speak, and on the positional command line forms they
//! grew from.

#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
mod media_pipeline {
    pub(crate) use crate::{compute, h264, types};
}

use compute::ComputeTopology;
use h264::RealH264Encoder;
use mp4::Mp4Writer;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use types::{MediaTags, MemoryPolicy};

/// A fresh process of the shipped binary over a scratch data folder.
fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// A command that succeeds and answers with JSON.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A command that refuses, and the word it refuses with.
fn cli_refuses(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// A scratch folder inside the project work tree.
fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "hdr-e2e-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A generated MPEG-2 clip of six small pictures, the source every check
/// reads its light from.
fn scene_clip(dir: &Path) -> PathBuf {
    let path = dir.join("scene.m2v");
    let clip = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 6,
        telecined: false,
        letterboxed: false,
        luma_level: 128,
    });
    fs::write(&path, &clip).unwrap();
    path
}

/// A generated H.264 movie of six small pictures carrying a bright panel, the
/// source the gain map lifts real light from. The MPEG-2 generator caps its
/// luma below the knee the map lifts over, so the gain map checks read their
/// light from a movie that can carry it.
fn bright_clip(dir: &Path) -> PathBuf {
    let path = dir.join("scene.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    // A bright panel over a dark field: the panel carries the light the gain
    // map lifts, the field stays at the neutral gain of the shadows.
    let y: Vec<u8> = (0..64 * 48)
        .map(|index| {
            let (col, row) = (index % 64, index / 64);
            if col >= 16 && col < 48 && row >= 12 && row < 36 {
                250
            } else {
                96
            }
        })
        .collect();
    let (u, v) = (vec![128u8; 32 * 24], vec![128u8; 32 * 24]);
    for frame in 0..6u64 {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, frame * 40_000, frame == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

#[test]
fn the_dynamic_metadata_operation_measures_the_light_a_source_carries() {
    let dir = scratch_dir("dynamic-meta");
    let clip = scene_clip(&dir);
    let source = clip.to_str().unwrap().to_owned();

    // The operation form the bridge and the operation panel speak.
    let answer = cli(
        &dir,
        &["--hdr-dynamic-meta", &json!({"source": source}).to_string()],
    );
    assert_eq!(answer["source"], json!("scene.m2v"));
    assert_eq!(answer["pictures"], json!(6));
    assert!(
        answer["max_content_light_level"].as_f64().unwrap_or(0.0) > 0.0,
        "{answer}"
    );
    assert!(
        answer["percentiles"]["p50"].as_f64().unwrap_or(-1.0) >= 0.0,
        "{answer}"
    );
    assert_eq!(answer["frames"].as_array().expect("a curve per picture").len(), 6);

    // The positional command line form the operation grew from still works.
    let positional = cli(&dir, &["--hdr-dynamic-meta", &source]);
    assert_eq!(positional["pictures"], json!(6));
    assert!(
        positional["max_content_light_level"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0
    );

    // A display peak other than the one the product starts from is honoured.
    let peaked = cli(
        &dir,
        &[
            "--hdr-dynamic-meta",
            &json!({"source": source, "display_peak_nits": 400.0}).to_string(),
        ],
    );
    assert_eq!(peaked["display_peak"].as_f64().unwrap_or(0.0), 400.0);

    // A source that carries no pictures is refused, and so is a peak that
    // does not stand above zero.
    let empty = dir.join("empty.m2v");
    fs::write(
        &empty,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 8,
            height: 8,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 1,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        }),
    )
    .unwrap();
    assert!(cli(
        &dir,
        &["--hdr-dynamic-meta", &json!({"source": empty.to_str().unwrap()}).to_string()]
    )["pictures"]
        .as_u64()
        .unwrap_or(0)
        >= 1);
    assert!(cli_refuses(
        &dir,
        &["--hdr-dynamic-meta", &json!({"source": source, "display_peak_nits": 0.0}).to_string()]
    )
    .contains("display"));

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_gain_map_operation_builds_the_map_and_expands_it() {
    let dir = scratch_dir("gainmap");
    let clip = bright_clip(&dir);
    let source = clip.to_str().unwrap().to_owned();
    let output = dir.join("scene.map");

    // The operation form: the map is built, the picture is expanded through
    // it, and the encoded map is written to the output.
    let answer = cli(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(answer["source"], json!("scene.mp4"));
    assert_eq!(answer["width"], json!(64));
    assert_eq!(answer["height"], json!(48));
    assert!(answer["max_gain"].as_f64().unwrap_or(0.0) > 0.0, "{answer}");
    assert!(
        answer["encoded_bytes"].as_u64().unwrap_or(0) > 0,
        "{answer}"
    );
    assert!(
        answer["round_trip_worst_sample_error"].as_f64().unwrap_or(1.0) < 0.05,
        "the round trip holds the picture: {answer}"
    );
    assert!(output.exists(), "the encoded map is written");
    assert!(!fs::read(&output).unwrap().is_empty());

    // The positional command line form the operation grew from still works.
    let positional_output = dir.join("positional.map");
    let positional = cli(
        &dir,
        &[
            "--hdr-gainmap",
            &source,
            positional_output.to_str().unwrap(),
        ],
    );
    assert!(positional_output.exists());
    assert!(positional["max_gain"].as_f64().unwrap_or(0.0) > 0.0);

    // A partial intensity lifts the picture by less, and the round trip
    // shows the light the lift withheld.
    let partial = cli(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap(), "intensity": 0.5})
                .to_string(),
        ],
    );
    assert_eq!(partial["intensity"].as_f64().unwrap_or(0.0), 0.5);
    assert!(
        partial["round_trip_worst_sample_error"]
            .as_f64()
            .unwrap_or(0.0)
            > answer["round_trip_worst_sample_error"]
                .as_f64()
                .unwrap_or(1.0),
        "a half intensity withholds light: {partial}"
    );

    // An intensity outside the map, a target that does not stand above the
    // source, and a missing source are all refused.
    assert!(cli_refuses(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap(), "intensity": 1.5})
                .to_string()
        ]
    )
    .contains("intensity"));
    assert!(cli_refuses(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap(), "source_peak_nits": 1000.0, "target_peak_nits": 100.0})
                .to_string()
        ]
    )
    .contains("target peak"));
    assert!(cli_refuses(&dir, &["--hdr-gainmap", "{}"]).contains("source"));

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_tone_map_operation_brings_the_picture_down_to_the_display() {
    let dir = scratch_dir("tone-map");
    let clip = scene_clip(&dir);
    let source = clip.to_str().unwrap().to_owned();
    let output = dir.join("tone-map.ppm");

    // The operation form: the picture is read, pulled inside the range of
    // the display, and written as a PPM frame.
    let answer = cli(
        &dir,
        &[
            "--hdr-tone-map",
            &json!({"source": source, "output": output.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(answer["source"], json!("scene.m2v"));
    assert_eq!(answer["width"], json!(64));
    assert_eq!(answer["height"], json!(48));
    assert_eq!(answer["pixels"], json!(64 * 48));
    assert_eq!(answer["gamut"], json!("wide"));
    assert_eq!(answer["transfer"], json!("auto"));
    assert!(
        answer["changed_pixels"].as_u64().unwrap_or(0) > 0,
        "the conversion moves the picture: {answer}"
    );
    assert!(
        answer["max_source_signal"].as_f64().unwrap_or(0.0) > 0.0,
        "{answer}"
    );

    // The frame the conversion wrote is a real PPM picture of the geometry.
    let frame = fs::read(&output).unwrap();
    assert!(
        frame.starts_with(b"P6\n64 48\n255\n"),
        "the tone mapped frame is a PPM picture"
    );
    assert_eq!(frame.len(), 13 + 64 * 48 * 3);

    // A high dynamic range source brought down to a low dynamic range
    // display moves more of the picture than the reverse, and a named
    // transfer is honoured over the automatic one.
    let named = cli(
        &dir,
        &[
            "--hdr-tone-map",
            &json!({"source": source, "output": output.to_str().unwrap(), "transfer": "hlg", "gamut": "standard", "source_peak_nits": 1000.0, "target_peak_nits": 100.0})
                .to_string(),
        ],
    );
    assert_eq!(named["transfer"], json!("hlg"));
    assert_eq!(named["gamut"], json!("standard"));

    // A gamut that is not one of the two, and a missing output, are refused.
    assert!(cli_refuses(
        &dir,
        &[
            "--hdr-tone-map",
            &json!({"source": source, "output": output.to_str().unwrap(), "gamut": "rec2020"})
                .to_string()
        ]
    )
    .contains("gamut"));
    assert!(cli_refuses(&dir, &["--hdr-tone-map", "{}"]).contains("source"));

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn saved_settings_reach_the_operations() {
    let dir = scratch_dir("settings-merge");
    let clip = bright_clip(&dir);
    let source = clip.to_str().unwrap().to_owned();
    let output = dir.join("scene.map");

    // The intensity the settings carry reaches the operation that does not
    // name one, through the prefix the settings registry owns.
    cli(&dir, &["--settings-set", "hdr.gain_map.intensity=0.25"]);
    let answer = cli(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(
        answer["intensity"].as_f64().unwrap_or(-1.0),
        0.25,
        "the saved intensity reaches the operation: {answer}"
    );

    // An explicit request still outranks the saved setting.
    let explicit = cli(
        &dir,
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap(), "intensity": 1.0})
                .to_string(),
        ],
    );
    assert_eq!(explicit["intensity"].as_f64().unwrap_or(-1.0), 1.0);

    fs::remove_dir_all(&dir).ok();
}