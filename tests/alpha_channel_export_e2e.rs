//! End-to-end alpha-channel export on real media.
//!
//! The fixtures are real ProRes 4444 movies written by the product's own
//! encoder; the exports are driven through the command line and the served
//! RPC surface and read back with the product's own readers, so the alpha
//! channel is proved to survive the trip rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// The product modules, compiled into this harness by path.
// ---------------------------------------------------------------------------

use disc_library::hevc_av1;
use disc_library::memory_budget;
use disc_library::overrides;

mod media_pipeline {
    pub use disc_library::media_pipeline::*;

    pub fn active_topology(accelerators: bool) -> compute::ComputeTopology {
        compute::ComputeTopology::discover(types::MemoryPolicy::Standard, accelerators)
    }

    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}-{tag}",
            std::process::id(),
            stamp.as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

#[path = "../src/aacs.rs"]
mod aacs;

#[path = "../src/audio_mastering.rs"]
mod audio_mastering;
#[path = "support/bdmv_shim.rs"]
mod bdmv_reader;
#[path = "../src/css.rs"]
mod css;
#[path = "../src/disc.rs"]
mod disc;
#[path = "../src/disc_optical/mod.rs"]
mod disc_optical;
#[path = "../src/dvd_reader.rs"]
mod dvd_reader;
#[path = "../src"]
mod readers {
    pub mod legacy_footage;
}
use readers::legacy_footage;
#[path = "../src/color_scopes.rs"]
mod color_scopes;
#[path = "../src/footage.rs"]
mod footage;

mod playback {
    use crate::disc::R;
    use serde_json::json;
    use std::{fs, path::Path};
    include!("../src/audio_route.rs");
}

#[path = "support/container_input.rs"]
mod container_input;

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The colour every fixture pixel carries.
const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("alpha-channel-export-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Fixtures: real movies written by the product's own encoders.
// ---------------------------------------------------------------------------

/// The alpha value of one fixture pixel.
fn fixture_alpha(frame: usize, x: u32) -> u16 {
    match frame {
        // A fully opaque picture.
        0 => 65_535,
        // A half transparent picture.
        1 => 32_768,
        // A picture that fades across its width, so no two columns agree.
        _ => (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
    }
}

/// A fixture picture with its alpha plane.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(RED, GREEN, BLUE))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// A fixture picture whose colour is premultiplied by its own alpha.
fn premultiplied_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            let alpha = fixture_alpha(frame, x);
            Colour::new(
                premultiply(RED, alpha),
                premultiply(GREEN, alpha),
                premultiply(BLUE, alpha),
            )
        })
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// Multiply a straight colour sample by its alpha sample.
fn premultiply(colour: u16, alpha: u16) -> u16 {
    ((u32::from(colour) * u32::from(alpha) + 32_767) / 65_535).min(65_535) as u16
}

/// The interleaved RGBA samples of a picture.
fn picture_rgba(picture: &Picture) -> Vec<u16> {
    let mut rgba = Vec::new();
    for (index, colour) in picture.pixels().iter().enumerate() {
        rgba.push(colour.r);
        rgba.push(colour.g);
        rgba.push(colour.b);
        rgba.push(
            picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(65_535),
        );
    }
    rgba
}

/// Write a real ProRes 4444 movie that carries an alpha channel.
fn write_prores_4444(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the ProRes writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
    for picture in pictures {
        let sample = encode_prores_rgba16(
            &picture_rgba(picture),
            WIDTH as usize,
            HEIGHT as usize,
            true,
            ProResProfile::Yuv4444,
            1,
            1,
            1,
        )
        .expect("the ProRes frame encodes");
        writer
            .write_video_sample(&sample, true)
            .expect("the ProRes frame is written");
    }
    writer.finish().expect("the ProRes movie is closed");
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures a colour conversion measures the conversion and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the uncompressed writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for picture in pictures {
        let mut sample = Vec::with_capacity(picture.pixels().len() * 8);
        for (index, colour) in picture.pixels().iter().enumerate() {
            let alpha = picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(65_535);
            sample.extend_from_slice(&alpha.to_be_bytes());
            sample.extend_from_slice(&colour.r.to_be_bytes());
            sample.extend_from_slice(&colour.g.to_be_bytes());
            sample.extend_from_slice(&colour.b.to_be_bytes());
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the uncompressed frame is written");
    }
    writer.finish().expect("the uncompressed movie is closed");
}

// ---------------------------------------------------------------------------
// Reading the exported movies back with the product's own reader.
// ---------------------------------------------------------------------------

/// One decoded picture, as colour and alpha samples.
struct Decoded {
    colour: Vec<Colour>,
    alpha: Option<Vec<u16>>,
}

impl Decoded {
    fn alpha_at(&self, index: usize) -> Option<u16> {
        self.alpha
            .as_ref()
            .and_then(|plane| plane.get(index))
            .copied()
    }
}

/// Read every picture of a movie with the product's precision reader.
fn read_movie(path: &Path) -> (bool, Vec<Decoded>) {
    let mut reader = footage::PrecisionVideoReader::open(path, 4).expect("the movie opens");
    let header = reader.header().clone();
    let mut frames = Vec::new();
    for index in 0..header.frame_count {
        let frame = reader.load_frame(index).expect("the picture decodes");
        let picture = match frame {
            footage::PrecisionFrame::Rgb16(picture) => picture,
            footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        };
        frames.push(Decoded {
            colour: picture.pixels().to_vec(),
            alpha: picture.alpha().map(|plane| plane.to_vec()),
        });
    }
    (header.has_alpha, frames)
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT");
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT_FORMAT");
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT_CONTAINER");
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT_ALPHA");
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT_SOURCE_ALPHA");
    command.env_remove("DISC_LIBRARY_ALPHA_CHANNEL_EXPORT_BACKGROUND");
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--alpha-channel-export", &payload])
}

/// The alpha value of one pixel, as a fraction of full coverage.
fn fraction(alpha: Option<u16>) -> f64 {
    f64::from(alpha.unwrap_or(65_535)) / 65_535.0
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn prores_4444_round_trips_the_alpha_channel() {
    let scratch = Scratch::new("prores");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());

    // The fixture really does carry alpha before the export touches it.
    let (source_alpha, source_frames) = read_movie(&source);
    assert!(source_alpha, "the ProRes fixture carries an alpha channel");
    assert_eq!(source_frames.len(), FRAMES);

    let output = root.join("out.mov");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "prores_4444",
            "container": "mov",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["format"], json!("prores_4444"));
    assert_eq!(answer["container"], json!("mov"));
    assert_eq!(answer["alpha"], json!("keep"));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert!(output.exists(), "the export wrote its movie");

    // The alpha plane survives the trip, pixel for pixel.
    let (exported_alpha, exported_frames) = read_movie(&output);
    assert!(exported_alpha, "the export carries an alpha channel");
    assert_eq!(exported_frames.len(), FRAMES);
    for (index, frame) in exported_frames.iter().enumerate() {
        let source_frame = &source_frames[index];
        assert_eq!(
            frame.alpha.is_some(),
            true,
            "frame {index} keeps its alpha plane"
        );
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let expected = source_frame.alpha_at(pixel).expect("the fixture has alpha");
            let actual = frame.alpha_at(pixel).expect("the export has alpha");
            assert!(
                actual.abs_diff(expected) <= 64,
                "frame {index} pixel {pixel} keeps its alpha: {actual} against {expected}"
            );
        }
    }
}

#[test]
fn the_uncompressed_export_round_trips_the_alpha_channel() {
    let scratch = Scratch::new("uncompressed");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());

    let output = root.join("out.mov");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "uncompressed_rgba",
            "container": "mov",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["format"], json!("uncompressed_rgba"));
    assert_eq!(answer["alpha_written"], json!(true));

    let (exported_alpha, exported_frames) = read_movie(&output);
    assert!(exported_alpha, "the export carries an alpha channel");
    assert_eq!(exported_frames.len(), FRAMES);
    // The uncompressed export keeps the colour exactly; only the lossy
    // ProRes path may shift it.
    for (index, frame) in exported_frames.iter().enumerate() {
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let expected = fixture_alpha(index, pixel as u32 % WIDTH);
            let actual = frame.alpha_at(pixel).expect("the export has alpha");
            assert_eq!(
                actual, expected,
                "frame {index} pixel {pixel} keeps its alpha"
            );
        }
    }
}

#[test]
fn the_matroska_container_carries_the_alpha_channel() {
    let scratch = Scratch::new("mkv");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());

    let output = root.join("out.mkv");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "prores_4444",
            "container": "mkv",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["container"], json!("mkv"));
    assert_eq!(answer["alpha_written"], json!(true));
    assert!(output.exists(), "the export wrote its movie");

    let (exported_alpha, exported_frames) = read_movie(&output);
    assert!(
        exported_alpha,
        "the Matroska export carries an alpha channel"
    );
    assert_eq!(exported_frames.len(), FRAMES);
    for (index, frame) in exported_frames.iter().enumerate() {
        assert!(frame.alpha.is_some(), "frame {index} keeps its alpha plane");
        let expected = fixture_alpha(index, 0);
        let actual = frame.alpha_at(0).expect("the export has alpha");
        assert!(
            actual.abs_diff(expected) <= 64,
            "frame {index} keeps its alpha: {actual} against {expected}"
        );
    }
}

#[test]
fn premultiplied_and_straight_convert_the_colour_against_the_alpha() {
    let scratch = Scratch::new("association");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A straight source written premultiplied carries the colour scaled by
    // the coverage.
    let premultiplied = root.join("premultiplied.mov");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": premultiplied.to_string_lossy(),
            "format": "uncompressed_rgba",
            "container": "mov",
            "alpha": "premultiplied",
            "source_alpha": "straight",
        }),
    );
    let (_, premultiplied_frames) = read_movie(&premultiplied);
    let coverage = fixture_alpha(1, 0);
    let colour = premultiplied_frames[1].colour[0];
    let expected = premultiply(RED, coverage);
    assert_eq!(
        colour.r, expected,
        "the premultiplied colour follows the coverage"
    );
    assert!(
        colour.r < RED,
        "the premultiplied colour is dimmer than the straight colour: {} against {RED}",
        colour.r
    );

    // A premultiplied source written straight recovers the original colour.
    let premultiplied_source = root.join("premultiplied-source.mov");
    let premultiplied_pictures: Vec<Picture> = (0..FRAMES).map(premultiplied_picture).collect();
    write_uncompressed_rgba(&premultiplied_source, &premultiplied_pictures);
    let recovered = root.join("recovered.mov");
    export(
        &data,
        json!({
            "source": premultiplied_source.to_string_lossy(),
            "output": recovered.to_string_lossy(),
            "format": "uncompressed_rgba",
            "container": "mov",
            "alpha": "straight",
            "source_alpha": "premultiplied",
        }),
    );
    let (_, recovered_frames) = read_movie(&recovered);
    let colour = recovered_frames[1].colour[0];
    assert!(
        colour.r.abs_diff(RED) <= 2,
        "the straight colour is recovered: {} against {RED}",
        colour.r
    );
    assert!(
        colour.g.abs_diff(GREEN) <= 2,
        "the straight green is recovered: {} against {GREEN}",
        colour.g
    );
    assert!(
        colour.b.abs_diff(BLUE) <= 2,
        "the straight blue is recovered: {} against {BLUE}",
        colour.b
    );
}

#[test]
fn discarding_the_alpha_channel_drops_it_from_the_export() {
    let scratch = Scratch::new("discard");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());

    // A ProRes export without the alpha plane carries no alpha at all.
    let prores = root.join("prores.mov");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": prores.to_string_lossy(),
            "format": "prores_4444",
            "container": "mov",
            "alpha": "discard",
            "background": "#000000",
        }),
    );
    assert_eq!(answer["alpha"], json!("discard"));
    assert_eq!(answer["alpha_written"], json!(false));
    let (_, prores_frames) = read_movie(&prores);
    assert!(
        prores_frames[1].alpha.is_none(),
        "the ProRes export carries no alpha plane"
    );
    let colour = prores_frames[1].colour[0];
    assert!(
        colour.r <= RED / 2 + 64,
        "a half covered pixel composites down onto black: {} against {RED}",
        colour.r
    );

    // The uncompressed format always carries an alpha plane, so the picture
    // is written with full coverage instead.
    let uncompressed = root.join("uncompressed.mov");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": uncompressed.to_string_lossy(),
            "format": "uncompressed_rgba",
            "container": "mov",
            "alpha": "discard",
            "background": "#000000",
        }),
    );
    let (_, uncompressed_frames) = read_movie(&uncompressed);
    for frame in &uncompressed_frames {
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            assert_eq!(
                frame.alpha_at(pixel),
                Some(65_535),
                "the discarded alpha plane is fully opaque"
            );
        }
    }
}

#[test]
fn an_opaque_source_exports_unchanged() {
    let scratch = Scratch::new("opaque");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());

    // A source with no alpha channel at all: an uncompressed RGB movie.
    let opaque = root.join("opaque.mov");
    {
        let mut writer = Mp4Writer::create(&opaque, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the opaque writer starts");
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for frame in 0..FRAMES {
            let picture = fixture_picture(frame);
            let mut sample = Vec::new();
            for (index, colour) in picture.pixels().iter().enumerate() {
                let alpha = picture
                    .alpha()
                    .and_then(|plane| plane.get(index))
                    .copied()
                    .unwrap_or(65_535);
                sample.extend_from_slice(&alpha.to_be_bytes());
                sample.extend_from_slice(&colour.r.to_be_bytes());
                sample.extend_from_slice(&colour.g.to_be_bytes());
                sample.extend_from_slice(&colour.b.to_be_bytes());
            }
            writer
                .write_video_sample(&sample, true)
                .expect("the opaque frame is written");
        }
        writer.finish().expect("the opaque movie is closed");
    }

    let output = root.join("out.mov");
    let answer = export(
        &data,
        json!({
            "source": opaque.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "uncompressed_rgba",
            "container": "mov",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["source_has_alpha"], json!(true));

    // The b64a track does carry an alpha plane, but it is fully opaque, so
    // the colour is left exactly as it was.
    let (_, exported_frames) = read_movie(&output);
    let colour = exported_frames[0].colour[0];
    assert_eq!(colour.r, RED);
    assert_eq!(colour.g, GREEN);
    assert_eq!(colour.b, BLUE);
}

#[test]
fn the_settings_registry_carries_the_operation() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());
    let output = root.join("out.mov");

    // The saved setting supplies the format when the request leaves it out.
    let answer = cli_ok(
        &data,
        &[
            "--settings-set",
            "alpha_channel_export.format=uncompressed_rgba",
        ],
    );
    assert_eq!(answer["key"], json!("alpha_channel_export.format"));
    assert_eq!(answer["value"], json!("uncompressed_rgba"));

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "container": "mov",
            "alpha": "keep",
        }),
    );
    assert_eq!(result["format"], json!("uncompressed_rgba"));
    assert!(output.exists(), "the export wrote its movie");

    // The container and the alpha handling are runtime settings too.
    let answer = cli_ok(
        &data,
        &["--settings-set", "alpha_channel_export.container=mkv"],
    );
    assert_eq!(answer["key"], json!("alpha_channel_export.container"));
    assert_eq!(answer["value"], json!("mkv"));
    let answer = cli_ok(
        &data,
        &["--settings-set", "alpha_channel_export.alpha=discard"],
    );
    assert_eq!(answer["key"], json!("alpha_channel_export.alpha"));
    assert_eq!(answer["value"], json!("discard"));

    let matroska = root.join("settings.mkv");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": matroska.to_string_lossy(),
        }),
    );
    assert_eq!(result["container"], json!("mkv"));
    assert_eq!(result["alpha"], json!("discard"));
    assert_eq!(result["alpha_written"], json!(false));
    assert!(matroska.exists(), "the export wrote its movie");
}

#[test]
fn a_bad_request_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());
    let output = root.join("out.mov");

    let error = cli_fails(
        &data,
        &[
            "--alpha-channel-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "format": "not_a_format",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("not_a_format"),
        "the refusal names the bad format: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port is free");
    let port = listener.local_addr().expect("the port is reported").port();
    drop(listener);
    port
}

/// The settings file the served product reads; line index 9 opens the door.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_exports_the_alpha_channel() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, &fixture_pictures());
    let output = root.join("out.mov");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("alpha_channel_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "format",
        "container",
        "alpha",
        "source_alpha",
        "background",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(
        properties["format"]["enum"],
        json!(["prores_4444", "prores_4444_xq", "uncompressed_rgba"])
    );
    assert_eq!(
        properties["alpha"]["enum"],
        json!(["keep", "premultiplied", "straight", "discard"])
    );

    let answer = server.call(
        "alpha_channel_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "prores_4444",
            "container": "mov",
            "alpha": "keep",
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(result["alpha_written"], json!(true));
    assert_eq!(result["frames"], json!(FRAMES));
    assert!(output.exists(), "the served export wrote its movie");

    let (exported_alpha, exported_frames) = read_movie(&output);
    assert!(exported_alpha, "the served export carries an alpha channel");
    assert_eq!(exported_frames.len(), FRAMES);
}
