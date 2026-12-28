//! End-to-end OpenEXR image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line, the settings
//! registry and the served RPC surface, and every OpenEXR file is read back
//! with the product's own probe, so the picture is proved to survive the trip —
//! its samples, its channel set, its compression, its frame range and its
//! naming — rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("openexr-sequence-export-scratch")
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
// Fixtures: a real movie written by the product's own encoder.
// ---------------------------------------------------------------------------

/// The red sample of one fixture pixel: a horizontal ramp.
fn fixture_r(x: u32) -> u16 {
    (x * 1_000) as u16
}

/// The green sample of one fixture pixel: a vertical ramp.
fn fixture_g(y: u32) -> u16 {
    (y * 1_000) as u16
}

/// The blue sample of one fixture frame: constant across the frame, so the
/// frame a file came from is read straight off its blue channel.
fn fixture_b(frame: usize) -> u16 {
    (32_768 + frame as u16 * 4_096) as u16
}

/// A fixture picture whose colour ramps across its width and height.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            let y = (index / WIDTH as usize) as u32;
            Colour::new(fixture_r(x), fixture_g(y), fixture_b(frame))
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, None).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie.
///
/// The uncompressed format keeps every sample exactly, so a test that measures
/// an OpenEXR sample measures the OpenEXR encoder and nothing else.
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

/// The normalised value the OpenEXR writer stores for a 16-bit sample.
fn expected_sample(sample: u16) -> f64 {
    f64::from(sample) / 65_535.0
}

/// The samples one frame carries, in the order the container stores them:
/// planar within each scan line, channels alphabetical. With an alpha channel
/// the coverage comes first; the fixture writes every pixel fully opaque.
fn expected_samples(frame: usize, rgba: bool) -> Vec<f64> {
    let count = if rgba { 4 } else { 3 };
    let mut samples = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * count);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..count {
                let value = match (rgba, channel) {
                    (true, 0) => 65_535u16,
                    (true, 1) => fixture_b(frame),
                    (true, 2) => fixture_g(y),
                    (true, _) => fixture_r(x),
                    (false, 0) => fixture_b(frame),
                    (false, 1) => fixture_g(y),
                    (false, _) => fixture_r(x),
                };
                samples.push(expected_sample(value));
            }
        }
    }
    samples
}

/// The tolerance a storage choice allows, relative to the sample it measures.
/// A half carries ten mantissa bits, so it cannot represent a 16-bit sample
/// exactly; PXR24 rounds every sample to fifteen mantissa bits whatever the
/// storage; a float carries twenty-three and round-trips one to the last place.
fn tolerance(compression: &str, pixel_type: &str, value: f64) -> f64 {
    let storage: f64 = match pixel_type {
        "half" => 1e-3,
        _ => 1e-6,
    };
    // PXR24 rounds every sample to fifteen mantissa bits whatever the storage,
    // so a half stored as PXR24 is limited by whichever loss is the larger.
    let rounding = if compression == "pxr24" { 3e-5f64 } else { 0.0f64 };
    storage.max(rounding) * value.abs().max(1e-4)
}

/// Assert a probe's samples match the expected values, naming the first that
/// disagrees beyond the tolerance the chosen storage allows.
fn assert_samples(probe: &Value, expected: &[f64], compression: &str, pixel_type: &str, label: &str) {
    let samples = probe["samples"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: the probe carries samples"));
    assert_eq!(
        samples.len(),
        expected.len(),
        "{label}: the probe carries every sample"
    );
    for (index, (sample, want)) in samples.iter().zip(expected.iter()).enumerate() {
        let got = sample
            .as_f64()
            .unwrap_or_else(|| panic!("{label}: sample {index} is a number"));
        let limit = tolerance(compression, pixel_type, *want);
        assert!(
            (got - want).abs() <= limit,
            "{label}: sample {index} survives the trip ({got} against {want})"
        );
    }
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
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
    let output = command(data, args).output().expect("the product binary runs");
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
    let output = command(data, args).output().expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run an export through the command line.
fn export(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--openexr-sequence-export", &request.to_string()])
}

/// Read one OpenEXR file back through the command line.
fn probe(data: &Path, source: &Path) -> Value {
    cli_ok(
        data,
        &[
            "--openexr-sequence-export",
            &json!({ "action": "probe", "source": source.to_string_lossy() }).to_string(),
        ],
    )
}

/// The names an export answer reports, in order.
fn file_names(answer: &Value) -> Vec<String> {
    answer["files"]
        .as_array()
        .unwrap_or_else(|| panic!("the export answer names its files: {answer}"))
        .iter()
        .filter_map(|value| value.as_str())
        .map(|path| {
            Path::new(path)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        })
        .collect()
}

/// The channel names a probe reports, in stored order.
fn channel_names(probe: &Value) -> Vec<String> {
    probe["channels"]
        .as_array()
        .unwrap_or_else(|| panic!("the probe carries channels: {probe}"))
        .iter()
        .filter_map(|channel| channel["name"].as_str())
        .map(str::to_owned)
        .collect()
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn an_openexr_sequence_round_trips_sample_for_sample() {
    let scratch = Scratch::new("round-trip");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "compression": "zip",
            "pixel_type": "float",
            "channels": "rgb",
        }),
    );
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["compression"], json!("zip"));
    assert_eq!(answer["pixel_type"], json!("float"));
    assert_eq!(answer["channels"], json!("rgb"));
    assert!(
        answer["bytes"].as_u64().unwrap_or(0) > 0,
        "the export counts the bytes it wrote: {answer}"
    );

    let names = file_names(&answer);
    assert_eq!(names.len(), FRAMES, "one file per frame");
    assert_eq!(
        names[0], "source_0000.exr",
        "the default pattern names the output"
    );

    for frame in 0..FRAMES {
        let path = Path::new(answer["files"][frame].as_str().expect("a file path"));
        assert!(path.exists(), "frame {frame} was written");
        assert!(
            fs::metadata(path).expect("the file is statable").len() > 0,
            "frame {frame} carries bytes"
        );
        let probed = probe(&data, path);
        assert_eq!(probed["action"], json!("probe"));
        assert_eq!(probed["version"], json!(2), "the file is an OpenEXR 2.0 file");
        assert_eq!(probed["width"], json!(WIDTH));
        assert_eq!(probed["height"], json!(HEIGHT));
        assert_eq!(probed["compression"], json!("zip"));
        assert_eq!(probed["line_order"], json!("increasing_y"));
        assert_eq!(
            channel_names(&probed),
            vec!["B".to_owned(), "G".to_owned(), "R".to_owned()],
            "the channels are stored alphabetically"
        );
        assert_samples(
            &probed,
            &expected_samples(frame, false),
            "zip",
            "float",
            &format!("frame {frame}"),
        );
    }
}

#[test]
fn every_compression_and_pixel_type_round_trips() {
    let scratch = Scratch::new("compressions");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for compression in ["none", "rle", "zips", "zip", "pxr24"] {
        for pixel_type in ["half", "float"] {
            let out = root.join(format!("{compression}-{pixel_type}"));
            let answer = export(
                &data,
                json!({
                    "source": source.to_string_lossy(),
                    "output_dir": out.to_string_lossy(),
                    "compression": compression,
                    "pixel_type": pixel_type,
                    "channels": "rgb",
                    "first_frame": 0,
                    "frame_count": 1,
                }),
            );
            assert_eq!(answer["compression"], json!(compression));
            assert_eq!(answer["pixel_type"], json!(pixel_type));

            let path = Path::new(answer["files"][0].as_str().expect("a file path"));
            let probed = probe(&data, path);
            assert_eq!(
                probed["compression"],
                json!(compression),
                "{compression} records the compression it used"
            );
            // PXR24 trades two decimal places for a third of the bytes.
            let written = fs::metadata(path).expect("the file is statable").len();
            assert!(written > 0, "{compression} writes {pixel_type} bytes");
            assert_samples(
                &probed,
                &expected_samples(0, false),
                compression,
                pixel_type,
                &format!("{compression}/{pixel_type}"),
            );
        }
    }
}

#[test]
fn the_alpha_channel_set_is_recorded() {
    let scratch = Scratch::new("alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "channels": "rgba",
            "pixel_type": "float",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(answer["channels"], json!("rgba"));

    let path = Path::new(answer["files"][0].as_str().expect("a file path"));
    let probed = probe(&data, path);
    assert_eq!(
        channel_names(&probed),
        vec![
            "A".to_owned(),
            "B".to_owned(),
            "G".to_owned(),
            "R".to_owned()
        ],
        "the alpha channel joins the alphabetical channel list"
    );
    assert_samples(
        &probed,
        &expected_samples(0, true),
        "zip",
        "float",
        "the alpha export",
    );
}

#[test]
fn the_frame_range_selects_the_right_pictures() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A window into the middle of the source.
    let out = root.join("window");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "pixel_type": "float",
            "first_frame": 1,
            "frame_count": 2,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    let names = file_names(&answer);
    assert_eq!(names, vec!["source_0000.exr", "source_0001.exr"]);
    for (index, frame) in [1usize, 2].into_iter().enumerate() {
        let path = Path::new(answer["files"][index].as_str().expect("a file path"));
        let probed = probe(&data, path);
        assert_samples(
            &probed,
            &expected_samples(frame, false),
            "zip",
            "float",
            &format!("window frame {index}"),
        );
    }

    // A step skips pictures, and the source frame each file came from is
    // reported against the file it produced.
    let out = root.join("step");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "pixel_type": "float",
            "frame_step": 2,
        }),
    );
    assert_eq!(answer["frames"], json!(2), "a step of two over three frames");
    let names = file_names(&answer);
    assert_eq!(names, vec!["source_0000.exr", "source_0001.exr"]);
    for (index, frame) in [0usize, 2].into_iter().enumerate() {
        let path = Path::new(answer["files"][index].as_str().expect("a file path"));
        let probed = probe(&data, path);
        assert_samples(
            &probed,
            &expected_samples(frame, false),
            "zip",
            "float",
            &format!("stepped frame {index}"),
        );
    }
}

#[test]
fn the_name_pattern_controls_the_output() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "pixel_type": "float",
            "name_pattern": "shot.{source_frame}.exr",
            "frame_digits": 2,
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(file_names(&answer), vec!["shot.00.exr"]);

    // A pattern that cannot produce a legal filename is refused before any
    // directory is created.
    let refused = root.join("refused");
    let error = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": refused.to_string_lossy(),
                "name_pattern": "bad/name",
                "first_frame": 0,
                "frame_count": 1,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("name_pattern"),
        "the refusal names the pattern: {error}"
    );
    assert!(!refused.exists(), "the refused export wrote no folder");

    // A first frame past the end of the source is refused.
    let error = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join("past").to_string_lossy(),
                "first_frame": 9,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("first_frame"), "the refusal names the range: {error}");
}

/// Append one PNG chunk.
fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    let mut body = Vec::with_capacity(4 + data.len());
    body.extend_from_slice(&(data.len() as u32).to_be_bytes());
    body.extend_from_slice(kind);
    body.extend_from_slice(data);
    let checksum = crc32(&body[4..]);
    out.extend_from_slice(&body);
    out.extend_from_slice(&checksum.to_be_bytes());
}

/// The CRC-32 a PNG chunk carries.
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (index, slot) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = if value & 1 != 0 { 0xEDB8_8320 ^ (value >> 1) } else { value >> 1 };
        }
        *slot = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for byte in data {
        crc = table[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

/// A real 24-bit PNG of the given 8-bit pixels, stored in uncompressed deflate
/// blocks so the fixture carries no codec of its own.
fn make_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width as usize * height as usize * 3);
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * width as usize * 3..(y + 1) * width as usize * 3]);
    }
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &stored_deflate(&raw));
    png_chunk(&mut png, b"IEND", &[]);
    png
}

/// A zlib stream of stored (uncompressed) deflate blocks over `raw`.
fn stored_deflate(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut offset = 0usize;
    loop {
        let take = (raw.len() - offset).min(0xFFFF);
        let last = offset + take == raw.len();
        out.push(u8::from(last));
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.extend_from_slice(&(!(take as u16)).to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
        if last {
            break;
        }
    }
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for byte in raw {
        s1 = (s1 + u32::from(*byte)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    out
}

/// The 8-bit red, green and blue of one fixture pixel, in the order a PNG
/// carries them.
fn fixture_rgb(frame: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 3);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for value in [fixture_r(x), fixture_g(y), fixture_b(frame)] {
                rgb.push(((u32::from(value) * 255) / 65_535) as u8);
            }
        }
    }
    rgb
}

#[test]
fn a_folder_of_stills_exports() {
    let scratch = Scratch::new("folder");
    let root = scratch.path();
    let data = scratch.data();
    let folder = root.join("stills");
    fs::create_dir_all(&folder).expect("the still folder is created");
    for frame in 0..FRAMES {
        let path = folder.join(format!("frame_{frame:04}.png"));
        fs::write(&path, make_png(WIDTH, HEIGHT, &fixture_rgb(frame)))
            .unwrap_or_else(|e| panic!("the still {} is written: {e}", path.display()));
    }

    let out = root.join("out");
    let answer = export(
        &data,
        json!({
            "source": folder.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "pixel_type": "float",
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(file_names(&answer).len(), FRAMES, "one OpenEXR per still");
    for frame in 0..FRAMES {
        let path = Path::new(answer["files"][frame].as_str().expect("a file path"));
        let probed = probe(&data, path);
        assert_eq!(probed["width"], json!(WIDTH));
        assert_eq!(probed["height"], json!(HEIGHT));
        // A PNG still carries 8-bit samples, so the picture is proved to
        // survive to within half of one 8-bit step.
        let samples = probed["samples"]
            .as_array()
            .expect("the probe carries samples");
        assert_eq!(
            samples.len(),
            WIDTH as usize * HEIGHT as usize * 3,
            "the still carries every sample"
        );
        for (index, sample) in samples.iter().enumerate() {
            let expected = expected_samples(frame, false)[index];
            let got = sample.as_f64().expect("the sample is a number");
            assert!(
                (got - expected).abs() <= 0.004,
                "folder frame {frame} sample {index} survives the trip ({got} against {expected})"
            );
        }
    }
}

#[test]
fn the_settings_registry_drives_the_export() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The saved settings supply the compression and the pixel type when the
    // request leaves them out.
    let answer = cli_ok(&data, &["--settings-set", "openexr_sequence_export.compression=rle"]);
    assert_eq!(answer["key"], json!("openexr_sequence_export.compression"));
    cli_ok(
        &data,
        &["--settings-set", "openexr_sequence_export.pixel_type=half"],
    );
    cli_ok(
        &data,
        &["--settings-set", "openexr_sequence_export.channels=rgb"],
    );

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("saved").to_string_lossy(),
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(result["compression"], json!("rle"), "the saved compression drives the export");
    assert_eq!(result["pixel_type"], json!("half"), "the saved pixel type drives the export");
    assert!(
        Path::new(result["files"][0].as_str().expect("a path")).exists(),
        "the settings-driven export wrote its file"
    );

    // An explicit request outranks the saved settings.
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("override").to_string_lossy(),
            "compression": "none",
            "pixel_type": "float",
            "channels": "rgb",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(result["compression"], json!("none"), "the request outranks the saved compression");
    assert_eq!(result["pixel_type"], json!("float"), "the request outranks the saved pixel type");
}

#[test]
fn a_bad_request_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    // A request with no source names nothing to export.
    let error = cli_fails(
        &data,
        &["--openexr-sequence-export", &json!({ "output_dir": out.to_string_lossy() }).to_string()],
    );
    assert!(error.contains("source"), "the refusal names the missing source: {error}");
    assert!(!out.exists(), "the refused export wrote no folder");

    // An action the operation does not carry is refused.
    let error = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "action": "render",
                "source": source.to_string_lossy(),
                "output_dir": out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("action"),
        "the refusal names the rejected action: {error}"
    );

    // A probe of something that is not an OpenEXR file is refused.
    let plain = root.join("plain.txt");
    fs::write(&plain, b"not an openexr file at all").expect("the plain file is written");
    let error = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({ "action": "probe", "source": plain.to_string_lossy() }).to_string(),
        ],
    );
    assert!(
        !error.is_empty(),
        "the probe of a plain file is refused: {error}"
    );
}

// ---------------------------------------------------------------------------
// The timeline.
// ---------------------------------------------------------------------------

#[test]
fn timeline_export_with_reel_sources_works_across_cli_and_rpc() {
    let scratch = Scratch::new("timeline");
    let root = scratch.path();
    let data = scratch.data();

    let reel_a = root.join("reel_a.mov");
    let reel_b = root.join("reel_b.mov");
    write_uncompressed_rgba(&reel_a, &[fixture_picture(0), fixture_picture(0)]);
    write_uncompressed_rgba(&reel_b, &[fixture_picture(2), fixture_picture(2)]);

    let edl_text = "\
TITLE: OPENEXR REELS
FCM: NON-DROP FRAME
001  REELA    V     C        01:00:00:00 01:00:00:01 00:00:00:00 00:00:00:01
002  REELB    V     C        01:00:00:00 01:00:00:01 00:00:00:01 00:00:00:02
";
    let edl_path = root.join("edit.edl");
    fs::write(&edl_path, edl_text).expect("the edit decision list is written");

    // A text_file with an object of reel sources.
    let answer = export(
        &data,
        json!({
            "text_file": edl_path.to_string_lossy(),
            "sources": {
                "REELA": reel_a.to_string_lossy(),
                "REELB": reel_b.to_string_lossy(),
            },
            "fps": FPS,
            "denominator": 1,
            "output_dir": root.join("object").to_string_lossy(),
            "pixel_type": "float",
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    let files = answer["files"].as_array().expect("the answer names its files");
    for (index, frame) in [0usize, 2].into_iter().enumerate() {
        let path = Path::new(files[index].as_str().expect("a file path"));
        let probed = probe(&data, path);
        assert_samples(
            &probed,
            &expected_samples(frame, false),
            "zip",
            "float",
            &format!("timeline frame {index}"),
        );
    }

    // Inline text with an array of reel rows.
    let answer = export(
        &data,
        json!({
            "text": edl_text,
            "sources": [
                {"reel": "REELA", "path": reel_a.to_string_lossy()},
                {"reel": "REELB", "path": reel_b.to_string_lossy()},
            ],
            "fps": FPS,
            "denominator": 1,
            "output_dir": root.join("array").to_string_lossy(),
            "pixel_type": "float",
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    let files = answer["files"].as_array().expect("the answer names its files");
    let path = Path::new(files[1].as_str().expect("a file path"));
    let probed = probe(&data, path);
    assert_samples(
        &probed,
        &expected_samples(2, false),
        "zip",
        "float",
        "timeline array frame 1",
    );

    // A reel the timeline cuts but the request never supplies is refused.
    let error = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "text": edl_text,
                "sources": { "REELA": reel_a.to_string_lossy() },
                "fps": FPS,
                "output_dir": root.join("missing").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("REELB"), "the refusal names the missing reel: {error}");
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
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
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
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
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
        Server { port, key: key.trim().to_string(), child }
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
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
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
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }

    /// The JSON an answer's content carries.
    fn answer_text(&self, answer: &Value) -> Value {
        let text = answer["content"]
            .as_array()
            .expect("the answer carries content")
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>();
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_exports_an_openexr_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    let server = Server::start(&data);

    // The operation is published with its runtime-configurable fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("openexr_sequence_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output_dir",
        "compression",
        "pixel_type",
        "channels",
        "name_pattern",
        "frame_digits",
        "first_frame",
        "frame_count",
        "frame_step",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert!(
        properties["sources"].get("type").is_some(),
        "the reel sources are published as a structured field"
    );

    let answer = server.call(
        "openexr_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "compression": "zips",
            "pixel_type": "float",
            "channels": "rgb",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    let result = server.answer_text(&answer);
    assert_eq!(result["action"], json!("export"));
    assert_eq!(result["frames"], json!(1));
    assert_eq!(result["compression"], json!("zips"));
    let written = Path::new(result["files"][0].as_str().expect("a file path"));
    assert!(written.exists(), "the served export wrote its OpenEXR file");

    // The served file reads back sample for sample.
    let probed = server.call(
        "openexr_sequence_export",
        json!({ "action": "probe", "source": written.to_string_lossy() }),
    );
    let result = server.answer_text(&probed);
    assert_eq!(result["action"], json!("probe"));
    assert_samples(
        &result,
        &expected_samples(0, false),
        "zips",
        "float",
        "the served export",
    );
}

// ---------------------------------------------------------------------------
// Regression tests for RGBA alpha preservation, frame_step validation, and
// default precision preservation on real media.
// ---------------------------------------------------------------------------

/// A real 32-bit RGBA PNG (8 bits per channel, colour type 6).
fn make_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), width as usize * height as usize * 4);
    let mut raw = Vec::with_capacity((width as usize * 4 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * width as usize * 4..(y + 1) * width as usize * 4]);
    }
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &stored_deflate(&raw));
    png_chunk(&mut png, b"IEND", &[]);
    png
}

/// A real 64-bit RGBA PNG (16 bits per channel, colour type 6).
fn make_rgba16_png(width: u32, height: u32, rgba: &[u16]) -> Vec<u8> {
    assert_eq!(rgba.len(), width as usize * height as usize * 4);
    let mut raw = Vec::with_capacity((width as usize * 8 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        for &sample in &rgba[y * width as usize * 4..(y + 1) * width as usize * 4] {
            raw.extend_from_slice(&sample.to_be_bytes());
        }
    }
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[16, 6, 0, 0, 0]);
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &stored_deflate(&raw));
    png_chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn rgba_still_alpha_is_preserved_end_to_end() {
    let scratch = Scratch::new("rgba-alpha");
    let root = scratch.path();
    let data = scratch.data();

    // Two-pixel 8-bit RGBA PNG with source alpha 0 and 128/255.
    let folder8 = root.join("stills8");
    fs::create_dir_all(&folder8).expect("stills8 folder created");
    let png8_path = folder8.join("frame_0000.png");
    let rgba8 = [
        255u8, 0, 0, 0, // pixel 0: red, alpha = 0
        0, 255, 64, 128, // pixel 1: green/blue, alpha = 128/255
    ];
    fs::write(&png8_path, make_rgba8_png(2, 1, &rgba8)).expect("8-bit RGBA PNG written");

    // Export the folder with channels=rgba.
    let out_folder = root.join("out-folder8");
    let answer = export(
        &data,
        json!({
            "source": folder8.to_string_lossy(),
            "output_dir": out_folder.to_string_lossy(),
            "channels": "rgba",
        }),
    );
    assert_eq!(answer["channels"], json!("rgba"));
    assert_eq!(answer["pixel_type"], json!("float"));
    let probed = probe(&data, Path::new(answer["files"][0].as_str().unwrap()));
    assert_eq!(
        channel_names(&probed),
        vec!["A".to_owned(), "B".to_owned(), "G".to_owned(), "R".to_owned()]
    );
    let samples: Vec<f64> = probed["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(samples.len(), 8);
    assert!(samples[0].abs() < 1e-6, "pixel 0 alpha must be 0.0, got {}", samples[0]);
    assert!(
        (samples[4] - 128.0 / 255.0).abs() < 1e-6,
        "pixel 1 alpha must be 128/255, got {}",
        samples[4]
    );
    assert!((samples[3] - 1.0).abs() < 1e-6, "pixel 0 red must be 1.0");
    assert!((samples[6] - 1.0).abs() < 1e-6, "pixel 1 green must be 1.0");
    assert!((samples[5] - 64.0 / 255.0).abs() < 1e-6, "pixel 1 blue must be 64/255");

    // Export a single RGBA PNG file directly as source.
    let out_single = root.join("out-single8");
    let answer_single = export(
        &data,
        json!({
            "source": png8_path.to_string_lossy(),
            "output_dir": out_single.to_string_lossy(),
            "channels": "rgba",
        }),
    );
    let probed_single = probe(&data, Path::new(answer_single["files"][0].as_str().unwrap()));
    let single_samples = probed_single["samples"].as_array().unwrap();
    assert!(single_samples[0].as_f64().unwrap().abs() < 1e-6);
    assert!((single_samples[4].as_f64().unwrap() - 128.0 / 255.0).abs() < 1e-6);

    // 16-bit RGBA PNG preserves exact 16-bit alpha values (0 and 32768/65535).
    let folder16 = root.join("stills16");
    fs::create_dir_all(&folder16).expect("stills16 folder created");
    let png16_path = folder16.join("frame_0000.png");
    let rgba16 = [
        32768u16, 1000, 2000, 0, // pixel 0: alpha = 0
        1000, 32768, 65535, 32768, // pixel 1: alpha = 32768/65535
    ];
    fs::write(&png16_path, make_rgba16_png(2, 1, &rgba16)).expect("16-bit RGBA PNG written");
    let out16 = root.join("out-folder16");
    let answer16 = export(
        &data,
        json!({
            "source": folder16.to_string_lossy(),
            "output_dir": out16.to_string_lossy(),
            "channels": "rgba",
        }),
    );
    let probed16 = probe(&data, Path::new(answer16["files"][0].as_str().unwrap()));
    let s16: Vec<f64> = probed16["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(s16[0].abs() < 1e-7, "16-bit pixel 0 alpha must be 0, got {}", s16[0]);
    assert!(
        (s16[4] - 32768.0 / 65535.0).abs() < 1e-7,
        "16-bit pixel 1 alpha must be 32768/65535, got {}",
        s16[4]
    );
    assert!(
        (s16[3] - 32768.0 / 65535.0).abs() < 1e-7,
        "16-bit pixel 0 red must preserve 32768/65535, got {}",
        s16[3]
    );
}

#[test]
fn invalid_frame_step_is_rejected_across_cli_and_rpc() {
    let scratch = Scratch::new("bad-step");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // CLI rejects frame_step=0 without creating the output directory.
    let out_zero = root.join("step-zero");
    let err_zero = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": out_zero.to_string_lossy(),
                "frame_step": 0,
            })
            .to_string(),
        ],
    );
    assert!(
        err_zero.contains("frame_step"),
        "frame_step=0 refusal must name frame_step: {err_zero}"
    );
    assert!(!out_zero.exists(), "frame_step=0 must not create output directory");

    // CLI rejects negative frame_step without creating the output directory.
    let out_neg = root.join("step-neg");
    let err_neg = cli_fails(
        &data,
        &[
            "--openexr-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": out_neg.to_string_lossy(),
                "frame_step": -1,
            })
            .to_string(),
        ],
    );
    assert!(
        err_neg.contains("frame_step"),
        "negative frame_step refusal must name frame_step: {err_neg}"
    );
    assert!(!out_neg.exists(), "negative frame_step must not create output directory");

    // Served RPC rejects frame_step=0 as a scoped error without affecting subsequent calls.
    let server = Server::start(&data);
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("openexr_sequence_export"))
        .expect("openexr_sequence_export is published");
    assert_eq!(
        tool["inputSchema"]["properties"]["frame_step"]["minimum"],
        json!(1),
        "MCP schema must advertise frame_step minimum of 1"
    );

    let out_rpc_bad = root.join("rpc-step-zero");
    let bad = server.call(
        "openexr_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_rpc_bad.to_string_lossy(),
            "frame_step": 0,
        }),
    );
    assert_eq!(bad["isError"], json!(true), "RPC frame_step=0 must return isError=true: {bad}");
    assert!(!out_rpc_bad.exists(), "RPC frame_step=0 must not create output directory");

    // Unrelated operation continues working after the scoped failure.
    let settings = server.call(
        "settings_get",
        json!({ "key": "openexr_sequence_export.pixel_type" }),
    );
    assert_ne!(settings["isError"], json!(true), "settings_get must succeed after scoped failure");
    let settings_body = server.answer_text(&settings);
    assert_eq!(settings_body["value"], json!("float"));
}

#[test]
fn default_storage_preserves_16_bit_source_precision_and_keeps_explicit_half() {
    let scratch = Scratch::new("default-precision");
    let root = scratch.path();
    let data = scratch.data();

    // 16-bit movie with sample 32768/65535 on every blue sample of frame 0.
    let source = root.join("source16.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Default export omits pixel_type and must preserve 16-bit source precision.
    let out_default = root.join("default-out");
    let answer_default = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_default.to_string_lossy(),
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(
        answer_default["pixel_type"],
        json!("float"),
        "default pixel_type must preserve source precision"
    );
    let probed_default = probe(&data, Path::new(answer_default["files"][0].as_str().unwrap()));
    for ch in probed_default["channels"].as_array().unwrap() {
        assert_eq!(ch["pixel_type"], json!("float"));
    }
    let expected_midpoint = 32768.0f64 / 65535.0f64;
    let got_midpoint = probed_default["samples"][0].as_f64().unwrap();
    assert!(
        (got_midpoint - expected_midpoint).abs() < 1e-7,
        "default export must preserve 32768/65535 without half quantization: got {got_midpoint}, want {expected_midpoint}"
    );
    assert!(
        (got_midpoint - 0.5).abs() > 1e-6,
        "default export must not collapse 32768/65535 to 0.5"
    );

    // Explicit half option remains available and writes IEEE 754 half samples.
    let out_half = root.join("half-out");
    let answer_half = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_half.to_string_lossy(),
            "pixel_type": "half",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(answer_half["pixel_type"], json!("half"));
    let probed_half = probe(&data, Path::new(answer_half["files"][0].as_str().unwrap()));
    for ch in probed_half["channels"].as_array().unwrap() {
        assert_eq!(ch["pixel_type"], json!("half"));
    }
    assert_eq!(
        probed_half["samples"][0].as_f64().unwrap(),
        0.5,
        "explicit half option still quantizes 32768/65535 to 0.5"
    );
}