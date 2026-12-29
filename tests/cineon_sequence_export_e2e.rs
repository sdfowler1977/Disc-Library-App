//! End-to-end Cineon image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line, the settings
//! registry and the served RPC surface, and every Cineon file is read back with
//! the product's own probe, so the picture is proved to survive the trip — its
//! samples, its bit depth, its orientation, its frame range and its naming —
//! rather than merely reported.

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
            .join("cineon-sequence-export-scratch")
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
/// a Cineon sample measures the Cineon encoder and nothing else.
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

/// The code value a full-range sample becomes under a linear transfer, the
/// same mapping the Cineon writer applies.
fn linear_code(sample: u16, bit_depth: u8) -> u32 {
    let highest = ((1u32 << bit_depth) - 1) as f64;
    let exposure = f64::from(sample) / 65_535.0;
    (exposure * highest).clamp(0.0, highest).round() as u32
}

/// The code values a linear export of one frame carries, pixel by pixel and
/// channel by channel, in the picture's own orientation.
fn expected_samples(frame: usize, bit_depth: u8) -> Vec<u32> {
    let mut samples = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 3);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..3 {
                let sample = match channel {
                    0 => fixture_r(x),
                    1 => fixture_g(y),
                    _ => fixture_b(frame),
                };
                samples.push(linear_code(sample, bit_depth));
            }
        }
    }
    samples
}

/// Assert a probe's samples match the expected code values, naming the first
/// that disagrees.
fn assert_samples(probe: &Value, expected: &[u32], label: &str) {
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
            .as_u64()
            .unwrap_or_else(|| panic!("{label}: sample {index} is a number"));
        assert_eq!(
            got as u32, *want,
            "{label}: sample {index} survives the trip"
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

/// Run an export through the command line.
fn export(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--cineon-sequence-export", &request.to_string()])
}

/// Read one Cineon file back through the command line.
fn probe(data: &Path, source: &Path) -> Value {
    cli_ok(
        data,
        &[
            "--cineon-sequence-export",
            &json!({ "action": "probe", "source": source.to_string_lossy() }).to_string(),
        ],
    )
}

/// The file names an export answer reports, in order.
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

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn a_cineon_sequence_round_trips_sample_for_sample() {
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
            "bit_depth": "16",
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(answer["operation"], json!("cineon_sequence_export"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["encoding"], json!("linear"));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    let names = file_names(&answer);
    assert_eq!(names.len(), 1, "the export writes one file");
    let cin = Path::new(answer["files"][0].as_str().expect("a file path"));
    assert!(cin.exists(), "the export wrote its Cineon file");

    let probed = probe(&data, cin);
    assert_eq!(probed["operation"], json!("cineon_sequence_export"));
    assert_eq!(probed["action"], json!("probe"));
    assert_eq!(probed["version"], json!("V4.5"));
    assert_eq!(probed["width"], json!(WIDTH));
    assert_eq!(probed["height"], json!(HEIGHT));
    assert_eq!(probed["stored_width"], json!(WIDTH));
    assert_eq!(probed["stored_height"], json!(HEIGHT));
    assert_eq!(probed["bit_depth"], json!(16));
    assert_eq!(probed["orientation"], json!(0));
    assert_eq!(probed["file_size"], json!(fs::metadata(cin).unwrap().len()));

    // A 16 bit linear picture keeps every sample exactly.
    assert_samples(
        &probed,
        &expected_samples(0, 16),
        "the 16 bit linear export",
    );

    // The blue channel is constant across the frame, and it names the frame.
    let blue = &probed["channels"][2];
    assert_eq!(blue["name"], json!("Blue"));
    assert_eq!(blue["minimum"], json!(fixture_b(0)));
    assert_eq!(blue["maximum"], json!(fixture_b(0)));

    // The three image elements carry the Rec. 709 descriptors.
    let elements = probed["elements"]
        .as_array()
        .expect("the probe lists elements");
    assert_eq!(elements.len(), 3);
    for (element, descriptor) in elements.iter().zip([4u64, 5, 6]) {
        assert_eq!(element["descriptor"], json!(descriptor));
        assert_eq!(element["bit_depth"], json!(16));
        assert_eq!(element["pixels_per_line"], json!(WIDTH));
        assert_eq!(element["lines_per_element"], json!(HEIGHT));
    }
}

#[test]
fn every_bit_depth_exports_and_reads_back() {
    let scratch = Scratch::new("bit-depths");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for bit_depth in [8u8, 10, 12, 16] {
        let out = root.join(format!("out-{bit_depth}"));
        let answer = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output_dir": out.to_string_lossy(),
                "bit_depth": bit_depth.to_string(),
                "encoding": "linear",
                "first_frame": 0,
                "frame_count": 1,
            }),
        );
        assert_eq!(answer["bit_depth"], json!(bit_depth));
        let cin = Path::new(answer["files"][0].as_str().expect("a file path"));
        assert!(cin.exists(), "the {bit_depth} bit export wrote its file");

        let probed = probe(&data, cin);
        assert_eq!(
            probed["bit_depth"],
            json!(bit_depth),
            "the {bit_depth} bit file reports its depth"
        );
        // The linear transfer keeps the exact code value at every depth, so
        // the tight packing and the word packing are both proved sample by
        // sample.
        assert_samples(
            &probed,
            &expected_samples(0, bit_depth),
            &format!("the {bit_depth} bit linear export"),
        );
        // No code ever climbs past the depth's ceiling.
        let highest = (1u32 << bit_depth) - 1;
        for channel in probed["channels"].as_array().expect("channels") {
            assert!(
                channel["maximum"].as_u64().expect("a maximum") <= u64::from(highest),
                "the {bit_depth} bit export stays within its ceiling"
            );
        }
    }
}

#[test]
fn orientation_is_recorded_and_recovered() {
    let scratch = Scratch::new("orientation");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The baseline: orientation zero stores the picture as it stands.
    let base = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("base").to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
            "orientation": "left_to_right_top_to_bottom",
        }),
    );
    let base_probe = probe(&data, Path::new(base["files"][0].as_str().expect("a path")));
    assert_eq!(base_probe["stored_width"], json!(WIDTH));
    assert_eq!(base_probe["stored_height"], json!(HEIGHT));
    assert_eq!(base_probe["orientation"], json!(0));
    let base_samples = base_probe["samples"].as_array().expect("samples").clone();

    // Every orientation recovers the same original picture, and the transposed
    // ones store it rotated.
    for (name, code, stored_w, stored_h) in [
        ("left_to_right_bottom_to_top", 1, WIDTH, HEIGHT),
        ("right_to_left_top_to_bottom", 2, WIDTH, HEIGHT),
        ("top_to_bottom_left_to_right", 4, HEIGHT, WIDTH),
        ("top_to_bottom_right_to_left", 5, HEIGHT, WIDTH),
        ("bottom_to_top_left_to_right", 6, HEIGHT, WIDTH),
        ("bottom_to_top_right_to_left", 7, HEIGHT, WIDTH),
    ] {
        let answer = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join(format!("orientation-{code}")).to_string_lossy(),
                "bit_depth": "16",
                "encoding": "linear",
                "first_frame": 0,
                "frame_count": 1,
                "orientation": name,
            }),
        );
        let probed = probe(
            &data,
            Path::new(answer["files"][0].as_str().expect("a path")),
        );
        assert_eq!(
            probed["orientation"],
            json!(code),
            "{name} records its code"
        );
        assert_eq!(
            probed["stored_width"],
            json!(stored_w),
            "{name} stores the width it promises"
        );
        assert_eq!(
            probed["stored_height"],
            json!(stored_h),
            "{name} stores the height it promises"
        );
        // The probe undoes the orientation, so the picture it reports is the
        // original at its original size.
        assert_eq!(probed["width"], json!(WIDTH), "{name} recovers the width");
        assert_eq!(
            probed["height"],
            json!(HEIGHT),
            "{name} recovers the height"
        );
        let samples = probed["samples"].as_array().expect("samples");
        assert_eq!(
            samples.len(),
            base_samples.len(),
            "{name} recovers every sample"
        );
        for (index, (sample, want)) in samples.iter().zip(base_samples.iter()).enumerate() {
            assert_eq!(sample, want, "{name} recovers sample {index}");
        }
    }
}

#[test]
fn the_frame_range_selects_the_right_pictures() {
    let scratch = Scratch::new("frame-range");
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
            "bit_depth": "16",
            "encoding": "linear",
            "first_frame": 1,
            "frame_count": 2,
            "frame_step": 1,
            "name_pattern": "{source_frame}.cin",
            "frame_digits": 3,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    let names = file_names(&answer);
    assert!(
        names.contains(&"001.cin".to_string()),
        "the range writes frame 1: {names:?}"
    );
    assert!(
        names.contains(&"002.cin".to_string()),
        "the range writes frame 2: {names:?}"
    );
    assert!(
        !names.contains(&"000.cin".to_string()),
        "the range skips frame 0: {names:?}"
    );

    // Each file carries its own frame position and its own blue channel, so
    // the range really did select those two source frames.
    for (name, frame) in [("001.cin", 1usize), ("002.cin", 2)] {
        let probed = probe(&data, &out.join(name));
        assert_eq!(
            probed["frame_position"],
            json!(frame),
            "{name} names its frame"
        );
        assert_eq!(
            probed["channels"][2]["minimum"],
            json!(fixture_b(frame)),
            "{name} carries frame {frame}'s blue"
        );
        assert_eq!(
            probed["channels"][2]["maximum"],
            json!(fixture_b(frame)),
            "{name} carries frame {frame}'s blue"
        );
    }
}

#[test]
fn the_name_pattern_controls_the_output() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("gradient-sequence.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
            "name_pattern": "{name}-frame-{frame}.cin",
            "frame_digits": 4,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    let names = file_names(&answer);
    assert_eq!(
        names,
        vec![
            "gradient-sequence-frame-0000.cin",
            "gradient-sequence-frame-0001.cin",
            "gradient-sequence-frame-0002.cin",
        ],
        "the pattern names every file"
    );
    for name in &names {
        assert!(out.join(name).exists(), "{name} was written");
    }
}

#[test]
fn log_encoding_records_the_reference_mapping() {
    let scratch = Scratch::new("log");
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
            "bit_depth": "10",
            "encoding": "log",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(answer["encoding"], json!("log"));
    let probed = probe(
        &data,
        Path::new(answer["files"][0].as_str().expect("a path")),
    );
    assert_eq!(probed["bit_depth"], json!(10));

    // The default Kodak reference mapping is recorded: code 685 at log
    // exposure 0.0 and code 940 at log exposure 2.045.
    let elements = probed["elements"].as_array().expect("elements");
    assert_eq!(elements.len(), 3);
    for ((element, descriptor), name) in elements
        .iter()
        .zip([4u8, 5, 6])
        .zip(["Red", "Green", "Blue"])
    {
        assert_eq!(element["descriptor"], json!(descriptor));
        assert_eq!(element["name"], json!(name));
        let low_data = element["low_data"].as_f64().expect("low data");
        let low_quantity = element["low_quantity"].as_f64().expect("low quantity");
        let high_data = element["high_data"].as_f64().expect("high data");
        let high_quantity = element["high_quantity"].as_f64().expect("high quantity");
        assert!((low_data - 685.0).abs() < 0.5, "the low code is {low_data}");
        assert!(
            low_quantity.abs() < 0.001,
            "the low quantity is {low_quantity}"
        );
        assert!(
            (high_data - 940.0).abs() < 0.5,
            "the high code is {high_data}"
        );
        assert!(
            (high_quantity - 2.045).abs() < 0.001,
            "the high quantity is {high_quantity}"
        );
    }

    // The picture still reads back, and a brighter sample carries a higher code
    // than a darker one.
    assert!(probed["samples"].as_array().expect("samples").len() == (WIDTH * HEIGHT * 3) as usize);
    let red_min = probed["channels"][0]["minimum"]
        .as_u64()
        .expect("a minimum");
    let red_max = probed["channels"][0]["maximum"]
        .as_u64()
        .expect("a maximum");
    assert!(red_max > red_min, "the log ramp keeps its order");
}

#[test]
fn the_settings_registry_drives_the_export() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The saved setting supplies the bit depth when the request leaves it out.
    let answer = cli_ok(
        &data,
        &["--settings-set", "cineon_sequence_export.bit_depth=12"],
    );
    assert_eq!(answer["key"], json!("cineon_sequence_export.bit_depth"));

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("saved").to_string_lossy(),
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(
        result["bit_depth"],
        json!(12),
        "the saved depth drives the export"
    );
    assert!(
        Path::new(result["files"][0].as_str().expect("a path")).exists(),
        "the settings-driven export wrote its file"
    );

    // An explicit request outranks the saved setting.
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("override").to_string_lossy(),
            "bit_depth": "8",
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    assert_eq!(
        result["bit_depth"],
        json!(8),
        "the request outranks the saved depth"
    );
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
        &[
            "--cineon-sequence-export",
            &json!({ "output_dir": out.to_string_lossy() }).to_string(),
        ],
    );
    assert!(
        error.contains("source"),
        "the refusal names the missing source: {error}"
    );
    assert!(!out.exists(), "the refused export wrote no folder");

    // An action the operation does not carry is refused.
    let error = cli_fails(
        &data,
        &[
            "--cineon-sequence-export",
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

    // A probe of something that is not a Cineon file is refused.
    let plain = root.join("plain.txt");
    fs::write(&plain, b"not a cineon file at all").expect("the plain file is written");
    let error = cli_fails(
        &data,
        &[
            "--cineon-sequence-export",
            &json!({ "action": "probe", "source": plain.to_string_lossy() }).to_string(),
        ],
    );
    assert!(
        error.contains("Cineon") || error.contains("cineon"),
        "the refusal names the format: {error}"
    );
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
fn the_served_surface_exports_a_cineon_sequence() {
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
        .find(|tool| tool["name"] == json!("cineon_sequence_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output_dir",
        "bit_depth",
        "orientation",
        "encoding",
        "name_pattern",
        "first_frame",
        "frame_count",
        "frame_step",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }

    let answer = server.call(
        "cineon_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["action"], json!("export"));
    assert_eq!(result["frames"], json!(1));
    assert_eq!(result["bit_depth"], json!(16));
    let cin = Path::new(result["files"][0].as_str().expect("a file path"));
    assert!(cin.exists(), "the served export wrote its Cineon file");

    // The served file reads back sample for sample.
    let probed = server.call(
        "cineon_sequence_export",
        json!({ "action": "probe", "source": cin.to_string_lossy() }),
    );
    let text = probed["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["action"], json!("probe"));
    assert_samples(&result, &expected_samples(0, 16), "the served export");
}

// ---------------------------------------------------------------------------
// Regression tests for the five audit defects.
// ---------------------------------------------------------------------------

/// Build an independent standard big-endian Kodak Cineon V4.5 file.
fn build_standard_be_cineon(
    width: u32,
    height: u32,
    bit_depth: u8,
    orientation: u8,
    packing: u8,
    body: &[u8],
) -> Vec<u8> {
    let mut buf = vec![0u8; 2048 + body.len()];
    let put_u32 = |b: &mut [u8], at: usize, v: u32| {
        b[at..at + 4].copy_from_slice(&v.to_be_bytes());
    };
    let put_f32 = |b: &mut [u8], at: usize, v: f32| {
        b[at..at + 4].copy_from_slice(&v.to_be_bytes());
    };
    put_u32(&mut buf, 0, 0x802A_5FD7);
    put_u32(&mut buf, 4, 2048);
    put_u32(&mut buf, 8, 1024);
    put_u32(&mut buf, 12, 1024);
    put_u32(&mut buf, 16, 0);
    put_u32(&mut buf, 20, (2048 + body.len()) as u32);
    buf[24..32].copy_from_slice(b"V4.5\0\0\0\0");
    buf[192] = orientation;
    buf[193] = 3;
    let high = ((1u32 << bit_depth) - 1) as f32;
    for (i, desc) in [4u8, 5, 6].into_iter().enumerate() {
        let at = 196 + i * 28;
        buf[at] = 0;
        buf[at + 1] = desc;
        buf[at + 2] = bit_depth;
        put_u32(&mut buf, at + 4, width);
        put_u32(&mut buf, at + 8, height);
        put_f32(&mut buf, at + 12, 0.0);
        put_f32(&mut buf, at + 16, 0.0);
        put_f32(&mut buf, at + 20, high);
        put_f32(&mut buf, at + 24, 1.0);
    }
    buf[680] = 0;
    buf[681] = packing;
    buf[2048..].copy_from_slice(body);
    buf
}

#[test]
fn filename_collisions_are_refused_while_single_frame_fixed_name_succeeds() {
    let scratch = Scratch::new("collision");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Multi-frame export with a fixed filename must fail before writing anything.
    let multi_out = root.join("multi-out");
    let err = cli_fails(
        &data,
        &[
            "--cineon-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": multi_out.to_string_lossy(),
                "bit_depth": "16",
                "encoding": "linear",
                "name_pattern": "same.cin",
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("collision")
            || err.to_ascii_lowercase().contains("duplicate")
            || err.contains("same.cin"),
        "expected a filename collision error, got: {err}"
    );
    assert!(
        !multi_out.exists(),
        "collision refusal must not create the output directory"
    );

    // Single-frame export with a fixed filename must still succeed.
    let single_out = root.join("single-out");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": single_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
            "first_frame": 1,
            "frame_count": 1,
            "name_pattern": "same.cin",
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(file_names(&answer), vec!["same.cin"]);
    let probed = probe(&data, &single_out.join("same.cin"));
    assert_eq!(probed["frame_position"], json!(1));
    assert_samples(&probed, &expected_samples(1, 16), "single fixed filename");
}

#[test]
fn orientation_codes_match_kodak_v45_stored_bytes_and_external_files() {
    let scratch = Scratch::new("orientation-kodak");
    let root = scratch.path();
    let data = scratch.data();

    // 2x3 16-bit PPM with unique colour at every (x, y).
    let folder = root.join("ppm");
    fs::create_dir_all(&folder).unwrap();
    let logical: [[u16; 3]; 6] = [
        [60_000, 10_000, 10_000], // (0,0) top-left
        [10_000, 50_000, 10_000], // (1,0) top-right
        [10_000, 10_000, 40_000], // (0,1) mid-left
        [50_000, 50_000, 10_000], // (1,1) mid-right
        [10_000, 50_000, 50_000], // (0,2) bottom-left
        [50_000, 10_000, 50_000], // (1,2) bottom-right
    ];
    let mut ppm = b"P6\n2 3\n65535\n".to_vec();
    for px in &logical {
        for c in px {
            ppm.extend_from_slice(&c.to_be_bytes());
        }
    }
    fs::write(folder.join("frame_00.ppm"), &ppm).unwrap();

    // Verify writer stores standard Kodak 4.5 code AND exact stored pixel order.
    let cases: [(&str, u8, u32, u32, [u16; 3], [u16; 3]); 4] = [
        // code 1: left-to-right, bottom-to-top -> stored(0,0)=bottom-left, stored(1,0)=bottom-right
        (
            "left_to_right_bottom_to_top",
            1,
            2,
            3,
            logical[4],
            logical[5],
        ),
        // code 2: right-to-left, top-to-bottom -> stored(0,0)=top-right, stored(1,0)=top-left
        (
            "right_to_left_top_to_bottom",
            2,
            2,
            3,
            logical[1],
            logical[0],
        ),
        // code 5: top-to-bottom, right-to-left -> stored(0,0)=top-right, stored(1,0)=mid-right
        (
            "top_to_bottom_right_to_left",
            5,
            3,
            2,
            logical[1],
            logical[3],
        ),
        // code 6: bottom-to-top, left-to-right -> stored(0,0)=bottom-left, stored(1,0)=mid-left
        (
            "bottom_to_top_left_to_right",
            6,
            3,
            2,
            logical[4],
            logical[2],
        ),
    ];
    for (name, expected_code, want_sw, want_sh, want_p0, want_p1) in cases {
        let out = root.join(format!("out-{expected_code}"));
        let ans = export(
            &data,
            json!({
                "source": folder.to_string_lossy(),
                "output_dir": out.to_string_lossy(),
                "bit_depth": "16",
                "encoding": "linear",
                "orientation": name,
            }),
        );
        let cin_path = Path::new(ans["files"][0].as_str().unwrap());
        let raw = fs::read(cin_path).unwrap();
        assert_eq!(
            &raw[0..4],
            &0x802A_5FD7u32.to_be_bytes(),
            "{name}: header magic must be big-endian"
        );
        assert_eq!(
            raw[192], expected_code,
            "{name}: Kodak 4.5 orientation byte"
        );
        let sw = u32::from_be_bytes(raw[200..204].try_into().unwrap());
        let sh = u32::from_be_bytes(raw[204..208].try_into().unwrap());
        assert_eq!((sw, sh), (want_sw, want_sh), "{name}: stored dimensions");
        let got_p0 = [
            u16::from_be_bytes([raw[2048], raw[2049]]),
            u16::from_be_bytes([raw[2050], raw[2051]]),
            u16::from_be_bytes([raw[2052], raw[2053]]),
        ];
        let got_p1 = [
            u16::from_be_bytes([raw[2054], raw[2055]]),
            u16::from_be_bytes([raw[2056], raw[2057]]),
            u16::from_be_bytes([raw[2058], raw[2059]]),
        ];
        assert_eq!(got_p0, want_p0, "{name}: stored pixel 0 matches Kodak 4.5");
        assert_eq!(got_p1, want_p1, "{name}: stored pixel 1 matches Kodak 4.5");
    }

    // Independently constructed Kodak 4.5 code-1 (L->R, B->T) and code-2 (R->L, T->B) files
    // must decode back to the logical top-left pixel first.
    let expected_flat: Vec<u32> = logical
        .iter()
        .flat_map(|px| px.iter().map(|&c| u32::from(c)))
        .collect();
    for (code, want_name, stored_order) in [
        (
            1u8,
            "left_to_right_bottom_to_top",
            [
                logical[4], logical[5], logical[2], logical[3], logical[0], logical[1],
            ],
        ),
        (
            2u8,
            "right_to_left_top_to_bottom",
            [
                logical[1], logical[0], logical[3], logical[2], logical[5], logical[4],
            ],
        ),
    ] {
        let mut body = Vec::new();
        for px in &stored_order {
            for c in px {
                body.extend_from_slice(&c.to_be_bytes());
            }
        }
        let ext = root.join(format!("external-orient-{code}.cin"));
        fs::write(&ext, build_standard_be_cineon(2, 3, 16, code, 4, &body)).unwrap();
        let probed = probe(&data, &ext);
        assert_eq!(probed["orientation"], json!(code));
        assert_eq!(probed["orientation_name"], json!(want_name));
        assert_samples(&probed, &expected_flat, want_name);
    }
}

#[test]
fn cineon_writer_produces_standard_big_endian_packing_five_and_probe_decodes_it() {
    let scratch = Scratch::new("interop-pack5");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 10-bit linear export must write big-endian magic, packing=5, and standard
    // left-justified 32-bit RGB words ((r<<22)|(g<<12)|(b<<2)).
    let out10 = root.join("out10");
    let ans10 = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out10.to_string_lossy(),
            "bit_depth": "10",
            "encoding": "linear",
            "first_frame": 0,
            "frame_count": 1,
        }),
    );
    let cin10 = Path::new(ans10["files"][0].as_str().unwrap());
    let raw = fs::read(cin10).unwrap();
    assert_eq!(
        &raw[0..4],
        &0x802A_5FD7u32.to_be_bytes(),
        "10-bit Cineon magic must be big-endian"
    );
    assert_eq!(raw[681], 5, "10-bit Cineon header must declare packing 5");
    assert_eq!(
        raw.len(),
        2048 + (WIDTH as usize * HEIGHT as usize * 4),
        "10-bit packing-5 stores one 32-bit word per RGB pixel"
    );
    let first_word = u32::from_be_bytes(raw[2048..2052].try_into().unwrap());
    let exp_r = linear_code(fixture_r(0), 10);
    let exp_g = linear_code(fixture_g(0), 10);
    let exp_b = linear_code(fixture_b(0), 10);
    assert_eq!(
        first_word,
        (exp_r << 22) | (exp_g << 12) | (exp_b << 2),
        "first 10-bit packing-5 word matches Kodak 4.5 layout"
    );

    // Independently constructed standard 10-bit packing-5 Cineon file (2x2)
    // must decode to the exact 10-bit sample values via probe.
    let pixels_10: [[u32; 3]; 4] = [[683, 94, 94], [100, 512, 1023], [0, 333, 666], [1023, 0, 1]];
    let mut body = Vec::new();
    for [r, g, b] in pixels_10 {
        let word = ((r & 0x3FF) << 22) | ((g & 0x3FF) << 12) | ((b & 0x3FF) << 2);
        body.extend_from_slice(&word.to_be_bytes());
    }
    let ext = root.join("external-pack5.cin");
    fs::write(&ext, build_standard_be_cineon(2, 2, 10, 0, 5, &body)).unwrap();
    let probed = probe(&data, &ext);
    assert_eq!(probed["packing"], json!(5));
    let expected: Vec<u32> = pixels_10.into_iter().flatten().collect();
    assert_samples(&probed, &expected, "external 10-bit packing-5 probe");
}

#[test]
fn timeline_export_with_reel_sources_and_text_file_works_across_cli_rpc_and_settings() {
    let scratch = Scratch::new("timeline-reels");
    let root = scratch.path();
    let data = scratch.data();

    let reel_a = root.join("reel_a.mov");
    let reel_b = root.join("reel_b.mov");
    write_uncompressed_rgba(&reel_a, &[fixture_picture(0), fixture_picture(0)]);
    write_uncompressed_rgba(&reel_b, &[fixture_picture(2), fixture_picture(2)]);

    let edl_text = "\
TITLE: CINEON REELS
FCM: NON-DROP FRAME
001  REELA    V     C        01:00:00:00 01:00:00:01 00:00:00:00 00:00:00:01
002  REELB    V     C        01:00:00:00 01:00:00:01 00:00:00:01 00:00:00:02
";
    let edl_path = root.join("edit.edl");
    fs::write(&edl_path, edl_text).unwrap();

    // 1. CLI with text_file + sources object.
    let cli_out = root.join("cli-timeline");
    let ans = export(
        &data,
        json!({
            "text_file": edl_path.to_string_lossy(),
            "sources": {
                "REELA": reel_a.to_string_lossy(),
                "REELB": reel_b.to_string_lossy(),
            },
            "fps": FPS,
            "denominator": 1,
            "output_dir": cli_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
        }),
    );
    assert_eq!(ans["frames"], json!(2));
    let files = ans["files"].as_array().unwrap();
    let p0 = probe(&data, Path::new(files[0].as_str().unwrap()));
    let p1 = probe(&data, Path::new(files[1].as_str().unwrap()));
    assert_samples(&p0, &expected_samples(0, 16), "timeline frame 0 from REELA");
    assert_samples(&p1, &expected_samples(2, 16), "timeline frame 1 from REELB");

    // 2. CLI with inline text + sources array of {reel, path} rows.
    let arr_out = root.join("cli-timeline-array");
    let ans_arr = export(
        &data,
        json!({
            "text": edl_text,
            "sources": [
                {"reel": "REELA", "path": reel_a.to_string_lossy()},
                {"reel": "REELB", "path": reel_b.to_string_lossy()},
            ],
            "fps": FPS,
            "denominator": 1,
            "output_dir": arr_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
        }),
    );
    assert_eq!(ans_arr["frames"], json!(2));
    let p1_arr = probe(&data, Path::new(ans_arr["files"][1].as_str().unwrap()));
    assert_samples(&p1_arr, &expected_samples(2, 16), "timeline array frame 1");

    // 3. Settings-driven text_file + sources.
    let settings_data = root.join("settings-data");
    fs::create_dir_all(&settings_data).unwrap();
    cli_ok(
        &settings_data,
        &[
            "--settings-set",
            &format!("cineon_sequence_export.text_file={}", edl_path.display()),
        ],
    );
    let sources_json = json!({
        "REELA": reel_a.to_string_lossy(),
        "REELB": reel_b.to_string_lossy(),
    })
    .to_string();
    cli_ok(
        &settings_data,
        &[
            "--settings-set",
            &format!("cineon_sequence_export.sources={sources_json}"),
        ],
    );
    let set_out = root.join("settings-timeline");
    let ans_set = export(
        &settings_data,
        json!({
            "output_dir": set_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
        }),
    );
    assert_eq!(ans_set["frames"], json!(2));
    let p0_set = probe(
        &settings_data,
        Path::new(ans_set["files"][0].as_str().unwrap()),
    );
    assert_samples(
        &p0_set,
        &expected_samples(0, 16),
        "settings timeline frame 0",
    );

    // 4. Served RPC/MCP exposes sources and text_file, executes timeline export,
    // and keeps the server healthy after a scoped missing-reel failure.
    let rpc_data = root.join("rpc-data");
    fs::create_dir_all(&rpc_data).unwrap();
    let server = Server::start(&rpc_data);
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("cineon_sequence_export"))
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    assert!(
        props.get("sources").is_some(),
        "MCP schema publishes sources"
    );
    assert!(
        props.get("text_file").is_some(),
        "MCP schema publishes text_file"
    );

    let rpc_out = root.join("rpc-timeline");
    let rpc_ans = server.call(
        "cineon_sequence_export",
        json!({
            "text_file": edl_path.to_string_lossy(),
            "sources": {
                "REELA": reel_a.to_string_lossy(),
                "REELB": reel_b.to_string_lossy(),
            },
            "fps": FPS,
            "denominator": 1,
            "output_dir": rpc_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
        }),
    );
    assert_ne!(
        rpc_ans["isError"],
        json!(true),
        "RPC timeline succeeds: {rpc_ans}"
    );
    let rpc_text = rpc_ans["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["text"].as_str())
        .collect::<String>();
    let rpc_res: Value = serde_json::from_str(&rpc_text).unwrap();
    assert_eq!(rpc_res["frames"], json!(2));

    // Scoped failure: missing reel must fail without disabling server.
    let bad_out = root.join("rpc-missing-reel");
    let bad = server.call(
        "cineon_sequence_export",
        json!({
            "text_file": edl_path.to_string_lossy(),
            "sources": { "REELA": reel_a.to_string_lossy() },
            "output_dir": bad_out.to_string_lossy(),
        }),
    );
    assert_eq!(
        bad["isError"],
        json!(true),
        "missing reel is refused: {bad}"
    );
    assert!(
        !bad_out.exists(),
        "refused timeline creates no output directory"
    );
    let tools_after = server.tools_list();
    assert!(
        tools_after["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == json!("cineon_sequence_export")),
        "server remains healthy after scoped failure"
    );
}

#[test]
fn out_of_range_first_frame_is_refused_and_memory_budget_governs_streaming() {
    let scratch = Scratch::new("range-and-budget");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. Out-of-range first_frame (99 and exact boundary 3 on 3-frame movie) must be refused.
    for bad_first in [3u32, 99u32] {
        let out = root.join(format!("oob-{bad_first}"));
        let err = cli_fails(
            &data,
            &[
                "--cineon-sequence-export",
                &json!({
                    "source": source.to_string_lossy(),
                    "output_dir": out.to_string_lossy(),
                    "first_frame": bad_first,
                    "frame_count": 1,
                })
                .to_string(),
            ],
        );
        assert!(
            err.contains("first_frame") || err.to_ascii_lowercase().contains("range"),
            "expected out-of-range refusal for first_frame={bad_first}, got: {err}"
        );
        assert!(
            !out.exists(),
            "out-of-range refusal must not create output_dir"
        );
    }

    // 2. Tiny Standard memory ceiling must refuse the export before creating output_dir.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4096"],
    );
    let blocked_out = root.join("blocked-budget");
    let req = json!({
        "source": source.to_string_lossy(),
        "output_dir": blocked_out.to_string_lossy(),
        "bit_depth": "16",
        "encoding": "linear",
    })
    .to_string();
    let err = cli_fails(&data, &["--cineon-sequence-export", &req]);
    assert!(
        err.to_ascii_lowercase().contains("budget") || err.to_ascii_lowercase().contains("memory"),
        "expected budget refusal under 4096-byte ceiling, got: {err}"
    );
    assert!(
        !blocked_out.exists(),
        "budget refusal must not create output_dir"
    );

    // 3. YOLO mode lifts the software ceiling so the same export succeeds.
    let yolo_res = cli_ok(&data, &["--yolo", "--cineon-sequence-export", &req]);
    assert_eq!(yolo_res["frames"], json!(FRAMES));
    // Restore automatic ceiling before probing in Standard mode.
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=0"]);
    let probed = probe(&data, Path::new(yolo_res["files"][0].as_str().unwrap()));
    assert_samples(&probed, &expected_samples(0, 16), "yolo export");

    // 4. A tight Standard ceiling that fits the reader and one slot still
    // streams the full sequence cleanly with workers == 1.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=360448"],
    );
    let tight_out = root.join("tight-budget");
    let tight_res = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": tight_out.to_string_lossy(),
            "bit_depth": "16",
            "encoding": "linear",
        }),
    );
    assert_eq!(tight_res["frames"], json!(FRAMES));
    assert_eq!(tight_res["workers"], json!(1));
    let probed_tight = probe(&data, Path::new(tight_res["files"][2].as_str().unwrap()));
    assert_samples(
        &probed_tight,
        &expected_samples(2, 16),
        "tight budget frame 2",
    );
}
