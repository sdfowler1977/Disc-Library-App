//! End-to-end SGI RGB image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line, the settings
//! registry and the served RPC surface, and every SGI file is read back with
//! the product's own probe, so the picture is proved to survive the trip — its
//! samples, its bit depth, its channel count, its storage method, its header
//! and its frame range — rather than merely reported.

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
const SGI_MAGIC: u64 = 474;
const SGI_HEADER_LEN: u64 = 512;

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
            .join("sgi-rgb-sequence-scratch")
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
/// an SGI sample measures the SGI writer and nothing else.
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

/// The luma of one fixture pixel.
fn fixture_luma(colour: &Colour) -> u16 {
    ((77 * u32::from(colour.r) + 150 * u32::from(colour.g) + 29 * u32::from(colour.b)) >> 8)
        as u16
}

/// The value a sample carries at the precision of the file.
fn quantize(value: u16, bit_depth: u8) -> u16 {
    match bit_depth {
        8 => (((u32::from(value) + 128) / 257) as u16) * 257,
        _ => value,
    }
}

/// The samples one exported frame carries, pixel by pixel and channel by
/// channel, in the picture's own order.
fn expected_samples(frame: usize, channels: u8, bit_depth: u8) -> Vec<u16> {
    let mut samples = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * channels as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let colour = Colour::new(fixture_r(x), fixture_g(y), fixture_b(frame));
            let luma = quantize(fixture_luma(&colour), bit_depth);
            let red = quantize(colour.r, bit_depth);
            let green = quantize(colour.g, bit_depth);
            let blue = quantize(colour.b, bit_depth);
            let opaque = quantize(65_535, bit_depth);
            match channels {
                1 => samples.push(luma),
                2 => {
                    samples.push(luma);
                    samples.push(opaque);
                }
                3 => {
                    samples.push(red);
                    samples.push(green);
                    samples.push(blue);
                }
                _ => {
                    samples.push(red);
                    samples.push(green);
                    samples.push(blue);
                    samples.push(opaque);
                }
            }
        }
    }
    samples
}

/// Assert a probe's samples match the expected values, naming the first that
/// disagrees.
fn assert_samples(probe: &Value, expected: &[u16], label: &str) {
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
        assert_eq!(got as u16, *want, "{label}: sample {index} survives the trip");
    }
}

/// Read the fixed part of an SGI header straight off the file.
fn read_header(path: &Path) -> Value {
    let bytes = fs::read(path).expect("the written file is read");
    let short = |at: usize| u16::from_be_bytes([bytes[at], bytes[at + 1]]) as u64;
    let long = |at: usize| {
        u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as u64
    };
    assert!(
        bytes.len() >= SGI_HEADER_LEN as usize,
        "the file carries a 512 byte header"
    );
    json!({
        "magic": short(0),
        "storage": short(2),
        "bit_depth": short(4),
        "width": short(6),
        "height": short(8),
        "channels": short(10),
        "zmax": short(16),
        "image_name": String::from_utf8_lossy(&bytes[30..110])
            .trim_end_matches('\0')
            .to_owned(),
        "colormap": bytes[110],
        "imasize": long(116),
        "datasize": long(120),
        "offset": long(124),
        "file_size": bytes.len() as u64,
    })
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
    cli_ok(data, &["--sgi-rgb-sequence", &request.to_string()])
}

/// Read one SGI file back through the command line.
fn probe(data: &Path, source: &Path) -> Value {
    cli_ok(
        data,
        &[
            "--sgi-rgb-sequence",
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
        .filter_map(|file| file["path"].as_str())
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
fn an_eight_bit_sgi_sequence_round_trips_sample_for_sample() {
    let scratch = Scratch::new("round-trip-8");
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
            "bit_depth": "8",
            "channels": "3",
            "compression": "verbatim",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    assert_eq!(answer["operation"], json!("sgi_rgb_sequence"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["bit_depth"], json!(8));
    assert_eq!(answer["channels"], json!(3));
    assert_eq!(answer["compression"], json!("verbatim"));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    let names = file_names(&answer);
    assert_eq!(names.len(), 1, "the export writes one file");
    let sgi = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    assert!(sgi.exists(), "the export wrote its SGI file");

    // The 512 byte header carries the magic, the storage method, the depth,
    // the dimensions, the channel count and an empty colour map.
    let header = read_header(sgi);
    assert_eq!(header["magic"], json!(SGI_MAGIC), "the header carries the SGI magic");
    assert_eq!(header["storage"], json!(0), "verbatim is storage method zero");
    assert_eq!(header["bit_depth"], json!(8));
    assert_eq!(header["width"], json!(WIDTH));
    assert_eq!(header["height"], json!(HEIGHT));
    assert_eq!(header["channels"], json!(3));
    assert_eq!(header["zmax"], json!(2), "the last plane is the third one");
    assert_eq!(header["colormap"], json!(0), "an SGI RGB file carries no colour map");
    assert_eq!(header["offset"], json!(SGI_HEADER_LEN));
    assert_eq!(header["image_name"], json!("source"));
    assert_eq!(
        header["imasize"],
        json!((WIDTH * HEIGHT * 3) as u64),
        "the image size matches the pixels it holds"
    );
    assert_eq!(
        header["file_size"],
        header["offset"].as_u64().unwrap() + header["imasize"].as_u64().unwrap(),
        "the file is the header followed by the samples"
    );

    let probed = probe(&data, sgi);
    assert_eq!(probed["operation"], json!("sgi_rgb_sequence"));
    assert_eq!(probed["action"], json!("probe"));
    assert_eq!(probed["headered"], json!(true));
    assert_eq!(probed["magic"], json!(SGI_MAGIC));
    assert_eq!(probed["storage"], json!("verbatim"));
    assert_eq!(probed["bit_depth"], json!(8));
    assert_eq!(probed["channel_count"], json!(3));
    assert_eq!(probed["width"], json!(WIDTH));
    assert_eq!(probed["height"], json!(HEIGHT));
    assert_eq!(probed["file_size"], json!(fs::metadata(sgi).unwrap().len()));
    assert_samples(&probed, &expected_samples(1, 3, 8), "the eight bit export");

    // The blue channel is constant across the frame, and it names the frame.
    let blue = &probed["channels"][2];
    assert_eq!(blue["name"], json!("Blue"));
    assert_eq!(blue["minimum"], json!(quantize(fixture_b(1), 8)));
    assert_eq!(blue["maximum"], json!(quantize(fixture_b(1), 8)));
}

#[test]
fn a_sixteen_bit_sgi_sequence_keeps_every_sample() {
    let scratch = Scratch::new("round-trip-16");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("out").to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
            "compression": "verbatim",
        }),
    );
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    let sgi = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    let header = read_header(sgi);
    assert_eq!(header["bit_depth"], json!(16));
    assert_eq!(
        header["imasize"],
        json!((WIDTH * HEIGHT * 3 * 2) as u64),
        "a sixteen bit sample occupies two bytes"
    );

    let probed = probe(&data, sgi);
    assert_eq!(probed["bit_depth"], json!(16));
    assert_samples(&probed, &expected_samples(0, 3, 16), "the sixteen bit export");

    // Every file of the sequence carries its own frame.
    for (index, name) in file_names(&answer).iter().enumerate() {
        let path = root.join("out").join(name);
        let each = probe(&data, &path);
        assert_eq!(
            each["channels"][2]["minimum"],
            json!(fixture_b(index)),
            "{name} carries frame {index}'s blue"
        );
    }
}

#[test]
fn every_channel_count_round_trips() {
    let scratch = Scratch::new("channels");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for (channels, names) in [
        ("1", &["Luma"][..]),
        ("2", &["Luma", "Alpha"][..]),
        ("3", &["Red", "Green", "Blue"][..]),
        ("4", &["Red", "Green", "Blue", "Alpha"][..]),
    ] {
        let count: u8 = channels.parse().expect("a channel count");
        let answer = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join(format!("out-{channels}")).to_string_lossy(),
                "bit_depth": "8",
                "channels": channels,
                "compression": "verbatim",
                "frame_start": 1,
                "frame_end": 1,
            }),
        );
        assert_eq!(answer["channels"], json!(count), "{channels} channels are written");
        let sgi = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
        let header = read_header(sgi);
        assert_eq!(header["channels"], json!(count), "{channels} channels are recorded");
        assert_eq!(header["zmax"], json!(u64::from(count) - 1));

        let probed = probe(&data, sgi);
        assert_eq!(probed["channel_count"], json!(count));
        let reported = probed["channels"]
            .as_array()
            .unwrap_or_else(|| panic!("{channels} channels are reported"));
        assert_eq!(reported.len(), names.len(), "{channels} channels are named");
        for (channel, name) in reported.iter().zip(names) {
            assert_eq!(channel["name"], json!(name), "channel {name} is named");
        }
        assert_samples(
            &probed,
            &expected_samples(1, count, 8),
            &format!("the {channels} channel export"),
        );
    }
}

#[test]
fn run_length_encoded_files_read_back_the_same_samples() {
    let scratch = Scratch::new("rle");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("out").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "compression": "rle",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    assert_eq!(answer["compression"], json!("rle"));
    let sgi = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    let header = read_header(sgi);
    assert_eq!(header["storage"], json!(1), "run length is storage method one");
    assert!(
        header["datasize"].as_u64().expect("a data size") > 0,
        "the run-length data is recorded"
    );

    let probed = probe(&data, sgi);
    assert_eq!(probed["storage"], json!("rle"));
    assert_eq!(probed["storage_code"], json!(1));
    assert_samples(&probed, &expected_samples(1, 3, 8), "the run-length export");

    // The same picture stored both ways reads back identically.
    let verbatim = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("plain").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "compression": "verbatim",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    let plain_probe = probe(
        &data,
        Path::new(verbatim["files"][0]["path"].as_str().expect("a file path")),
    );
    assert_eq!(
        plain_probe["samples"], probed["samples"],
        "the storage method changes the bytes and not the picture"
    );
}

#[test]
fn the_frame_range_start_number_and_naming_select_the_files() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("gradient-sequence.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("out").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 1,
            "frame_end": 2,
            "frame_step": 1,
            "start_number": 7,
            "name_pattern": "{name}-{source_frame}.sgi",
            "frame_digits": 3,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["start_number"], json!(7));
    let names = file_names(&answer);
    assert_eq!(
        names,
        vec![
            "gradient-sequence-001.sgi",
            "gradient-sequence-002.sgi",
        ],
        "the range and the pattern name every file"
    );
    for name in &names {
        assert!(
            root.join("out").join(name).exists(),
            "{name} was written"
        );
    }

    // Each file carries its own frame position and its own blue channel.
    for (name, frame) in [("gradient-sequence-001.sgi", 1usize), ("gradient-sequence-002.sgi", 2)] {
        let probed = probe(&data, &root.join("out").join(name));
        assert_eq!(
            probed["channels"][2]["minimum"],
            json!(quantize(fixture_b(frame), 8)),
            "{name} carries frame {frame}'s blue"
        );
    }

    // A pattern without an extension still writes an SGI file.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("bare").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "name_pattern": "{name}_{frame}",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    assert_eq!(
        file_names(&answer),
        vec!["gradient-sequence_0001.sgi"],
        "the extension is supplied when the pattern omits it"
    );
}

#[test]
fn the_overwrite_policy_never_destroys_an_unowned_file() {
    let scratch = Scratch::new("overwrite");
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
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 0,
            "frame_end": 1,
        }),
    );
    let first = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    let written = fs::read(first).expect("the first file is read");

    // A file that is already there is left alone when overwrite is off.
    let owned = root.join("owned.sgi");
    fs::write(&owned, b"a file this operation does not own").expect("the file is written");
    let error = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": owned.to_string_lossy(),
                "bit_depth": "8",
                "channels": "3",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("owned") || error.contains("already"),
        "the refusal names the file that stands in the way: {error}"
    );
    assert_eq!(
        fs::read(&owned).expect("the file is read again"),
        b"a file this operation does not own",
        "the unowned file keeps its bytes"
    );

    // Overwrite rewrites the file it is allowed to rewrite, and only that one.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": first.parent().expect("a folder").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 0,
            "frame_end": 1,
            "overwrite": true,
        }),
    );
    assert_eq!(answer["overwrite"], json!(true));
    let rewritten = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    assert_eq!(
        fs::read(rewritten).expect("the rewritten file is read"),
        written,
        "the same picture is written again"
    );
}

#[test]
fn the_settings_registry_drives_the_export() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The saved setting supplies the bit depth when the request leaves it out.
    let answer = cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.bit_depth=16"]);
    assert_eq!(answer["key"], json!("sgi_rgb_sequence.bit_depth"));

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("saved").to_string_lossy(),
            "channels": "3",
            "frame_start": 0,
            "frame_end": 1,
        }),
    );
    assert_eq!(result["bit_depth"], json!(16), "the saved depth drives the export");
    assert!(
        Path::new(result["files"][0]["path"].as_str().expect("a path")).exists(),
        "the settings-driven export wrote its file"
    );

    // An explicit request outranks the saved setting.
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("override").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 0,
            "frame_end": 1,
        }),
    );
    assert_eq!(result["bit_depth"], json!(8), "the request outranks the saved depth");
}

#[test]
fn a_folder_of_sgi_files_is_read_back_as_a_sequence() {
    let scratch = Scratch::new("reimport");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let written = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("out").to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    let folder = Path::new(written["files"][0]["path"].as_str().expect("a path"))
        .parent()
        .expect("a folder")
        .to_path_buf();

    // The folder the operation wrote is the folder it reads back.
    let answer = export(
        &data,
        json!({
            "source": folder.to_string_lossy(),
            "output_dir": root.join("back").to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    let back = Path::new(answer["files"][0]["path"].as_str().expect("a file path"));
    assert!(back.exists(), "the imported folder wrote its file");
    let probed = probe(&data, back);
    assert_samples(&probed, &expected_samples(1, 3, 16), "the imported folder");

    // One written SGI file is a source the operation reads as a picture.
    let one = Path::new(written["files"][0]["path"].as_str().expect("a path"));
    let single = export(
        &data,
        json!({
            "source": one.to_string_lossy(),
            "output_dir": root.join("single").to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
        }),
    );
    let probed = probe(
        &data,
        Path::new(single["files"][0]["path"].as_str().expect("a file path")),
    );
    assert_samples(&probed, &expected_samples(1, 3, 16), "the single SGI file");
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
        &["--sgi-rgb-sequence", &json!({ "output_dir": out.to_string_lossy() }).to_string()],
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
            "--sgi-rgb-sequence",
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

    // A channel count the format does not carry is refused.
    let error = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": out.to_string_lossy(),
                "channels": "5",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("channels"),
        "the refusal names the rejected channel count: {error}"
    );

    // A probe of something that is not an SGI file is refused.
    let plain = root.join("plain.txt");
    fs::write(&plain, b"not an sgi file at all").expect("the plain file is written");
    let error = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({ "action": "probe", "source": plain.to_string_lossy() }).to_string(),
        ],
    );
    assert!(
        !error.is_empty(),
        "the refusal of a plain file names something: {error}"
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
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_exports_and_probes_an_sgi_sequence() {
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
        .find(|tool| tool["name"] == json!("sgi_rgb_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output_dir",
        "timeline",
        "timeline_text",
        "sources",
        "bit_depth",
        "channels",
        "compression",
        "orientation",
        "name_pattern",
        "frame_digits",
        "start_number",
        "frame_start",
        "frame_end",
        "frame_step",
        "fps",
        "denominator",
        "image_name",
        "overwrite",
        "workers",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(properties["bit_depth"]["enum"], json!(["8", "16"]));
    assert_eq!(properties["channels"]["enum"], json!(["1", "2", "3", "4"]));
    assert_eq!(
        properties["compression"]["enum"],
        json!(["verbatim", "rle"])
    );
    assert_eq!(properties["sources"]["type"], json!("object"));

    let answer = server.call(
        "sgi_rgb_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
            "compression": "verbatim",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["action"], json!("export"));
    assert_eq!(result["frames"], json!(1));
    assert_eq!(result["bit_depth"], json!(16));
    let sgi = Path::new(result["files"][0]["path"].as_str().expect("a file path"));
    assert!(sgi.exists(), "the served export wrote its SGI file");

    // The served file reads back sample for sample.
    let probed = server.call(
        "sgi_rgb_sequence",
        json!({ "action": "probe", "source": sgi.to_string_lossy() }),
    );
    let text = probed["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["action"], json!("probe"));
    assert_samples(&result, &expected_samples(1, 3, 16), "the served export");
}
