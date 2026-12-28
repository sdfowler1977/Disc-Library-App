//! End-to-end Netpbm image-sequence export and import on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the sequences are written and read back through the command line
//! and the served RPC surface. Every family the operation publishes is
//! proved to carry the pictures the caller asked for: the bit and grey
//! families through the product's own PNM and PFM decoder, the binary PPM
//! and the portabale pixmap families through their headers and rasters, and
//! the import leg through a re-export that must land byte for byte where the
//! first export landed.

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
use disc_library::preview_stills::decode_pnm_or_pfm_bytes;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The colour every fixture pixel carries.
const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

/// The number of pixels one fixture picture holds.
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("netpbm-sequence-scratch")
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
    let pixels = (0..PIXELS).map(|_| Colour::new(RED, GREEN, BLUE)).collect();
    let alpha = (0..PIXELS)
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures the written picture measures the export and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(
        path,
        pictures[0].width(),
        pictures[0].height(),
        FPS,
        &MediaTags::default(),
        &[],
    )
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
// The arithmetic the exporter is expected to carry out.
// ---------------------------------------------------------------------------

/// The grey value the exporter draws from one colour.
fn luma(r: u16, g: u16, b: u16) -> u16 {
    let value = 299u32 * u32::from(r) + 587u32 * u32::from(g) + 114u32 * u32::from(b) + 500;
    (value / 1000) as u16
}

/// The grey value every fixture pixel carries.
fn expected_luma() -> u16 {
    luma(RED, GREEN, BLUE)
}

/// The eight-bit sample the exporter writes for one sixteen-bit sample.
fn to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The colour the exporter writes for one fixture pixel at eight bits.
fn expected_rgb8() -> [u8; 3] {
    [to_u8(RED), to_u8(GREEN), to_u8(BLUE)]
}

/// The premultiplied value of one sample against one alpha.
fn premultiply(colour: u16, alpha: u16) -> u16 {
    let value = (u32::from(colour) * u32::from(alpha) + 32_767) / 65_535;
    value.min(65_535) as u16
}

/// The sixteen-bit big endian sample of one plane of one fixture pixel.
fn expected_plane_be(frame: usize, index: usize) -> u16 {
    match frame {
        0 => match index {
            0 => RED,
            1 => GREEN,
            2 => BLUE,
            _ => 65_535,
        },
        1 => match index {
            0 => RED,
            1 => GREEN,
            2 => BLUE,
            _ => 32_768,
        },
        _ => match index {
            0 => RED,
            1 => GREEN,
            2 => BLUE,
            _ => {
                let x = (index % WIDTH as usize) as u32;
                fixture_alpha(2, x)
            }
        },
    }
}

// ---------------------------------------------------------------------------
// Reading the written pictures back.
// ---------------------------------------------------------------------------

/// Read one picture with the product's own PNM and PFM decoder.
fn read_pnm(path: &Path) -> disc_library::preview_media_io::FrameData {
    let bytes = fs::read(path).expect("the written picture is there");
    decode_pnm_or_pfm_bytes(&bytes, 0)
        .unwrap_or_else(|e| panic!("the written picture {} decodes: {e}", path.display()))
}

/// The raster of a binary picture, past its header.
///
/// The writer terminates every header line with a newline and the raster
/// begins at once after the last one: three lines for the binary PPM family,
/// seven for the PAM family, whose `ENDHDR` line closes the header.
fn binary_raster(path: &Path) -> Vec<u8> {
    let bytes = fs::read(path).expect("the picture is there");
    let mut at = 0usize;
    let lines = if bytes.starts_with(b"P7") { 7 } else { 3 };
    for _ in 0..lines {
        at = bytes[at..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|position| at + position + 1)
            .unwrap_or_else(|| panic!("the header of {} carries {lines} lines", path.display()));
    }
    bytes[at..].to_vec()
}

/// The header lines of a picture, up to and including its last header line.
fn header_text(path: &Path) -> String {
    let bytes = fs::read(path).expect("the picture is there");
    let mut at = 0usize;
    let lines = if bytes.starts_with(b"P7") { 7 } else { 3 };
    for _ in 0..lines {
        at = bytes[at..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|position| at + position + 1)
            .unwrap_or(bytes.len());
    }
    String::from_utf8_lossy(&bytes[..at]).into_owned()
}

/// The raster of a PAM picture as sixteen-bit big endian plane samples, one
/// frame at a time.
fn pam_planes(path: &Path, planes: usize) -> Vec<Vec<u16>> {
    let raster = binary_raster(path);
    let samples = raster
        .chunks_exact(2)
        .map(|chunk| u16::from_be_bytes([chunk[0], chunk[1]]))
        .collect::<Vec<u16>>();
    assert_eq!(
        samples.len(),
        PIXELS * planes,
        "the raster of {} holds one frame of {planes} planes",
        path.display()
    );
    samples.chunks(planes).map(<[u16]>::to_vec).collect()
}

/// The bytes the exported picture of one frame is expected to carry.
fn expected_raster(frame: usize, family: &str, channels: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(PIXELS * 8);
    let push = |out: &mut Vec<u8>, value: u16| out.extend_from_slice(&value.to_be_bytes());
    for index in 0..PIXELS {
        let x = (index % WIDTH as usize) as u32;
        let alpha = fixture_alpha(frame, x);
        match (family, channels) {
            ("ppm", "rgb") => {
                push(&mut out, RED);
                push(&mut out, GREEN);
                push(&mut out, BLUE);
            }
            ("pam", "rgba") => {
                push(&mut out, RED);
                push(&mut out, GREEN);
                push(&mut out, BLUE);
                push(&mut out, alpha);
            }
            ("pam", "grayalpha") => {
                push(&mut out, expected_luma());
                push(&mut out, alpha);
            }
            ("pam", "gray") => push(&mut out, expected_luma()),
            ("ppm", "rgba") => {
                // The colour is flattened over black: a premultiplied colour
                // against the alpha the family carries no plane for.
                push(&mut out, premultiply(RED, alpha));
                push(&mut out, premultiply(GREEN, alpha));
                push(&mut out, premultiply(BLUE, alpha));
            }
            other => panic!("the test does not know the {other:?} family"),
        }
    }
    out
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
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE");
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE_FORMAT");
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE_STORAGE");
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE_DEPTH");
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE_CHANNELS");
    command.env_remove("DISC_LIBRARY_NETPBM_SEQUENCE_ALPHA");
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
fn run(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--netpbm-sequence", &payload])
}

/// Run the export through the command line.
fn export(data: &Path, source: &Path, output: &Path, request: Value) -> Value {
    let mut request = request;
    request["source"] = json!(source.to_string_lossy());
    request["output"] = json!(output.to_string_lossy());
    request["action"] = json!("export");
    run(data, request)
}

/// The request with the extra fields merged over the ones it already carries.
fn with(request: Value, extra: Value) -> Value {
    let mut object = request.as_object().expect("a request object").clone();
    for (key, value) in extra.as_object().expect("an object of extras") {
        object.insert(key.clone(), value.clone());
    }
    Value::Object(object)
}

/// The names of the files the answer reports.
fn written_names(answer: &Value) -> Vec<String> {
    answer["files"]
        .as_array()
        .expect("the answer names the written files")
        .iter()
        .map(|file| {
            Path::new(file.as_str().expect("a file name"))
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>()
}

/// The source and the output folder of a fresh fixture.
fn fixture(scratch: &Scratch) -> (PathBuf, PathBuf) {
    let source = scratch.path().join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    (source, scratch.path().join("sequence"))
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_writes_a_netpbm_sequence() {
    let scratch = Scratch::new("sequence");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);

    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["family"], json!("ppm"));
    assert_eq!(answer["storage"], json!("binary"));
    assert_eq!(answer["maxval"], json!(65_535));
    assert_eq!(answer["planes"], json!(3));
    assert_eq!(answer["alpha"], json!("discard"));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["composited"], json!(false));
    assert_eq!(
        answer["exact"],
        json!(true),
        "a sixteen-bit colour picture with the alpha discarded keeps every sample"
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert_eq!(answer["frames_from"], json!("source"));
    assert_eq!(answer["timeline"], Value::Null);
    assert_eq!(answer["timeline_frames"], Value::Null);
    assert_eq!(answer["pfm_scale"], Value::Null);
    assert!(
        answer["bytes_written"].as_u64().unwrap_or(0) > 0,
        "the answer reports the bytes it wrote: {answer}"
    );

    // The pictures are named and numbered the way the caller asked for.
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec!["frame0001.ppm", "frame0002.ppm", "frame0003.ppm"]
    );

    // Every picture carries the header and the raster the family promises.
    for (frame, name) in names.iter().enumerate() {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(
            header.starts_with("P6\n64 48\n65535\n"),
            "the picture {name} carries the P6 header: {header:?}"
        );
        let raster = binary_raster(&path);
        assert_eq!(
            raster,
            expected_raster(frame, "ppm", "rgb"),
            "the picture {name} carries its own frame"
        );
    }
}

#[test]
fn every_family_writes_its_pictures() {
    let scratch = Scratch::new("families");
    let data = scratch.data();
    let (source, root) = fixture(&scratch);

    // PBM: one bit per sample, the grey thresholded at half the range.
    let output = root.join("pbm");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pbm", "channels": "gray", "alpha": "discard", "source_alpha": "straight" }),
    );
    assert_eq!(answer["family"], json!("pbm"));
    assert_eq!(answer["maxval"], json!(1));
    assert_eq!(answer["planes"], json!(1));
    assert_eq!(
        answer["exact"],
        json!(false),
        "a bit picture of a colour source is new information"
    );
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pbm", "frame0002.pbm", "frame0003.pbm"]);
    for name in &names {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(header.starts_with("P4\n64 48\n"), "the picture {name} is a P4: {header:?}");
        let decoded = read_pnm(&path);
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        let grey = expected_luma();
        let expected = if grey < 32_768 { 0 } else { 65_535 };
        for index in 0..PIXELS {
            assert_eq!(
                decoded.rgba16[index * 4], expected,
                "the picture {name} pixel {index} follows the threshold"
            );
        }
    }

    // PGM: one grey plane, exact at sixteen bits.
    let output = root.join("pgm");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pgm", "depth": "16", "channels": "gray", "alpha": "discard", "source_alpha": "straight" }),
    );
    assert_eq!(answer["family"], json!("pgm"));
    assert_eq!(answer["maxval"], json!(65_535));
    assert_eq!(answer["planes"], json!(1));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pgm", "frame0002.pgm", "frame0003.pgm"]);
    for name in &names {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(header.starts_with("P5\n64 48\n65535\n"), "the picture {name} is a P5: {header:?}");
        let decoded = read_pnm(&path);
        for index in 0..PIXELS {
            assert_eq!(
                decoded.rgba16[index * 4],
                expected_luma(),
                "the picture {name} pixel {index} carries the luma"
            );
        }
    }

    // PPM in ascii at eight bits: the product's own decoder reads it back.
    let output = root.join("ppm-ascii");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "ppm", "storage": "ascii", "channels": "rgb", "alpha": "discard", "source_alpha": "straight" }),
    );
    assert_eq!(answer["storage"], json!("ascii"));
    assert_eq!(answer["maxval"], json!(255));
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec!["frame0001.ppm", "frame0002.ppm", "frame0003.ppm"]
    );
    for name in &names {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(header.starts_with("P3\n64 48\n255\n"), "the picture {name} is a P3: {header:?}");
        let decoded = read_pnm(&path);
        for index in 0..PIXELS {
            let expected = expected_rgb8();
            assert_eq!(
                decoded.rgba16[index * 4],
                u16::from(expected[0]) * 257,
                "the picture {name} pixel {index} keeps its red"
            );
            assert_eq!(decoded.rgba16[index * 4 + 1], u16::from(expected[1]) * 257);
            assert_eq!(decoded.rgba16[index * 4 + 2], u16::from(expected[2]) * 257);
        }
    }

    // PFM: three float planes at a scale of one, read back by the product's
    // own PFM decoder.
    let output = root.join("pfm");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pfm", "channels": "rgb", "alpha": "discard", "source_alpha": "straight", "pfm_scale": 1.0 }),
    );
    assert_eq!(answer["family"], json!("pfm"));
    assert_eq!(answer["planes"], json!(3));
    assert_eq!(answer["pfm_scale"], json!(1.0));
    assert_eq!(answer["exact"], json!(true), "a scale of one keeps every sample");
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pfm", "frame0002.pfm", "frame0003.pfm"]);
    for name in &names {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(header.starts_with("PF\n64 48\n1\n"), "the picture {name} is a PF: {header:?}");
        let decoded = read_pnm(&path);
        for index in 0..PIXELS {
            assert_eq!(decoded.rgba16[index * 4], RED, "the picture {name} pixel {index} keeps its red");
            assert_eq!(decoded.rgba16[index * 4 + 1], GREEN);
            assert_eq!(decoded.rgba16[index * 4 + 2], BLUE);
        }
    }

    // PAM: four planes at sixteen bits, proved through its header and its
    // raster (the product's PNM decoder does not carry the P7 family).
    let output = root.join("pam");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pam", "depth": "16", "channels": "rgba", "alpha": "keep", "source_alpha": "straight" }),
    );
    assert_eq!(answer["family"], json!("pam"));
    assert_eq!(answer["maxval"], json!(65_535));
    assert_eq!(answer["planes"], json!(4));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["exact"], json!(true));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pam", "frame0002.pam", "frame0003.pam"]);
    for (frame, name) in names.iter().enumerate() {
        let path = output.join(name);
        let header = header_text(&path);
        assert!(
            header.contains("TUPLTYPE RGB_ALPHA") && header.contains("DEPTH 4"),
            "the picture {name} is a four plane PAM: {header:?}"
        );
        assert_eq!(
            binary_raster(&path),
            expected_raster(frame, "pam", "rgba"),
            "the picture {name} carries its own frame"
        );
    }
}

#[test]
fn the_pam_family_carries_its_planes() {
    let scratch = Scratch::new("pam-planes");
    let data = scratch.data();
    let (source, root) = fixture(&scratch);

    for (channels, tupltype, planes) in [
        ("gray", "GRAYSCALE", 1),
        ("grayalpha", "GRAYSCALE_ALPHA", 2),
        ("rgb", "RGB", 3),
        ("rgba", "RGB_ALPHA", 4),
    ] {
        let output = root.join(channels);
        let answer = export(
            &data,
            &source,
            &output,
            json!({ "format": "pam", "depth": "16", "channels": channels, "alpha": "keep", "source_alpha": "straight" }),
        );
        assert_eq!(answer["planes"], json!(planes), "the {channels} layout carries {planes} planes");
        let names = written_names(&answer);
        let path = output.join(&names[0]);
        let header = header_text(&path);
        assert!(
            header.contains(&format!("TUPLTYPE {tupltype}")) && header.contains(&format!("DEPTH {planes}")),
            "the {channels} picture names {tupltype} at DEPTH {planes}: {header:?}"
        );
        // The alpha plane survives exactly where the family carries one.
        let written_alpha = planes == 2 || planes == 4;
        assert_eq!(answer["alpha_written"], json!(written_alpha));
        let samples = pam_planes(&path, planes);
        for (pixel, sample) in samples.iter().enumerate() {
            let x = (pixel % WIDTH as usize) as u32;
            let alpha = fixture_alpha(0, x);
            match planes {
                1 => assert_eq!(sample[0], expected_luma()),
                2 => {
                    assert_eq!(sample[0], expected_luma());
                    assert_eq!(sample[1], alpha);
                }
                3 => {
                    assert_eq!(sample[0], RED);
                    assert_eq!(sample[1], GREEN);
                    assert_eq!(sample[2], BLUE);
                }
                _ => {
                    assert_eq!(sample[0], RED);
                    assert_eq!(sample[1], GREEN);
                    assert_eq!(sample[2], BLUE);
                    assert_eq!(sample[3], alpha);
                }
            }
        }
    }
}

#[test]
fn the_pfm_family_sets_its_endianness_from_the_scale() {
    let scratch = Scratch::new("pfm");
    let data = scratch.data();
    let (source, root) = fixture(&scratch);

    // A positive scale writes big endian floats; a negative scale writes
    // little endian floats; the product's decoder reads the endianness from
    // the sign and both land on the same samples.
    let mut decoded_greys = Vec::new();
    for (scale, magic) in [(1.0f64, "PF"), (-1.0, "Pf")] {
        let output = root.join(format!("scale-{scale}"));
        let channels = if magic == "PF" { "rgb" } else { "gray" };
        let answer = export(
            &data,
            &source,
            &output,
            json!({ "format": "pfm", "channels": channels, "alpha": "discard", "source_alpha": "straight", "pfm_scale": scale }),
        );
        // The rgb picture carries its colour unchanged; the grey picture
        // draws its plane from a colour that is not grey, so it does not.
        let expected_exact = channels == "rgb";
        assert_eq!(
            answer["exact"],
            json!(expected_exact),
            "the {channels} picture at scale {scale}"
        );
        let names = written_names(&answer);
        let path = output.join(&names[0]);
        let header = header_text(&path);
        assert!(
            header.starts_with(&format!("{magic}\n64 48\n{scale}\n")),
            "the picture {names:?} names the scale {scale}: {header:?}"
        );
        let decoded = read_pnm(&path);
        let grey = if channels == "gray" {
            decoded.rgba16[0]
        } else {
            luma(
                decoded.rgba16[0],
                decoded.rgba16[1],
                decoded.rgba16[2],
            )
        };
        decoded_greys.push(grey);
    }
    assert_eq!(
        decoded_greys[0], decoded_greys[1],
        "both endiannesses land on the same grey"
    );
    assert_eq!(decoded_greys[0], expected_luma());

    // A scale magnitude of 2 halves the stored floats in the file and the
    // decoder multiplies by the scale magnitude to recover the original sample.
    let output = root.join("scale-2");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pfm", "channels": "gray", "alpha": "discard", "source_alpha": "straight", "pfm_scale": 2.0 }),
    );
    assert_eq!(answer["exact"], json!(false), "grey from colour is not exact");
    let names = written_names(&answer);
    let path = output.join(&names[0]);
    let raster = binary_raster(&path);
    let stored = f32::from_be_bytes(raster[..4].try_into().unwrap());
    let expected_stored = expected_luma() as f32 / (65_535.0 * 2.0);
    assert!(
        (stored - expected_stored).abs() < 1e-6,
        "the scale 2 stores halved float {stored} against {expected_stored}"
    );
    let decoded = read_pnm(&path);
    assert_eq!(
        decoded.rgba16[0],
        expected_luma(),
        "decoding applies the scale magnitude 2.0 to recover the sample"
    );
}

#[test]
fn the_alpha_is_carried_or_flattened_as_asked() {
    let scratch = Scratch::new("alpha");
    let data = scratch.data();
    let (source, root) = fixture(&scratch);

    // A PAM rgba picture keeps the source alpha exactly.
    let output = root.join("keep");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pam", "depth": "16", "channels": "rgba", "alpha": "keep", "source_alpha": "straight" }),
    );
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["composited"], json!(false));
    assert_eq!(answer["exact"], json!(true));
    let names = written_names(&answer);
    let samples = pam_planes(&output.join(&names[1]), 4);
    for (pixel, sample) in samples.iter().enumerate() {
        let x = (pixel % WIDTH as usize) as u32;
        assert_eq!(sample[3], fixture_alpha(1, x), "the alpha plane of frame 1 is carried");
    }

    // A PPM rgba picture carries no alpha plane, so the colour is flattened
    // over black and the answer says so.
    let output = root.join("flatten");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "ppm", "depth": "16", "channels": "rgba", "alpha": "keep", "source_alpha": "straight" }),
    );
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["composited"], json!(true));
    assert_eq!(answer["exact"], json!(false));
    let names = written_names(&answer);
    assert_eq!(
        binary_raster(&output.join(&names[0])),
        expected_raster(0, "ppm", "rgba"),
        "the opaque frame of the flattened picture"
    );
    assert_eq!(
        binary_raster(&output.join(&names[1])),
        expected_raster(1, "ppm", "rgba"),
        "the half transparent frame is premultiplied over black"
    );

    // A discard drops the alpha and keeps the colour as the source holds it.
    let output = root.join("discard");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "ppm", "depth": "16", "channels": "rgba", "alpha": "discard", "source_alpha": "straight" }),
    );
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["composited"], json!(false));
    assert_eq!(answer["exact"], json!(true));
    let names = written_names(&answer);
    assert_eq!(
        binary_raster(&output.join(&names[1])),
        expected_raster(1, "ppm", "rgb"),
        "the discarded picture keeps its colour"
    );

    // A premultiplied target multiplies a straight source and carries the
    // alpha beside it.
    let output = root.join("premultiplied");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "format": "pam", "depth": "16", "channels": "rgba", "alpha": "premultiplied", "source_alpha": "straight" }),
    );
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["composited"], json!(false));
    assert_eq!(answer["exact"], json!(false), "the multiplication is lossy");
    let names = written_names(&answer);
    let samples = pam_planes(&output.join(&names[1]), 4);
    for (pixel, sample) in samples.iter().enumerate() {
        let x = (pixel % WIDTH as usize) as u32;
        let alpha = fixture_alpha(1, x);
        assert_eq!(sample[0], premultiply(RED, alpha), "the premultiplied red of pixel {pixel}");
        assert_eq!(sample[3], alpha, "the alpha of pixel {pixel} is carried");
    }
}

// ---------------------------------------------------------------------------
// The frame range, the names and the rate.
// ---------------------------------------------------------------------------

#[test]
fn the_frame_range_picks_the_pictures() {
    let scratch = Scratch::new("range");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "ppm", "depth": "16", "channels": "rgb",
            "alpha": "discard", "source_alpha": "straight",
            "frame_start": 1, "frame_count": 1,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.ppm"]);
    assert_eq!(
        binary_raster(&output.join("frame0001.ppm")),
        expected_raster(1, "ppm", "rgb"),
        "the written picture is the second picture of the source"
    );
}

#[test]
fn the_names_carry_the_prefix_and_the_width() {
    let scratch = Scratch::new("names");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "ppm", "depth": "16", "channels": "rgb",
            "alpha": "discard", "source_alpha": "straight",
            "prefix": "shot", "start_number": 42, "digits": 6,
        }),
    );
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec!["shot000042.ppm", "shot000043.ppm", "shot000044.ppm"]
    );
    for name in &names {
        assert!(output.join(name).is_file(), "the file {name} is there");
    }
}

#[test]
fn the_rate_choice_moves_the_sequence() {
    let scratch = Scratch::new("rate");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "ppm", "depth": "16", "channels": "rgb",
            "alpha": "discard", "source_alpha": "straight",
            "frame_rate": "48",
        }),
    );
    assert_eq!(answer["fps"], json!(48));
    assert_eq!(answer["fps_denominator"], json!(1));
    // Three pictures at 24fps resampled at 48fps hold six.
    assert_eq!(answer["frames"], json!(6));
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec![
            "frame0001.ppm",
            "frame0002.ppm",
            "frame0003.ppm",
            "frame0004.ppm",
            "frame0005.ppm",
            "frame0006.ppm"
        ]
    );
    // The resampling holds each source picture for two output pictures.
    for (step, name) in names.iter().enumerate() {
        let frame = step / 2;
        assert_eq!(
            binary_raster(&output.join(name)),
            expected_raster(frame, "ppm", "rgb"),
            "the picture {name} holds source picture {frame}"
        );
    }
}

// ---------------------------------------------------------------------------
// The refusals.
// ---------------------------------------------------------------------------

#[test]
fn the_refusals_name_the_reason() {
    let scratch = Scratch::new("refusals");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("refused");

    let refusals = [
        (
            json!({ "format": "jpeg" }),
            "Invalid format: \"jpeg\" (netpbm_sequence.format)",
        ),
        (
            json!({ "action": "copy" }),
            "Invalid action: \"copy\" (netpbm_sequence.action)",
        ),
        (
            json!({ "storage": "zip" }),
            "Invalid storage: \"zip\" (netpbm_sequence.storage)",
        ),
        (
            json!({ "depth": "10" }),
            "Invalid depth: \"10\" (netpbm_sequence.depth)",
        ),
        (
            json!({ "channels": "cmyk" }),
            "Invalid channels: \"cmyk\" (netpbm_sequence.channels)",
        ),
        (
            json!({ "alpha": "maybe" }),
            "Invalid alpha: \"maybe\" (netpbm_sequence.alpha)",
        ),
        (
            json!({ "source_alpha": "multiply" }),
            "Invalid source_alpha: \"multiply\" (netpbm_sequence.source_alpha)",
        ),
        (
            json!({ "overwrite": "maybe" }),
            "Invalid overwrite: \"maybe\" (netpbm_sequence.overwrite)",
        ),
        (
            json!({ "start_number": 0 }),
            "Invalid start_number: start_number 0 is out of range (netpbm_sequence.start_number)",
        ),
        (
            json!({ "digits": 0 }),
            "Invalid digits: digits 0 is out of range (netpbm_sequence.digits)",
        ),
        (
            json!({ "format": "pbm", "channels": "rgb" }),
            "the pbm family stores a single grey plane and the channel layout rgb does not fit it",
        ),
        (
            json!({ "format": "pam", "storage": "ascii" }),
            "the pam family is stored in binary",
        ),
        (
            json!({ "pfm_scale": 0 }),
            "the PFM scale must be a finite number other than zero",
        ),
        (
            json!({ "prefix": "../escaped-" }),
            "the prefix must be a plain name without a path",
        ),
        (
            json!({ "frame_rate": "fast" }),
            "the frame rate fast does not read",
        ),
        (
            json!({ "frame_start": 5 }),
            "the first picture 5 lies past the end of the source, which holds 3 pictures",
        ),
    ];
    for (extra, reason) in refusals {
        let mut request = json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "ppm",
            "channels": "rgb",
        });
        for (key, value) in extra.as_object().expect("a request object") {
            request[key] = value.clone();
        }
        let refusal = cli_fails(&data, &["--netpbm-sequence", &request.to_string()]);
        assert!(
            refusal.contains(reason),
            "the refusal {reason:?} names the reason: {refusal}"
        );
    }
    assert!(
        !output.exists(),
        "no refused export wrote a file"
    );
}

// ---------------------------------------------------------------------------
// The overwrite policies.
// ---------------------------------------------------------------------------

#[test]
fn a_written_sequence_is_never_destroyed_without_the_overwrite() {
    let scratch = Scratch::new("overwrite");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let request = json!({
        "format": "ppm", "depth": "16", "channels": "rgb",
        "alpha": "discard", "source_alpha": "straight",
    });

    export(&data, &source, &output, request.clone());
    assert!(output.join("frame0001.ppm").is_file());
    let first = binary_raster(&output.join("frame0001.ppm"));

    // The second export finds the files the first one wrote.
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "format": "ppm", "depth": "16", "channels": "rgb",
                "alpha": "discard", "source_alpha": "straight",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the file is already there"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(
        binary_raster(&output.join("frame0001.ppm")),
        first,
        "the refused export left the first one's picture alone"
    );

    // The manifest names the files the operation wrote, so the operation may
    // write them again under replace.
    let manifest = output.join(".netpbm-sequence.json");
    assert!(manifest.is_file(), "the operation leaves a manifest behind");
    let answer = export(
        &data,
        &source,
        &output,
        with(request.clone(), json!({ "overwrite": "replace" })),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(
        binary_raster(&output.join("frame0001.ppm")),
        first,
        "the replaced picture carries the same samples"
    );

    // A file the operation did not write is never destroyed.
    fs::write(output.join("frame0002.ppm"), b"foreign").expect("the foreign file lands");
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "format": "ppm", "depth": "16", "channels": "rgb",
                "alpha": "discard", "source_alpha": "straight",
                "overwrite": "replace",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("it is not a file this operation wrote"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(
        fs::read(output.join("frame0002.ppm")).unwrap(),
        b"foreign",
        "the foreign file is untouched"
    );
}

#[test]
fn the_unique_policy_moves_onto_a_free_number() {
    let scratch = Scratch::new("unique");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let request = json!({
        "format": "ppm", "depth": "16", "channels": "rgb",
        "alpha": "discard", "source_alpha": "straight",
    });

    export(&data, &source, &output, request.clone());
    let first = binary_raster(&output.join("frame0001.ppm"));

    let answer = export(
        &data,
        &source,
        &output,
        with(request, json!({ "overwrite": "unique" })),
    );
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec![
            "frame0004.ppm",
            "frame0005.ppm",
            "frame0006.ppm"
        ],
        "the unique policy moves past the files that are already there"
    );
    assert_eq!(
        binary_raster(&output.join("frame0001.ppm")),
        first,
        "the first run's pictures are untouched"
    );
    for name in &names {
        assert!(output.join(name).is_file(), "the file {name} is there");
    }
}

// ---------------------------------------------------------------------------
// The import.
// ---------------------------------------------------------------------------

#[test]
fn the_import_reads_the_pictures_back() {
    let scratch = Scratch::new("import");
    let data = scratch.data();
    let (source, sequence) = fixture(&scratch);

    let answer = export(
        &data,
        &source,
        &sequence,
        json!({ "format": "pam", "depth": "16", "channels": "rgba", "alpha": "keep", "source_alpha": "straight" }),
    );
    let names = written_names(&answer);
    let original: Vec<Vec<u8>> = names
        .iter()
        .map(|name| fs::read(sequence.join(name)).expect("the picture is there"))
        .collect();

    // The imported source reads back at the size and the rate the sequence
    // names.
    let restored = scratch.path().join("restored.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": sequence.to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["family"], json!("pam"));
    assert_eq!(answer["storage"], json!("binary"));
    assert_eq!(answer["maxval"], json!(65_535));
    assert_eq!(answer["planes"], json!(4));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert!(restored.is_file(), "the import writes the source it was asked for");

    // The imported source re-exports byte for byte where the first export
    // landed, so every sample of every picture survived the trip.
    let again = scratch.path().join("again");
    let answer = export(
        &data,
        &restored,
        &again,
        json!({ "format": "pam", "depth": "16", "channels": "rgba", "alpha": "keep", "source_alpha": "straight" }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["exact"], json!(true));
    let names = written_names(&answer);
    assert_eq!(names.len(), original.len());
    for (name, expected) in names.iter().zip(&original) {
        let written = fs::read(again.join(name)).expect("the re-export is there");
        assert_eq!(&written, expected, "the re-exported {name} is byte for byte the first");
    }
}

#[test]
fn the_import_reads_one_named_picture() {
    let scratch = Scratch::new("import-one");
    let data = scratch.data();
    let (source, sequence) = fixture(&scratch);
    export(
        &data,
        &source,
        &sequence,
        json!({ "format": "ppm", "depth": "16", "channels": "rgb", "alpha": "discard", "source_alpha": "straight" }),
    );

    let restored = scratch.path().join("restored-one.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": sequence.join("frame0002.ppm").to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["family"], json!("ppm"));
    assert!(restored.is_file());

    // The single picture re-exports as the single picture it was.
    let again = scratch.path().join("again-one");
    let answer = export(
        &data,
        &restored,
        &again,
        json!({ "format": "ppm", "depth": "16", "channels": "rgb", "alpha": "discard", "source_alpha": "straight" }),
    );
    assert_eq!(answer["frames"], json!(1));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.ppm"]);
    assert_eq!(
        binary_raster(&again.join("frame0001.ppm")),
        binary_raster(&sequence.join("frame0002.ppm")),
        "the re-exported picture is the picture that was imported"
    );
}

#[test]
fn crlf_binary_ppm_import_preserves_raster_bytes() {
    let scratch = Scratch::new("import-crlf-p6");
    let root = scratch.path();
    let data = scratch.data();

    // Real CRLF-terminated P6 file matching the audit reproducer plus a second
    // CRLF P6 file whose raster starts with whitespace bytes (\n, \r, space).
    let seq = root.join("crlf-seq");
    fs::create_dir_all(&seq).expect("the CRLF folder is created");
    let mut frame1 = b"P6\r\n2 1\r\n255\r\n".to_vec();
    frame1.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
    fs::write(seq.join("frame0001.ppm"), &frame1).expect("frame 1 writes");

    let mut frame2 = b"P6\r\n2 1\r\n255\r\n".to_vec();
    frame2.extend_from_slice(&[b'\n', b'\r', b' ', 0x77, 0x88, 0x99]);
    fs::write(seq.join("frame0002.ppm"), &frame2).expect("frame 2 writes");

    let restored = root.join("crlf.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": seq.to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["width"], json!(2));
    assert_eq!(answer["height"], json!(1));
    assert_eq!(answer["family"], json!("ppm"));
    assert_eq!(answer["exact"], json!(true));

    let reexport = root.join("reexport");
    export(
        &data,
        &restored,
        &reexport,
        json!({
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );

    let expected_frame1: Vec<u8> = [0x1111u16, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(
        binary_raster(&reexport.join("frame0001.ppm")),
        expected_frame1,
        "CRLF P6 import must not treat the header LF as the first raster byte"
    );

    let expected_frame2: Vec<u8> = [0x0a0au16, 0x0d0d, 0x2020, 0x7777, 0x8888, 0x9999]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(
        binary_raster(&reexport.join("frame0002.ppm")),
        expected_frame2,
        "CRLF P6 import must preserve leading whitespace bytes in the raster"
    );
}

#[test]
fn pfm_import_applies_scale_magnitude_and_reports_exactness() {
    let scratch = Scratch::new("import-pfm-scale");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Little-endian Pf with scale -2.0 and sample 0.1f -> scaled 0.2 -> 0x3333.
    let pf_path = root.join("scale-neg2.pfm");
    let mut pf_bytes = b"Pf\n2 1\n-2.0\n".to_vec();
    pf_bytes.extend_from_slice(&0.1f32.to_le_bytes());
    pf_bytes.extend_from_slice(&0.5f32.to_le_bytes());
    fs::write(&pf_path, &pf_bytes).expect("Pf file writes");

    let pf_mov = root.join("scale-neg2.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": pf_path.to_string_lossy(),
            "output": pf_mov.to_string_lossy(),
        }),
    );
    assert_eq!(answer["family"], json!("pfm"));
    assert_eq!(answer["pfm_scale"], json!(-2.0));
    assert_eq!(answer["exact"], json!(true));

    let pf_out = root.join("scale-neg2-ppm");
    export(
        &data,
        &pf_mov,
        &pf_out,
        json!({
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    let expected_pf: Vec<u8> = [0x3333u16, 0x3333, 0x3333, 0xffff, 0xffff, 0xffff]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(
        binary_raster(&pf_out.join("frame0001.ppm")),
        expected_pf,
        "Pf scale -2.0 must scale 0.1f to 0.2 (0x3333) and 0.5f to 1.0 (0xffff)"
    );

    // 2. Little-endian PF with scale -0.5 and HDR-range floats [1.6, 0.8, 0.4]
    //    scaled before clamping to [0.8, 0.4, 0.2] -> [0xcccc, 0x6666, 0x3333].
    let half_path = root.join("scale-neg-half.pfm");
    let mut half_bytes = b"PF\n1 1\n-0.5\n".to_vec();
    for sample in [1.6f32, 0.8, 0.4] {
        half_bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&half_path, &half_bytes).expect("PF scale -0.5 file writes");

    let half_mov = root.join("scale-neg-half.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": half_path.to_string_lossy(),
            "output": half_mov.to_string_lossy(),
        }),
    );
    assert_eq!(answer["pfm_scale"], json!(-0.5));
    assert_eq!(answer["exact"], json!(true));

    let half_out = root.join("scale-neg-half-ppm");
    export(
        &data,
        &half_mov,
        &half_out,
        json!({
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    let expected_half: Vec<u8> = [0xccccu16, 0x6666, 0x3333]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(
        binary_raster(&half_out.join("frame0001.ppm")),
        expected_half,
        "PF scale -0.5 must scale before clamping"
    );

    // 3. Lossy PFM imports (quantization and HDR clipping) must report exact = false.
    let lossy_path = root.join("lossy.pfm");
    let mut lossy_bytes = b"Pf\n2 1\n-2.0\n".to_vec();
    lossy_bytes.extend_from_slice(&0.25f32.to_le_bytes());
    lossy_bytes.extend_from_slice(&0.75f32.to_le_bytes());
    fs::write(&lossy_path, &lossy_bytes).expect("lossy Pf file writes");

    let lossy_mov = root.join("lossy.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": lossy_path.to_string_lossy(),
            "output": lossy_mov.to_string_lossy(),
        }),
    );
    assert_eq!(answer["pfm_scale"], json!(-2.0));
    assert_eq!(
        answer["exact"],
        json!(false),
        "quantized and HDR-clipped PFM import must report exact = false"
    );

    let lossy_out = root.join("lossy-ppm");
    export(
        &data,
        &lossy_mov,
        &lossy_out,
        json!({
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    let expected_lossy: Vec<u8> = [0x8000u16, 0x8000, 0x8000, 0xffff, 0xffff, 0xffff]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(
        binary_raster(&lossy_out.join("frame0001.ppm")),
        expected_lossy,
        "lossy Pf decodes 0.25*2.0 to 0x8000 and clips 0.75*2.0 to 0xffff"
    );
}

#[test]
fn the_import_refuses_a_sequence_it_cannot_read() {
    let scratch = Scratch::new("import-refuses");
    let root = scratch.path();
    let data = scratch.data();

    // A folder that carries no Netpbm pictures.
    let empty = root.join("empty");
    fs::create_dir_all(&empty).expect("the folder is created");
    let restored = root.join("restored.mov");
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "import",
                "source": empty.to_string_lossy(),
                "output": restored.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("holds no Netpbm pictures"),
        "the refusal names the reason: {refusal}"
    );

    // A folder whose pictures are not pictures at all.
    let garbage = root.join("garbage");
    fs::create_dir_all(&garbage).expect("the folder is created");
    fs::write(garbage.join("frame0001.ppm"), b"not a netpbm picture at all")
        .expect("the garbage picture is written");
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "import",
                "source": garbage.to_string_lossy(),
                "output": restored.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("not a Netpbm picture"),
        "the refusal names the reason: {refusal}"
    );
    assert!(!restored.exists(), "the refused import wrote no file");
}

#[test]
fn the_import_refuses_a_destination_it_did_not_write() {
    let scratch = Scratch::new("import-overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let (source, sequence) = fixture(&scratch);
    export(
        &data,
        &source,
        &sequence,
        json!({ "format": "ppm", "depth": "16", "channels": "rgb", "alpha": "discard", "source_alpha": "straight" }),
    );

    // A destination that is already there under refuse.
    let restored = root.join("restored.mov");
    fs::write(&restored, b"foreign").expect("the foreign destination lands");
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "import",
                "source": sequence.to_string_lossy(),
                "output": restored.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the file is already there"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(fs::read(&restored).unwrap(), b"foreign");

    // Under replace, a destination the operation wrote before may be
    // replaced; a foreign one may not.
    let own = root.join("own.mov");
    run(
        &data,
        json!({
            "action": "import",
            "source": sequence.to_string_lossy(),
            "output": own.to_string_lossy(),
        }),
    );
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": sequence.to_string_lossy(),
            "output": own.to_string_lossy(),
            "overwrite": "replace",
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES), "the owned destination is replaced");
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "import",
                "source": sequence.to_string_lossy(),
                "output": restored.to_string_lossy(),
                "overwrite": "replace",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("it is not a file this operation wrote"),
        "the refusal names the reason: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The timeline.
// ---------------------------------------------------------------------------

/// The edit decision list the timeline tests draw from: two clips over one
/// reel with a hole between them.
fn timeline_text() -> String {
    "TITLE: netpbm cut\nFCM: NON-DROP FRAME\n\n001  REEL01   V     C        01:00:00:01 01:00:00:03 00:00:00:00 00:00:00:02\n002  REEL01   V     C        01:00:00:01 01:00:00:02 00:00:00:05 00:00:00:06\n".to_owned()
}

#[test]
fn the_timeline_draws_its_frames() {
    let scratch = Scratch::new("timeline");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "pam", "depth": "16", "channels": "rgba",
            "alpha": "keep", "source_alpha": "straight",
            "timeline_text": timeline_text(),
            "fps": FPS,
            "sources": [{ "reel": "REEL01", "path": source.to_string_lossy() }],
        }),
    );
    assert_eq!(answer["frames"], json!(6));
    assert_eq!(answer["frames_from"], json!("timeline"));
    assert_eq!(answer["timeline"], json!("netpbm cut"));
    assert_eq!(answer["timeline_frames"], json!(6));
    let names = written_names(&answer);
    assert_eq!(names.len(), 6);

    // The plan is [source 1, source 2, black, black, black, source 1]: the
    // first clip draws two pictures, the hole between the clips is filled
    // with black, and the second clip draws one.
    let black: Vec<u8> = (0..PIXELS)
        .flat_map(|_| [0u16, 0, 0, 65_535])
        .flat_map(|value| value.to_be_bytes())
        .collect();
    assert_eq!(
        binary_raster(&output.join(&names[0])),
        expected_raster(1, "pam", "rgba"),
        "the first written picture is the first picture of the first clip"
    );
    assert_eq!(
        binary_raster(&output.join(&names[1])),
        expected_raster(2, "pam", "rgba"),
        "the second written picture is the second picture of the first clip"
    );
    for index in 2..5 {
        assert_eq!(
            binary_raster(&output.join(&names[index])),
            black,
            "the written picture {index} is the black hole in the timeline"
        );
    }
    assert_eq!(
        binary_raster(&output.join(&names[5])),
        expected_raster(1, "pam", "rgba"),
        "the last written picture is the picture of the second clip"
    );
}

#[test]
fn the_timeline_rate_choice_holds_the_cut() {
    let scratch = Scratch::new("timeline-rate");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "format": "pam", "depth": "16", "channels": "rgba",
            "alpha": "keep", "source_alpha": "straight",
            "timeline_text": timeline_text(),
            "fps": FPS,
            "frame_rate": "48",
            "sources": [{ "reel": "REEL01", "path": source.to_string_lossy() }],
        }),
    );
    assert_eq!(answer["fps"], json!(48));
    // The six frame cut resampled at 48fps holds twelve.
    assert_eq!(answer["frames"], json!(12));
    let names = written_names(&answer);
    assert_eq!(names.len(), 12);

    // The resampling holds each drawn frame for two output pictures.
    let black: Vec<u8> = (0..PIXELS)
        .flat_map(|_| [0u16, 0, 0, 65_535])
        .flat_map(|value| value.to_be_bytes())
        .collect();
    let expected = [
        expected_raster(1, "pam", "rgba"),
        expected_raster(1, "pam", "rgba"),
        expected_raster(2, "pam", "rgba"),
        expected_raster(2, "pam", "rgba"),
        black.clone(),
        black.clone(),
        black.clone(),
        black.clone(),
        black.clone(),
        black.clone(),
        expected_raster(1, "pam", "rgba"),
        expected_raster(1, "pam", "rgba"),
    ];
    for (step, name) in names.iter().enumerate() {
        assert_eq!(
            binary_raster(&output.join(name)),
            expected[step],
            "the written picture {name} holds drawn frame {}",
            step / 2
        );
    }
}

#[test]
fn the_timeline_refuses_a_reel_it_was_not_given() {
    let scratch = Scratch::new("timeline-refuses");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    // The timeline names the reel REEL01, and the one source the caller
    // gives carries a different reel, so the cut has no picture to draw.
    let refusal = cli_fails(
        &data,
        &[
            "--netpbm-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "format": "ppm", "depth": "16", "channels": "rgb",
                "alpha": "discard", "source_alpha": "straight",
                "timeline_text": timeline_text(),
                "fps": FPS,
                "sources": [{ "reel": "SOMEOTHER", "path": source.to_string_lossy() }],
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the timeline names the reel REEL01 and no source was given for it"),
        "the refusal names the reason: {refusal}"
    );
    assert!(
        !output.join("frame0001.ppm").exists(),
        "the refused export wrote no file"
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

/// The text the served surface answers with.
fn answer_text(answer: &Value) -> String {
    answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>()
}

#[test]
fn the_served_surface_writes_the_sequence() {
    let scratch = Scratch::new("served");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let server = Server::start(&data);

    let answer = server.call(
        "netpbm_sequence",
        json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "format": "ppm",
            "depth": "16",
            "channels": "rgb",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    assert_eq!(answer["isError"], false, "{answer}");
    let text = answer_text(&answer);
    let report: Value =
        serde_json::from_str(text.trim()).expect("the served answer is the report");
    assert_eq!(report["action"], json!("export"));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["family"], json!("ppm"));
    let names = written_names(&report);
    assert_eq!(
        names,
        vec!["frame0001.ppm", "frame0002.ppm", "frame0003.ppm"]
    );
    for (frame, name) in names.iter().enumerate() {
        assert_eq!(
            binary_raster(&output.join(name)),
            expected_raster(frame, "ppm", "rgb"),
            "the served picture {name} carries its own frame"
        );
    }
}

#[test]
fn the_published_fields_round_trip_and_a_misspelled_field_is_refused() {
    let scratch = Scratch::new("fields");
    let data = scratch.data();
    let (source, output) = fixture(&scratch);
    let server = Server::start(&data);

    let mut request = serde_json::Map::new();
    request.insert("action".into(), json!("export"));
    request.insert("source".into(), json!(source.to_string_lossy()));
    request.insert("output".into(), json!(output.to_string_lossy()));
    request.insert("format".into(), json!("ppm"));
    request.insert("storage".into(), json!("binary"));
    request.insert("depth".into(), json!("16"));
    request.insert("channels".into(), json!("rgb"));
    request.insert("alpha".into(), json!("keep"));
    request.insert("source_alpha".into(), json!("straight"));
    request.insert("pfm_scale".into(), json!(1.0));
    request.insert("frame_start".into(), json!(0));
    request.insert("frame_count".into(), json!(FRAMES));
    request.insert("frame_rate".into(), json!("24"));
    request.insert("prefix".into(), json!("round"));
    request.insert("start_number".into(), json!(1));
    request.insert("digits".into(), json!(2));
    request.insert("overwrite".into(), json!("refuse"));
    request.insert("timeline_text".into(), json!(timeline_text()));
    request.insert("fps".into(), json!(FPS));
    request.insert("denominator".into(), json!(1));
    request.insert(
        "sources".into(),
        json!([{ "reel": "REEL01", "path": source.to_string_lossy() }]),
    );

    // The published surface and the request agree on the field names.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("netpbm_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the published properties are an object");
    for key in request.keys() {
        assert!(
            properties.contains_key(key),
            "the {key} field is published"
        );
    }

    // The whole request, every field under its own name, is accepted.
    let answer = server.call("netpbm_sequence", Value::Object(request.clone()));
    assert_eq!(answer["isError"], false, "{answer}");
    assert!(
        output.join("round01.ppm").is_file(),
        "the pictures are written: {}",
        answer_text(&answer)
    );

    // Every field, spelled wrongly, is refused and named in the refusal.
    for key in request.keys() {
        let mut typo = request.clone();
        let value = typo.remove(key).expect("the field is there");
        let bad = format!("{key}_typo");
        typo.insert(bad.clone(), value);
        let answer = server.call("netpbm_sequence", Value::Object(typo));
        assert_eq!(answer["isError"], true, "the {bad} field is refused");
        let text = answer_text(&answer);
        assert!(text.contains(&bad), "the refusal names {bad}: {text}");
    }
}

#[test]
fn the_widget_control_declares_only_fields_the_served_surface_accepts() {
    let scratch = Scratch::new("widget");
    let data = scratch.data();
    let server = Server::start(&data);

    let document: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .expect("the operations widget declaration parses");
    let control = document["controls"]["netpbm_sequence"].clone();
    assert!(
        !control.is_null(),
        "the operation carries a .dzv3 control"
    );
    let specs = control["fields"]
        .as_array()
        .expect("the control declares fields")
        .clone();
    assert!(!specs.is_empty(), "the control declares fields");

    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("netpbm_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the published properties are an object");

    for spec in specs.iter().filter_map(Value::as_str) {
        let mut parts = spec.split(':');
        let key = parts.next().unwrap_or(spec);
        assert!(
            properties.contains_key(key),
            "the control declares {key} but the request table rejects it"
        );
        // A choice the control offers is a choice the surface publishes.
        if let Some(choices) = parts.find_map(|part| part.strip_prefix("choice:")) {
            let published = properties[key]["enum"]
                .as_array()
                .unwrap_or_else(|| panic!("the {key} field carries an enum"));
            for choice in choices.split('|') {
                assert!(
                    published.iter().any(|value| value.as_str() == Some(choice)),
                    "the control offers the choice {choice} but the surface does not publish it"
                );
            }
        }
    }
}