//! End-to-end PCX image-sequence export and import on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the sequences are written and read back through the command line
//! and the served RPC surface, and every sample of every written picture is
//! compared with the sample the exporter was given, so the pictures are
//! proved to survive the trip rather than merely reported.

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
use disc_library::pcx::{self, Compression, Image, PixelFormat};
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
            .join("pcx-sequence-scratch")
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

/// The colour sample as the exporter writes it.
fn eight_bit(colour: u16) -> u8 {
    ((u32::from(colour) * 255 + 32768) / 65535) as u8
}

/// The colour every fixture pixel carries as an eight bit sample.
fn expected_rgb() -> [u8; 3] {
    [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)]
}

/// The alpha sample of one fixture pixel as the exporter writes it.
fn expected_alpha(frame: usize, x: u32) -> u8 {
    (fixture_alpha(frame, x) >> 8) as u8
}

/// Read one written picture back with the product's own decoder.
fn read_pcx(path: &Path) -> pcx::Decoded {
    let bytes = fs::read(path).expect("the written picture is there");
    pcx::decode(&bytes).unwrap_or_else(|e| panic!("the written picture decodes: {e}"))
}

/// The names of the files the answer names.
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

/// A picture of a flat colour, written by the product's own codec.
fn flat_picture(width: u32, height: u32, colour: [u8; 3]) -> Image {
    let pixels = (width as usize) * (height as usize);
    let rgb = (0..pixels)
        .flat_map(|_| colour.to_vec())
        .collect::<Vec<u8>>();
    Image::new(width, height, rgb, None).expect("the flat picture is built")
}

/// Write a picture as a PCX file with the product's own codec.
fn write_pcx(path: &Path, image: &Image, format: PixelFormat, compression: Compression) {
    let encoded = pcx::encode(image, format, compression).expect("the picture is encoded");
    fs::write(path, encoded.bytes()).expect("the picture is written");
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
    command.env_remove("DISC_LIBRARY_PCX_SEQUENCE");
    command.env_remove("DISC_LIBRARY_PCX_SEQUENCE_PIXEL_FORMAT");
    command.env_remove("DISC_LIBRARY_PCX_SEQUENCE_COMPRESSION");
    command.env_remove("DISC_LIBRARY_PCX_SEQUENCE_ALPHA");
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
    cli_ok(data, &["--pcx-sequence", &payload])
}

/// Run the export through the command line.
fn export(data: &Path, source: &Path, output: &Path, request: Value) -> Value {
    let mut request = request;
    request["source"] = json!(source.to_string_lossy());
    request["output"] = json!(output.to_string_lossy());
    request["action"] = json!("export");
    run(data, request)
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_writes_a_pcx_sequence() {
    let scratch = Scratch::new("sequence");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("sequence");
    let answer = export(
        &data,
        &source,
        &output,
        json!({ "pixel_format": "rgba32", "compression": "rle", "alpha": "keep" }),
    );
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["pixel_format"], json!("rgba32"));
    assert_eq!(answer["compression"], json!("rle"));
    assert_eq!(answer["alpha"], json!("keep"));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(
        answer["exact"],
        json!(false),
        "16-bit fixture samples (0xE000 / 32768) narrow to 8-bit and must not claim exact"
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert!(
        answer["bytes_written"].as_u64().unwrap_or(0) > 0,
        "the answer reports the bytes it wrote: {answer}"
    );

    // The pictures are named and numbered the way the caller asked for.
    let names = written_names(&answer);
    assert_eq!(
        names,
        vec!["frame0001.pcx", "frame0002.pcx", "frame0003.pcx"]
    );

    // Every picture carries the pixels of its own frame.
    for (frame, name) in names.iter().enumerate() {
        let decoded = read_pcx(&output.join(name));
        assert_eq!(
            decoded.format,
            PixelFormat::Rgba32,
            "the picture {name} is a 32 bit picture"
        );
        assert_eq!(
            decoded.compression,
            Compression::Rle,
            "the picture {name} is run length coded"
        );
        assert_eq!(decoded.width(), WIDTH, "the picture {name} keeps its width");
        assert_eq!(
            decoded.height(),
            HEIGHT,
            "the picture {name} keeps its height"
        );
        let alpha = decoded
            .alpha()
            .unwrap_or_else(|| panic!("the picture {name} carries its alpha plane"));
        for pixel in 0..PIXELS {
            let x = (pixel % WIDTH as usize) as u32;
            assert_eq!(
                decoded.rgb()[pixel * 3..pixel * 3 + 3],
                expected_rgb(),
                "the picture {name} pixel {pixel} keeps its colour"
            );
            assert_eq!(
                alpha[pixel],
                expected_alpha(frame, x),
                "the picture {name} pixel {pixel} keeps its alpha"
            );
        }
    }
}

#[test]
fn every_pixel_format_and_storage_choice_writes_the_pictures() {
    let scratch = Scratch::new("formats");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for format in ["palette8", "rgb24", "rgba32"] {
        for compression in ["rle", "none"] {
            let output = root.join(format!("{format}-{compression}"));
            let answer = export(
                &data,
                &source,
                &output,
                json!({
                    "pixel_format": format,
                    "compression": compression,
                    "alpha": "keep",
                }),
            );
            assert_eq!(answer["pixel_format"], json!(format));
            assert_eq!(answer["compression"], json!(compression));
            assert_eq!(answer["frames"], json!(FRAMES));
            assert_eq!(answer["exact"], json!(false), "{answer}");

            let name = &written_names(&answer)[0];
            let path = output.join(name);
            let bytes = fs::read(&path).expect("the picture is there");
            assert_eq!(
                bytes[0],
                pcx::MANUFACTURER,
                "the picture carries the PCX byte"
            );
            assert_eq!(
                bytes[1], 5,
                "every exported PCX (including palette8 with appended palette) writes version 5"
            );
            if format == "palette8" {
                assert_eq!(
                    bytes[bytes.len() - pcx::PALETTE_BYTES - 1],
                    pcx::PALETTE_MARKER,
                    "palette8 carries the 0x0C palette marker"
                );
            }
            assert_eq!(
                bytes[2],
                u8::from(compression == "rle"),
                "the picture carries the encoding the caller asked for"
            );
            assert_eq!(
                bytes[65],
                match format {
                    "palette8" => 1,
                    "rgb24" => 3,
                    _ => 4,
                },
                "the picture carries the colour planes the caller asked for"
            );

            let decoded = read_pcx(&path);
            assert_eq!(decoded.width(), WIDTH);
            assert_eq!(decoded.height(), HEIGHT);
            for pixel in 0..PIXELS {
                assert_eq!(
                    decoded.rgb()[pixel * 3..pixel * 3 + 3],
                    expected_rgb(),
                    "the {format} picture pixel {pixel} keeps its colour"
                );
            }
            // Only the 32 bit format can hold the alpha channel, and the
            // report says so.
            if format == "rgba32" {
                assert_eq!(answer["alpha_written"], json!(true), "{answer}");
                assert!(
                    decoded.alpha().is_some(),
                    "the {format} picture carries its alpha"
                );
            } else {
                assert_eq!(answer["alpha_written"], json!(false), "{answer}");
                assert!(
                    decoded.alpha().is_none(),
                    "the {format} picture carries no alpha plane"
                );
            }
        }
    }
}

#[test]
fn the_alpha_channel_is_written_only_by_the_format_that_can_hold_it() {
    let scratch = Scratch::new("alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The 32 bit format keeps the alpha channel of the source.
    let kept = root.join("kept");
    let answer = export(
        &data,
        &source,
        &kept,
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    let decoded = read_pcx(&kept.join("frame0001.pcx"));
    let alpha = decoded
        .alpha()
        .expect("the picture carries its alpha plane");
    for pixel in 0..PIXELS {
        let x = (pixel % WIDTH as usize) as u32;
        assert_eq!(alpha[pixel], expected_alpha(0, x));
    }

    // The 24 bit format has no alpha plane to fill, and the report says so
    // rather than claiming an alpha channel the files do not carry.
    let dropped = root.join("dropped");
    let answer = export(
        &data,
        &source,
        &dropped,
        json!({ "pixel_format": "rgb24", "alpha": "keep" }),
    );
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["alpha_written"], json!(false));
    let decoded = read_pcx(&dropped.join("frame0001.pcx"));
    assert!(
        decoded.alpha().is_none(),
        "the picture carries no alpha plane"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.rgb()[pixel * 3..pixel * 3 + 3], expected_rgb());
    }

    // The caller may ask for the alpha channel to be dropped.
    let discarded = root.join("discarded");
    let answer = export(
        &data,
        &source,
        &discarded,
        json!({ "pixel_format": "rgba32", "alpha": "discard" }),
    );
    assert_eq!(answer["alpha"], json!("discard"));
    assert_eq!(answer["alpha_written"], json!(false));
    let decoded = read_pcx(&discarded.join("frame0001.pcx"));
    let alpha = decoded
        .alpha()
        .expect("the 32 bit picture carries an alpha plane");
    assert!(
        alpha.iter().all(|sample| *sample == 255),
        "the dropped alpha channel is written as opaque"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.rgb()[pixel * 3..pixel * 3 + 3], expected_rgb());
    }
}

#[test]
fn the_frame_range_picks_the_pictures_the_caller_names() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("second-frame");
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "pixel_format": "rgba32",
            "alpha": "keep",
            "frame_start": 1,
            "frame_count": 1,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pcx"]);
    let decoded = read_pcx(&output.join(&names[0]));
    let alpha = decoded.alpha().expect("the picture carries its alpha");
    for pixel in 0..PIXELS {
        let x = (pixel % WIDTH as usize) as u32;
        assert_eq!(
            alpha[pixel],
            expected_alpha(1, x),
            "the picture holds the second frame of the source"
        );
    }

    // A first picture past the end of the source is refused.
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": root.join("past-the-end").to_string_lossy(),
                "pixel_format": "rgba32",
                "alpha": "keep",
                "frame_start": 9,
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("lies past the end of the source"),
        "the refusal names the reason: {refusal}"
    );
}

#[test]
fn another_rate_writes_the_pictures_the_rate_holds() {
    let scratch = Scratch::new("rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("half-rate");
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "pixel_format": "rgba32",
            "alpha": "keep",
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert_eq!(answer["frames"], json!(2));
    let names = written_names(&answer);
    assert_eq!(names, vec!["frame0001.pcx", "frame0002.pcx"]);

    // The half rate holds the first and the last picture of the source.
    let first = read_pcx(&output.join(&names[0]));
    let last = read_pcx(&output.join(&names[1]));
    let first_alpha = first.alpha().expect("the picture carries its alpha");
    let last_alpha = last.alpha().expect("the picture carries its alpha");
    for pixel in 0..PIXELS {
        let x = (pixel % WIDTH as usize) as u32;
        assert_eq!(
            first_alpha[pixel],
            expected_alpha(0, x),
            "the first picture of the slower sequence holds the first picture of the source"
        );
        assert_eq!(
            last_alpha[pixel],
            expected_alpha(2, x),
            "the last picture of the slower sequence holds the last picture of the source"
        );
    }
}

#[test]
fn the_names_carry_the_prefix_the_number_and_the_width() {
    let scratch = Scratch::new("names");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("named");
    let answer = export(
        &data,
        &source,
        &output,
        json!({
            "pixel_format": "rgba32",
            "alpha": "keep",
            "prefix": "shot",
            "start_number": 7,
            "digits": 3,
        }),
    );
    assert_eq!(
        written_names(&answer),
        vec!["shot007.pcx", "shot008.pcx", "shot009.pcx"]
    );
}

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
            json!({ "action": "copy" }),
            "Invalid action: \"copy\" (pcx_sequence.action)",
        ),
        (
            json!({ "pixel_format": "tga" }),
            "Invalid pixel_format: \"tga\" (pcx_sequence.pixel_format)",
        ),
        (
            json!({ "compression": "zip" }),
            "Invalid compression: \"zip\" (pcx_sequence.compression)",
        ),
        (
            json!({ "alpha": "maybe" }),
            "Invalid alpha: \"maybe\" (pcx_sequence.alpha)",
        ),
        (
            json!({ "start_number": 0 }),
            "Invalid start_number: start_number 0 is out of range (pcx_sequence.start_number)",
        ),
        (
            json!({ "prefix": "../escaped-" }),
            "pcx_sequence: the prefix must be a plain name without a path",
        ),
        (
            json!({ "digits": 0 }),
            "Invalid digits: digits 0 is out of range (pcx_sequence.digits)",
        ),
        (
            json!({ "frame_rate": "fast" }),
            "pcx_sequence: invalid frame rate fast",
        ),
    ];
    for (extra, reason) in refusals {
        let mut request = json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "pixel_format": "rgba32",
            "alpha": "keep",
        });
        for (key, value) in extra.as_object().expect("a request object") {
            request[key] = value.clone();
        }
        let refusal = cli_fails(&data, &["--pcx-sequence", &request.to_string()]);
        assert!(
            refusal.contains(reason),
            "the refusal {reason:?} names the reason: {refusal}"
        );
    }
    assert!(!output.exists(), "no refused export wrote a file");
}

#[test]
fn a_written_sequence_is_never_destroyed_without_the_overwrite() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");
    let request = json!({ "pixel_format": "rgba32", "alpha": "keep" });

    export(&data, &source, &output, request.clone());
    assert!(output.join("frame0001.pcx").is_file());

    // The second export finds the files the first one wrote.
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "pixel_format": "rgba32",
                "alpha": "keep",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the file is already there"),
        "the refusal names the reason: {refusal}"
    );

    // The manifest names the files the operation wrote, so the operation may
    // write them again.
    let manifest = output.join(".pcx-sequence.json");
    assert!(manifest.is_file(), "the operation leaves a manifest behind");
    let recorded: Value =
        serde_json::from_str(&fs::read_to_string(&manifest).expect("the manifest is there"))
            .expect("the manifest is JSON");
    assert!(
        recorded["files"]
            .as_object()
            .expect("the manifest names the written files")
            .contains_key("frame0001.pcx"),
        "the manifest names the written picture: {recorded}"
    );

    let answer = export(
        &data,
        &source,
        &output,
        json!({ "pixel_format": "rgba32", "alpha": "keep", "overwrite": true }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));

    // A file another hand changed is not the file the operation wrote.
    let changed = output.join("frame0002.pcx");
    let mut bytes = fs::read(&changed).expect("the picture is there");
    bytes.push(0);
    fs::write(&changed, &bytes).expect("the picture is changed");
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "pixel_format": "rgba32",
                "alpha": "keep",
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("it is not a file this operation wrote"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(
        fs::read(&changed).expect("the picture is there"),
        bytes,
        "the changed picture is left alone"
    );
}

#[test]
fn a_deeply_nested_unknown_key_does_not_make_the_operation_forget() {
    let scratch = Scratch::new("deep-manifest");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    export(
        &data,
        &source,
        &output,
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    assert!(output.join("frame0001.pcx").is_file());

    // Something leaves a key nested far deeper than the old fixed cap beside
    // the written pictures. The scanner skips it iteratively, so the manifest
    // still names what the operation wrote and the overwrite policy holds.
    let manifest = output.join(".pcx-sequence.json");
    let mut recorded: Value =
        serde_json::from_str(&fs::read_to_string(&manifest).expect("the manifest is there"))
            .expect("the manifest is JSON");
    let mut deep = json!([]);
    for _ in 0..200 {
        deep = json!([deep]);
    }
    recorded["deep"] = deep;
    fs::write(&manifest, recorded.to_string()).expect("the manifest is rewritten");

    let answer = export(
        &data,
        &source,
        &output,
        json!({ "pixel_format": "rgba32", "alpha": "keep", "overwrite": true }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));

    // The rewritten manifest names the written pictures again.
    let rewritten: Value =
        serde_json::from_str(&fs::read_to_string(&manifest).expect("the manifest is there"))
            .expect("the manifest is JSON");
    assert!(
        rewritten["files"]
            .as_object()
            .expect("the manifest names the written files")
            .contains_key("frame0001.pcx"),
        "the manifest names the written picture: {rewritten}"
    );
}

#[test]
fn a_saved_setting_names_the_choice() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    cli_ok(
        &data,
        &["--settings-set", "pcx_sequence.pixel_format=palette8"],
    );
    let output = root.join("saved");
    let answer = export(&data, &source, &output, json!({ "alpha": "discard" }));
    assert_eq!(answer["pixel_format"], json!("palette8"));
    assert_eq!(answer["compression"], json!("rle"));
    let decoded = read_pcx(&output.join("frame0001.pcx"));
    assert_eq!(decoded.format, PixelFormat::Palette8);
    for pixel in 0..PIXELS {
        assert_eq!(decoded.rgb()[pixel * 3..pixel * 3 + 3], expected_rgb());
    }
}

// ---------------------------------------------------------------------------
// The import itself.
// ---------------------------------------------------------------------------

#[test]
fn the_import_reads_the_pictures_back() {
    let scratch = Scratch::new("import");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let sequence = root.join("sequence");
    export(
        &data,
        &source,
        &sequence,
        json!({ "pixel_format": "rgba32", "compression": "rle", "alpha": "keep" }),
    );

    let restored = root.join("restored.mov");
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
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert_eq!(answer["pixel_format"], json!("rgba32"));
    assert_eq!(answer["compression"], json!("rle"));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert!(
        restored.is_file(),
        "the import writes the source it was asked for"
    );
    assert!(
        fs::metadata(&restored).expect("the source is there").len() > 0,
        "the written source holds bytes"
    );
    assert_eq!(
        written_names(&answer),
        vec!["frame0001.pcx", "frame0002.pcx", "frame0003.pcx",]
    );

    // The pictures survive the round trip through the imported source.
    let again = root.join("again");
    export(
        &data,
        &restored,
        &again,
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    for (frame, name) in written_names(&answer).iter().enumerate() {
        let before = read_pcx(&sequence.join(name));
        let after = read_pcx(&again.join(name));
        assert_eq!(before.width(), after.width());
        assert_eq!(before.height(), after.height());
        let before_alpha = before.alpha().expect("the picture carries its alpha");
        let after_alpha = after.alpha().expect("the picture carries its alpha");
        for pixel in 0..PIXELS {
            let x = (pixel % WIDTH as usize) as u32;
            assert_eq!(
                after.rgb()[pixel * 3..pixel * 3 + 3],
                before.rgb()[pixel * 3..pixel * 3 + 3],
                "the picture {name} pixel {pixel} keeps its colour through the import"
            );
            assert_eq!(
                before_alpha[pixel],
                expected_alpha(frame, x),
                "the written picture {name} pixel {pixel} holds the alpha of its frame"
            );
            assert_eq!(
                after_alpha[pixel], before_alpha[pixel],
                "the picture {name} pixel {pixel} keeps its alpha through the import"
            );
        }
    }
}

#[test]
fn the_import_reads_one_named_picture() {
    let scratch = Scratch::new("import-one");
    let root = scratch.path();
    let data = scratch.data();
    let picture = root.join("one.pcx");
    write_pcx(
        &picture,
        &flat_picture(16, 8, [10, 20, 30]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );

    let restored = root.join("one.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": picture.to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(16));
    assert_eq!(answer["height"], json!(8));
    assert_eq!(answer["pixel_format"], json!("rgb24"));
    assert!(
        restored.is_file(),
        "the import writes the source it was asked for"
    );
}

#[test]
fn the_import_refuses_a_sequence_it_cannot_read() {
    let scratch = Scratch::new("import-refusals");
    let root = scratch.path();
    let data = scratch.data();

    // A folder that holds no picture at all.
    let empty = root.join("empty");
    fs::create_dir_all(&empty).expect("the folder is created");
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": empty.to_string_lossy(),
                "output": root.join("empty.mov").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("holds no PCX pictures"),
        "the refusal names the reason: {refusal}"
    );

    // A folder that holds two different formats.
    let mixed = root.join("mixed");
    fs::create_dir_all(&mixed).expect("the folder is created");
    write_pcx(
        &mixed.join("a-palette.pcx"),
        &flat_picture(16, 8, [10, 20, 30]),
        PixelFormat::Palette8,
        Compression::Rle,
    );
    write_pcx(
        &mixed.join("b-rgb.pcx"),
        &flat_picture(16, 8, [40, 50, 60]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": mixed.to_string_lossy(),
                "output": root.join("mixed.mov").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the picture is a rgb24 picture, the sequence is a palette8 picture"),
        "the refusal names the reason: {refusal}"
    );

    // A folder that holds two different sizes.
    let sizes = root.join("sizes");
    fs::create_dir_all(&sizes).expect("the folder is created");
    write_pcx(
        &sizes.join("a-small.pcx"),
        &flat_picture(16, 8, [10, 20, 30]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );
    write_pcx(
        &sizes.join("b-large.pcx"),
        &flat_picture(32, 16, [40, 50, 60]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": sizes.to_string_lossy(),
                "output": root.join("sizes.mov").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the picture is 32 x 16, the sequence is 16 x 8"),
        "the refusal names the reason: {refusal}"
    );
    assert!(
        !root.join("mixed.mov").exists() && !root.join("sizes.mov").exists(),
        "no refused import wrote a file"
    );
}

#[test]
fn the_import_never_destroys_a_file_it_does_not_own() {
    let scratch = Scratch::new("import-overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let picture = root.join("one.pcx");
    write_pcx(
        &picture,
        &flat_picture(16, 8, [10, 20, 30]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );
    let target = root.join("target.mov");
    fs::write(&target, b"a file the operation never wrote").expect("the file is written");

    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": picture.to_string_lossy(),
                "output": target.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("the file is already there"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(
        fs::read(&target).expect("the file is there"),
        b"a file the operation never wrote",
        "the refused import left the file alone"
    );

    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": picture.to_string_lossy(),
                "output": target.to_string_lossy(),
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("it is not a file this operation wrote"),
        "the refusal names the reason: {refusal}"
    );
    assert_eq!(
        fs::read(&target).expect("the file is there"),
        b"a file the operation never wrote",
        "the refused import left the file alone"
    );

    // No staging file is left behind by a refused import.
    let leftovers = fs::read_dir(&root)
        .expect("the folder is there")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .filter(|name| name.contains(".tmp"))
        .collect::<Vec<String>>();
    assert!(
        leftovers.is_empty(),
        "the refused imports left no staging file behind: {leftovers:?}"
    );

    // A file the operation wrote itself may be written again.
    let owned = root.join("owned.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": picture.to_string_lossy(),
            "output": owned.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": picture.to_string_lossy(),
            "output": owned.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert!(
        owned.is_file(),
        "the import writes the source it was asked for"
    );
}

#[test]
fn the_import_reads_the_rate_the_written_sequence_names() {
    let scratch = Scratch::new("import-rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let sequence = root.join("sequence");
    export(
        &data,
        &source,
        &sequence,
        json!({ "pixel_format": "rgba32", "alpha": "keep", "frame_rate": "12" }),
    );

    let restored = root.join("restored.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": sequence.to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert_eq!(answer["frames"], json!(2));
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
fn the_served_surface_writes_the_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("pcx_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "action",
        "source",
        "output",
        "pixel_format",
        "compression",
        "alpha",
        "frame_start",
        "frame_count",
        "frame_rate",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["action"]["enum"], json!(["export", "import"]));
    assert_eq!(
        properties["pixel_format"]["enum"],
        json!(["palette8", "rgb24", "rgba32"])
    );
    assert_eq!(properties["compression"]["enum"], json!(["rle", "none"]));
    assert_eq!(properties["alpha"]["enum"], json!(["keep", "discard"]));
    assert_eq!(properties["start_number"]["minimum"], 1);
    assert_eq!(properties["start_number"]["maximum"], u32::MAX);
    assert_eq!(properties["digits"]["minimum"], 1);
    assert_eq!(properties["overwrite"]["type"], json!("boolean"));

    let failure = server.call(
        "pcx_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "prefix": "../escaped-",
        }),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(!output.exists());
    assert!(!root.join("escaped-0001.pcx").exists());
    assert_eq!(
        server.tools_list()["tools"].as_array().unwrap().len(),
        tools["tools"].as_array().unwrap().len()
    );
    let capabilities = server.call("get_capabilities", json!({}));
    assert_eq!(capabilities["isError"], false, "{capabilities}");
    let live: Value =
        serde_json::from_str(capabilities["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(live["tools"]
        .as_array()
        .unwrap()
        .contains(&json!("pcx_sequence")));

    let answer = server.call(
        "pcx_sequence",
        json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "pixel_format": "rgba32",
            "compression": "rle",
            "alpha": "keep",
            "prefix": "served",
            "digits": 2,
        }),
    );
    assert_eq!(answer["isError"], false, "{answer}");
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

    // The pictures are on the disk, named the way the caller asked for.
    let mut names = fs::read_dir(&output)
        .expect("the output folder is there")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .filter(|name| name.ends_with(".pcx"))
        .collect::<Vec<String>>();
    names.sort();
    assert_eq!(names, vec!["served01.pcx", "served02.pcx", "served03.pcx"]);
    let decoded = read_pcx(&output.join("served01.pcx"));
    assert_eq!(decoded.width(), WIDTH);
    assert_eq!(decoded.height(), HEIGHT);
    assert!(
        decoded.alpha().is_some(),
        "the served picture carries its alpha plane"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.rgb()[pixel * 3..pixel * 3 + 3], expected_rgb());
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

/// Every published field travels under its own name, and a field spelled
/// wrongly is refused by name, so a client can never send a request the
/// engine silently drops.
#[test]
fn the_published_fields_round_trip_and_a_misspelled_field_is_refused() {
    let scratch = Scratch::new("fields");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("pictures");
    let server = Server::start(&data);

    let mut request = serde_json::Map::new();
    request.insert("action".into(), json!("export"));
    request.insert("source".into(), json!(source.to_string_lossy()));
    request.insert("output".into(), json!(output.to_string_lossy()));
    request.insert("pixel_format".into(), json!("rgba32"));
    request.insert("compression".into(), json!("rle"));
    request.insert("alpha".into(), json!("keep"));
    request.insert("frame_start".into(), json!(0));
    request.insert("frame_count".into(), json!(FRAMES));
    request.insert("frame_rate".into(), json!("25"));
    request.insert("prefix".into(), json!("round"));
    request.insert("start_number".into(), json!(1));
    request.insert("digits".into(), json!(2));
    request.insert("overwrite".into(), json!(true));
    request.insert("manifest_write_buffer_bytes".into(), json!(131_072));

    // The published surface and the request agree on the field names.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("pcx_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the published properties are an object");
    for key in request.keys() {
        assert!(properties.contains_key(key), "the {key} field is published");
    }

    // The whole request, every field under its own name, is accepted.
    let answer = server.call("pcx_sequence", Value::Object(request.clone()));
    assert_eq!(answer["isError"], false, "{answer}");
    assert!(
        output.join("round01.pcx").is_file(),
        "the pictures are written"
    );

    // Every field, spelled wrongly, is refused and named in the refusal.
    for key in request.keys() {
        let mut typo = request.clone();
        let value = typo.remove(key).expect("the field is there");
        let bad = format!("{key}_typo");
        typo.insert(bad.clone(), value);
        let answer = server.call("pcx_sequence", Value::Object(typo));
        assert_eq!(answer["isError"], true, "the {bad} field is refused");
        let text = answer_text(&answer);
        assert!(text.contains(&bad), "the refusal names {bad}: {text}");
    }
}

/// The widget control declares only fields the served surface accepts, and
/// its choices are the choices the surface publishes.
#[test]
fn the_widget_control_declares_only_fields_the_served_surface_accepts() {
    let scratch = Scratch::new("widget");
    let data = scratch.data();
    let server = Server::start(&data);

    let document: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .expect("the operations widget declaration parses");
    let control = document["controls"]["pcx_sequence"].clone();
    assert!(!control.is_null(), "the operation carries a .dzv3 control");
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
        .find(|tool| tool["name"] == json!("pcx_sequence"))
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
            let offered: Vec<String> = choices.split('|').map(str::to_owned).collect();
            let published: Vec<String> = properties[key]["enum"]
                .as_array()
                .unwrap_or_else(|| panic!("the {key} field publishes its choices"))
                .iter()
                .filter_map(|value| value.as_str().map(str::to_owned))
                .collect();
            assert_eq!(
                offered, published,
                "the control and the surface publish the same {key} choices"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Regression tests for every audit finding on real material.
// ---------------------------------------------------------------------------

fn build_test_pcx(
    version: u8,
    compression: Compression,
    bits: u8,
    planes: u8,
    width: u16,
    height: u16,
    bytes_per_line: u16,
    palette: Option<&[[u8; 3]]>,
    raw_lines: &[u8],
) -> Vec<u8> {
    let mut header = [0u8; pcx::HEADER_BYTES];
    header[0] = pcx::MANUFACTURER;
    header[1] = version;
    header[2] = u8::from(compression == Compression::Rle);
    header[3] = bits;
    header[8..10].copy_from_slice(&(width - 1).to_le_bytes());
    header[10..12].copy_from_slice(&(height - 1).to_le_bytes());
    if let Some(pal) = palette {
        for (i, c) in pal.iter().take(16).enumerate() {
            header[16 + i * 3..16 + i * 3 + 3].copy_from_slice(c);
        }
    }
    header[65] = planes;
    header[66..68].copy_from_slice(&bytes_per_line.to_le_bytes());
    header[68..70].copy_from_slice(&1u16.to_le_bytes());
    let mut out = header.to_vec();
    match compression {
        Compression::None => out.extend_from_slice(raw_lines),
        Compression::Rle => {
            for line in raw_lines.chunks_exact(usize::from(bytes_per_line)) {
                let mut at = 0;
                while at < line.len() {
                    let v = line[at];
                    let mut run = 1;
                    while at + run < line.len() && line[at + run] == v && run < 63 {
                        run += 1;
                    }
                    if run > 1 || v >= 0xC0 {
                        out.push(0xC0 | run as u8);
                        out.push(v);
                    } else {
                        out.push(v);
                    }
                    at += run;
                }
            }
        }
    }
    out
}

#[test]
fn finding1_cli_import_and_preview_decode_one_two_and_four_bit_pcx() {
    let scratch = Scratch::new("low-bit-pcx");
    let root = scratch.path();
    let data = scratch.data();

    let pal = [
        [10, 20, 30],
        [40, 50, 60],
        [70, 80, 90],
        [100, 110, 120],
        [130, 140, 150],
        [160, 170, 180],
        [190, 200, 210],
        [220, 230, 240],
        [15, 25, 35],
        [45, 55, 65],
        [75, 85, 95],
        [105, 115, 125],
        [135, 145, 155],
        [165, 175, 185],
        [195, 205, 215],
        [225, 235, 245],
    ];

    let one_bit = build_test_pcx(
        5,
        Compression::Rle,
        1,
        1,
        8,
        2,
        2,
        None,
        &[0b1010_0101, 0, 0b0101_1010, 0],
    );
    let two_bit = build_test_pcx(
        5,
        Compression::Rle,
        2,
        1,
        4,
        2,
        2,
        Some(&pal),
        &[0x1B, 0, 0xE4, 0],
    );
    let four_bit = build_test_pcx(
        5,
        Compression::Rle,
        4,
        1,
        4,
        2,
        2,
        Some(&pal),
        &[0x19, 0xEF, 0x23, 0x45],
    );

    for (label, bytes, expected_w, expected_h, first_rgb) in [
        ("one-bit", one_bit, 8u32, 2u32, [255u8, 255, 255]),
        ("two-bit", two_bit, 4u32, 2u32, pal[0]),
        ("four-bit", four_bit, 4u32, 2u32, pal[1]),
    ] {
        let src = root.join(format!("{label}.pcx"));
        let dst = root.join(format!("{label}.mov"));
        fs::write(&src, &bytes).expect("write low-bit pcx");

        let answer = run(
            &data,
            json!({
                "action": "import",
                "source": src.to_string_lossy(),
                "output": dst.to_string_lossy(),
            }),
        );
        assert_eq!(answer["frames"], json!(1), "{label}: {answer}");
        assert_eq!(answer["width"], json!(expected_w), "{label}: {answer}");
        assert_eq!(answer["height"], json!(expected_h), "{label}: {answer}");
        assert!(dst.is_file(), "{label}: imported movie created");

        let preview = disc_library::preview_stills::decode_pcx_bytes(&bytes, 0)
            .unwrap_or_else(|e| panic!("{label}: preview decode failed: {e}"));
        assert_eq!((preview.width, preview.height), (expected_w, expected_h));
        assert_eq!(
            [preview.rgba16[0], preview.rgba16[1], preview.rgba16[2]],
            [
                u16::from(first_rgb[0]) * 257,
                u16::from(first_rgb[1]) * 257,
                u16::from(first_rgb[2]) * 257,
            ],
            "{label}: preview decoded pixel 0 matches"
        );
    }
}

#[test]
fn finding3_oversized_pcx_header_is_refused_in_cli_and_preview() {
    let scratch = Scratch::new("oversized-pcx");
    let root = scratch.path();
    let data = scratch.data();

    let mut bad = [0u8; 200];
    bad[0] = pcx::MANUFACTURER;
    bad[1] = 5;
    bad[2] = 1;
    bad[3] = 8;
    bad[8..10].copy_from_slice(&u16::MAX.to_le_bytes());
    bad[10..12].copy_from_slice(&u16::MAX.to_le_bytes());
    bad[65] = 4;
    bad[66..68].copy_from_slice(&u16::MAX.to_le_bytes());

    let src = root.join("giant.pcx");
    let dst = root.join("giant.mov");
    fs::write(&src, &bad).unwrap();

    let err = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": src.to_string_lossy(),
                "output": dst.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(!err.is_empty());
    assert!(!dst.exists());

    assert!(
        disc_library::preview_stills::decode_pcx_bytes(&bad, 0).is_err(),
        "preview decoder must refuse giant untrusted PCX header"
    );

    // Also verify preview_stills accounts for `resident` before allocating.
    let valid = pcx::encode(
        &flat_picture(8, 8, [10, 20, 30]),
        PixelFormat::Rgb24,
        Compression::Rle,
    )
    .unwrap();
    assert!(
        disc_library::preview_stills::decode_pcx_bytes(valid.bytes(), usize::MAX).is_err(),
        "preview decoder must refuse when resident exceeds configured budget"
    );
}

#[test]
fn finding4_malformed_sidecar_does_not_block_absent_output_or_source_folder() {
    let scratch = Scratch::new("malformed-sidecar");
    let root = scratch.path();
    let data = scratch.data();

    let src_dir = root.join("frames");
    fs::create_dir_all(&src_dir).unwrap();
    let frame = src_dir.join("frame0001.pcx");
    write_pcx(
        &frame,
        &flat_picture(8, 4, [10, 20, 30]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );
    // Corrupt the source folder bookkeeping manifest as well.
    fs::write(
        src_dir.join(".pcx-sequence.json"),
        "{corrupt-source-manifest",
    )
    .unwrap();

    // Corrupt the destination sidecar while the destination itself is absent.
    let dst = root.join("blocked.mov");
    fs::write(
        root.join(".blocked.mov.pcx-sequence.json"),
        "{not-valid-json",
    )
    .unwrap();
    assert!(!dst.exists());

    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": src_dir.to_string_lossy(),
            "output": dst.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1), "{answer}");
    assert!(
        dst.is_file(),
        "absent output must be created despite malformed sidecar"
    );
    let manifest_text = fs::read_to_string(root.join(".blocked.mov.pcx-sequence.json")).unwrap();
    let manifest: Value =
        serde_json::from_str(&manifest_text).expect("rewritten sidecar is valid JSON");
    assert!(manifest["files"]["blocked.mov"].is_string());
}

#[test]
fn finding5_exported_rle_pcx_never_crosses_scanline_boundaries() {
    let scratch = Scratch::new("rle-scanline");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for format in ["palette8", "rgb24", "rgba32"] {
        let out_dir = root.join(format!("seq-{format}"));
        export(
            &data,
            &source,
            &out_dir,
            json!({ "pixel_format": format, "compression": "rle", "frame_count": 1 }),
        );
        let bytes = fs::read(out_dir.join("frame0001.pcx")).unwrap();
        let info = pcx::probe_header(&bytes).unwrap();
        let data_end = if format == "palette8" {
            bytes.len() - pcx::PALETTE_BYTES - 1
        } else {
            bytes.len()
        };
        let rle = &bytes[pcx::HEADER_BYTES..data_end];
        let mut at = 0usize;
        let scanline_bytes = usize::from(info.planes) * info.bytes_per_line;
        for row in 0..info.height as usize {
            let mut produced = 0usize;
            while produced < scanline_bytes {
                let b = rle[at];
                at += 1;
                if b & 0xC0 == 0xC0 {
                    let count = usize::from(b & 0x3F);
                    at += 1;
                    assert!(
                        produced + count <= scanline_bytes,
                        "{format} row {row}: RLE run crossed scanline boundary"
                    );
                    produced += count;
                } else {
                    produced += 1;
                }
            }
        }
        assert_eq!(at, rle.len(), "{format}: RLE stream ended cleanly");
    }
}

#[test]
fn finding6_shorter_overwrite_cleans_stale_frames_and_mid_failure_persists_manifest() {
    let scratch = Scratch::new("shorter-and-retry");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Part A: shorter overwrite removes previously owned trailing frames so import matches.
    let seq_dir = root.join("shorter");
    export(
        &data,
        &source,
        &seq_dir,
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    assert!(seq_dir.join("frame0001.pcx").is_file());
    assert!(seq_dir.join("frame0002.pcx").is_file());
    assert!(seq_dir.join("frame0003.pcx").is_file());

    let shorter = export(
        &data,
        &source,
        &seq_dir,
        json!({
            "pixel_format": "rgba32",
            "alpha": "keep",
            "frame_count": 1,
            "overwrite": true,
        }),
    );
    assert_eq!(shorter["frames"], json!(1));
    assert!(seq_dir.join("frame0001.pcx").is_file());
    assert!(
        !seq_dir.join("frame0002.pcx").exists(),
        "stale frame0002.pcx must be removed"
    );
    assert!(
        !seq_dir.join("frame0003.pcx").exists(),
        "stale frame0003.pcx must be removed"
    );

    let imported = root.join("reimported.mov");
    let import_answer = run(
        &data,
        json!({
            "action": "import",
            "source": seq_dir.to_string_lossy(),
            "output": imported.to_string_lossy(),
        }),
    );
    assert_eq!(
        import_answer["frames"],
        json!(1),
        "import sees only the 1 current frame"
    );

    // Part B: mid-export failure persists manifest for already-written files so overwrite retry works.
    let retry_dir = root.join("retry");
    fs::create_dir_all(&retry_dir).unwrap();
    let blocker = retry_dir.join("frame0002.pcx");
    fs::write(&blocker, b"unowned-user-file").unwrap();

    let failure = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output": retry_dir.to_string_lossy(),
                "pixel_format": "rgba32",
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(
        failure.contains("it is not a file this operation wrote"),
        "blocker caused mid-export refusal: {failure}"
    );
    assert!(
        retry_dir.join("frame0001.pcx").is_file(),
        "frame 1 was written before failure"
    );
    assert!(
        retry_dir.join(".pcx-sequence.json").is_file(),
        "manifest must be persisted even after a mid-export failure"
    );

    // User removes the unowned blocker and retries with overwrite: true.
    fs::remove_file(&blocker).unwrap();
    let recovered = export(
        &data,
        &source,
        &retry_dir,
        json!({ "pixel_format": "rgba32", "overwrite": true }),
    );
    assert_eq!(recovered["frames"], json!(FRAMES));
}

#[test]
fn finding7_start_number_300_works_and_excessive_digits_is_refused() {
    let scratch = Scratch::new("naming-bounds");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let out_dir = root.join("start-300");
    let answer = export(
        &data,
        &source,
        &out_dir,
        json!({
            "prefix": "frame",
            "start_number": 300,
            "digits": 4,
        }),
    );
    assert_eq!(
        written_names(&answer),
        vec!["frame0300.pcx", "frame0301.pcx", "frame0302.pcx"]
    );

    for bad_digits in [247u32, 300, u32::MAX] {
        let bad_dir = root.join(format!("bad-{bad_digits}"));
        let refusal = cli_fails(
            &data,
            &[
                "--pcx-sequence",
                &json!({
                    "action": "export",
                    "source": source.to_string_lossy(),
                    "output": bad_dir.to_string_lossy(),
                    "prefix": "frame",
                    "digits": bad_digits,
                })
                .to_string(),
            ],
        );
        assert!(!refusal.is_empty());
        assert!(!bad_dir.exists());
    }
}

#[test]
fn finding8_exact_is_truthful_for_8bit_exact_and_16bit_lossy_sources() {
    let scratch = Scratch::new("exact-truthful");
    let root = scratch.path();
    let data = scratch.data();

    // 1) Truly 8-bit-exact RGBA source (every u16 channel is v * 257).
    let exact_rgba_pic = Picture::with_alpha(
        8,
        4,
        vec![Colour::new(200 * 257, 100 * 257, 50 * 257); 32],
        Some(vec![128 * 257; 32]),
    )
    .unwrap();
    let exact_rgba_mov = root.join("exact-rgba.mov");
    write_uncompressed_rgba(&exact_rgba_mov, &[exact_rgba_pic]);

    let kept = export(
        &data,
        &exact_rgba_mov,
        &root.join("out-exact-rgba32"),
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    assert_eq!(
        kept["exact"],
        json!(true),
        "8-bit-exact RGBA -> rgba32 keep is truly exact"
    );

    let dropped_by_fmt = export(
        &data,
        &exact_rgba_mov,
        &root.join("out-drop-rgb24"),
        json!({ "pixel_format": "rgb24", "alpha": "keep" }),
    );
    assert_eq!(
        dropped_by_fmt["exact"],
        json!(false),
        "dropping non-opaque alpha via rgb24 must report exact: false"
    );

    let dropped_by_choice = export(
        &data,
        &exact_rgba_mov,
        &root.join("out-drop-alpha"),
        json!({ "pixel_format": "rgba32", "alpha": "discard" }),
    );
    assert_eq!(
        dropped_by_choice["exact"],
        json!(false),
        "discarding non-opaque alpha must report exact: false"
    );

    // 2) Truly 8-bit-exact opaque source -> rgb24 and palette8 are exact.
    let exact_opaque_pic = Picture::with_alpha(
        8,
        4,
        vec![Colour::new(200 * 257, 100 * 257, 50 * 257); 32],
        Some(vec![65_535; 32]),
    )
    .unwrap();
    let exact_opaque_mov = root.join("exact-opaque.mov");
    write_uncompressed_rgba(&exact_opaque_mov, &[exact_opaque_pic]);

    for fmt in ["rgb24", "palette8"] {
        let res = export(
            &data,
            &exact_opaque_mov,
            &root.join(format!("out-opaque-{fmt}")),
            json!({ "pixel_format": fmt, "alpha": "keep" }),
        );
        assert_eq!(
            res["exact"],
            json!(true),
            "opaque 8-bit-exact -> {fmt} is exact"
        );
    }

    // 3) 16-bit source with non-8-bit alpha (32768) -> truncated -> exact: false.
    let lossy_alpha_pic = Picture::with_alpha(
        8,
        4,
        vec![Colour::new(200 * 257, 100 * 257, 50 * 257); 32],
        Some(vec![32_768; 32]),
    )
    .unwrap();
    let lossy_alpha_mov = root.join("lossy-alpha.mov");
    write_uncompressed_rgba(&lossy_alpha_mov, &[lossy_alpha_pic]);
    let res = export(
        &data,
        &lossy_alpha_mov,
        &root.join("out-lossy-alpha"),
        json!({ "pixel_format": "rgba32", "alpha": "keep" }),
    );
    assert_eq!(
        res["exact"],
        json!(false),
        "16-bit alpha truncation must report exact: false"
    );
}

/// The import keeps the pictures it reads inside the memory budget the user
/// chose, and the uncapped mode the user chooses keeps them uncapped.
#[test]
fn the_import_keeps_the_pictures_inside_the_memory_budget() {
    let scratch = Scratch::new("import-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Real pictures written by the product's own encoder.
    let sequence = root.join("sequence");
    fs::create_dir_all(&sequence).expect("the folder is created");
    for index in 0..FRAMES {
        write_pcx(
            &sequence.join(format!("frame{:04}.pcx", index + 1)),
            &flat_picture(WIDTH, HEIGHT, [10, 20, 30]),
            PixelFormat::Rgb24,
            Compression::Rle,
        );
    }

    // A ceiling with no room refuses the import and names the budget.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "standard", "ceiling_bytes": 1 }).to_string(),
        ],
    );
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": sequence.to_string_lossy(),
                "output": root.join("refused.mov").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("memory budget"),
        "the refusal names the budget: {refusal}"
    );

    // The YOLO mode the user selects keeps the same import uncapped.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "yolo", "ceiling_bytes": 1 }).to_string(),
        ],
    );
    let restored = root.join("restored.mov");
    let answer = run(
        &data,
        json!({
            "action": "import",
            "source": sequence.to_string_lossy(),
            "output": restored.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES), "{answer}");
    assert_eq!(answer["width"], json!(WIDTH as usize), "{answer}");
    assert_eq!(answer["height"], json!(HEIGHT as usize), "{answer}");
    assert!(
        restored.is_file(),
        "the uncapped import writes the source it was asked for"
    );

    // The pictures that were read back hold the colours they were written with.
    let picture = read_pcx(&sequence.join("frame0001.pcx"));
    assert_eq!(picture.width(), WIDTH);
    assert_eq!(picture.height(), HEIGHT);
    assert_eq!(&picture.rgb()[0..3], &[10, 20, 30]);
}

/// Importing a large real PCX file charges the encoded file allocation against
/// the active R16 budget before reading/decoding, keeps it leased across decode,
/// isolates the refusal from smaller imports, and succeeds when Standard room
/// or YOLO mode is configured.
#[test]
fn the_import_charges_a_large_pcx_file_against_the_memory_budget() {
    const LARGE_W: u32 = 1024;
    const LARGE_H: u32 = 1024;
    let scratch = Scratch::new("large-pcx-memory-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Build a real 1024x1024 RGBA32 PCX with alternating high-bit samples so
    // the product-encoded RLE file (~8 MiB) is larger than the decoded working
    // buffers (~4 MiB).
    let pixels = (LARGE_W * LARGE_H) as usize;
    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut alpha = Vec::with_capacity(pixels);
    for pixel in 0..pixels {
        let lo = if pixel % 2 == 0 { 0xC0u8 } else { 0xC1u8 };
        rgb.extend_from_slice(&[lo, lo ^ 0x03, lo ^ 0x05]);
        alpha.push(lo ^ 0x07);
    }
    let large_image = Image::new(LARGE_W, LARGE_H, rgb, Some(alpha)).expect("large image builds");
    let large_path = root.join("large.pcx");
    write_pcx(
        &large_path,
        &large_image,
        PixelFormat::Rgba32,
        Compression::Rle,
    );
    let file_len = fs::metadata(&large_path)
        .expect("large PCX exists on disk")
        .len();
    let scanline_bytes = (LARGE_W as u64).next_multiple_of(2) * 4;
    let working_bytes = scanline_bytes + (pixels as u64) * 4;
    assert!(
        file_len > working_bytes,
        "large PCX file ({file_len} B) must exceed decoded working size ({working_bytes} B)"
    );

    // A small real PCX file to verify scoped-failure isolation in Standard mode.
    let small_path = root.join("small.pcx");
    write_pcx(
        &small_path,
        &flat_picture(16, 16, [25, 50, 75]),
        PixelFormat::Rgb24,
        Compression::Rle,
    );

    // 1. Finite Standard ceiling above decoded working size (~4 MiB) but below
    //    the encoded file size (~8 MiB): import must refuse the file allocation
    //    before reading or decoding it.
    let below_file_ceiling = working_bytes + 1_048_576;
    assert!(below_file_ceiling < file_len);
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": below_file_ceiling
            })
            .to_string(),
        ],
    );
    let refused_file_out = root.join("refused-file.mov");
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": large_path.to_string_lossy(),
                "output": refused_file_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("memory budget") && refusal.contains(&file_len.to_string()),
        "refusal must charge the encoded file size ({file_len}) against the budget: {refusal}"
    );
    assert!(
        !refused_file_out.exists(),
        "refused large-file import must not write an output movie"
    );

    // 2. Scoped failure isolation: a smaller import still succeeds under the
    //    exact same finite Standard ceiling.
    let small_out = root.join("small.mov");
    let small_answer = run(
        &data,
        json!({
            "action": "import",
            "source": small_path.to_string_lossy(),
            "output": small_out.to_string_lossy(),
        }),
    );
    assert_eq!(small_answer["frames"], json!(1), "{small_answer}");
    assert_eq!(small_answer["width"], json!(16), "{small_answer}");
    assert_eq!(small_answer["height"], json!(16), "{small_answer}");
    assert!(small_out.is_file(), "smaller import succeeds cleanly");

    // 3. Finite Standard ceiling above file_len (~8 MiB) and above working_bytes
    //    (~4 MiB), yet below file_len + working_bytes (~12 MiB): file stays
    //    charged in the ledger while pcx::decode runs, so decode refuses against
    //    the reduced headroom (ceiling - file_len).
    let headroom_after_file = 1_048_576u64;
    let below_peak_ceiling = file_len + headroom_after_file;
    assert!(below_peak_ceiling < file_len + working_bytes);
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": below_peak_ceiling
            })
            .to_string(),
        ],
    );
    let refused_peak_out = root.join("refused-peak.mov");
    let peak_refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": large_path.to_string_lossy(),
                "output": refused_peak_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    // Remaining headroom during decode reflects both the encoded file lease and
    // the live collected file-list lease, so reported headroom is slightly
    // below `headroom_after_file` (by the single PathBuf entry lease).
    let reported_headroom = peak_refusal
        .split('(')
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|num| num.parse::<u64>().ok())
        .unwrap_or(u64::MAX);
    assert!(
        peak_refusal.contains("memory budget")
            && peak_refusal.contains(&working_bytes.to_string())
            && reported_headroom <= headroom_after_file
            && reported_headroom >= headroom_after_file.saturating_sub(4096),
        "decode refusal must reflect remaining headroom after file + path leases ({reported_headroom} vs {headroom_after_file}): {peak_refusal}"
    );
    assert!(
        !refused_peak_out.exists(),
        "refused peak import must not write an output movie"
    );

    // 4. Roomy Standard ceiling covering peak (32 MiB) imports the large PCX cleanly.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 32 * 1024 * 1024
            })
            .to_string(),
        ],
    );
    let standard_out = root.join("standard-large.mov");
    let standard_answer = run(
        &data,
        json!({
            "action": "import",
            "source": large_path.to_string_lossy(),
            "output": standard_out.to_string_lossy(),
        }),
    );
    assert_eq!(standard_answer["frames"], json!(1), "{standard_answer}");
    assert_eq!(
        standard_answer["width"],
        json!(LARGE_W as usize),
        "{standard_answer}"
    );
    assert_eq!(
        standard_answer["height"],
        json!(LARGE_H as usize),
        "{standard_answer}"
    );
    assert_eq!(
        standard_answer["alpha_written"],
        json!(true),
        "{standard_answer}"
    );
    assert!(
        standard_out.is_file() && fs::metadata(&standard_out).unwrap().len() > 0,
        "roomy Standard import writes a nonempty movie"
    );

    // 5. YOLO mode with the tight ceiling still configured imports the same
    //    large PCX uncapped and preserves real pixel and alpha samples.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": below_file_ceiling
            })
            .to_string(),
        ],
    );
    let yolo_out = root.join("yolo-large.mov");
    let yolo_answer = run(
        &data,
        json!({
            "action": "import",
            "source": large_path.to_string_lossy(),
            "output": yolo_out.to_string_lossy(),
        }),
    );
    assert_eq!(yolo_answer["frames"], json!(1), "{yolo_answer}");
    assert_eq!(
        yolo_answer["width"],
        json!(LARGE_W as usize),
        "{yolo_answer}"
    );
    assert_eq!(
        yolo_answer["height"],
        json!(LARGE_H as usize),
        "{yolo_answer}"
    );
    assert_eq!(yolo_answer["alpha_written"], json!(true), "{yolo_answer}");
    assert!(
        yolo_out.is_file() && fs::metadata(&yolo_out).unwrap().len() > 0,
        "YOLO import writes a nonempty movie"
    );

    // Round-trip the imported large MOV back through PCX export and verify samples.
    let reexported = root.join("reexported");
    let export_answer = export(
        &data,
        &yolo_out,
        &reexported,
        json!({
            "pixel_format": "rgba32",
            "compression": "rle",
            "alpha": "keep",
        }),
    );
    assert_eq!(export_answer["frames"], json!(1), "{export_answer}");
    let checked =
        pcx::decode_file(&reexported.join("frame0001.pcx")).expect("re-exported large PCX decodes");
    assert_eq!(checked.width(), LARGE_W);
    assert_eq!(checked.height(), LARGE_H);
    assert_eq!(checked.colour(0), [0xC0, 0xC3, 0xC5]);
    assert_eq!(checked.colour(1), [0xC1, 0xC2, 0xC4]);
    let checked_alpha = checked.alpha().expect("re-exported alpha plane");
    assert_eq!(checked_alpha[0], 0xC7);
    assert_eq!(checked_alpha[1], 0xC6);
}

/// Exporting a multi-frame real movie accounts for per-worker batch buffers,
/// `pcx::encode` scanline and output leases, and live collected `Encoded`
/// results against the active R16 memory budget:
/// - refuses cleanly when headroom covers only the reader and cannot fit even
///   one worker's batch + encode peak;
/// - isolates that refusal so a smaller movie still exports cleanly under the
///   same Standard ceiling;
/// - scales down concurrent worker count when Standard headroom fits a single
///   worker but not full multicore concurrency;
/// - runs uncapped in YOLO mode while producing verified round-trip frames.
#[test]
fn the_export_accounts_for_encode_buffers_and_worker_count_in_memory_budget() {
    const EXP_W: u32 = 256;
    const EXP_H: u32 = 256;
    const EXP_FRAMES: usize = 4;
    let scratch = Scratch::new("export-memory-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Build a real 4-frame 256x256 uncompressed RGBA movie whose alternating
    // high-bit samples force worst-case ~2x PCX RLE expansion on every frame.
    let pixels = (EXP_W * EXP_H) as usize;
    let mut pictures = Vec::with_capacity(EXP_FRAMES);
    for frame in 0..EXP_FRAMES {
        let mut colours = Vec::with_capacity(pixels);
        let mut alpha = Vec::with_capacity(pixels);
        let tag = (frame as u8) & 0x07;
        for pixel in 0..pixels {
            let lo = if pixel % 2 == 0 { 0xC0u8 } else { 0xC1u8 };
            let r = lo ^ tag;
            let g = lo ^ 0x08;
            let b = lo ^ 0x10;
            let a = lo ^ 0x18;
            colours.push(Colour::new(
                u16::from(r) * 257,
                u16::from(g) * 257,
                u16::from(b) * 257,
            ));
            alpha.push(u16::from(a) * 257);
        }
        pictures.push(
            Picture::with_alpha(EXP_W, EXP_H, colours, Some(alpha))
                .expect("export budget fixture picture builds"),
        );
    }
    let large_movie = root.join("large.mov");
    write_uncompressed_rgba(&large_movie, &pictures);

    // Build a small 1-frame 16x16 movie to verify scoped-failure isolation.
    let small_pic = Picture::with_alpha(
        16,
        16,
        vec![Colour::new(0x40 * 257, 0x80 * 257, 0xC0 * 257); 256],
        Some(vec![65_535; 256]),
    )
    .expect("small fixture builds");
    let small_movie = root.join("small.mov");
    write_uncompressed_rgba(&small_movie, &[small_pic]);

    // Streaming reader base peak for 256x256 (512 KiB/frame):
    //   reader_peak = 5 * frame (~2.5 MiB) + index (~640 B)
    //   decode_group_bytes = 1 uncompressed b64a packet (512 KiB)
    //   total reader_lease ~= 3.0 MiB
    // One worker slot (streaming cache + batch + RGBA conversion + worst-case
    // Rgba32 RLE scanline 256 KiB + output 512 KiB) ~= 2.0 MiB.
    // So 3.5 MiB fits reader_lease (~3.0 MiB) cleanly, yet cannot admit even
    // 1 worker's batch + encode peak (~2.0 MiB).
    let reader_only_ceiling = 3_670_016u64; // 3.5 MiB
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": reader_only_ceiling
            })
            .to_string(),
        ],
    );
    let refused_dir = root.join("refused-export");
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": large_movie.to_string_lossy(),
                "output": refused_dir.to_string_lossy(),
                "pixel_format": "rgba32",
                "compression": "rle",
                "alpha": "keep",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("memory budget") && refusal.contains("encoding"),
        "export refusal must charge worker encode slot against the memory budget: {refusal}"
    );
    assert!(
        !refused_dir.exists(),
        "refused export must not create the output folder or partial files"
    );

    // Scoped failure isolation: the small movie exports cleanly under the exact
    // same 3.5 MiB Standard ceiling.
    let small_out = root.join("small-export");
    let small_answer = export(
        &data,
        &small_movie,
        &small_out,
        json!({
            "pixel_format": "rgba32",
            "compression": "rle",
            "alpha": "keep",
        }),
    );
    assert_eq!(small_answer["frames"], json!(1), "{small_answer}");
    let small_decoded = read_pcx(&small_out.join("frame0001.pcx"));
    assert_eq!(small_decoded.colour(0), [0x40, 0x80, 0xC0]);

    // Single-worker Standard ceiling (~5.5 MiB): fits reader (~3.0 MiB) plus
    // 1 worker (~2.0 MiB) while staying well below 4 concurrent workers
    // (~11.0 MiB). Export must scale workers down to fit and write all 4 frames.
    let single_worker_ceiling = 5_767_168u64; // 5.5 MiB
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": single_worker_ceiling
            })
            .to_string(),
        ],
    );
    let budgeted_out = root.join("budgeted-export");
    let budgeted_answer = export(
        &data,
        &large_movie,
        &budgeted_out,
        json!({
            "pixel_format": "rgba32",
            "compression": "rle",
            "alpha": "keep",
        }),
    );
    assert_eq!(
        budgeted_answer["frames"],
        json!(EXP_FRAMES),
        "{budgeted_answer}"
    );
    assert_eq!(budgeted_answer["width"], json!(EXP_W as usize));
    assert_eq!(budgeted_answer["height"], json!(EXP_H as usize));
    assert_eq!(budgeted_answer["exact"], json!(true));
    for frame in 0..EXP_FRAMES {
        let decoded = read_pcx(&budgeted_out.join(format!("frame{:04}.pcx", frame + 1)));
        let tag = (frame as u8) & 0x07;
        assert_eq!(decoded.colour(0), [0xC0 ^ tag, 0xC0 ^ 0x08, 0xC0 ^ 0x10]);
        assert_eq!(decoded.colour(1), [0xC1 ^ tag, 0xC1 ^ 0x08, 0xC1 ^ 0x10]);
        let alpha = decoded.alpha().expect("exported alpha plane");
        assert_eq!(alpha[0], 0xC0 ^ 0x18);
        assert_eq!(alpha[1], 0xC1 ^ 0x18);
    }

    // YOLO mode with a 1-byte ceiling lifts software budget refusals and
    // exports all 4 frames cleanly.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": 1
            })
            .to_string(),
        ],
    );
    let yolo_out = root.join("yolo-export");
    let yolo_answer = export(
        &data,
        &large_movie,
        &yolo_out,
        json!({
            "pixel_format": "rgba32",
            "compression": "rle",
            "alpha": "keep",
        }),
    );
    assert_eq!(yolo_answer["frames"], json!(EXP_FRAMES), "{yolo_answer}");
    assert_eq!(yolo_answer["exact"], json!(true));
    let yolo_last = read_pcx(&yolo_out.join("frame0004.pcx"));
    assert_eq!(yolo_last.colour(0), [0xC0 ^ 3, 0xC0 ^ 0x08, 0xC0 ^ 0x10]);
    assert_eq!(yolo_last.alpha().expect("yolo alpha")[0], 0xC0 ^ 0x18);
}

/// Exporting a high-cardinality movie (every pixel a unique 24-bit colour) in
/// `palette8` mode through the public CLI operation accounts for the real
/// Palette8 quantisation peak (`pixel_colour` + `colours` + `HashMap` growth):
/// - refuses a Standard ceiling that would have fit the old 13 B/px formula
///   but cannot hold the true Palette8 quantisation peak;
/// - isolates that refusal so a smaller movie still exports cleanly under the
///   same Standard ceiling;
/// - succeeds when the Standard ceiling covers reader + 1 true Palette8 worker
///   slot, writing valid decodable `Palette8` PCX frames;
/// - succeeds uncapped in YOLO mode.
#[test]
fn the_export_accounts_for_high_cardinality_palette8_peak_in_memory_budget() {
    const W: u32 = 256;
    const H: u32 = 256;
    const EXP_FRAMES: usize = 3;
    let scratch = Scratch::new("palette8-high-cardinality-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Build a real 3-frame 256x256 movie where every frame has 65,536 distinct
    // 24-bit RGB colours (maximum cardinality for 256x256).
    let pixels = (W * H) as usize;
    let mut pictures = Vec::with_capacity(EXP_FRAMES);
    for frame in 0..EXP_FRAMES {
        let mut colours = Vec::with_capacity(pixels);
        let shift = (frame as u8).wrapping_mul(53);
        for p in 0..pixels {
            let r = ((p & 0xFF) as u8).wrapping_add(shift);
            let g = (((p >> 8) & 0xFF) as u8).wrapping_add(shift);
            let b = (((p.wrapping_mul(37) >> 4) & 0xFF) as u8) ^ shift;
            colours.push(Colour::new(
                u16::from(r) * 257,
                u16::from(g) * 257,
                u16::from(b) * 257,
            ));
        }
        pictures.push(
            Picture::with_alpha(W, H, colours, Some(vec![65_535; pixels]))
                .expect("high-cardinality fixture picture builds"),
        );
    }
    let high_card_movie = root.join("high-cardinality.mov");
    write_uncompressed_rgba(&high_card_movie, &pictures);

    let small_pic = Picture::with_alpha(
        16,
        16,
        vec![Colour::new(0x20 * 257, 0x60 * 257, 0xA0 * 257); 256],
        Some(vec![65_535; 256]),
    )
    .expect("small picture builds");
    let small_movie = root.join("small.mov");
    write_uncompressed_rgba(&small_movie, &[small_pic]);

    // Streaming reader base peak (~3.0 MiB) + non_encode_slot (~1.25 MiB):
    // - Old 13 B/px Palette8 peak was ~0.81 MiB -> old 1-worker total ~5.06 MiB.
    // - True Palette8 peak (pixel_colour + colours + HashMap rehash) is ~2.19 MiB
    //   -> true 1-worker total ~6.44 MiB.
    // A 5.5 MiB Standard ceiling sits strictly above the old underestimated
    // single-worker peak yet below the true high-cardinality peak.
    let pal_peak =
        pcx::encode_peak_bytes(W, H, PixelFormat::Palette8, Compression::Rle).expect("peak");
    assert!(
        pal_peak > (pixels as u64) * 30,
        "true Palette8 peak is {pal_peak}"
    );
    let underestimated_ceiling = 5_767_168u64; // 5.5 MiB
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": underestimated_ceiling
            })
            .to_string(),
        ],
    );
    let refused_dir = root.join("refused-pal8");
    let refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "export",
                "source": high_card_movie.to_string_lossy(),
                "output": refused_dir.to_string_lossy(),
                "pixel_format": "palette8",
                "compression": "rle",
                "alpha": "discard",
            })
            .to_string(),
        ],
    );
    assert!(
        refusal.contains("memory budget") && refusal.contains("encoding"),
        "high-cardinality Palette8 export must refuse underestimated Standard ceiling: {refusal}"
    );
    assert!(
        !refused_dir.exists(),
        "refused Palette8 export must not create the output folder"
    );

    // Scoped failure isolation: a smaller movie exports cleanly in palette8
    // under the exact same 5.5 MiB Standard ceiling.
    let small_out = root.join("small-pal8");
    let small_answer = export(
        &data,
        &small_movie,
        &small_out,
        json!({
            "pixel_format": "palette8",
            "compression": "rle",
            "alpha": "discard",
        }),
    );
    assert_eq!(small_answer["frames"], json!(1), "{small_answer}");
    assert_eq!(small_answer["exact"], json!(true));

    // A 7.5 MiB Standard ceiling covers reader (~3.0 MiB) + 1 true Palette8
    // worker (~3.5 MiB), while scaling down concurrency below 3 workers.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 7_864_320u64
            })
            .to_string(),
        ],
    );
    let standard_out = root.join("standard-pal8");
    let standard_answer = export(
        &data,
        &high_card_movie,
        &standard_out,
        json!({
            "pixel_format": "palette8",
            "compression": "rle",
            "alpha": "discard",
        }),
    );
    assert_eq!(
        standard_answer["frames"],
        json!(EXP_FRAMES),
        "{standard_answer}"
    );
    assert_eq!(standard_answer["pixel_format"], json!("palette8"));
    assert_eq!(
        standard_answer["exact"],
        json!(false),
        "65,536 distinct colours require lossy median cut"
    );
    for frame in 0..EXP_FRAMES {
        let decoded = read_pcx(&standard_out.join(format!("frame{:04}.pcx", frame + 1)));
        assert_eq!(decoded.format, PixelFormat::Palette8);
        assert_eq!(decoded.width(), W);
        assert_eq!(decoded.height(), H);
    }

    // YOLO mode exports the same high-cardinality movie uncapped even under a
    // 1-byte configured ceiling.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": 1
            })
            .to_string(),
        ],
    );
    let yolo_out = root.join("yolo-pal8");
    let yolo_answer = export(
        &data,
        &high_card_movie,
        &yolo_out,
        json!({
            "pixel_format": "palette8",
            "compression": "rle",
            "alpha": "discard",
        }),
    );
    assert_eq!(yolo_answer["frames"], json!(EXP_FRAMES), "{yolo_answer}");
    let decoded = read_pcx(&yolo_out.join("frame0003.pcx"));
    assert_eq!(decoded.format, PixelFormat::Palette8);
    assert_eq!(decoded.width(), W);
    assert_eq!(decoded.height(), H);
}

/// Importing a large folder of real PCX files and/or a large manifest sidecar
/// through the public CLI operation charges `collect_pcx_files`,
/// `Manifest::load`, and `Manifest::save` against the active R16 memory
/// budget, isolates refusals so smaller folders still succeed under the same
/// ceiling, and runs uncapped in YOLO mode.
#[test]
fn the_import_accounts_for_large_folder_and_manifest_in_memory_budget() {
    const LARGE_COUNT: usize = 1_500;
    let scratch = Scratch::new("large-folder-manifest-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Encode one real 8x8 RGB24 PCX picture once and copy it into a 1,500-file
    // folder so each individual picture is tiny (~200 B) while the folder's
    // collected path list + JSON report exceeds 500 KiB.
    let tiny_encoded = pcx::encode(
        &flat_picture(8, 8, [30, 90, 150]),
        PixelFormat::Rgb24,
        Compression::Rle,
    )
    .expect("tiny PCX encodes");
    let tiny_bytes = tiny_encoded.bytes().to_vec();
    drop(tiny_encoded);

    let large_dir = root.join("large-folder");
    fs::create_dir_all(&large_dir).expect("large folder created");
    for i in 1..=LARGE_COUNT {
        fs::write(large_dir.join(format!("frame{i:06}.pcx")), &tiny_bytes).expect("frame written");
    }

    // Small 2-frame folder for scoped-failure isolation.
    let small_dir = root.join("small-folder");
    fs::create_dir_all(&small_dir).expect("small folder created");
    for i in 1..=2usize {
        fs::write(small_dir.join(format!("frame{i:04}.pcx")), &tiny_bytes)
            .expect("small frame written");
    }

    // Small 2-frame folder accompanied by a large (~400 KiB) valid manifest
    // sidecar recording rate [24, 1] and 4,000 entries.
    let large_manifest_dir = root.join("large-manifest-folder");
    fs::create_dir_all(&large_manifest_dir).expect("large manifest folder created");
    for i in 1..=2usize {
        fs::write(
            large_manifest_dir.join(format!("frame{i:04}.pcx")),
            &tiny_bytes,
        )
        .expect("manifest test frame written");
    }
    let dummy_hash = "b".repeat(64);
    let mut manifest_json = String::from("{\n  \"files\": {\n");
    for i in 0..4_000usize {
        if i > 0 {
            manifest_json.push_str(",\n");
        }
        manifest_json.push_str(&format!("    \"frame{i:06}.pcx\": \"{dummy_hash}\""));
    }
    manifest_json.push_str("\n  },\n  \"rate\": [24, 1]\n}\n");
    let large_manifest_len = manifest_json.len() as u64;
    assert!(
        large_manifest_len > 300 * 1024,
        "large manifest fixture must exceed 300 KiB ({large_manifest_len})"
    );
    fs::write(
        large_manifest_dir.join(".pcx-sequence.json"),
        &manifest_json,
    )
    .expect("large manifest written");

    // 1. Finite Standard ceiling = 128 KiB: plenty for individual 8x8 PCX
    //    files (~2 KiB peak), yet smaller than the 1,500-file collected path
    //    list (~600+ KiB) and smaller than the 400 KiB manifest sidecar.
    let tight_ceiling = 128 * 1024u64;
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": tight_ceiling
            })
            .to_string(),
        ],
    );

    // 1a. Large folder import is refused during collect_pcx_files.
    let refused_folder_out = root.join("refused-large-folder.mov");
    let folder_refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": large_dir.to_string_lossy(),
                "output": refused_folder_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        folder_refusal.contains("the file list") && folder_refusal.contains("memory budget"),
        "large folder import must refuse collect_pcx_files against memory budget: {folder_refusal}"
    );
    assert!(
        !refused_folder_out.exists(),
        "refused large-folder import must not write an output movie"
    );

    // 1b. Large manifest sidecar import is refused during Manifest::load
    //     (never silently bypassed by load_lenient).
    let refused_manifest_out = root.join("refused-large-manifest.mov");
    let manifest_refusal = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": large_manifest_dir.to_string_lossy(),
                "output": refused_manifest_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        manifest_refusal.contains("manifest") && manifest_refusal.contains("memory budget"),
        "large manifest import must refuse Manifest::load against memory budget: {manifest_refusal}"
    );
    assert!(
        !refused_manifest_out.exists(),
        "refused large-manifest import must not write an output movie"
    );

    // 1c. Scoped failure isolation: the small 2-frame folder imports cleanly
    //     under the exact same 128 KiB Standard ceiling.
    let small_out = root.join("small-folder.mov");
    let small_answer = run(
        &data,
        json!({
            "action": "import",
            "source": small_dir.to_string_lossy(),
            "output": small_out.to_string_lossy(),
        }),
    );
    assert_eq!(small_answer["frames"], json!(2), "{small_answer}");
    assert_eq!(small_answer["width"], json!(8));
    assert_eq!(small_answer["height"], json!(8));
    assert!(small_out.is_file());

    // 2. Roomy Standard ceiling (16 MiB) admits both the large manifest folder
    //    (preserving its 24/1 rate) and the 1,500-file large folder.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 16 * 1024 * 1024
            })
            .to_string(),
        ],
    );
    let manifest_ok_out = root.join("large-manifest-ok.mov");
    let manifest_ok = run(
        &data,
        json!({
            "action": "import",
            "source": large_manifest_dir.to_string_lossy(),
            "output": manifest_ok_out.to_string_lossy(),
        }),
    );
    assert_eq!(manifest_ok["frames"], json!(2), "{manifest_ok}");
    assert_eq!(manifest_ok["fps"], json!(24));
    assert_eq!(manifest_ok["fps_denominator"], json!(1));
    assert!(manifest_ok_out.is_file());

    let large_ok_out = root.join("large-folder-ok.mov");
    let large_ok = run(
        &data,
        json!({
            "action": "import",
            "source": large_dir.to_string_lossy(),
            "output": large_ok_out.to_string_lossy(),
        }),
    );
    assert_eq!(large_ok["frames"], json!(LARGE_COUNT), "{large_ok}");
    assert_eq!(large_ok["width"], json!(8));
    assert_eq!(large_ok["height"], json!(8));
    assert!(large_ok_out.is_file() && fs::metadata(&large_ok_out).unwrap().len() > 0);
    // Verify the destination sidecar manifest written by Manifest::save is valid JSON.
    let saved_sidecar = fs::read_to_string(root.join(".large-folder-ok.mov.pcx-sequence.json"))
        .expect("destination sidecar manifest written");
    let parsed_sidecar: Value =
        serde_json::from_str(&saved_sidecar).expect("saved sidecar is valid JSON");
    assert!(parsed_sidecar["files"]["large-folder-ok.mov"].is_string());

    // 3. YOLO mode with a 1-byte ceiling imports the 1,500-file folder uncapped.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": 1
            })
            .to_string(),
        ],
    );
    let yolo_large_out = root.join("yolo-large-folder.mov");
    let yolo_large = run(
        &data,
        json!({
            "action": "import",
            "source": large_dir.to_string_lossy(),
            "output": yolo_large_out.to_string_lossy(),
        }),
    );
    assert_eq!(yolo_large["frames"], json!(LARGE_COUNT), "{yolo_large}");
    assert!(yolo_large_out.is_file() && fs::metadata(&yolo_large_out).unwrap().len() > 0);
}

/// The manifest write buffer is runtime-configurable across CLI, persisted
/// `settings_registry`, and served RPC (never hard-capped at 64 KiB) and is
/// uncapped in YOLO mode. Invalid buffer values fail locally without affecting
/// subsequent valid operations.
#[test]
fn the_manifest_write_buffer_is_runtime_configurable_and_uncapped_in_yolo() {
    let scratch = Scratch::new("manifest-write-buffer-config");
    let root = scratch.path();
    let data = scratch.data();

    // Create a 1,000-frame uncompressed movie (tiny 4x4 frames) so the exported
    // `.pcx-sequence.json` manifest exceeds 64 KiB (~90 KiB) on real media.
    const FRAME_COUNT: usize = 900;
    let frame = Picture::with_alpha(4, 4, vec![Colour::new(0x40_00, 0x80_00, 0xC0_00); 16], None)
        .expect("tiny picture built");
    let pictures = vec![frame; FRAME_COUNT];
    let source = root.join("tiny-900.mov");
    write_uncompressed_rgba(&source, &pictures);

    // 1. Default Standard mode uses 64 KiB for a > 64 KiB manifest.
    let out_std = root.join("seq-std");
    let std_answer = export(
        &data,
        &source,
        &out_std,
        json!({ "pixel_format": "rgb24", "compression": "rle" }),
    );
    let manifest_len = fs::metadata(out_std.join(".pcx-sequence.json"))
        .expect("exported manifest exists")
        .len();
    assert!(
        manifest_len > 64 * 1024,
        "exported manifest must exceed 64 KiB (actual {manifest_len})"
    );
    assert_eq!(
        std_answer["manifest_write_buffer_bytes"],
        json!(64 * 1024),
        "Standard automatic default must use 64 KiB: {std_answer}"
    );

    // 2. Explicit CLI override > 64 KiB (128 KiB) is honoured with no 64 KiB cap.
    let out_wide = root.join("seq-wide");
    let wide_answer = export(
        &data,
        &source,
        &out_wide,
        json!({
            "pixel_format": "rgb24",
            "compression": "rle",
            "manifest_write_buffer_bytes": 131_072
        }),
    );
    let wide_expected = manifest_len.min(131_072);
    assert_eq!(
        wide_answer["manifest_write_buffer_bytes"],
        json!(wide_expected),
        "explicit 128 KiB buffer must not be capped at 64 KiB: {wide_answer}"
    );
    assert!(wide_expected > 64 * 1024);

    // 3. Persisted `pcx_sequence.manifest_write_buffer_bytes` setting drives
    //    subsequent CLI and served RPC calls.
    cli_ok(
        &data,
        &[
            "--settings-set",
            "pcx_sequence.manifest_write_buffer_bytes=4096",
        ],
    );
    let server = Server::start(&data);
    let out_rpc_small = root.join("seq-rpc-small");
    let rpc_answer = server.call(
        "pcx_sequence",
        json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": out_rpc_small.to_string_lossy(),
            "pixel_format": "rgb24",
            "compression": "rle"
        }),
    );
    assert_eq!(rpc_answer["isError"], false, "{rpc_answer}");
    let rpc_payload: Value =
        serde_json::from_str(&answer_text(&rpc_answer)).expect("RPC response JSON");
    assert_eq!(
        rpc_payload["manifest_write_buffer_bytes"],
        json!(4096),
        "persisted 4 KiB buffer setting must govern served RPC export: {rpc_payload}"
    );

    // 4. Scoped refusal: negative buffer size fails locally without degrading RPC.
    let bad_rpc = server.call(
        "pcx_sequence",
        json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": root.join("seq-bad").to_string_lossy(),
            "manifest_write_buffer_bytes": -5
        }),
    );
    assert_eq!(
        bad_rpc["isError"], true,
        "negative buffer size must be refused"
    );
    assert!(!root.join("seq-bad").exists());

    // Subsequent valid RPC call succeeds cleanly in the same server process.
    let out_rpc_after = root.join("seq-rpc-after");
    let recovered = server.call(
        "pcx_sequence",
        json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": out_rpc_after.to_string_lossy(),
            "frame_count": 2,
            "manifest_write_buffer_bytes": 4096
        }),
    );
    assert_eq!(
        recovered["isError"], false,
        "RPC stays healthy after scoped refusal: {recovered}"
    );
    drop(server);

    // 5. YOLO mode lifts the buffer cap completely (even with the persisted
    //    4096 setting still stored), using the full serialized manifest length.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": 1
            })
            .to_string(),
        ],
    );
    let out_yolo = root.join("seq-yolo");
    let yolo_answer = export(
        &data,
        &source,
        &out_yolo,
        json!({ "pixel_format": "rgb24", "compression": "rle" }),
    );
    let yolo_manifest_len = fs::metadata(out_yolo.join(".pcx-sequence.json"))
        .expect("YOLO manifest exists")
        .len();
    assert_eq!(
        yolo_answer["manifest_write_buffer_bytes"],
        json!(yolo_manifest_len),
        "YOLO mode must lift manifest write buffer cap to full serialized length: {yolo_answer}"
    );
    assert!(yolo_manifest_len > 64 * 1024);
}

/// Escaped-string manifests are charged before allocation through the public
/// CLI import path, refused cleanly under a tight Standard ceiling, and
/// accepted under a roomy ceiling or YOLO mode.
#[test]
fn escaped_manifest_strings_are_accounted_in_cli_import() {
    let scratch = Scratch::new("escaped-manifest-cli-budget");
    let root = scratch.path();
    let data = scratch.data();

    let src_dir = root.join("escaped-folder");
    fs::create_dir_all(&src_dir).expect("folder created");
    let frame = flat_picture(8, 8, [64, 128, 192]);
    write_pcx(
        &src_dir.join("frame0001.pcx"),
        &frame,
        PixelFormat::Rgb24,
        Compression::Rle,
    );

    // Build a manifest with ~80 KiB of escaped string entries (each entry uses
    // `\u0061` escapes so it would previously allocate unleased temporaries).
    let mut entries = Vec::with_capacity(400);
    let escaped_digest = format!("\\u0061{}", "f".repeat(120));
    for i in 0..400usize {
        entries.push(format!("\"frame\\u005f{i:06}.pcx\":\"{escaped_digest}\""));
    }
    let manifest_body = format!("{{\"files\":{{{}}},\"rate\":[30,1]}}", entries.join(","));
    fs::write(src_dir.join(".pcx-sequence.json"), &manifest_body)
        .expect("escaped manifest written");
    let manifest_len = manifest_body.len() as u64;

    // Ceiling covers raw manifest + 4 KiB, too small for parsed entries + BTree nodes.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": manifest_len + 4096
            })
            .to_string(),
        ],
    );
    let refused_out = root.join("escaped-refused.mov");
    let err = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": src_dir.to_string_lossy(),
                "output": refused_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("manifest") && err.contains("memory budget"),
        "tight ceiling must refuse escaped manifest against memory budget: {err}"
    );
    assert!(!refused_out.exists());

    // Roomy ceiling imports cleanly and preserves the manifest rate (30/1).
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 16 * 1024 * 1024
            })
            .to_string(),
        ],
    );
    let ok_out = root.join("escaped-ok.mov");
    let ok = run(
        &data,
        json!({
            "action": "import",
            "source": src_dir.to_string_lossy(),
            "output": ok_out.to_string_lossy(),
        }),
    );
    assert_eq!(ok["frames"], json!(1), "{ok}");
    assert_eq!(ok["fps"], json!(30), "{ok}");
    assert!(ok_out.is_file());
}

/// Deeply nested skipped JSON containers in `.pcx-sequence.json` reserve their
/// explicit nesting stack against the active R16 host-memory budget through
/// the public CLI import path, refusing cleanly under a tight Standard ceiling
/// and succeeding under a roomy ceiling or YOLO mode.
#[test]
fn deeply_nested_manifest_skip_stack_is_accounted_in_cli_import() {
    let scratch = Scratch::new("deep-manifest-skip-stack-cli");
    let root = scratch.path();
    let data = scratch.data();

    let src_dir = root.join("deep-folder");
    fs::create_dir_all(&src_dir).expect("folder created");
    let frame = flat_picture(8, 8, [32, 96, 160]);
    write_pcx(
        &src_dir.join("frame0001.pcx"),
        &frame,
        PixelFormat::Rgb24,
        Compression::Rle,
    );

    const DEPTH: usize = 65_536;
    let mut manifest_body = String::with_capacity(2 * DEPTH + 64);
    manifest_body.push_str("{\"rate\":[30,1],\"deep\":");
    for _ in 0..DEPTH {
        manifest_body.push('[');
    }
    for _ in 0..DEPTH {
        manifest_body.push(']');
    }
    manifest_body.push('}');
    fs::write(src_dir.join(".pcx-sequence.json"), &manifest_body).expect("deep manifest written");
    let manifest_len = manifest_body.len() as u64;

    // Ceiling admits the raw manifest buffer plus 4 KiB, but NOT the 65 536-byte
    // explicit skip_value nesting stack (and its doubling transient peak).
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": manifest_len + 4096
            })
            .to_string(),
        ],
    );
    let refused_out = root.join("deep-refused.mov");
    let err = cli_fails(
        &data,
        &[
            "--pcx-sequence",
            &json!({
                "action": "import",
                "source": src_dir.to_string_lossy(),
                "output": refused_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("manifest") && err.contains("memory budget"),
        "tight ceiling must refuse deep skip_value stack against memory budget: {err}"
    );
    assert!(!refused_out.exists());

    // Roomy Standard ceiling imports cleanly and preserves the manifest rate.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 16 * 1024 * 1024
            })
            .to_string(),
        ],
    );
    let ok_out = root.join("deep-ok.mov");
    let ok = run(
        &data,
        json!({
            "action": "import",
            "source": src_dir.to_string_lossy(),
            "output": ok_out.to_string_lossy(),
        }),
    );
    assert_eq!(ok["frames"], json!(1), "{ok}");
    assert_eq!(ok["fps"], json!(30), "{ok}");
    assert!(ok_out.is_file());

    // YOLO mode lifts the ceiling and imports cleanly.
    cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo",
                "ceiling_bytes": 1
            })
            .to_string(),
        ],
    );
    let yolo_out = root.join("deep-yolo.mov");
    let yolo = run(
        &data,
        json!({
            "action": "import",
            "source": src_dir.to_string_lossy(),
            "output": yolo_out.to_string_lossy(),
        }),
    );
    assert_eq!(yolo["frames"], json!(1), "{yolo}");
    assert_eq!(yolo["fps"], json!(30), "{yolo}");
    assert!(yolo_out.is_file());
}
