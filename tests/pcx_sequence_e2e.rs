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
    fs::write(path, &encoded.bytes).expect("the picture is written");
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
    assert_eq!(answer["exact"], json!(true));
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
        assert_eq!(decoded.format, PixelFormat::Rgba32, "the picture {name} is a 32 bit picture");
        assert_eq!(decoded.compression, Compression::Rle, "the picture {name} is run length coded");
        assert_eq!(decoded.image.width, WIDTH, "the picture {name} keeps its width");
        assert_eq!(decoded.image.height, HEIGHT, "the picture {name} keeps its height");
        let alpha = decoded
            .image
            .alpha
            .as_ref()
            .unwrap_or_else(|| panic!("the picture {name} carries its alpha plane"));
        for pixel in 0..PIXELS {
            let x = (pixel % WIDTH as usize) as u32;
            assert_eq!(
                decoded.image.rgb[pixel * 3..pixel * 3 + 3],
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
            assert_eq!(answer["exact"], json!(true), "{answer}");

            let name = &written_names(&answer)[0];
            let path = output.join(name);
            let bytes = fs::read(&path).expect("the picture is there");
            assert_eq!(bytes[0], pcx::MANUFACTURER, "the picture carries the PCX byte");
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
            assert_eq!(decoded.image.width, WIDTH);
            assert_eq!(decoded.image.height, HEIGHT);
            for pixel in 0..PIXELS {
                assert_eq!(
                    decoded.image.rgb[pixel * 3..pixel * 3 + 3],
                    expected_rgb(),
                    "the {format} picture pixel {pixel} keeps its colour"
                );
            }
            // Only the 32 bit format can hold the alpha channel, and the
            // report says so.
            if format == "rgba32" {
                assert_eq!(answer["alpha_written"], json!(true), "{answer}");
                assert!(decoded.image.alpha.is_some(), "the {format} picture carries its alpha");
            } else {
                assert_eq!(answer["alpha_written"], json!(false), "{answer}");
                assert!(
                    decoded.image.alpha.is_none(),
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
        .image
        .alpha
        .as_ref()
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
        decoded.image.alpha.is_none(),
        "the picture carries no alpha plane"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.image.rgb[pixel * 3..pixel * 3 + 3], expected_rgb());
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
        .image
        .alpha
        .as_ref()
        .expect("the 32 bit picture carries an alpha plane");
    assert!(
        alpha.iter().all(|sample| *sample == 255),
        "the dropped alpha channel is written as opaque"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.image.rgb[pixel * 3..pixel * 3 + 3], expected_rgb());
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
    let alpha = decoded.image.alpha.expect("the picture carries its alpha");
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
    let first_alpha = first.image.alpha.expect("the picture carries its alpha");
    let last_alpha = last.image.alpha.expect("the picture carries its alpha");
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
    assert!(
        !output.exists(),
        "no refused export wrote a file"
    );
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
fn a_saved_setting_names_the_choice() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    cli_ok(&data, &["--settings-set", "pcx_sequence.pixel_format=palette8"]);
    let output = root.join("saved");
    let answer = export(&data, &source, &output, json!({ "alpha": "discard" }));
    assert_eq!(answer["pixel_format"], json!("palette8"));
    assert_eq!(answer["compression"], json!("rle"));
    let decoded = read_pcx(&output.join("frame0001.pcx"));
    assert_eq!(decoded.format, PixelFormat::Palette8);
    for pixel in 0..PIXELS {
        assert_eq!(decoded.image.rgb[pixel * 3..pixel * 3 + 3], expected_rgb());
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
        vec![
            "frame0001.pcx",
            "frame0002.pcx",
            "frame0003.pcx",
        ]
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
        assert_eq!(before.image.width, after.image.width);
        assert_eq!(before.image.height, after.image.height);
        let before_alpha = before.image.alpha.expect("the picture carries its alpha");
        let after_alpha = after.image.alpha.expect("the picture carries its alpha");
        for pixel in 0..PIXELS {
            let x = (pixel % WIDTH as usize) as u32;
            assert_eq!(
                after.image.rgb[pixel * 3..pixel * 3 + 3],
                before.image.rgb[pixel * 3..pixel * 3 + 3],
                "the picture {name} pixel {pixel} keeps its colour through the import"
            );
            assert_eq!(
                before_alpha[pixel],
                expected_alpha(frame, x),
                "the written picture {name} pixel {pixel} holds the alpha of its frame"
            );
            assert_eq!(
                after_alpha[pixel],
                before_alpha[pixel],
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
    assert!(restored.is_file(), "the import writes the source it was asked for");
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
        .map(|entry| entry.expect("an entry").file_name().to_string_lossy().to_string())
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
    assert!(owned.is_file(), "the import writes the source it was asked for");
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
    assert_eq!(decoded.image.width, WIDTH);
    assert_eq!(decoded.image.height, HEIGHT);
    assert!(
        decoded.image.alpha.is_some(),
        "the served picture carries its alpha plane"
    );
    for pixel in 0..PIXELS {
        assert_eq!(decoded.image.rgb[pixel * 3..pixel * 3 + 3], expected_rgb());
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
        assert!(
            properties.contains_key(key),
            "the {key} field is published"
        );
    }

    // The whole request, every field under its own name, is accepted.
    let answer = server.call("pcx_sequence", Value::Object(request.clone()));
    assert_eq!(answer["isError"], false, "{answer}");
    assert!(output.join("round01.pcx").is_file(), "the pictures are written");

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
