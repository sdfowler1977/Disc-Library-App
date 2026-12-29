//! The end-to-end proof of the JPEG image-sequence export.
//!
//! The test drives the shipped binary over a movie the product itself
//! wrote, and reads the written pictures back with the product's own JPEG
//! reader. Every claim is about bytes on a disk, never about an internal
//! value.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::jpeg::{encode, JpegColorRange, JpegEncoderConfig, JpegMode, JpegSubsampling};
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::preview_media_io::FrameData;
use disc_library::preview_stills::decode_jpeg_bytes;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// A scratch folder inside the lane's bloat tree, removed when the guard drops.
// ---------------------------------------------------------------------------

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("jpeg-sequence-scratch")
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

/// A fixture picture with a solid colour and a full alpha plane.
fn fixture_picture() -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(RED, GREEN, BLUE))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| 65_535)
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(|_| fixture_picture()).collect()
}

/// A fixture picture whose samples change across the frame.
///
/// A solid colour survives any quantisation untouched, so only a picture
/// with detail can show what a quality setting does to the written bytes.
fn gradient_picture() -> Picture {
    let mut pixels = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let r = (u32::from(x) * 65_535 / (WIDTH - 1)) as u16;
            let g = (u32::from(y) * 65_535 / (HEIGHT - 1)) as u16;
            let b = ((u32::from(x) + u32::from(y)) * 65_535 / (WIDTH + HEIGHT - 2)) as u16;
            pixels.push(Colour::new(r, g, b));
        }
    }
    Picture::with_alpha(WIDTH, HEIGHT, pixels, None).expect("the gradient picture is built")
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

/// Read one written picture back with the product's own decoder.
fn read_jpeg(path: &Path) -> FrameData {
    let bytes = fs::read(path).expect("the written picture is there");
    decode_jpeg_bytes(&bytes, 0).expect("the written picture decodes")
}

// ---------------------------------------------------------------------------
// What a written JPEG says about itself.
// ---------------------------------------------------------------------------

/// The frame header of a written picture.
struct FrameHeader {
    /// The marker that names the stream kind.
    marker: u8,
    width: usize,
    height: usize,
    /// The components as (identifier, horizontal factor, vertical factor).
    components: Vec<(u8, usize, usize)>,
    restart_interval: usize,
    /// The offset the entropy-coded data starts at.
    scan_start: usize,
}

/// Read the frame header out of a written JPEG.
fn frame_header(bytes: &[u8]) -> FrameHeader {
    assert_eq!(
        &bytes[0..2],
        &[0xFF, 0xD8],
        "the picture starts with the start-of-image marker"
    );
    let mut pos = 2usize;
    let mut header: Option<FrameHeader> = None;
    let mut restart_interval = 0usize;
    while pos + 1 < bytes.len() {
        assert_eq!(bytes[pos], 0xFF, "a marker follows at {pos}");
        let marker = bytes[pos + 1];
        pos += 2;
        match marker {
            // A marker without a length.
            0x01 | 0xD8 | 0xD9 | 0xD0..=0xD7 => continue,
            _ => {}
        }
        let length = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        let body = &bytes[pos + 2..pos + length];
        match marker {
            0xC0 | 0xC1 | 0xC2 => {
                let height = usize::from(u16::from_be_bytes([body[1], body[2]]));
                let width = usize::from(u16::from_be_bytes([body[3], body[4]]));
                let count = usize::from(body[5]);
                let mut components = Vec::with_capacity(count);
                for index in 0..count {
                    let at = 6 + index * 3;
                    components.push((
                        body[at],
                        usize::from(body[at + 1] >> 4),
                        usize::from(body[at + 1] & 0x0F),
                    ));
                }
                header = Some(FrameHeader {
                    marker,
                    width,
                    height,
                    components,
                    restart_interval: 0,
                    scan_start: 0,
                });
            }
            0xDD => {
                restart_interval = usize::from(u16::from_be_bytes([body[0], body[1]]));
            }
            // The scan header ends the marker run; the coded data follows.
            0xDA => {
                pos += length;
                break;
            }
            _ => {}
        }
        pos += length;
    }
    let mut header = header.expect("the picture carries a frame header");
    header.restart_interval = restart_interval;
    header.scan_start = pos;
    header
}

/// The number of restart markers the entropy-coded data carries.
fn restart_markers(bytes: &[u8], header: &FrameHeader) -> usize {
    bytes[header.scan_start..]
        .windows(2)
        .filter(|window| window[0] == 0xFF && (0xD0..=0xD7).contains(&window[1]))
        .count()
}

/// The mean and the worst difference between a decoded picture and a colour.
fn compare(frame: &FrameData, want: [u8; 3]) -> (f64, u8) {
    let mut total = 0f64;
    let mut worst = 0u8;
    let samples = frame.width as usize * frame.height as usize;
    for index in 0..samples {
        for channel in 0..3 {
            let got = frame.rgb[index * 3 + channel];
            let difference = got.abs_diff(want[channel]);
            total += f64::from(difference);
            worst = worst.max(difference);
        }
    }
    (total / (samples * 3) as f64, worst)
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
    command.env_remove("DISC_LIBRARY_JPEG_SEQUENCE");
    command.env_remove("DISC_LIBRARY_JPEG_SEQUENCE_MODE");
    command.env_remove("DISC_LIBRARY_JPEG_SEQUENCE_SUBSAMPLING");
    command.env_remove("DISC_LIBRARY_JPEG_SEQUENCE_QUALITY");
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
    cli_ok(data, &["--jpeg-sequence", &payload])
}

/// The names of the files the export wrote.
fn written_names(output: &Path) -> Vec<String> {
    let mut names = fs::read_dir(output)
        .expect("the output folder is there")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<String>>();
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_writes_a_jpeg_sequence_the_reader_accepts() {
    let scratch = Scratch::new("baseline");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "baseline",
            "subsampling": "420",
            "quality": 85,
        }),
    );

    assert_eq!(result["mode"], json!("baseline"));
    assert_eq!(result["subsampling"], json!("420"));
    assert_eq!(result["color_range"], json!("full"));
    assert_eq!(result["quality"], json!(85));
    assert_eq!(result["frames"], json!(FRAMES));
    assert_eq!(result["width"], json!(WIDTH));
    assert_eq!(result["height"], json!(HEIGHT));
    assert_eq!(result["fps"], json!(FPS));
    assert_eq!(result["fps_denominator"], json!(1));
    assert_eq!(result["source_has_alpha"], json!(true));

    assert_eq!(
        written_names(&output),
        vec!["frame0001.jpg", "frame0002.jpg", "frame0003.jpg"]
    );

    // The written picture is a baseline JPEG the reader takes back.
    let bytes = fs::read(output.join("frame0001.jpg")).expect("the picture is written");
    let header = frame_header(&bytes);
    assert_eq!(header.marker, 0xC0, "the picture names a baseline stream");
    assert_eq!(header.width, WIDTH as usize);
    assert_eq!(header.height, HEIGHT as usize);
    assert_eq!(header.components.len(), 3);
    assert_eq!(
        header.components[0],
        (1, 2, 2),
        "the luma carries the frame factors of a 4:2:0 picture"
    );
    assert_eq!(header.components[1], (2, 1, 1));
    assert_eq!(header.components[2], (3, 1, 1));
    assert_eq!(header.restart_interval, 0);

    // The picture decodes back to the colour the source held.
    let frame = read_jpeg(&output.join("frame0001.jpg"));
    assert_eq!(frame.width, WIDTH);
    assert_eq!(frame.height, HEIGHT);
    assert!(!frame.has_alpha, "a JPEG carries no alpha plane");
    let want = [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)];
    let (mean, worst) = compare(&frame, want);
    assert!(
        mean <= 2.0,
        "the decoded picture sits close to the source: mean {mean}"
    );
    assert!(
        worst <= 8,
        "no sample wanders far from the source: worst {worst}"
    );
}

#[test]
fn the_progressive_stream_is_read_back_by_the_products_own_reader() {
    let scratch = Scratch::new("progressive");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "progressive",
            "subsampling": "444",
            "quality": 90,
        }),
    );
    assert_eq!(result["mode"], json!("progressive"));
    assert_eq!(result["subsampling"], json!("444"));

    let bytes = fs::read(output.join("frame0001.jpg")).expect("the picture is written");
    let header = frame_header(&bytes);
    assert_eq!(
        header.marker, 0xC2,
        "the picture names a progressive stream"
    );
    assert_eq!(header.components[0], (1, 1, 1));
    assert_eq!(header.components[1], (2, 1, 1));
    assert_eq!(header.components[2], (3, 1, 1));

    let frame = read_jpeg(&output.join("frame0001.jpg"));
    let want = [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)];
    let (mean, worst) = compare(&frame, want);
    assert!(
        mean <= 2.0,
        "the decoded picture sits close to the source: mean {mean}"
    );
    assert!(
        worst <= 8,
        "no sample wanders far from the source: worst {worst}"
    );
}

#[test]
fn every_sampling_writes_the_factors_the_frame_header_names() {
    let scratch = Scratch::new("sampling");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for (subsampling, luma) in [("444", (1, 1)), ("422", (2, 1)), ("420", (2, 2))] {
        for mode in ["baseline", "progressive"] {
            let output = root.join(format!("{subsampling}-{mode}"));
            let result = export(
                &data,
                json!({
                    "source": source.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "mode": mode,
                    "subsampling": subsampling,
                }),
            );
            assert_eq!(result["subsampling"], json!(subsampling));
            assert_eq!(result["mode"], json!(mode));

            let bytes = fs::read(output.join("frame0001.jpg")).expect("the picture is written");
            let header = frame_header(&bytes);
            assert_eq!(
                header.components[0],
                (1, luma.0, luma.1),
                "the luma of a {subsampling} picture carries the frame factors"
            );
            assert_eq!(header.components[1], (2, 1, 1));
            assert_eq!(header.components[2], (3, 1, 1));

            let frame = read_jpeg(&output.join("frame0001.jpg"));
            assert_eq!(frame.width, WIDTH);
            assert_eq!(frame.height, HEIGHT);
            let want = [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)];
            let (mean, _) = compare(&frame, want);
            assert!(
                mean <= 4.0,
                "the {subsampling} {mode} picture sits close to the source: mean {mean}"
            );
        }
    }
}

#[test]
fn the_quality_moves_the_written_size() {
    let scratch = Scratch::new("quality");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures = (0..FRAMES)
        .map(|_| gradient_picture())
        .collect::<Vec<Picture>>();
    write_uncompressed_rgba(&source, &pictures);

    let mut sizes = Vec::new();
    for quality in [20, 95] {
        let output = root.join(format!("quality-{quality}"));
        let result = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "quality": quality,
            }),
        );
        assert_eq!(result["quality"], json!(quality));
        let written = fs::read(output.join("frame0001.jpg")).expect("the picture is written");
        sizes.push(written.len());
    }
    assert!(
        sizes[0] < sizes[1],
        "a coarse quality writes fewer bytes: {sizes:?}"
    );
}

#[test]
fn the_restart_interval_writes_restart_markers() {
    let scratch = Scratch::new("restart");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let plain = root.join("plain");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": plain.to_string_lossy(),
        }),
    );
    let plain_bytes = fs::read(plain.join("frame0001.jpg")).expect("the picture is written");
    let plain_header = frame_header(&plain_bytes);
    assert_eq!(plain_header.restart_interval, 0);
    assert_eq!(
        restart_markers(&plain_bytes, &plain_header),
        0,
        "no restart marker is written without an interval"
    );

    let marked = root.join("marked");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": marked.to_string_lossy(),
            "restart_interval": 1,
        }),
    );
    assert_eq!(result["restart_interval"], json!(1));
    let marked_bytes = fs::read(marked.join("frame0001.jpg")).expect("the picture is written");
    let marked_header = frame_header(&marked_bytes);
    assert_eq!(marked_header.restart_interval, 1);
    // A 4:2:0 picture of this size holds twelve units of sixteen pixels, and
    // a restart marker opens every unit but the first.
    assert_eq!(
        restart_markers(&marked_bytes, &marked_header),
        11,
        "every unit after the first opens with a restart marker"
    );

    // The marked picture still reads back.
    let frame = read_jpeg(&marked.join("frame0001.jpg"));
    assert_eq!(frame.width, WIDTH);
    let want = [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)];
    let (mean, _) = compare(&frame, want);
    assert!(
        mean <= 4.0,
        "the marked picture sits close to the source: mean {mean}"
    );
}

#[test]
fn the_reader_takes_back_every_stream_the_encoder_writes() {
    // A smooth picture, so the only thing that can move a sample is a
    // misread stream.
    let mut rgb = Vec::with_capacity((WIDTH * HEIGHT * 3) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let r = (x * 255 / (WIDTH - 1)) as u8;
            let g = (y * 255 / (HEIGHT - 1)) as u8;
            let b = ((x + y) * 255 / (WIDTH + HEIGHT - 2)) as u8;
            rgb.extend_from_slice(&[r, g, b]);
        }
    }

    for mode in [JpegMode::Baseline, JpegMode::Progressive] {
        for subsampling in [
            JpegSubsampling::FourFourFour,
            JpegSubsampling::FourTwoTwo,
            JpegSubsampling::FourTwoZero,
        ] {
            let plain = JpegEncoderConfig {
                quality: 90,
                subsampling,
                mode,
                restart_interval: 0,
                color_range: JpegColorRange::Full,
            };
            let plain_bytes = encode(&rgb, WIDTH as usize, HEIGHT as usize, &plain)
                .expect("the picture is encoded");
            let plain_frame =
                decode_jpeg_bytes(&plain_bytes, 0).expect("the plain picture decodes");
            assert_eq!(plain_frame.width, WIDTH);
            assert_eq!(plain_frame.height, HEIGHT);

            for restart_interval in [1u16, 2, 3] {
                let marked = JpegEncoderConfig {
                    restart_interval,
                    ..plain
                };
                let marked_bytes = encode(&rgb, WIDTH as usize, HEIGHT as usize, &marked)
                    .expect("the marked picture is encoded");
                let marked_frame =
                    decode_jpeg_bytes(&marked_bytes, 0).expect("the marked picture decodes");

                // A restart marker only changes how the coefficients travel;
                // the picture that comes back must not move.
                assert_eq!(
                    marked_frame.rgb, plain_frame.rgb,
                    "the {mode:?} {subsampling:?} stream with an interval of {restart_interval} reads back the same picture"
                );

                // The lossy format keeps the picture close to the source.
                let mut worst = 0u8;
                for index in 0..rgb.len() {
                    worst = worst.max(marked_frame.rgb[index].abs_diff(rgb[index]));
                }
                assert!(
                    worst <= 16,
                    "the {mode:?} {subsampling:?} stream sits close to the source: worst {worst}"
                );
            }
        }
    }
}

#[test]
fn the_colour_range_reaches_the_written_samples() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let full = root.join("full");
    let full_result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": full.to_string_lossy(),
            "color_range": "full",
        }),
    );
    assert_eq!(full_result["color_range"], json!("full"));

    let limited = root.join("limited");
    let limited_result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": limited.to_string_lossy(),
            "color_range": "limited",
        }),
    );
    assert_eq!(limited_result["color_range"], json!("limited"));

    let full_bytes = fs::read(full.join("frame0001.jpg")).expect("the picture is written");
    let limited_bytes = fs::read(limited.join("frame0001.jpg")).expect("the picture is written");
    assert_ne!(
        full_bytes, limited_bytes,
        "the two ranges write different samples"
    );

    // The studio range trades headroom for contrast, so the same reader
    // reads a different picture out of the two files.
    let want = [eight_bit(RED), eight_bit(GREEN), eight_bit(BLUE)];
    let (full_mean, _) = compare(&read_jpeg(&full.join("frame0001.jpg")), want);
    let (limited_mean, _) = compare(&read_jpeg(&limited.join("frame0001.jpg")), want);
    assert!(
        (full_mean - limited_mean).abs() > 1.0,
        "the range reaches the samples: full {full_mean}, limited {limited_mean}"
    );
}

#[test]
fn the_written_sequence_comes_back_as_a_source() {
    let scratch = Scratch::new("source");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let folder = root.join("sequence");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": folder.to_string_lossy(),
            "mode": "progressive",
            "subsampling": "420",
        }),
    );

    // The product reads the written pictures back as a photo source and
    // turns them into a movie.
    for setting in [
        "slideshow.width=64",
        "slideshow.height=48",
        "slideshow.duration_ms=500",
    ] {
        cli_ok(&data, &["--settings-set", setting]);
    }
    let movie = root.join("movie.mp4");
    let output = command(
        &data,
        &[
            "--photo-slideshow",
            folder.to_str().expect("the folder path reads"),
            movie.to_str().expect("the movie path reads"),
        ],
    )
    .output()
    .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the slideshow reads the written pictures: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    let receipt: Value = serde_json::from_str(text.trim()).expect("the answer is JSON");
    assert!(
        receipt["frames"]
            .as_u64()
            .expect("the receipt counts frames")
            > 0,
        "the movie holds frames: {receipt}"
    );
    assert!(movie.exists(), "the movie is written");
}

#[test]
fn the_sequence_runs_at_the_rate_the_caller_names() {
    let scratch = Scratch::new("rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(answer["fps_denominator"], json!(1));
    // Three pictures of a 24 frame a second source hold two pictures of a
    // 12 frame a second sequence.
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(
        fs::read_dir(&output)
            .expect("the output folder is there")
            .count(),
        2,
        "the sequence holds two pictures"
    );
}

#[test]
fn a_saved_setting_names_the_encoding() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let answer = cli_ok(&data, &["--settings-set", "jpeg_sequence.mode=progressive"]);
    assert_eq!(answer["key"], json!("jpeg_sequence.mode"));
    assert_eq!(answer["value"], json!("progressive"));

    let output = root.join("sequence");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(
        result["mode"],
        json!("progressive"),
        "the saved setting names the encoding"
    );
    assert_eq!(
        result["subsampling"],
        json!("420"),
        "the saved subsampling choice is the default"
    );
}

#[test]
fn saved_sequence_fields_and_explicit_overrides_reach_the_exporter() {
    let scratch = Scratch::new("saved-sequence");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");
    let defaults = json!({
        "prefix":"take-", "start_number":7, "digits":2, "frame_start":1,
        "frame_count":1, "frame_rate":"48", "mode":"progressive",
        "subsampling":"444", "quality":63, "color_range":"limited"
    });
    cli_ok(
        &data,
        &["--settings-set", &format!("jpeg_sequence={defaults}")],
    );
    let result = export(
        &data,
        json!({"source":source, "output":output, "subsampling":"420"}),
    );
    assert_eq!(result["frames"], 2);
    assert_eq!(result["fps"], 48);
    assert_eq!(result["mode"], "progressive");
    assert_eq!(result["quality"], 63);
    assert_eq!(
        result["subsampling"], "420",
        "the request overrules the setting"
    );
    assert_eq!(result["color_range"], "limited");
    assert_eq!(
        written_names(&output),
        vec!["take-07.jpg", "take-08.jpg"],
        "the saved prefix and numbering reach the file names"
    );
}

#[test]
fn a_bad_request_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    for (field, value, needle) in [
        ("mode", json!("not_a_mode"), "not_a_mode"),
        ("subsampling", json!("411"), "411"),
        ("color_range", json!("studio"), "studio"),
        ("quality", json!(0), "quality"),
        ("quality", json!(101), "quality"),
    ] {
        let error = cli_fails(
            &data,
            &[
                "--jpeg-sequence",
                &json!({
                    "source": source.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    field: value,
                })
                .to_string(),
            ],
        );
        assert!(
            error.contains(needle),
            "the refusal names the bad {field}: {error}"
        );
        assert!(!output.exists(), "the refused export wrote no file");
    }
}

#[test]
fn a_frame_range_that_lies_past_the_source_is_refused() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--jpeg-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_start": 99,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("past the end"),
        "the refusal names the range: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
}

#[test]
fn invalid_names_never_reach_the_filesystem() {
    let scratch = Scratch::new("names");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("sequence");

    let error = cli_fails(
        &data,
        &[
            "--jpeg-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "prefix": "../escaped-",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("prefix"),
        "the refusal names the prefix: {error}"
    );
    assert!(!output.exists(), "the refused export wrote no file");
    assert!(!root.join("escaped-0001.jpg").exists());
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
        .find(|tool| tool["name"] == json!("jpeg_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "mode",
        "subsampling",
        "color_range",
        "quality",
        "restart_interval",
        "frame_start",
        "frame_count",
        "frame_rate",
        "prefix",
        "start_number",
        "digits",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(
        properties["mode"]["enum"],
        json!(["baseline", "progressive"])
    );
    assert_eq!(
        properties["subsampling"]["enum"],
        json!(["444", "422", "420"])
    );
    assert_eq!(
        properties["color_range"]["enum"],
        json!(["full", "limited"])
    );
    assert_eq!(properties["start_number"]["maximum"], u32::MAX);
    assert_eq!(properties["digits"]["minimum"], 1);

    let failure = server.call(
        "jpeg_sequence",
        json!({
            "source":source, "output":output, "prefix":"../escaped-"
        }),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(!output.exists());
    assert!(!root.join("escaped-0001.jpg").exists());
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
        .contains(&json!("jpeg_sequence")));

    let answer = server.call(
        "jpeg_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "mode": "progressive",
            "subsampling": "444",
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
    assert_eq!(result["frames"], json!(FRAMES));
    assert_eq!(result["mode"], json!("progressive"));
    assert_eq!(result["subsampling"], json!("444"));

    // The pictures are on the disk, named the way the caller asked for.
    assert_eq!(
        written_names(&output),
        vec!["served01.jpg", "served02.jpg", "served03.jpg"]
    );
    let picture = read_jpeg(&output.join("served01.jpg"));
    assert_eq!(picture.width, WIDTH);
    assert_eq!(picture.height, HEIGHT);
}
