//! End-to-end playback preview thumbnails on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder: twelve frames at twenty four frames per second, every frame
//! carrying its own solid colour so the frame a preview shows is read
//! straight off its pixels, and two chapters so the chapter previews have
//! something to stand on. The previews are driven through the command line,
//! the settings registry and the served RPC surface, and every image is read
//! back with the product's own decoders — its size, its frame colours, its
//! labels — so the picture is proved to survive the trip rather than merely
//! reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags};
use disc_library::preview_stills::{decode_jpeg_bytes, decode_webp_bytes};
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const FRAMES: usize = 12;
const FPS: u32 = 24;

/// The thumbnail every preview test renders at.
const THUMB_W: usize = 48;
const THUMB_H: usize = 32;
const MARGIN: usize = 8;
const SPACING: usize = 8;

/// The interval the preview set is built at: a sixth of a second across the
/// five hundred millisecond source picks the frames four and eight.
const INTERVAL_SECONDS: f64 = 0.15;

/// The file a running generation announces itself with.
const STATE_FILE: &str = "generation.state";

/// The file a cancellation request is written to.
const CANCEL_FILE: &str = "cancel.request";

static SCRATCH_PREVIEW: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_PREVIEW.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("playback-preview-scratch")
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

/// The sixteen bit colour of one fixture frame: every frame carries its own
/// solid colour, so the frame a preview shows is read straight off its
/// pixels. The tint shifts the blue channel, so a source written with a
/// different tint is a different source without changing its shape.
fn frame_colour(frame: usize, tint: u16) -> Colour {
    if frame < 6 {
        let base = 2_000 + frame as u16 * 500;
        Colour::new(base, base, 8_000 + frame as u16 * 500 + tint)
    } else {
        let step = ((frame as u16 - 6) % 16) * 500;
        let base = 40_000 + step;
        Colour::new(base, base, 52_000 + step + tint)
    }
}

/// A fixture picture: one frame of solid colour.
fn fixture_picture(frame: usize, tint: u16) -> Picture {
    let colour = frame_colour(frame, tint);
    let pixels = vec![colour; (WIDTH as usize) * (HEIGHT as usize)];
    Picture::with_alpha(WIDTH, HEIGHT, pixels, None).expect("the fixture picture is built")
}

/// Write a real uncompressed RGBA movie, optionally carrying chapters.
///
/// The uncompressed format keeps every sample exactly, so a test that measures
/// a preview colour measures the preview encoder and nothing else.
fn write_source(path: &Path, chapters: &[MarkerSpan], tint: u16) {
    write_frames(path, chapters, tint, FRAMES)
}

/// Write a real uncompressed RGBA movie of a given number of frames.
fn write_frames(path: &Path, chapters: &[MarkerSpan], tint: u16, frames: usize) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), chapters)
        .expect("the writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..frames {
        let picture = fixture_picture(frame, tint);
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
            .expect("the frame is written");
    }
    writer.finish().expect("the movie is closed");
}

/// The two chapters the chapter fixture carries.
fn fixture_chapters() -> Vec<MarkerSpan> {
    vec![
        MarkerSpan {
            start_ms: 0,
            end_ms: 250,
            kind: MarkerKind::Chapter,
            label: "Opening".to_owned(),
        },
        MarkerSpan {
            start_ms: 250,
            end_ms: 500,
            kind: MarkerKind::Chapter,
            label: "Closing".to_owned(),
        },
    ]
}

// ---------------------------------------------------------------------------
// Readback: the product's own decoders, normalised to a top-down RGB buffer.
// ---------------------------------------------------------------------------

/// The eight bit sample the product's own rounding gives a sixteen bit value.
fn expected8(sample: u16) -> u8 {
    (((f64::from(sample) * 255.0 + 32_768.0) / 65_535.0).round()).clamp(0.0, 255.0) as u8
}

/// The eight bit colour one fixture frame reduces to on a preview.
fn expected_colour(frame: usize, tint: u16) -> [u8; 3] {
    let colour = frame_colour(frame, tint);
    [
        expected8(colour.r),
        expected8(colour.g),
        expected8(colour.b),
    ]
}

/// Read back a preview the product's own PNG encoder wrote: eight bit RGB,
/// non-interlaced, zlib stored blocks, filter byte zero on every row.
fn read_png(bytes: &[u8]) -> (usize, usize, Vec<u8>) {
    assert!(
        bytes.len() > 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "the file is a PNG"
    );
    let mut at = 8;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut idat: Vec<u8> = Vec::new();
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = &bytes[at + 8..at + 8 + len];
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                assert_eq!(body[8], 8, "the PNG carries eight bit samples");
                assert_eq!(body[9], 2, "the PNG carries RGB");
                assert_eq!(body[12], 0, "the PNG is not interlaced");
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    assert!(width > 0 && height > 0, "the PNG names its size");
    // The zlib stream: a two byte header, stored deflate blocks, and adler32.
    assert_eq!(&idat[..2], &[0x78, 0x01], "the PNG zlib header");
    let mut cursor = 2;
    let mut raw: Vec<u8> = Vec::with_capacity(height * (1 + width * 3));
    loop {
        let last = idat[cursor] & 1 == 1;
        cursor += 1;
        let len = u16::from_le_bytes(idat[cursor..cursor + 2].try_into().unwrap()) as usize;
        cursor += 2;
        let _nlen = u16::from_le_bytes(idat[cursor..cursor + 2].try_into().unwrap());
        cursor += 2;
        raw.extend_from_slice(&idat[cursor..cursor + len]);
        cursor += len;
        if last {
            break;
        }
    }
    let row = 1 + width * 3;
    assert_eq!(raw.len(), height * row, "the PNG carries every scanline");
    let mut rgb = Vec::with_capacity(width * height * 3);
    for row_no in 0..height {
        assert_eq!(raw[row_no * row], 0, "the PNG filter is none");
        rgb.extend_from_slice(&raw[row_no * row + 1..(row_no + 1) * row]);
    }
    (width, height, rgb)
}

/// Read one preview back into a top-down eight bit RGB buffer, through the
/// product's own decoders.
fn readback(path: &Path, format: &str) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("the preview reads: {e}"));
    match format {
        "png" => read_png(&bytes),
        "jpg" | "jpeg" => {
            let frame = decode_jpeg_bytes(&bytes, 0).expect("the JPEG decodes");
            (frame.width as usize, frame.height as usize, frame.rgb)
        }
        "webp" => {
            let frame = decode_webp_bytes(&bytes, 0).expect("the WebP decodes");
            (frame.width as usize, frame.height as usize, frame.rgb)
        }
        other => panic!("unknown format {other}"),
    }
}

/// The eight bit colour of one image pixel.
fn sample(rgb: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
    let at = (y * width + x) * 3;
    [rgb[at], rgb[at + 1], rgb[at + 2]]
}

/// Assert one image pixel carries an expected colour, within a tolerance.
fn assert_colour(
    rgb: &[u8],
    width: usize,
    x: usize,
    y: usize,
    expected: [u8; 3],
    tolerance: i32,
    label: &str,
) {
    let got = sample(rgb, width, x, y);
    for channel in 0..3 {
        let drift = (i32::from(got[channel]) - i32::from(expected[channel])).abs();
        assert!(
            drift <= tolerance,
            "{label}: channel {channel} is {}, want {} within {tolerance}",
            got[channel],
            expected[channel]
        );
    }
}

/// Count the pixels of one band that differ from the plain frame colour.
fn count_label_pixels(
    rgb: &[u8],
    width: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    expected: [u8; 3],
    tolerance: i32,
) -> usize {
    let mut count = 0usize;
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let colour = sample(rgb, width, x, y);
            let differs = (0..3).any(|channel| {
                (i32::from(colour[channel]) - i32::from(expected[channel])).abs() > tolerance
            });
            if differs {
                count += 1;
            }
        }
    }
    count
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

/// Run one action of the operation through the command line.
fn preview(data: &Path, request: &Value) -> Value {
    cli_ok(
        data,
        &["--playback-preview-thumbnails", &request.to_string()],
    )
}

/// Start one action of the operation in the background, so a test can reach
/// it while it runs.
fn spawn_preview(data: &Path, request: &Value) -> Child {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .arg("--playback-preview-thumbnails")
        .arg(request.to_string())
        .env("DISC_LIBRARY_DATA", data)
        .env("XDG_DATA_HOME", data.join("xdg-data"))
        .env("XDG_CONFIG_HOME", data.join("xdg-config"))
        .env("XDG_CACHE_HOME", data.join("xdg-cache"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product binary starts")
}

/// The base request every preview test shares: a small fixed thumbnail.
fn base_request(source: &Path, output: &Path) -> Value {
    json!({
        "source": source.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "interval_seconds": INTERVAL_SECONDS,
        "thumbnail_width": THUMB_W,
        "thumbnail_height": THUMB_H,
        "fit": "stretch",
        "scale_filter": "nearest",
        "format": "png",
    })
}

/// The name of one entry the answer reports.
fn entry_file(answer: &Value, index: usize) -> String {
    answer["entries"][index]["file"]
        .as_str()
        .unwrap_or_else(|| panic!("the answer names its entries: {answer}"))
        .to_string()
}

/// The folder one answer reports.
fn answer_dir(answer: &Value) -> PathBuf {
    PathBuf::from(
        answer["output_dir"]
            .as_str()
            .expect("the answer names its output folder"),
    )
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn the_preview_set_carries_a_thumbnail_for_every_chapter_and_interval() {
    let scratch = Scratch::new("generate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let answer = preview(&data, &base_request(&source, &out));

    assert_eq!(answer["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(answer["action"], json!("generate"));
    assert_eq!(answer["source"], json!(source.to_string_lossy()));
    assert_eq!(answer["output_dir"], json!(out.to_string_lossy()));
    assert_eq!(answer["format"], json!("png"));
    assert_eq!(answer["interval_ms"], json!(150));
    assert_eq!(answer["thumbnail_width"], json!(THUMB_W));
    assert_eq!(answer["thumbnail_height"], json!(THUMB_H));
    assert_eq!(answer["duration_ms"], json!(500));
    assert_eq!(answer["chapters"], json!(2));
    assert_eq!(answer["cancelled"], json!(false));
    assert!(
        answer["bytes"].as_u64().expect("bytes is a number") > 0,
        "the set wrote images"
    );

    // The two chapters stand on frames zero and six and the interval picks
    // the frames four and eight, so the set holds four previews.
    assert_eq!(answer["previews"], json!(4));
    assert_eq!(answer["chapter_previews"], json!(2));
    assert_eq!(answer["interval_previews"], json!(2));

    let entries = answer["entries"]
        .as_array()
        .expect("the answer carries its entries")
        .clone();
    assert_eq!(entries.len(), 4);
    assert_eq!(entries[0]["kind"], json!("chapter"));
    assert_eq!(entries[0]["timestamp_ms"], json!(0));
    assert_eq!(entries[0]["chapter"], json!(0));
    assert_eq!(entries[0]["title"], json!("Opening"));
    assert_eq!(entries[0]["file"], json!("chapter_000.png"));
    assert_eq!(entries[1]["kind"], json!("interval"));
    assert_eq!(entries[1]["timestamp_ms"], json!(166));
    assert_eq!(entries[1]["chapter"], json!(null));
    assert_eq!(entries[1]["file"], json!("preview_000000000166.png"));
    assert_eq!(entries[2]["kind"], json!("chapter"));
    assert_eq!(entries[2]["timestamp_ms"], json!(250));
    assert_eq!(entries[2]["chapter"], json!(1));
    assert_eq!(entries[2]["title"], json!("Closing"));
    assert_eq!(entries[2]["file"], json!("chapter_001.png"));
    assert_eq!(entries[3]["kind"], json!("interval"));
    assert_eq!(entries[3]["timestamp_ms"], json!(333));
    assert_eq!(entries[3]["file"], json!("preview_000000000333.png"));

    // Every image the answer names is on disk, and the folder holds the index.
    for entry in &entries {
        let file = entry["file"].as_str().expect("the entry names its file");
        assert!(out.join(file).is_file(), "{file} was written");
    }
    let index = out.join("preview_index.json");
    assert!(index.is_file(), "the set carries its index");
    let index: Value = serde_json::from_slice(&fs::read(&index).expect("the index reads"))
        .expect("the index parses");
    assert_eq!(index["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(index["interval_ms"], json!(150));
    assert_eq!(index["width"], json!(THUMB_W));
    assert_eq!(index["height"], json!(THUMB_H));
    assert_eq!(
        index["previews"]
            .as_array()
            .expect("the index lists previews")
            .len(),
        4
    );
    let fingerprint = index["source_fingerprint"]
        .as_str()
        .expect("the index carries the source fingerprint");
    assert_eq!(fingerprint.len(), 64, "the fingerprint is a sha256 digest");
    assert!(
        fingerprint.chars().all(|digit| digit.is_ascii_hexdigit()),
        "the fingerprint is hexadecimal"
    );
    assert!(index["generated_at_ms"].as_u64().expect("a stamp") > 0);
}

#[test]
fn the_preview_images_read_back_as_the_frames_they_name() {
    let scratch = Scratch::new("readback");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let answer = preview(&data, &base_request(&source, &out));
    assert_eq!(answer["previews"], json!(4));

    // Every preview is the frame it names: the two chapter previews stand on
    // the chapter frames and the interval previews on the interval frames.
    for (index, frame) in [0usize, 4, 6, 8].into_iter().enumerate() {
        let file = entry_file(&answer, index);
        let image = readback(&out.join(&file), "png");
        assert_eq!(
            (image.0, image.1),
            (THUMB_W, THUMB_H),
            "the preview for frame {frame} carries its size"
        );
        assert_colour(
            &image.2,
            image.0,
            THUMB_W / 2,
            THUMB_H / 2,
            expected_colour(frame, 0),
            0,
            &format!("the preview for frame {frame}"),
        );
        assert_colour(
            &image.2,
            image.0,
            1,
            1,
            expected_colour(frame, 0),
            0,
            &format!("the corner of the preview for frame {frame}"),
        );
    }
}

#[test]
fn the_labels_are_drawn_on_the_preview_images() {
    let scratch = Scratch::new("labels");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);

    // Without a label the preview is the plain frame.
    let plain = root.join("plain");
    let answer = preview(&data, &base_request(&source, &plain));
    let image = readback(&plain.join(entry_file(&answer, 0)), "png");
    assert_eq!(
        count_label_pixels(
            &image.2,
            image.0,
            0,
            0,
            THUMB_W,
            THUMB_H,
            expected_colour(0, 0),
            0
        ),
        0,
        "an unlabelled preview is the plain frame"
    );

    // The timestamp is drawn along the bottom of the preview and the chapter
    // title along its top, and neither reaches the topmost rows.
    let labelled = root.join("labelled");
    let mut request = base_request(&source, &labelled);
    request["label_timestamp"] = json!(true);
    request["label_chapter"] = json!(true);
    let answer = preview(&data, &request);
    let image = readback(&labelled.join(entry_file(&answer, 0)), "png");
    assert!(
        count_label_pixels(
            &image.2,
            image.0,
            0,
            4,
            THUMB_W,
            18,
            expected_colour(0, 0),
            0
        ) > 0,
        "the preview carries its chapter title"
    );
    assert!(
        count_label_pixels(
            &image.2,
            image.0,
            0,
            THUMB_H - 16,
            THUMB_W,
            16,
            expected_colour(0, 0),
            0
        ) > 0,
        "the preview carries its timestamp"
    );
    assert_eq!(
        count_label_pixels(
            &image.2,
            image.0,
            0,
            0,
            THUMB_W,
            4,
            expected_colour(0, 0),
            0
        ),
        0,
        "the top of the preview stays plain"
    );
}

#[test]
fn every_image_format_writes_a_preview_that_reads_back() {
    for (request_format, extension) in [("png", "png"), ("jpeg", "jpg"), ("webp", "webp")] {
        let scratch = Scratch::new(&format!("format-{request_format}"));
        let root = scratch.path();
        let data = scratch.data();
        let source = root.join("source.mov");
        write_source(&source, &fixture_chapters(), 0);
        let out = root.join("previews");

        let mut request = base_request(&source, &out);
        request["format"] = json!(request_format);
        let answer = preview(&data, &request);

        assert_eq!(answer["format"], json!(extension));
        assert_eq!(answer["previews"], json!(4));
        let file = entry_file(&answer, 0);
        assert!(
            file.ends_with(&format!(".{extension}")),
            "the {request_format} preview carries its extension"
        );
        let image = readback(&out.join(&file), extension);
        assert_eq!(
            (image.0, image.1),
            (THUMB_W, THUMB_H),
            "the {request_format} preview carries its size"
        );
        // Lossless formats keep every sample exactly; lossy JPEG stays within
        // its own noise.
        let tolerance = if request_format == "jpeg" { 4 } else { 0 };
        assert_colour(
            &image.2,
            image.0,
            THUMB_W / 2,
            THUMB_H / 2,
            expected_colour(0, 0),
            tolerance,
            &format!("the {request_format} preview"),
        );
    }
}

#[test]
fn regenerating_rebuilds_only_when_the_source_changed() {
    let scratch = Scratch::new("regenerate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    preview(&data, &base_request(&source, &out));

    // The source has not changed, so the set is left alone.
    let mut request = base_request(&source, &out);
    request["action"] = json!("regenerate");
    let answer = preview(&data, &request);
    assert_eq!(answer["action"], json!("regenerate"));
    assert_eq!(answer["regenerated"], json!(false));
    assert_eq!(answer["up_to_date"], json!(true));
    assert_eq!(answer["reason"], json!("the source has not changed"));
    assert_eq!(answer["previews"], json!(4));

    // The source changed, so the set is built again and says so.
    write_source(&source, &fixture_chapters(), 4_000);
    let answer = preview(&data, &request);
    assert_eq!(answer["regenerated"], json!(true));
    assert_eq!(answer["up_to_date"], json!(false));
    assert_eq!(answer["reason"], json!("the source changed"));
    assert_eq!(answer["previews"], json!(4));

    // The rebuilt set holds the new frames.
    let image = readback(&out.join(entry_file(&answer, 0)), "png");
    assert_colour(
        &image.2,
        image.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 4_000),
        0,
        "the rebuilt preview",
    );

    // A forced regeneration rebuilds an unchanged source too.
    let mut forced = base_request(&source, &out);
    forced["action"] = json!("regenerate");
    forced["force"] = json!(true);
    let answer = preview(&data, &forced);
    assert_eq!(answer["regenerated"], json!(true));
    assert_eq!(answer["up_to_date"], json!(false));
    assert_eq!(answer["reason"], json!("the source changed"));
}

#[test]
fn a_cancellation_request_stops_a_running_generation() {
    let scratch = Scratch::new("cancel");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");
    fs::create_dir_all(&out).expect("the preview folder is made");

    // A running generation announces itself, and the cancel action answers
    // that announcement with a request the generation will find.
    fs::write(
        out.join(STATE_FILE),
        serde_json::to_vec(&json!({
            "operation": "playback_preview_thumbnails",
            "state": "running",
            "pid": std::process::id(),
        }))
        .expect("the state is written"),
    )
    .expect("the state file is written");

    let mut request = base_request(&source, &out);
    request["action"] = json!("cancel");
    let answer = preview(&data, &request);
    assert_eq!(answer["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(answer["action"], json!("cancel"));
    assert_eq!(answer["cancel_requested"], json!(true));
    assert_eq!(answer["state"], json!("running"));
    assert!(
        out.join(CANCEL_FILE).is_file(),
        "the request reached the folder"
    );

    // A generation that finds the request stops before it writes an image.
    let answer = preview(&data, &base_request(&source, &out));
    assert_eq!(answer["cancelled"], json!(true));
    assert_eq!(answer["previews"], json!(0));
    assert_eq!(answer["chapter_previews"], json!(0));
    assert_eq!(answer["interval_previews"], json!(0));
    let images = fs::read_dir(&out)
        .expect("the folder reads")
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".png"))
        .count();
    assert_eq!(images, 0, "the stopped generation wrote no image");
    // The request is cleared once the generation has seen it.
    assert!(
        !out.join(CANCEL_FILE).exists(),
        "the request is cleared after the run"
    );
    assert!(
        !out.join(STATE_FILE).exists(),
        "the generation clears its announcement"
    );
}

#[test]
fn a_running_generation_stops_when_the_request_reaches_it() {
    let scratch = Scratch::new("cancel-running");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    // A long source carries many previews, so the generation runs long enough
    // for the request to reach it.
    write_frames(&source, &fixture_chapters(), 0, 240);
    let out = root.join("previews");

    let mut request = base_request(&source, &out);
    request["interval_seconds"] = json!(0.05);
    request["thumbnail_width"] = json!(320);
    request["thumbnail_height"] = json!(240);

    // The generation runs in the background and announces itself.
    let child = spawn_preview(&data, &request);
    let state = out.join(STATE_FILE);
    let deadline = Instant::now() + Duration::from_secs(60);
    while !state.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(state.exists(), "the generation announced itself");

    // The request reaches the running generation.
    fs::write(
        out.join(CANCEL_FILE),
        b"{\"operation\":\"playback_preview_thumbnails\"}",
    )
    .expect("the request is written");

    // The generation stops before it writes every preview.
    let output = child.wait_with_output().expect("the generation ends");
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    let answer: Value = serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(answer["cancelled"], json!(true));
    let written = answer["previews"].as_u64().expect("previews is a number");
    assert!(
        written < 200,
        "the generation stopped early, it wrote {written} previews"
    );
}

#[test]
fn cancelling_when_nothing_runs_reports_an_idle_set() {
    let scratch = Scratch::new("cancel-idle");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let mut request = base_request(&source, &out);
    request["action"] = json!("cancel");
    let answer = preview(&data, &request);
    assert_eq!(answer["cancel_requested"], json!(false));
    assert_eq!(answer["state"], json!("idle"));
    assert!(
        !out.join(CANCEL_FILE).exists(),
        "an idle set is not asked to stop"
    );
}

#[test]
fn exporting_writes_a_timestamped_sheet_and_its_index() {
    let scratch = Scratch::new("export");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    preview(&data, &base_request(&source, &out));

    let mut request = base_request(&source, &out);
    request["action"] = json!("export");
    request["sheet_rows"] = json!(2);
    request["sheet_columns"] = json!(2);
    request["sheet_margin"] = json!(MARGIN);
    request["sheet_spacing"] = json!(SPACING);
    request["sheet_cell_width"] = json!(THUMB_W);
    request["sheet_cell_height"] = json!(THUMB_H);
    let answer = preview(&data, &request);

    assert_eq!(answer["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["sheets"], json!(1));
    assert_eq!(answer["cells"], json!(4));
    assert_eq!(answer["rows"], json!(2));
    assert_eq!(answer["columns"], json!(2));
    assert_eq!(answer["format"], json!("png"));
    assert_eq!(answer["sheet_width"], json!(120));
    assert_eq!(answer["sheet_height"], json!(88));
    assert!(
        answer["bytes"].as_u64().expect("bytes is a number") > 0,
        "the sheet was written"
    );
    assert_eq!(
        answer["files"][0],
        json!("source_preview_sheet_01.png"),
        "the sheet is named after the source"
    );

    // The sheet reads back and every cell holds the preview it names.
    let sheet = readback(&out.join(answer["files"][0].as_str().unwrap()), "png");
    assert_eq!((sheet.0, sheet.1), (120, 88));
    for (slot, frame) in [0usize, 4, 6, 8].into_iter().enumerate() {
        let column = slot % 2;
        let row = slot / 2;
        let x = MARGIN + column * (THUMB_W + SPACING);
        let y = MARGIN + row * (THUMB_H + SPACING);
        assert_colour(
            &sheet.2,
            sheet.0,
            x + 2,
            y + 2,
            expected_colour(frame, 0),
            0,
            &format!("the sheet cell for frame {frame}"),
        );
    }

    // The sheet index names every cell and the time it stands for.
    let index = out.join("preview_sheet_index.json");
    assert!(index.is_file(), "the sheet carries its index");
    let index: Value = serde_json::from_slice(&fs::read(&index).expect("the index reads"))
        .expect("the index parses");
    assert_eq!(index["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(index["sheet_width"], json!(120));
    assert_eq!(index["sheet_height"], json!(88));
    let cells = index["cells"]
        .as_array()
        .expect("the index lists its cells");
    assert_eq!(cells.len(), 4);
    assert_eq!(cells[0]["timestamp_ms"], json!(0));
    assert_eq!(cells[0]["kind"], json!("chapter"));
    assert_eq!(cells[0]["title"], json!("Opening"));
    assert_eq!(cells[0]["page"], json!(0));
    assert_eq!(cells[0]["row"], json!(0));
    assert_eq!(cells[0]["column"], json!(0));
    assert_eq!(cells[3]["timestamp_ms"], json!(333));
    assert_eq!(cells[3]["kind"], json!("interval"));
    assert_eq!(cells[3]["row"], json!(1));
    assert_eq!(cells[3]["column"], json!(1));

    // Exporting a set that was never generated is refused.
    let mut missing = base_request(&source, &root.join("missing"));
    missing["action"] = json!("export");
    let error = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &missing.to_string()],
    );
    assert!(error.contains("no preview set"), "{error}");
}

#[test]
fn looking_up_finds_the_preview_and_the_chapter_at_a_time() {
    let scratch = Scratch::new("lookup");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    preview(&data, &base_request(&source, &out));

    // A time inside the closing chapter finds the closing preview.
    let mut request = base_request(&source, &out);
    request["action"] = json!("lookup");
    request["position_ms"] = json!(300);
    let answer = preview(&data, &request);
    assert_eq!(answer["action"], json!("lookup"));
    assert_eq!(answer["position_ms"], json!(300));
    assert_eq!(answer["previews"], json!(4));
    assert_eq!(answer["preview"]["timestamp_ms"], json!(250));
    assert_eq!(answer["preview"]["kind"], json!("chapter"));
    assert_eq!(answer["preview"]["chapter"], json!(1));
    assert_eq!(answer["preview"]["title"], json!("Closing"));
    assert_eq!(answer["chapter"]["index"], json!(1));
    assert_eq!(answer["chapter"]["title"], json!("Closing"));
    assert_eq!(answer["chapter"]["start_ms"], json!(250));
    assert!(
        answer["preview"]["path"]
            .as_str()
            .expect("the preview names its path")
            .ends_with("chapter_001.png"),
        "the preview names the image on disk"
    );

    // A time between the previews finds the one before it.
    request["position_ms"] = json!(200);
    let answer = preview(&data, &request);
    assert_eq!(answer["preview"]["timestamp_ms"], json!(166));
    assert_eq!(answer["preview"]["kind"], json!("interval"));
    assert_eq!(answer["chapter"]["index"], json!(0));
    assert_eq!(answer["chapter"]["title"], json!("Opening"));

    // A time before the first preview still finds one.
    request["position_ms"] = json!(0);
    let answer = preview(&data, &request);
    assert_eq!(answer["preview"]["timestamp_ms"], json!(0));
}

#[test]
fn the_status_action_reports_the_set() {
    let scratch = Scratch::new("status");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    // A set that was never generated is reported as missing.
    let mut request = base_request(&source, &out);
    request["action"] = json!("status");
    let answer = preview(&data, &request);
    assert_eq!(answer["exists"], json!(false));
    assert_eq!(answer["running"], json!(false));
    assert_eq!(answer["up_to_date"], json!(false));
    assert_eq!(answer["previews"], json!(0));
    assert_eq!(answer["chapters"], json!(0));

    preview(&data, &base_request(&source, &out));

    let answer = preview(&data, &request);
    assert_eq!(answer["exists"], json!(true));
    assert_eq!(answer["running"], json!(false));
    assert_eq!(answer["up_to_date"], json!(true));
    assert_eq!(answer["previews"], json!(4));
    assert_eq!(answer["chapters"], json!(2));
    assert!(answer["generated_at_ms"].as_u64().expect("a stamp") > 0);
    assert_eq!(
        answer["source_fingerprint"].as_str().map(str::len),
        Some(64)
    );

    // A source that changed leaves the set out of date.
    write_source(&source, &fixture_chapters(), 4_000);
    let answer = preview(&data, &request);
    assert_eq!(answer["exists"], json!(true));
    assert_eq!(answer["up_to_date"], json!(false));
}

#[test]
fn a_scoped_failure_stays_local() {
    let scratch = Scratch::new("scoped");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);

    // A missing source is refused.
    let error = cli_fails(
        &data,
        &[
            "--playback-preview-thumbnails",
            &json!({
                "source": root.join("nowhere.mov").to_string_lossy(),
                "output_dir": root.join("missing").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("playback_preview_thumbnails"), "{error}");
    assert!(error.contains("is not a file"), "{error}");
    assert!(
        !root.join("missing").exists(),
        "the refused run wrote no folder"
    );

    // A source that is not a movie is refused.
    let broken = root.join("broken.mov");
    fs::write(&broken, b"this is not a movie").expect("the broken source is written");
    let error = cli_fails(
        &data,
        &[
            "--playback-preview-thumbnails",
            &json!({
                "source": broken.to_string_lossy(),
                "output_dir": root.join("broken-out").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("playback_preview_thumbnails"), "{error}");
    assert!(
        !root.join("broken-out").exists(),
        "the refused run wrote no folder"
    );

    // A source without chapters cannot carry chapter previews.
    let plain = root.join("plain.mov");
    write_source(&plain, &[], 0);
    let error = cli_fails(
        &data,
        &[
            "--playback-preview-thumbnails",
            &json!({
                "source": plain.to_string_lossy(),
                "output_dir": root.join("plain-out").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("no chapters"), "{error}");
    assert!(
        !root.join("plain-out").exists(),
        "the refused run wrote no folder"
    );

    // An unknown action is refused.
    let error = cli_fails(
        &data,
        &[
            "--playback-preview-thumbnails",
            &json!({
                "source": source.to_string_lossy(),
                "action": "thumbnail",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("action"), "{error}");

    // The operation and the source are untouched: a preview set is still
    // built afterwards.
    let answer = preview(&data, &base_request(&source, &root.join("fine")));
    assert_eq!(answer["previews"], json!(4));
    assert!(answer_dir(&answer).join("chapter_000.png").is_file());
}

#[test]
fn the_settings_registry_drives_the_generation() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);

    // The saved interval drives the generation when the request leaves it out.
    let saved = cli_ok(
        &data,
        &[
            "--settings-set",
            "playback_preview_thumbnails.interval_seconds=0.2",
        ],
    );
    assert_eq!(
        saved["key"],
        json!("playback_preview_thumbnails.interval_seconds")
    );

    let mut request = base_request(&source, &root.join("saved"));
    request.as_object_mut().unwrap().remove("interval_seconds");
    let answer = preview(&data, &request);
    assert_eq!(answer["interval_ms"], json!(200));
    // A fifth of a second across the source picks the frames five and ten.
    assert_eq!(answer["previews"], json!(4));
    assert_eq!(answer["interval_previews"], json!(2));

    // An explicit request outranks the saved setting.
    let mut request = base_request(&source, &root.join("override"));
    request["interval_seconds"] = json!(0.15);
    let answer = preview(&data, &request);
    assert_eq!(answer["interval_ms"], json!(150));

    // A saved switch drives the generation too: the timestamp is drawn
    // without the request naming it.
    cli_ok(
        &data,
        &[
            "--settings-set",
            "playback_preview_thumbnails.label_timestamp=true",
        ],
    );
    let mut request = base_request(&source, &root.join("labelled"));
    request.as_object_mut().unwrap().remove("interval_seconds");
    let answer = preview(&data, &request);
    let image = readback(&answer_dir(&answer).join(entry_file(&answer, 0)), "png");
    assert!(
        count_label_pixels(
            &image.2,
            image.0,
            0,
            THUMB_H - 16,
            THUMB_W,
            16,
            expected_colour(0, 0),
            0
        ) > 0,
        "the saved switch draws the timestamp"
    );
}

#[test]
fn the_worker_count_is_honoured() {
    let scratch = Scratch::new("workers");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);

    // One worker renders the whole set on one thread.
    let mut request = base_request(&source, &root.join("workers-1"));
    request["workers"] = json!(1);
    let answer = preview(&data, &request);
    assert_eq!(answer["previews"], json!(4));
    assert_eq!(
        answer["threads"],
        json!(1),
        "workers=1 renders on one thread"
    );

    // An explicit count of two is honoured on a multicore host.
    let cpus = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let mut request = base_request(&source, &root.join("workers-2"));
    request["workers"] = json!(2);
    let answer = preview(&data, &request);
    assert_eq!(answer["previews"], json!(4));
    let expected = 2usize.min(cpus) as u64;
    assert_eq!(answer["threads"], json!(expected));

    // The default spreads the work over the cores the host has.
    let mut request = base_request(&source, &root.join("workers-auto"));
    request["workers"] = json!(0);
    let answer = preview(&data, &request);
    let threads = answer["threads"].as_u64().expect("threads is a number");
    assert!(threads >= 1, "the default uses at least one thread");
    if cpus >= 2 {
        assert!(
            threads >= 2,
            "the default spreads the work over the {cpus} cores of the host"
        );
    }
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

    /// The text an MCP call answer carries.
    fn call_text(&self, name: &str, arguments: Value) -> (String, bool) {
        let answer = self.call(name, arguments);
        let is_error = answer["isError"].as_bool().unwrap_or(false);
        let text = answer["content"]
            .as_array()
            .unwrap_or_else(|| panic!("the answer carries content: {answer}"))
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>();
        (text, is_error)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_generates_previews_and_stays_available() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let server = Server::start(&data);

    // The operation is published with every runtime-configurable field.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("playback_preview_thumbnails"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "action",
        "source",
        "output_dir",
        "interval_seconds",
        "chapter_thumbnails",
        "thumbnail_width",
        "thumbnail_height",
        "scale_filter",
        "fit",
        "background",
        "label_timestamp",
        "label_chapter",
        "label_px",
        "label_color",
        "sheet_rows",
        "sheet_columns",
        "sheet_spacing",
        "sheet_margin",
        "sheet_cell_width",
        "sheet_cell_height",
        "sheet_name_pattern",
        "format",
        "index_name",
        "sheet_index_name",
        "start_ms",
        "end_ms",
        "workers",
        "force",
        "position_ms",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    let actions = properties["action"]["enum"]
        .as_array()
        .expect("the action carries its choices");
    for action in [
        "generate",
        "regenerate",
        "cancel",
        "export",
        "lookup",
        "status",
    ] {
        assert!(
            actions.iter().any(|choice| choice == action),
            "the {action} action is published"
        );
    }

    // A served generation writes its previews and reads back.
    let (text, is_error) =
        server.call_text("playback_preview_thumbnails", base_request(&source, &out));
    assert!(!is_error, "the served generation succeeds: {text}");
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["operation"], json!("playback_preview_thumbnails"));
    assert_eq!(result["previews"], json!(4));
    let image = readback(&out.join(entry_file(&result, 0)), "png");
    assert_eq!((image.0, image.1), (THUMB_W, THUMB_H));
    assert_colour(
        &image.2,
        image.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 0),
        0,
        "the served preview",
    );

    // A source that is not a movie is a scoped failure.
    let broken = root.join("broken.mov");
    fs::write(&broken, b"this is not a movie").expect("the broken source is written");
    let (text, is_error) = server.call_text(
        "playback_preview_thumbnails",
        json!({
            "source": broken.to_string_lossy(),
            "output_dir": root.join("broken-out").to_string_lossy(),
        }),
    );
    assert!(is_error, "the served generation fails: {text}");
    assert!(text.contains("playback_preview_thumbnails"), "{text}");

    // Requesting lookup or export for another movie against source's output_dir
    // is a scoped failure and never returns source's thumbnails.
    let other = root.join("other.mov");
    write_source(&other, &fixture_chapters(), 6_000);
    let mut wrong_lookup = base_request(&other, &out);
    wrong_lookup["action"] = json!("lookup");
    wrong_lookup["position_ms"] = json!(0);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", wrong_lookup);
    assert!(is_error, "wrong-source served lookup must fail: {text}");
    assert!(text.contains("belongs to"), "{text}");

    let mut wrong_export = base_request(&other, &out);
    wrong_export["action"] = json!("export");
    let (text, is_error) = server.call_text("playback_preview_thumbnails", wrong_export);
    assert!(is_error, "wrong-source served export must fail: {text}");
    assert!(text.contains("belongs to"), "{text}");

    // The failure stays local: the server still generates, and the operation
    // is still published.
    let (text, is_error) = server.call_text(
        "playback_preview_thumbnails",
        base_request(&source, &root.join("again")),
    );
    assert!(!is_error, "the served generation still succeeds: {text}");
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["previews"], json!(4));
    let tools = server.tools_list();
    assert!(
        tools["tools"]
            .as_array()
            .expect("the tool list is an array")
            .iter()
            .any(|tool| tool["name"] == json!("playback_preview_thumbnails")),
        "the operation is still published after the failure"
    );
}

#[test]
fn lookup_and_export_reject_wrong_source_and_stale_previews() {
    let scratch = Scratch::new("source-validation");
    let root = scratch.path();
    let data = scratch.data();
    let source_a = root.join("source_a.mov");
    let source_b = root.join("source_b.mov");
    let source_a_copy = root.join("source_a_copy.mov");
    write_source(&source_a, &fixture_chapters(), 0);
    write_source(&source_b, &fixture_chapters(), 4_000);
    fs::copy(&source_a, &source_a_copy).expect("source_a copies");
    let shared = root.join("shared_previews");

    // Generate previews for source A in the shared folder.
    let generated = preview(&data, &base_request(&source_a, &shared));
    assert_eq!(generated["previews"], json!(4));

    // Lookup and export for source B against source A's folder must fail with
    // scoped errors and write no sheet for source B.
    let mut lookup_b = base_request(&source_b, &shared);
    lookup_b["action"] = json!("lookup");
    lookup_b["position_ms"] = json!(0);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &lookup_b.to_string()],
    );
    assert!(err.contains("playback_preview_thumbnails"), "{err}");
    assert!(err.contains("belongs to"), "{err}");

    let mut export_b = base_request(&source_b, &shared);
    export_b["action"] = json!("export");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &export_b.to_string()],
    );
    assert!(err.contains("playback_preview_thumbnails"), "{err}");
    assert!(err.contains("belongs to"), "{err}");
    assert!(
        !shared.join("source_b_preview_sheet_01.png").exists(),
        "refused wrong-source export must not write a sheet"
    );

    // A byte-identical copy at another path is also rejected on lookup, export,
    // and reported as out of date by status.
    let mut status_copy = base_request(&source_a_copy, &shared);
    status_copy["action"] = json!("status");
    let st = preview(&data, &status_copy);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["up_to_date"], json!(false));

    let mut lookup_copy = base_request(&source_a_copy, &shared);
    lookup_copy["action"] = json!("lookup");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &lookup_copy.to_string()],
    );
    assert!(err.contains("belongs to"), "{err}");

    // Regenerating for source B replaces the set with source B's frames so
    // lookup and export for source B now succeed with source B's pixels.
    let mut regen_b = base_request(&source_b, &shared);
    regen_b["action"] = json!("regenerate");
    let rebuilt = preview(&data, &regen_b);
    assert_eq!(rebuilt["regenerated"], json!(true));
    assert_eq!(rebuilt["up_to_date"], json!(false));

    let looked_up = preview(&data, &lookup_b);
    assert_eq!(looked_up["source"], json!(source_b.to_string_lossy()));
    let thumb_path = PathBuf::from(looked_up["preview"]["path"].as_str().unwrap());
    let img = readback(&thumb_path, "png");
    assert_colour(
        &img.2,
        img.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 4_000),
        0,
        "regenerated source B preview",
    );

    let exported = preview(&data, &export_b);
    assert_eq!(exported["sheets"], json!(1));
    assert!(shared.join("source_b_preview_sheet_01.png").is_file());

    // Modifying source B in place invalidates the fingerprint for lookup and export.
    write_source(&source_b, &fixture_chapters(), 8_000);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &lookup_b.to_string()],
    );
    assert!(err.contains("fingerprint mismatch"), "{err}");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &export_b.to_string()],
    );
    assert!(err.contains("fingerprint mismatch"), "{err}");
}

#[test]
fn more_than_sixteen_chapters_generate_and_lookup_cleanly() {
    let scratch = Scratch::new("many-chapters");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("many.mov");
    let chapter_count = 25usize;
    let frames_per_chapter = 3usize; // 3 frames at 24 fps = exact 125 ms per chapter.
    let chapters: Vec<MarkerSpan> = (0..chapter_count)
        .map(|i| {
            let start_ms = (i as u64) * 125;
            let end_ms = ((i + 1) as u64) * 125;
            MarkerSpan {
                start_ms,
                end_ms,
                kind: MarkerKind::Chapter,
                label: format!("Chapter {}", i + 1),
            }
        })
        .collect();
    write_frames(&source, &chapters, 0, chapter_count * frames_per_chapter);
    let out = root.join("previews");

    let mut req = base_request(&source, &out);
    req["interval_seconds"] = json!(10.0);
    let answer = preview(&data, &req);
    assert_eq!(answer["chapters"], json!(chapter_count));
    assert_eq!(answer["chapter_previews"], json!(chapter_count));

    // Chapter 25 (beyond the old 16-chapter limit) is written and discoverable via lookup.
    let last_start = chapters[chapter_count - 1].start_ms;
    let mut lookup_last = base_request(&source, &out);
    lookup_last["action"] = json!("lookup");
    lookup_last["position_ms"] = json!(last_start);
    let found = preview(&data, &lookup_last);
    assert_eq!(found["preview"]["kind"], json!("chapter"));
    assert_eq!(found["preview"]["chapter"], json!(chapter_count - 1));
    assert_eq!(found["preview"]["title"], json!("Chapter 25"));
}

#[test]
fn a_cancelled_build_is_never_up_to_date_and_regenerate_rebuilds_it() {
    let scratch = Scratch::new("cancel-completion");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");
    fs::create_dir_all(&out).expect("the preview folder is made");

    // 1. Zero-preview cancelled generate writes an index marked incomplete.
    fs::write(
        out.join(CANCEL_FILE),
        b"{\"operation\":\"playback_preview_thumbnails\"}",
    )
    .expect("cancel request written");
    let cancelled = preview(&data, &base_request(&source, &out));
    assert_eq!(cancelled["cancelled"], json!(true));
    assert_eq!(cancelled["complete"], json!(false));
    assert_eq!(cancelled["previews"], json!(0));
    assert_eq!(cancelled["planned_previews"], json!(4));

    let index_doc: Value =
        serde_json::from_slice(&fs::read(out.join("preview_index.json")).expect("index reads"))
            .expect("index parses");
    assert_eq!(index_doc["complete"], json!(false));
    assert_eq!(index_doc["cancelled"], json!(true));
    assert_eq!(index_doc["planned_previews"], json!(4));

    // Status must NOT report up_to_date after a cancelled build.
    let mut status_req = base_request(&source, &out);
    status_req["action"] = json!("status");
    let st = preview(&data, &status_req);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["complete"], json!(false));
    assert_eq!(st["cancelled"], json!(true));
    assert_eq!(st["up_to_date"], json!(false));
    assert_eq!(st["planned_previews"], json!(4));

    // Regenerate (without force) must rebuild the complete set.
    let mut regen_req = base_request(&source, &out);
    regen_req["action"] = json!("regenerate");
    let rebuilt = preview(&data, &regen_req);
    assert_eq!(rebuilt["regenerated"], json!(true));
    assert_eq!(rebuilt["complete"], json!(true));
    assert_eq!(rebuilt["cancelled"], json!(false));
    assert_eq!(rebuilt["previews"], json!(4));
    assert_eq!(
        rebuilt["reason"],
        json!("the previous preview set was incomplete")
    );
    let image = readback(&out.join(entry_file(&rebuilt, 0)), "png");
    assert_colour(
        &image.2,
        image.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 0),
        0,
        "rebuilt preview after cancellation",
    );

    // Status now reports complete and up_to_date.
    let st = preview(&data, &status_req);
    assert_eq!(st["complete"], json!(true));
    assert_eq!(st["cancelled"], json!(false));
    assert_eq!(st["up_to_date"], json!(true));

    // 2. Partial mid-run cancellation on a long movie is also never up_to_date,
    //    and regenerate (without force) rebuilds the full set.
    let long_source = root.join("long.mov");
    write_frames(&long_source, &fixture_chapters(), 0, 240);
    let long_out = root.join("long_previews");
    let mut long_req = base_request(&long_source, &long_out);
    long_req["interval_seconds"] = json!(0.05);
    long_req["thumbnail_width"] = json!(320);
    long_req["thumbnail_height"] = json!(240);
    let child = spawn_preview(&data, &long_req);
    let state = long_out.join(STATE_FILE);
    let deadline = Instant::now() + Duration::from_secs(60);
    while !state.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(state.exists(), "long generation announced itself");
    fs::write(
        long_out.join(CANCEL_FILE),
        b"{\"operation\":\"playback_preview_thumbnails\"}",
    )
    .expect("cancel request written");
    let output = child.wait_with_output().expect("long generation ended");
    let partial: Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim()).unwrap();
    assert_eq!(partial["cancelled"], json!(true));
    assert_eq!(partial["complete"], json!(false));

    let mut long_status = long_req.clone();
    long_status["action"] = json!("status");
    let st = preview(&data, &long_status);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["complete"], json!(false));
    assert_eq!(st["cancelled"], json!(true));
    assert_eq!(st["up_to_date"], json!(false));

    let mut long_regen = base_request(&long_source, &long_out);
    long_regen["action"] = json!("regenerate");
    long_regen["interval_seconds"] = json!(1.0);
    let rebuilt_long = preview(&data, &long_regen);
    assert_eq!(rebuilt_long["regenerated"], json!(true));
    assert_eq!(rebuilt_long["complete"], json!(true));
    assert_eq!(rebuilt_long["cancelled"], json!(false));
    let st = preview(&data, &long_status);
    assert_eq!(st["complete"], json!(true));
    assert_eq!(st["up_to_date"], json!(true));
}

#[test]
fn regeneration_preserves_previous_working_set_on_failure_and_cancellation() {
    let scratch = Scratch::new("regen-atomic");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let initial = preview(&data, &base_request(&source, &out));
    assert_eq!(initial["complete"], json!(true));
    assert_eq!(initial["previews"], json!(4));
    let orig_files: Vec<String> = initial["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let orig_index_bytes = fs::read(out.join("preview_index.json")).unwrap();
    let orig_image_bytes: Vec<(String, Vec<u8>)> = orig_files
        .iter()
        .map(|name| (name.clone(), fs::read(out.join(name)).unwrap()))
        .collect();

    let assert_working_set_intact = |stage: &str| {
        assert_eq!(
            fs::read(out.join("preview_index.json")).unwrap(),
            orig_index_bytes,
            "{stage}: previous index must remain intact"
        );
        for (name, expected) in &orig_image_bytes {
            let got = fs::read(out.join(name))
                .unwrap_or_else(|e| panic!("{stage}: previous image {name} missing: {e}"));
            assert_eq!(
                &got, expected,
                "{stage}: previous image {name} bytes changed"
            );
        }
        let img = readback(&out.join("chapter_000.png"), "png");
        assert_colour(
            &img.2,
            img.0,
            THUMB_W / 2,
            THUMB_H / 2,
            expected_colour(0, 0),
            0,
            &format!("{stage}: chapter_000 still holds original tint"),
        );
        for entry in fs::read_dir(&out).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".preview-staging-") && !name.starts_with(".preview-backup-"),
                "{stage}: leftover temp dir {name}"
            );
        }
    };

    // Mutate the source so regeneration is triggered.
    write_source(&source, &fixture_chapters(), 4_000);

    // 1. Failure inside generate after read_source/reserve_source (range beyond duration).
    let mut bad_range = base_request(&source, &out);
    bad_range["action"] = json!("regenerate");
    bad_range["start_ms"] = json!(5_000_000_000u64);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &bad_range.to_string()],
    );
    assert!(err.contains("lies beyond the end"), "{err}");
    assert_working_set_intact("range-error");

    // 2. Resource budget refusal during worker planning inside build_set preserves the previous set.
    let mut regen = base_request(&source, &out);
    regen["action"] = json!("regenerate");
    let mut oom_regen = regen.clone();
    oom_regen["thumbnail_width"] = json!(1_000_000_000u32);
    oom_regen["thumbnail_height"] = json!(1_000_000_000u32);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &oom_regen.to_string()],
    );
    assert!(err.contains("playback_preview_thumbnails"), "{err}");
    assert_working_set_intact("worker-budget-error");

    // 3. Corrupt source failure during regeneration preserves the previous set.
    let broken_copy = root.join("broken_source.mov");
    fs::write(&broken_copy, b"not a valid mov").unwrap();
    let mut broken_regen = base_request(&broken_copy, &out);
    broken_regen["action"] = json!("regenerate");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &broken_regen.to_string()],
    );
    assert!(err.contains("playback_preview_thumbnails"), "{err}");
    assert_working_set_intact("corrupt-source-error");

    // 4. Cancelled regeneration discards staged work and preserves the previous set.
    fs::write(
        out.join(CANCEL_FILE),
        b"{\"operation\":\"playback_preview_thumbnails\"}",
    )
    .unwrap();
    let cancelled = preview(&data, &regen);
    assert_eq!(cancelled["action"], json!("regenerate"));
    assert_eq!(cancelled["regenerated"], json!(false));
    assert_eq!(cancelled["cancelled"], json!(true));
    assert_eq!(cancelled["complete"], json!(false));
    assert_working_set_intact("cancelled-regeneration");

    // 5. Successful regeneration swaps atomically (including across format change png -> webp).
    let mut swap_webp = regen.clone();
    swap_webp["format"] = json!("webp");
    let rebuilt = preview(&data, &swap_webp);
    assert_eq!(rebuilt["regenerated"], json!(true));
    assert_eq!(rebuilt["complete"], json!(true));
    assert_eq!(rebuilt["cancelled"], json!(false));
    assert_eq!(rebuilt["format"], json!("webp"));
    assert_eq!(rebuilt["previews"], json!(4));
    assert!(
        !out.join("chapter_000.png").exists(),
        "old format preview image must be retired on successful swap"
    );
    let img = readback(&out.join("chapter_000.webp"), "webp");
    assert_colour(
        &img.2,
        img.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 4_000),
        0,
        "atomically swapped webp preview",
    );
}

#[test]
fn millisecond_fields_exceeding_u32_max_work_across_cli_settings_and_served_rpc() {
    let scratch = Scratch::new("u64-ms");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let over_u32: u64 = 5_000_000_000;
    assert!(over_u32 > u64::from(u32::MAX));

    // CLI generate accepts end_ms > u32::MAX.
    let mut gen_req = base_request(&source, &out);
    gen_req["end_ms"] = json!(over_u32);
    let generated = preview(&data, &gen_req);
    assert_eq!(generated["complete"], json!(true));
    assert_eq!(generated["previews"], json!(4));

    // CLI generate accepts start_ms > u32::MAX as a valid u64 (reports range error, not u32 parse error).
    let mut high_start = base_request(&source, &root.join("high-start"));
    high_start["start_ms"] = json!(over_u32);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &high_start.to_string()],
    );
    assert!(err.contains("lies beyond the end"), "{err}");

    // CLI lookup accepts position_ms > u32::MAX and u64::MAX.
    let mut lookup_req = base_request(&source, &out);
    lookup_req["action"] = json!("lookup");
    lookup_req["position_ms"] = json!(over_u32);
    let found = preview(&data, &lookup_req);
    assert_eq!(found["position_ms"], json!(over_u32));
    assert_eq!(found["preview"]["timestamp_ms"], json!(333));

    lookup_req["position_ms"] = json!(u64::MAX);
    let found_max = preview(&data, &lookup_req);
    assert_eq!(found_max["position_ms"], json!(u64::MAX));
    assert_eq!(found_max["preview"]["timestamp_ms"], json!(333));

    // CLI rejects negative millisecond values.
    let mut neg_req = base_request(&source, &out);
    neg_req["action"] = json!("lookup");
    neg_req["position_ms"] = json!(-1);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &neg_req.to_string()],
    );
    assert!(
        err.contains("negative") || err.contains("out of range"),
        "{err}"
    );

    // Settings CLI accepts u64 values above u32::MAX and drives lookup.
    for (key, value) in [
        ("playback_preview_thumbnails.start_ms", over_u32),
        ("playback_preview_thumbnails.end_ms", u64::MAX),
        ("playback_preview_thumbnails.position_ms", over_u32),
    ] {
        let set_ans = cli_ok(&data, &["--settings-set", &format!("{key}={value}")]);
        assert_eq!(set_ans["key"], json!(key));
        assert_eq!(set_ans["value"], json!(value));
        let get_ans = cli_ok(&data, &["--settings-get", key]);
        assert_eq!(get_ans["value"], json!(value));
    }
    let mut saved_lookup = base_request(&source, &out);
    saved_lookup["action"] = json!("lookup");
    let found_from_setting = preview(&data, &saved_lookup);
    assert_eq!(found_from_setting["position_ms"], json!(over_u32));

    // Served MCP RPC accepts u64 millisecond values > u32::MAX and u64::MAX,
    // rejects invalid negative values cleanly, and stays available.
    let server = Server::start(&data);
    let mut rpc_lookup = base_request(&source, &out);
    rpc_lookup["action"] = json!("lookup");
    rpc_lookup["position_ms"] = json!(u64::MAX);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", rpc_lookup);
    assert!(!is_error, "served u64::MAX lookup must succeed: {text}");
    let rpc_res: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rpc_res["position_ms"], json!(u64::MAX));
    assert_eq!(rpc_res["preview"]["timestamp_ms"], json!(333));

    let mut rpc_gen = base_request(&source, &root.join("rpc-end-u64"));
    rpc_gen["start_ms"] = json!(0);
    rpc_gen["end_ms"] = json!(over_u32);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", rpc_gen);
    assert!(
        !is_error,
        "served end_ms > u32::MAX generate must succeed: {text}"
    );
    let rpc_gen_res: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rpc_gen_res["previews"], json!(4));

    let (text, is_error) = server.call_text(
        "settings_set",
        json!({ "key": "playback_preview_thumbnails.position_ms", "value": over_u32 }),
    );
    assert!(!is_error, "served settings_set u64 must succeed: {text}");
    let (text, is_error) = server.call_text(
        "settings_get",
        json!({ "key": "playback_preview_thumbnails.position_ms" }),
    );
    assert!(!is_error, "served settings_get u64 must succeed: {text}");
    let got_setting: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(got_setting["value"], json!(over_u32));

    let mut rpc_neg = base_request(&source, &out);
    rpc_neg["action"] = json!("lookup");
    rpc_neg["position_ms"] = json!(-1);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", rpc_neg);
    assert!(is_error, "served negative position_ms must fail: {text}");

    // Server remains healthy after scoped validation refusal.
    let mut rpc_ok = base_request(&source, &out);
    rpc_ok["action"] = json!("lookup");
    rpc_ok["position_ms"] = json!(over_u32);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", rpc_ok);
    assert!(
        !is_error,
        "served lookup after scoped failure must succeed: {text}"
    );
}

#[test]
fn same_size_edit_outside_sampled_windows_invalidates_previews_and_regenerates() {
    let scratch = Scratch::new("unsampled-edit");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let out = root.join("previews");

    let write_with_single_frame_tint = |path: &Path, target_frame: usize, target_tint: u16| {
        let chapters = fixture_chapters();
        let mut writer =
            Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &chapters)
                .expect("the writer starts");
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for frame in 0..FRAMES {
            let tint = if frame == target_frame {
                target_tint
            } else {
                0
            };
            let picture = fixture_picture(frame, tint);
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
                .expect("the frame is written");
        }
        writer.finish().expect("the movie is closed");
    };

    // Frame 4 (48 KiB at ~192 KiB..240 KiB inside the ~592 KiB 12-frame MOV)
    // lies strictly in the unsampled gap between the head [0..64 KiB) and
    // middle [~264 KiB..328 KiB) sampled windows, AND is an interval preview.
    let edited_frame = 4usize;
    let new_tint = 12_000u16;
    write_with_single_frame_tint(&source, edited_frame, 0);
    let size_before = fs::metadata(&source).expect("metadata reads").len();
    assert!(
        size_before > 3 * 64 * 1024,
        "fixture must exceed 3 * 64 KiB to have unsampled regions, got {size_before}"
    );
    let sampled_before =
        disc_library::content_fingerprint::fingerprint(&source, size_before).unwrap();

    let generated = preview(&data, &base_request(&source, &out));
    assert_eq!(generated["previews"], json!(4));
    let before_img = readback(&out.join(entry_file(&generated, 1)), "png");
    assert_colour(
        &before_img.2,
        before_img.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(edited_frame, 0),
        0,
        "initial frame 4 preview",
    );

    // Rewrite ONLY frame 4 with a different colour while keeping the exact same
    // container layout and byte length.
    write_with_single_frame_tint(&source, edited_frame, new_tint);
    let size_after = fs::metadata(&source).expect("metadata reads").len();
    assert_eq!(
        size_before, size_after,
        "same-size edit must keep file size"
    );
    let sampled_after =
        disc_library::content_fingerprint::fingerprint(&source, size_after).unwrap();
    assert_eq!(
        sampled_before, sampled_after,
        "sampled structural fingerprint must be unchanged so the test proves full-file digest validation"
    );

    // Status must immediately mark the cached set out of date.
    let mut status_req = base_request(&source, &out);
    status_req["action"] = json!("status");
    let st = preview(&data, &status_req);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["up_to_date"], json!(false));

    // Lookup and export must refuse stale thumbnails via CLI.
    let mut lookup_req = base_request(&source, &out);
    lookup_req["action"] = json!("lookup");
    lookup_req["position_ms"] = json!(166);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &lookup_req.to_string()],
    );
    assert!(err.contains("fingerprint mismatch"), "{err}");

    let mut export_req = base_request(&source, &out);
    export_req["action"] = json!("export");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &export_req.to_string()],
    );
    assert!(err.contains("fingerprint mismatch"), "{err}");
    assert!(
        !out.join("source_preview_sheet_01.png").exists(),
        "stale export refusal must not write a sheet"
    );

    // Served RPC lookup must also refuse the stale cache and stay healthy.
    let server = Server::start(&data);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", lookup_req.clone());
    assert!(
        is_error,
        "served lookup on unsampled-region edit must fail: {text}"
    );
    assert!(text.contains("fingerprint mismatch"), "{text}");

    // Regenerate (without force) must detect the unsampled-region edit and rebuild.
    let mut regen_req = base_request(&source, &out);
    regen_req["action"] = json!("regenerate");
    let (text, is_error) = server.call_text("playback_preview_thumbnails", regen_req.clone());
    assert!(!is_error, "served regenerate must succeed: {text}");
    let rebuilt: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rebuilt["regenerated"], json!(true));
    assert_eq!(rebuilt["up_to_date"], json!(false));
    assert_eq!(rebuilt["reason"], json!("the source changed"));

    // The regenerated frame-4 preview must carry the edited colour while frame 0 is unchanged.
    let after_img = readback(&out.join(entry_file(&rebuilt, 1)), "png");
    assert_colour(
        &after_img.2,
        after_img.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(edited_frame, new_tint),
        0,
        "regenerated frame 4 preview after unsampled-region edit",
    );
    let ch0_img = readback(&out.join(entry_file(&rebuilt, 0)), "png");
    assert_colour(
        &ch0_img.2,
        ch0_img.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 0),
        0,
        "chapter 0 remains unchanged",
    );

    // Subsequent status, lookup, export, and regenerate confirm the new cache is current.
    let st_after = preview(&data, &status_req);
    assert_eq!(st_after["up_to_date"], json!(true));
    let looked_up = preview(&data, &lookup_req);
    assert_eq!(looked_up["preview"]["timestamp_ms"], json!(166));
    let exported = preview(&data, &export_req);
    assert_eq!(exported["sheets"], json!(1));
    let second_regen = preview(&data, &regen_req);
    assert_eq!(second_regen["regenerated"], json!(false));
    assert_eq!(second_regen["up_to_date"], json!(true));
}

#[test]
fn index_paths_and_names_reject_escapes_and_collisions_across_cli_settings_and_rpc() {
    let scratch = Scratch::new("index-boundary-and-collision");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    // 1. Direct generation with traversal index_name fails and writes nothing outside output_dir.
    let mut escape_gen = base_request(&source, &out);
    escape_gen["index_name"] = json!("../escaped-index.json");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &escape_gen.to_string()],
    );
    assert!(err.contains("playback_preview_thumbnails"), "{err}");
    assert!(err.contains("index_name"), "{err}");
    assert!(
        !root.join("escaped-index.json").exists(),
        "refused traversal index_name must never write outside output_dir"
    );
    assert!(
        !out.exists(),
        "refused generation must not create the output folder"
    );

    // 2. Settings CLI rejects traversal and colliding index names.
    let err = cli_fails(
        &data,
        &[
            "--settings-set",
            "playback_preview_thumbnails.index_name=../escaped-index.json",
        ],
    );
    assert!(
        err.contains("separator") || err.contains("index_name"),
        "{err}"
    );

    let err = cli_fails(
        &data,
        &[
            "--settings-set",
            "playback_preview_thumbnails.sheet_index_name=preview_index.json",
        ],
    );
    assert!(err.contains("differ from index_name"), "{err}");

    // 3. Ordinary generation succeeds cleanly.
    let generated = preview(&data, &base_request(&source, &out));
    assert_eq!(generated["previews"], json!(4));
    let original_index = fs::read(out.join("preview_index.json")).unwrap();

    // 4. Export with sheet_index_name colliding with index_name (exact or case variant)
    //    or escaping output_dir fails and preserves preview_index.json intact.
    for bad_sheet_index in [
        "preview_index.json",
        "PREVIEW_INDEX.JSON",
        "../escaped-sheet-index.json",
        "sub/sheet-index.json",
    ] {
        let mut bad_export = base_request(&source, &out);
        bad_export["action"] = json!("export");
        bad_export["sheet_index_name"] = json!(bad_sheet_index);
        let err = cli_fails(
            &data,
            &["--playback-preview-thumbnails", &bad_export.to_string()],
        );
        assert!(err.contains("playback_preview_thumbnails"), "{err}");
    }
    assert!(!root.join("escaped-sheet-index.json").exists());
    assert_eq!(
        fs::read(out.join("preview_index.json")).unwrap(),
        original_index,
        "refused colliding export must leave preview_index.json untouched"
    );

    // 5. Export with sheet_name_pattern colliding with preview_index.json fails cleanly.
    let mut bad_pattern_export = base_request(&source, &out);
    bad_pattern_export["action"] = json!("export");
    bad_pattern_export["sheet_name_pattern"] = json!("preview_index.json");
    let err = cli_fails(
        &data,
        &[
            "--playback-preview-thumbnails",
            &bad_pattern_export.to_string(),
        ],
    );
    assert!(err.contains("collides"), "{err}");
    assert_eq!(
        fs::read(out.join("preview_index.json")).unwrap(),
        original_index
    );

    // 6. Lookup immediately afterward still succeeds against the intact preview index.
    let mut lookup_req = base_request(&source, &out);
    lookup_req["action"] = json!("lookup");
    lookup_req["position_ms"] = json!(250);
    let looked = preview(&data, &lookup_req);
    assert_eq!(looked["preview"]["kind"], json!("chapter"));
    assert_eq!(looked["preview"]["title"], json!("Closing"));

    // 7. Served RPC also rejects path escape and index collision, then remains healthy.
    let server = Server::start(&data);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", escape_gen);
    assert!(is_error, "served traversal index_name must fail: {text}");
    assert!(!root.join("escaped-index.json").exists());

    let mut rpc_collide = base_request(&source, &out);
    rpc_collide["action"] = json!("export");
    rpc_collide["sheet_index_name"] = json!("preview_index.json");
    let (text, is_error) = server.call_text("playback_preview_thumbnails", rpc_collide);
    assert!(
        is_error,
        "served colliding sheet_index_name must fail: {text}"
    );
    assert!(text.contains("must differ from index_name"), "{text}");

    // Server still serves ordinary lookup and export after scoped refusals.
    let (text, is_error) = server.call_text("playback_preview_thumbnails", lookup_req);
    assert!(
        !is_error,
        "served lookup after scoped failure must succeed: {text}"
    );
    let mut good_export = base_request(&source, &out);
    good_export["action"] = json!("export");
    let (text, is_error) = server.call_text("playback_preview_thumbnails", good_export);
    assert!(
        !is_error,
        "served export after scoped failure must succeed: {text}"
    );
    let exported: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(exported["sheets"], json!(1));
}

#[test]
fn sheet_export_respects_memory_budget_and_recovers_cleanly_on_cli_and_rpc() {
    let scratch = Scratch::new("export-memory-budget");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    let generated = preview(&data, &base_request(&source, &out));
    assert_eq!(generated["previews"], json!(4));
    let original_index = fs::read(out.join("preview_index.json")).unwrap();

    // Configure a tight Standard memory budget via CLI settings so an oversized
    // valid sheet (e.g. 20x20 cells of 256x256 => 5120x5120 sheet ~ 104 MiB
    // canvas + encode buffers) is refused cleanly before allocating or writing.
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4194304"],
    );
    cli_ok(&data, &["--settings-set", "memory_budget.reserve_bytes=0"]);

    let mut huge_export = base_request(&source, &out);
    huge_export["action"] = json!("export");
    huge_export["sheet_rows"] = json!(20);
    huge_export["sheet_columns"] = json!(20);
    huge_export["sheet_cell_width"] = json!(256);
    huge_export["sheet_cell_height"] = json!(256);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &huge_export.to_string()],
    );
    assert!(
        err.contains("memory budget"),
        "oversized sheet export must fail cleanly on memory budget: {err}"
    );
    assert!(
        !out.join("preview_sheet_index.json").exists(),
        "budget-refused export must not write a sheet index"
    );
    assert!(
        !out.join("source_preview_sheet_01.png").exists(),
        "budget-refused export must not write a partial sheet image"
    );
    assert_eq!(
        fs::read(out.join("preview_index.json")).unwrap(),
        original_index
    );

    // Served RPC also refuses the oversized sheet cleanly and stays available
    // for a normal-sized export right after.
    let server = Server::start(&data);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", huge_export);
    assert!(
        is_error,
        "served oversized export must fail cleanly: {text}"
    );
    assert!(text.contains("memory budget"), "{text}");

    let mut small_export = base_request(&source, &out);
    small_export["action"] = json!("export");
    small_export["sheet_rows"] = json!(2);
    small_export["sheet_columns"] = json!(2);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", small_export);
    assert!(
        !is_error,
        "served export within budget must succeed: {text}"
    );
    let exported: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(exported["sheets"], json!(1));
    assert!(out.join("preview_sheet_index.json").is_file());
}

#[test]
fn removing_or_corrupting_preview_image_marks_set_incomplete_and_regenerate_restores_it() {
    let scratch = Scratch::new("missing-preview-integrity");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters(), 0);
    let out = root.join("previews");

    // 1. Generate a complete PNG preview set.
    let generated = preview(&data, &base_request(&source, &out));
    assert_eq!(generated["complete"], json!(true));
    assert_eq!(generated["previews"], json!(4));
    assert!(out.join("chapter_000.png").is_file());
    assert!(out.join("chapter_001.png").is_file());

    let mut status_req = base_request(&source, &out);
    status_req["action"] = json!("status");
    let st = preview(&data, &status_req);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["complete"], json!(true));
    assert_eq!(st["up_to_date"], json!(true));

    // 2. Remove chapter_000.png (exact audit scenario): status must report
    //    complete=false and up_to_date=false, lookup/export must fail cleanly,
    //    and unrelated commands remain healthy.
    fs::remove_file(out.join("chapter_000.png")).expect("chapter_000.png removed");
    let st = preview(&data, &status_req);
    assert_eq!(st["exists"], json!(true));
    assert_eq!(st["complete"], json!(false));
    assert_eq!(st["cancelled"], json!(false));
    assert_eq!(st["up_to_date"], json!(false));

    let mut lookup_req = base_request(&source, &out);
    lookup_req["action"] = json!("lookup");
    lookup_req["position_ms"] = json!(0);
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &lookup_req.to_string()],
    );
    assert!(err.contains("missing or unreadable"), "{err}");

    let mut export_req = base_request(&source, &out);
    export_req["action"] = json!("export");
    let err = cli_fails(
        &data,
        &["--playback-preview-thumbnails", &export_req.to_string()],
    );
    assert!(err.contains("missing or unreadable"), "{err}");
    assert!(!out.join("preview_sheet_index.json").exists());

    // Unrelated settings CLI command stays unaffected after scoped refusal.
    let setting = cli_ok(
        &data,
        &[
            "--settings-get",
            "playback_preview_thumbnails.interval_seconds",
        ],
    );
    assert_eq!(
        setting["key"],
        json!("playback_preview_thumbnails.interval_seconds")
    );

    // 3. Regenerate (without force) must detect the missing image and restore it.
    let mut regen_req = base_request(&source, &out);
    regen_req["action"] = json!("regenerate");
    let rebuilt = preview(&data, &regen_req);
    assert_eq!(rebuilt["regenerated"], json!(true));
    assert_eq!(rebuilt["complete"], json!(true));
    assert_eq!(rebuilt["cancelled"], json!(false));
    assert_eq!(rebuilt["up_to_date"], json!(false));
    assert_eq!(
        rebuilt["reason"],
        json!("the previous preview set was incomplete")
    );
    assert!(
        out.join("chapter_000.png").is_file(),
        "regenerate must restore chapter_000.png"
    );
    let restored = readback(&out.join("chapter_000.png"), "png");
    assert_eq!((restored.0, restored.1), (THUMB_W, THUMB_H));
    assert_colour(
        &restored.2,
        restored.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(0, 0),
        0,
        "restored chapter_000.png",
    );

    // Status and subsequent regenerate now report complete and up_to_date.
    let st = preview(&data, &status_req);
    assert_eq!(st["complete"], json!(true));
    assert_eq!(st["up_to_date"], json!(true));
    let noop = preview(&data, &regen_req);
    assert_eq!(noop["regenerated"], json!(false));
    assert_eq!(noop["up_to_date"], json!(true));

    // 4. Corrupting chapter_001.png is detected across served RPC status,
    //    lookup, and repaired by served RPC regenerate.
    fs::write(out.join("chapter_001.png"), b"corrupt-non-png-payload")
        .expect("corrupt chapter_001.png");
    let server = Server::start(&data);
    let (text, is_error) = server.call_text("playback_preview_thumbnails", status_req.clone());
    assert!(!is_error, "served status must succeed: {text}");
    let rpc_st: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rpc_st["complete"], json!(false));
    assert_eq!(rpc_st["up_to_date"], json!(false));

    let (text, is_error) = server.call_text("playback_preview_thumbnails", lookup_req.clone());
    assert!(
        is_error,
        "served lookup with corrupt preview must fail: {text}"
    );
    assert!(text.contains("truncated or corrupt"), "{text}");

    let (text, is_error) = server.call_text("playback_preview_thumbnails", regen_req.clone());
    assert!(
        !is_error,
        "served regenerate must repair corrupt preview: {text}"
    );
    let rpc_rebuilt: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(rpc_rebuilt["regenerated"], json!(true));
    assert_eq!(rpc_rebuilt["complete"], json!(true));
    let ch1 = readback(&out.join("chapter_001.png"), "png");
    assert_colour(
        &ch1.2,
        ch1.0,
        THUMB_W / 2,
        THUMB_H / 2,
        expected_colour(6, 0),
        0,
        "repaired chapter_001.png",
    );

    // 5. Missing preview detection and regeneration also works for JPEG and WebP sets.
    for (fmt, ext) in [("jpeg", "jpg"), ("webp", "webp")] {
        let fmt_dir = root.join(format!("previews-{fmt}"));
        let mut req = base_request(&source, &fmt_dir);
        req["format"] = json!(fmt);
        let built = preview(&data, &req);
        assert_eq!(built["complete"], json!(true));
        let first_file = format!("chapter_000.{ext}");
        assert!(fmt_dir.join(&first_file).is_file());

        fs::remove_file(fmt_dir.join(&first_file)).expect("removed format preview");
        let mut st_req = req.clone();
        st_req["action"] = json!("status");
        let st = preview(&data, &st_req);
        assert_eq!(
            st["complete"],
            json!(false),
            "{fmt}: missing preview must mark incomplete"
        );
        assert_eq!(
            st["up_to_date"],
            json!(false),
            "{fmt}: missing preview must mark stale"
        );

        let mut rg_req = req.clone();
        rg_req["action"] = json!("regenerate");
        let rg = preview(&data, &rg_req);
        assert_eq!(
            rg["regenerated"],
            json!(true),
            "{fmt}: regenerate must rebuild"
        );
        assert!(
            fmt_dir.join(&first_file).is_file(),
            "{fmt}: missing preview restored"
        );
    }
}
