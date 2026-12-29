//! End-to-end video contact-sheet export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder: twelve frames at twenty four frames per second, six dark and six
//! bright, every frame carrying its own solid colour so the frame a thumbnail
//! shows is read straight off its pixels. The exports are driven through the
//! command line, the settings registry and the served RPC surface, and every
//! sheet is read back with the product's own decoders — its size, its
//! background, its thumbnail colours, its labels — so the picture is proved to
//! survive the trip rather than merely reported.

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
use disc_library::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags};
use disc_library::preview_stills::{decode_jpeg_bytes, decode_qoi_bytes, decode_webp_bytes};
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const FRAMES: usize = 12;
const FPS: u32 = 24;

/// The thumbnail, margin and spacing every sheet test composes at.
const THUMB_W: usize = 48;
const THUMB_H: usize = 32;
const MARGIN: usize = 8;
const SPACING: usize = 8;

static SCRATCH_SHEET: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SHEET.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("contact-sheet-export-scratch")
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
/// solid colour, so the frame a thumbnail shows is read straight off its
/// pixels. Frames zero to five are dark and six to eleven are bright, which
/// gives the scene detector one unambiguous cut at frame six.
fn frame_colour(frame: usize) -> Colour {
    if frame < 6 {
        let base = 2_000 + frame as u16 * 500;
        Colour::new(base, base, 8_000 + frame as u16 * 500)
    } else {
        let base = 40_000 + (frame as u16 - 6) * 500;
        Colour::new(base, base, 52_000 + (frame as u16 - 6) * 500)
    }
}

/// A fixture picture: one frame of solid colour.
fn fixture_picture(frame: usize) -> Picture {
    let colour = frame_colour(frame);
    let pixels = vec![colour; (WIDTH as usize) * (HEIGHT as usize)];
    Picture::with_alpha(WIDTH, HEIGHT, pixels, None).expect("the fixture picture is built")
}

/// Write a real uncompressed RGBA movie, optionally carrying chapters.
///
/// The uncompressed format keeps every sample exactly, so a test that measures
/// a thumbnail colour measures the contact-sheet encoder and nothing else.
fn write_source(path: &Path, chapters: &[MarkerSpan]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), chapters)
        .expect("the writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..FRAMES {
        let picture = fixture_picture(frame);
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

/// The eight bit colour one fixture frame reduces to on a sheet.
fn expected_colour(frame: usize) -> [u8; 3] {
    let colour = frame_colour(frame);
    [
        expected8(colour.r),
        expected8(colour.g),
        expected8(colour.b),
    ]
}

/// Read back a sheet the product's own PNG encoder wrote: eight bit RGB,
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

/// Read back a sheet the product's own BMP encoder wrote: a twenty four bit
/// bitmap whose rows run top down, so the height field carries the negative of
/// the row count. The product's BMP decoder reads the height as unsigned and
/// so only serves bottom-up files, which is why this reader is test-local.
fn read_bmp(bytes: &[u8]) -> (usize, usize, Vec<u8>) {
    assert!(
        bytes.len() > 54 && &bytes[..2] == b"BM",
        "the file is a bitmap"
    );
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = u32::from_le_bytes(bytes[18..22].try_into().unwrap()) as usize;
    let height_field = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let top_down = height_field < 0;
    let height = height_field.unsigned_abs() as usize;
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    assert_eq!(bpp, 24, "the bitmap carries twenty four bit samples");
    let stride = (width * 3 + 3) & !3;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for row in 0..height {
        // A top-down file holds the first row first; a bottom-up file holds
        // the last row first.
        let file_row = if top_down { row } else { height - 1 - row };
        let base = data_offset + file_row * stride;
        for column in 0..width {
            let at = base + column * 3;
            // The rows hold blue, green and red in that order.
            rgb.extend([bytes[at + 2], bytes[at + 1], bytes[at]]);
        }
    }
    (width, height, rgb)
}

/// Read one exported sheet back into a top-down eight bit RGB buffer, through
/// the product's own decoders.
fn readback(path: &Path, format: &str) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("the sheet reads: {e}"));
    match format {
        "png" => read_png(&bytes),
        "jpeg" | "jpg" => {
            let frame = decode_jpeg_bytes(&bytes, 0).expect("the JPEG decodes");
            (frame.width as usize, frame.height as usize, frame.rgb)
        }
        "webp" => {
            let frame = decode_webp_bytes(&bytes, 0).expect("the WebP decodes");
            (frame.width as usize, frame.height as usize, frame.rgb)
        }
        "qoi" => {
            let frame = decode_qoi_bytes(&bytes, 0).expect("the QOI decodes");
            (frame.width as usize, frame.height as usize, frame.rgb)
        }
        "bmp" => read_bmp(&bytes),
        other => panic!("unknown format {other}"),
    }
}

/// The centre of one thumbnail cell, in sheet coordinates.
fn cell_xy(row: usize, column: usize) -> (usize, usize) {
    (
        MARGIN + column * (THUMB_W + SPACING) + THUMB_W / 2,
        MARGIN + row * (THUMB_H + SPACING) + THUMB_H / 2,
    )
}

/// The eight bit colour of one sheet pixel.
fn sample(rgb: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
    let at = (y * width + x) * 3;
    [rgb[at], rgb[at + 1], rgb[at + 2]]
}

/// Assert one sheet pixel carries an expected colour, within a tolerance.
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

/// Count the pixels of one cell band that differ from the plain frame colour.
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

/// Run an export through the command line.
fn export(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--contact-sheet", &request.to_string()])
}

/// The base request every sheet test shares: a small fixed sheet geometry.
fn base_request(source: &Path, output: &Path) -> Value {
    json!({
        "source": source.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "thumbnail_width": THUMB_W,
        "thumbnail_height": THUMB_H,
        "margin": MARGIN,
        "spacing": SPACING,
        "fit": "stretch",
        "scale_filter": "nearest",
    })
}

/// The file name an export answer reports at one index.
fn file_name(answer: &Value, index: usize) -> String {
    answer["files"][index]
        .as_str()
        .unwrap_or_else(|| panic!("the answer names its files: {answer}"))
        .to_string()
}

/// The path of one sheet an export answer reports.
fn sheet_path(answer: &Value, index: usize) -> PathBuf {
    let dir = Path::new(
        answer["output_dir"]
            .as_str()
            .expect("the answer names its output folder"),
    );
    dir.join(file_name(answer, index))
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn interval_sampling_paginates_the_sheets() {
    let scratch = Scratch::new("interval");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    let mut request = base_request(&source, &out);
    request["sampling"] = json!("interval");
    request["interval_seconds"] = json!(0.1);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);

    assert_eq!(answer["operation"], json!("contact_sheet"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["sampling"], json!("interval"));
    assert_eq!(answer["interval_ms"], json!(100));
    // A tenth of a second across the five hundred millisecond source carries
    // four frames, on two pages of one row and two columns.
    assert_eq!(answer["sampled_frames"], json!(4));
    assert_eq!(answer["sheets"], json!(2));
    assert_eq!(answer["sheet_width"], json!(120));
    assert_eq!(answer["sheet_height"], json!(48));
    assert_eq!(
        file_name(&answer, 0),
        "source_contact_sheet_01.png",
        "the first page is named in order"
    );
    assert_eq!(
        file_name(&answer, 1),
        "source_contact_sheet_02.png",
        "the second page is named in order"
    );

    // Both pages read back: every thumbnail is the real frame it names, the
    // frames run in time order across the pages, and the margin carries the
    // background.
    let page_one = readback(&sheet_path(&answer, 0), "png");
    let page_two = readback(&sheet_path(&answer, 1), "png");
    assert_eq!((page_one.0, page_one.1), (120, 48));
    assert_eq!((page_two.0, page_two.1), (120, 48));
    let (x0, y0) = cell_xy(0, 0);
    let (x1, y1) = cell_xy(0, 1);
    assert_colour(
        &page_one.2,
        page_one.0,
        x0,
        y0,
        expected_colour(0),
        0,
        "the first thumbnail",
    );
    assert_colour(
        &page_one.2,
        page_one.0,
        x1,
        y1,
        expected_colour(3),
        0,
        "the second thumbnail",
    );
    assert_colour(
        &page_two.2,
        page_two.0,
        x0,
        y0,
        expected_colour(6),
        0,
        "the third thumbnail",
    );
    assert_colour(
        &page_two.2,
        page_two.0,
        x1,
        y1,
        expected_colour(9),
        0,
        "the fourth thumbnail",
    );
    assert_colour(&page_one.2, page_one.0, 4, 4, [0, 0, 0], 0, "the margin");
}

#[test]
fn count_sampling_fills_pages_in_order() {
    let scratch = Scratch::new("count");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    let mut request = base_request(&source, &out);
    request["sampling"] = json!("count");
    request["frame_count"] = json!(6);
    request["rows"] = json!(2);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);

    assert_eq!(answer["sampling"], json!("count"));
    assert_eq!(answer["frame_count"], json!(6));
    // Six frames spread evenly across twelve are zero, two, four, six, eight
    // and eleven: the first page holds a full two by two grid, the second
    // holds the last two and leaves the rest of its grid on the background.
    assert_eq!(answer["sampled_frames"], json!(6));
    assert_eq!(answer["sheets"], json!(2));
    assert_eq!(answer["sheet_width"], json!(120));
    assert_eq!(answer["sheet_height"], json!(88));

    let page_one = readback(&sheet_path(&answer, 0), "png");
    let page_two = readback(&sheet_path(&answer, 1), "png");
    for (slot, frame) in [0usize, 2, 4, 6].into_iter().enumerate() {
        let (row, column) = (slot / 2, slot % 2);
        let (x, y) = cell_xy(row, column);
        assert_colour(
            &page_one.2,
            page_one.0,
            x,
            y,
            expected_colour(frame),
            0,
            &format!("the first page cell {slot}"),
        );
    }
    let (x0, y0) = cell_xy(0, 0);
    let (x1, y1) = cell_xy(0, 1);
    let (x2, y2) = cell_xy(1, 0);
    let (x3, y3) = cell_xy(1, 1);
    assert_colour(
        &page_two.2,
        page_two.0,
        x0,
        y0,
        expected_colour(8),
        0,
        "the second page first cell",
    );
    assert_colour(
        &page_two.2,
        page_two.0,
        x1,
        y1,
        expected_colour(11),
        0,
        "the second page second cell",
    );
    assert_colour(
        &page_two.2,
        page_two.0,
        x2,
        y2,
        [0, 0, 0],
        0,
        "the second page third cell is background",
    );
    assert_colour(
        &page_two.2,
        page_two.0,
        x3,
        y3,
        [0, 0, 0],
        0,
        "the second page fourth cell is background",
    );
}

#[test]
fn scene_sampling_finds_the_only_cut() {
    let scratch = Scratch::new("scene");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    let mut request = base_request(&source, &out);
    request["sampling"] = json!("scene");
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);

    assert_eq!(answer["sampling"], json!("scene"));
    // The in-house detector finds the one cut between the dark and bright
    // halves, so the sheet carries the opening frame and the first frame
    // after the cut.
    assert_eq!(answer["sampled_frames"], json!(2));
    assert_eq!(answer["sheets"], json!(1));

    let sheet = readback(&sheet_path(&answer, 0), "png");
    let (x0, y0) = cell_xy(0, 0);
    let (x1, y1) = cell_xy(0, 1);
    assert_colour(
        &sheet.2,
        sheet.0,
        x0,
        y0,
        expected_colour(0),
        0,
        "the first thumbnail is the dark opening frame",
    );
    assert_colour(
        &sheet.2,
        sheet.0,
        x1,
        y1,
        expected_colour(6),
        0,
        "the second thumbnail is the first frame after the cut",
    );
}

#[test]
fn chapter_sampling_walks_the_chapter_list() {
    let scratch = Scratch::new("chapter");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &fixture_chapters());
    let out = root.join("sheets");

    let mut request = base_request(&source, &out);
    request["sampling"] = json!("chapter");
    request["label_chapter"] = json!(true);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);

    assert_eq!(answer["sampling"], json!("chapter"));
    assert_eq!(answer["chapters"], json!(2));
    // The two chapter starts land on frames zero and six.
    assert_eq!(answer["sampled_frames"], json!(2));
    assert_eq!(answer["sheets"], json!(1));

    let sheet = readback(&sheet_path(&answer, 0), "png");
    let (x0, y0) = cell_xy(0, 0);
    let (x1, y1) = cell_xy(0, 1);
    // The chapter title is drawn across the top band of each cell, so the cell
    // centres sit on the title; the lower part of each cell stays the plain
    // frame colour, and that is what these assertions read.
    let clean_y0 = y0 - THUMB_H / 2 + 27;
    let clean_y1 = y1 - THUMB_H / 2 + 27;
    assert_colour(
        &sheet.2,
        sheet.0,
        x0,
        clean_y0,
        expected_colour(0),
        0,
        "the first thumbnail is the first chapter frame",
    );
    assert_colour(
        &sheet.2,
        sheet.0,
        x1,
        clean_y1,
        expected_colour(6),
        0,
        "the second thumbnail is the second chapter frame",
    );
    // The chapter titles are drawn: the top band of each cell carries text
    // that differs from the plain frame colour.
    assert!(
        count_label_pixels(
            &sheet.2,
            sheet.0,
            x0 - THUMB_W / 2 + 4,
            y0 - THUMB_H / 2 + 4,
            THUMB_W - 8,
            22,
            expected_colour(0),
            0
        ) > 0,
        "the first cell carries its chapter title"
    );
    assert!(
        count_label_pixels(
            &sheet.2,
            sheet.0,
            x1 - THUMB_W / 2 + 4,
            y1 - THUMB_H / 2 + 4,
            THUMB_W - 8,
            22,
            expected_colour(6),
            0
        ) > 0,
        "the second cell carries its chapter title"
    );
}

#[test]
fn every_format_writes_a_sheet_that_reads_back() {
    for format in ["png", "jpeg", "bmp", "webp", "qoi"] {
        let scratch = Scratch::new(&format!("format-{format}"));
        let root = scratch.path();
        let data = scratch.data();
        let source = root.join("source.mov");
        write_source(&source, &[]);
        let out = root.join("sheets");

        let mut request = base_request(&source, &out);
        request["sampling"] = json!("count");
        request["frame_count"] = json!(2);
        request["rows"] = json!(1);
        request["columns"] = json!(2);
        request["format"] = json!(format);
        let answer = export(&data, request);

        assert_eq!(
            answer["format"],
            json!(if format == "jpeg" { "jpg" } else { format })
        );
        // Two frames spread evenly across twelve are the first and the last.
        assert_eq!(answer["sampled_frames"], json!(2));
        assert_eq!(answer["sheets"], json!(1));
        let extension = if format == "jpeg" { "jpg" } else { format };
        assert!(
            file_name(&answer, 0).ends_with(&format!(".{extension}")),
            "the {format} sheet carries its extension"
        );

        let sheet = readback(&sheet_path(&answer, 0), format);
        assert_eq!(
            (sheet.0, sheet.1),
            (120, 48),
            "the {format} sheet carries its size"
        );
        // Lossless formats keep every sample exactly; lossy JPEG stays within
        // its own noise. The cell centres are the frame colours and the margin
        // is the background in every case.
        let tolerance = if format == "jpeg" { 4 } else { 0 };
        let (x0, y0) = cell_xy(0, 0);
        let (x1, y1) = cell_xy(0, 1);
        assert_colour(
            &sheet.2,
            sheet.0,
            x0,
            y0,
            expected_colour(0),
            tolerance,
            &format!("the {format} first thumbnail"),
        );
        assert_colour(
            &sheet.2,
            sheet.0,
            x1,
            y1,
            expected_colour(11),
            tolerance,
            &format!("the {format} second thumbnail"),
        );
        assert_colour(
            &sheet.2,
            sheet.0,
            4,
            4,
            [0, 0, 0],
            tolerance,
            &format!("the {format} margin"),
        );
    }
}

#[test]
fn timestamps_label_every_thumbnail() {
    let scratch = Scratch::new("timestamps");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    let mut request = base_request(&source, &out);
    request["sampling"] = json!("count");
    request["frame_count"] = json!(2);
    request["label_timestamp"] = json!(true);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);
    assert_eq!(answer["sampled_frames"], json!(2));

    let sheet = readback(&sheet_path(&answer, 0), "png");
    for (column, frame) in [0usize, 11].into_iter().enumerate() {
        let (x, y) = cell_xy(0, column);
        let cell_x = x - THUMB_W / 2;
        let cell_y = y - THUMB_H / 2;
        // The bottom band of the cell carries the timestamp; the top stays the
        // plain frame colour.
        assert!(
            count_label_pixels(
                &sheet.2,
                sheet.0,
                cell_x + 4,
                cell_y + 10,
                THUMB_W - 8,
                22,
                expected_colour(frame),
                0
            ) > 0,
            "the cell for frame {frame} carries its timestamp"
        );
        assert_eq!(
            count_label_pixels(
                &sheet.2,
                sheet.0,
                cell_x,
                cell_y,
                THUMB_W,
                9,
                expected_colour(frame),
                0
            ),
            0,
            "the top of the cell for frame {frame} stays plain"
        );
    }
}

#[test]
fn the_range_limits_the_frames() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    // The two hundred to three hundred fifty millisecond window holds frames
    // five and eight.
    let mut request = base_request(&source, &out);
    request["sampling"] = json!("interval");
    request["interval_seconds"] = json!(0.1);
    request["start_ms"] = json!(200);
    request["end_ms"] = json!(350);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let answer = export(&data, request);
    assert_eq!(answer["sampled_frames"], json!(2));
    let sheet = readback(&sheet_path(&answer, 0), "png");
    let (x0, y0) = cell_xy(0, 0);
    let (x1, y1) = cell_xy(0, 1);
    assert_colour(
        &sheet.2,
        sheet.0,
        x0,
        y0,
        expected_colour(5),
        0,
        "the first ranged thumbnail",
    );
    assert_colour(
        &sheet.2,
        sheet.0,
        x1,
        y1,
        expected_colour(8),
        0,
        "the second ranged thumbnail",
    );

    // A start beyond the end of the source is refused, and a range that runs
    // backwards is refused, both without writing a folder.
    let error = cli_fails(
        &data,
        &[
            "--contact-sheet",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join("beyond").to_string_lossy(),
                "start_ms": 600,
                "end_ms": 700,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("beyond the end"), "{error}");
    assert!(
        !root.join("beyond").exists(),
        "the refused export wrote no folder"
    );

    let error = cli_fails(
        &data,
        &[
            "--contact-sheet",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join("backwards").to_string_lossy(),
                "start_ms": 400,
                "end_ms": 100,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("before start_ms"), "{error}");
    assert!(
        !root.join("backwards").exists(),
        "the refused export wrote no folder"
    );
}

#[test]
fn the_settings_registry_drives_the_export() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);

    // The saved row count drives the export when the request leaves it out.
    let answer = cli_ok(&data, &["--settings-set", "contact_sheet.rows=1"]);
    assert_eq!(answer["key"], json!("contact_sheet.rows"));

    let mut request = base_request(&source, &root.join("saved"));
    request["sampling"] = json!("count");
    request["frame_count"] = json!(4);
    request["columns"] = json!(4);
    request["format"] = json!("png");
    let result = export(&data, request);
    assert_eq!(
        result["rows"],
        json!(1),
        "the saved row count drives the export"
    );
    assert_eq!(result["sheet_height"], json!(48));

    // An explicit request outranks the saved setting.
    let mut request = base_request(&source, &root.join("override"));
    request["sampling"] = json!("count");
    request["frame_count"] = json!(4);
    request["rows"] = json!(2);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let result = export(&data, request);
    assert_eq!(
        result["rows"],
        json!(2),
        "the request outranks the saved row count"
    );
    assert_eq!(result["sheet_height"], json!(88));

    // A saved switch drives the export too: the timestamp is drawn without the
    // request naming it.
    cli_ok(
        &data,
        &["--settings-set", "contact_sheet.label_timestamp=true"],
    );
    let mut request = base_request(&source, &root.join("labelled"));
    request["sampling"] = json!("count");
    request["frame_count"] = json!(2);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let result = export(&data, request);
    let sheet = readback(&sheet_path(&result, 0), "png");
    let (x, y) = cell_xy(0, 0);
    assert!(
        count_label_pixels(
            &sheet.2,
            sheet.0,
            x - THUMB_W / 2 + 4,
            y - THUMB_H / 2 + 10,
            THUMB_W - 8,
            22,
            expected_colour(0),
            0
        ) > 0,
        "the saved switch draws the timestamp"
    );
}

#[test]
fn a_scoped_failure_stays_local() {
    let scratch = Scratch::new("scoped");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);

    // Chapter sampling on a source without chapters is a scoped failure.
    let error = cli_fails(
        &data,
        &[
            "--contact-sheet",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": root.join("chapters").to_string_lossy(),
                "sampling": "chapter",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("no chapter"), "{error}");
    assert!(
        !root.join("chapters").exists(),
        "the refused export wrote no folder"
    );

    // An unknown action and a missing source are refused too.
    let error = cli_fails(
        &data,
        &[
            "--contact-sheet",
            &json!({
                "source": source.to_string_lossy(),
                "action": "preview",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("action"), "{error}");
    let error = cli_fails(
        &data,
        &[
            "--contact-sheet",
            &json!({ "output_dir": root.join("x").to_string_lossy() }).to_string(),
        ],
    );
    assert!(error.contains("source"), "{error}");

    // The operation and the source are untouched: an export still writes its
    // sheet afterwards.
    let mut request = base_request(&source, &root.join("fine"));
    request["sampling"] = json!("count");
    request["frame_count"] = json!(2);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let result = export(&data, request);
    assert_eq!(result["sampled_frames"], json!(2));
    assert!(
        sheet_path(&result, 0).exists(),
        "the export still writes its sheet"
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
fn the_served_surface_exports_reports_and_stays_available() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);
    let out = root.join("sheets");

    let server = Server::start(&data);

    // The operation is published with every runtime-configurable field.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("contact_sheet"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output_dir",
        "sampling",
        "interval_seconds",
        "frame_count",
        "scene_change_percent",
        "scene_gap",
        "scene_scan_frames",
        "rows",
        "columns",
        "thumbnail_width",
        "thumbnail_height",
        "scale_filter",
        "fit",
        "spacing",
        "margin",
        "background",
        "label_timestamp",
        "label_chapter",
        "label_px",
        "label_color",
        "format",
        "name_pattern",
        "start_ms",
        "end_ms",
        "workers",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }

    // A served export writes its sheet and reads back.
    let mut request = base_request(&source, &out);
    request["sampling"] = json!("count");
    request["frame_count"] = json!(2);
    request["rows"] = json!(1);
    request["columns"] = json!(2);
    request["format"] = json!("png");
    let (text, is_error) = server.call_text("contact_sheet", request);
    assert!(!is_error, "the served export succeeds: {text}");
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["operation"], json!("contact_sheet"));
    assert_eq!(result["sampled_frames"], json!(2));
    let sheet = root.join("sheets").join(file_name(&result, 0));
    assert!(sheet.exists(), "the served export wrote its sheet");
    let read = readback(&sheet, "png");
    let (x0, y0) = cell_xy(0, 0);
    assert_colour(
        &read.2,
        read.0,
        x0,
        y0,
        expected_colour(0),
        0,
        "the served sheet thumbnail",
    );

    // Chapter sampling on a source without chapters is a scoped failure: the
    // answer carries an error and names the missing chapters.
    let mut failed = base_request(&source, &root.join("chapters"));
    failed["sampling"] = json!("chapter");
    let (text, is_error) = server.call_text("contact_sheet", failed);
    assert!(is_error, "the served chapter export fails: {text}");
    assert!(text.contains("no chapter"), "{text}");

    // The failure stays local: the server still exports, and the operation is
    // still published.
    let mut again = base_request(&source, &root.join("again"));
    again["sampling"] = json!("count");
    again["frame_count"] = json!(2);
    again["rows"] = json!(1);
    again["columns"] = json!(2);
    again["format"] = json!("png");
    let (text, is_error) = server.call_text("contact_sheet", again);
    assert!(!is_error, "the served export still succeeds: {text}");
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["sampled_frames"], json!(2));
    let tools = server.tools_list();
    assert!(
        tools["tools"]
            .as_array()
            .expect("the tool list is an array")
            .iter()
            .any(|tool| tool["name"] == json!("contact_sheet")),
        "the operation is still published after the failure"
    );
}

#[test]
fn workers_setting_and_request_control_rendering_concurrency() {
    let scratch = Scratch::new("workers");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_source(&source, &[]);

    // Twelve frames on one-by-one sheets gives twelve independent page jobs,
    // which previously ran on the full pool even when workers=1 was requested.
    let mut single = base_request(&source, &root.join("workers-1"));
    single["sampling"] = json!("count");
    single["frame_count"] = json!(FRAMES);
    single["rows"] = json!(1);
    single["columns"] = json!(1);
    single["format"] = json!("png");
    single["workers"] = json!(1);
    let result_one = export(&data, single);
    assert_eq!(result_one["sheets"], json!(FRAMES));
    assert_eq!(result_one["workers"], json!(1));
    assert_eq!(
        result_one["threads"],
        json!(1),
        "workers=1 must render on a single thread"
    );
    let first_sheet_one = fs::read(sheet_path(&result_one, 0)).expect("sheet 1 reads");
    let last_sheet_one = fs::read(sheet_path(&result_one, FRAMES - 1)).expect("last sheet reads");

    // The saved settings registry key contact_sheet.workers=1 must govern
    // concurrency when the request omits workers.
    let saved = cli_ok(&data, &["--settings-set", "contact_sheet.workers=1"]);
    assert_eq!(saved["key"], json!("contact_sheet.workers"));
    let mut from_settings = base_request(&source, &root.join("workers-from-settings"));
    from_settings["sampling"] = json!("count");
    from_settings["frame_count"] = json!(FRAMES);
    from_settings["rows"] = json!(1);
    from_settings["columns"] = json!(1);
    from_settings["format"] = json!("png");
    let result_saved = export(&data, from_settings);
    assert_eq!(result_saved["sheets"], json!(FRAMES));
    assert_eq!(result_saved["workers"], json!(1));
    assert_eq!(
        result_saved["threads"],
        json!(1),
        "saved contact_sheet.workers=1 must control actual threads"
    );

    // Explicit workers=2 overrides saved workers=1, bounds concurrency to at
    // most 2 (exactly 2 on multicore hosts), and produces identical PNG bytes.
    let mut two = base_request(&source, &root.join("workers-2"));
    two["sampling"] = json!("count");
    two["frame_count"] = json!(FRAMES);
    two["rows"] = json!(1);
    two["columns"] = json!(1);
    two["format"] = json!("png");
    two["workers"] = json!(2);
    let result_two = export(&data, two);
    assert_eq!(result_two["sheets"], json!(FRAMES));
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let expected_two = 2usize.min(cpus) as u64;
    assert_eq!(result_two["workers"], json!(expected_two));
    assert_eq!(result_two["threads"], json!(expected_two));
    assert_eq!(
        fs::read(sheet_path(&result_two, 0)).expect("sheet 1 reads"),
        first_sheet_one,
        "workers=2 must match workers=1 output byte for byte"
    );
    assert_eq!(
        fs::read(sheet_path(&result_two, FRAMES - 1)).expect("last sheet reads"),
        last_sheet_one,
        "workers=2 last sheet must match workers=1 output byte for byte"
    );

    // Explicit workers=0 restores bounded multicore auto scheduling and never
    // exceeds its reserved worker count.
    let mut auto = base_request(&source, &root.join("workers-auto"));
    auto["sampling"] = json!("count");
    auto["frame_count"] = json!(FRAMES);
    auto["rows"] = json!(1);
    auto["columns"] = json!(1);
    auto["format"] = json!("png");
    auto["workers"] = json!(0);
    let result_auto = export(&data, auto);
    let auto_workers = result_auto["workers"]
        .as_u64()
        .expect("workers is a number");
    let auto_threads = result_auto["threads"]
        .as_u64()
        .expect("threads is a number");
    assert!(auto_workers >= 1);
    assert!(auto_threads >= 1);
    assert!(
        auto_threads <= auto_workers,
        "threads ({auto_threads}) must never exceed memory-accounted workers ({auto_workers})"
    );
    if cpus >= 2 {
        assert!(
            auto_threads >= 2,
            "auto mode must use multicore concurrency on a {cpus}-core host"
        );
    }
}
