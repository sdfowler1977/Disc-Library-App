//! End-to-end bitmap sequence export on real media.
//!
//! The fixtures are real movies written by the product's own encoders, the
//! exports are driven through the command line, the settings and the served
//! RPC surface, and the written bitmaps are read back byte by byte, so the
//! pictures are proved to survive the trip rather than merely reported.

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
// The product's own encoders, reached through the shipped library.
// ---------------------------------------------------------------------------

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 32;
const HEIGHT: u32 = 24;
const FRAMES: usize = 4;
const FPS: u32 = 24;

/// The colour every fixture pixel carries.
const RED: u16 = 0xE0_00;
const GREEN: u16 = 0x40_00;
const BLUE: u16 = 0x80_00;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("bmp-sequence-scratch")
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
    // The red channel carries the number of the frame, so no two frames of
    // the fixture hold the same picture and a written bitmap can be traced
    // back to the frame it came from.
    let red = RED + frame as u16 * 0x01_00;
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(red, GREEN, BLUE))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| {
            let x = (index % WIDTH as usize) as u32;
            fixture_alpha(frame, x)
        })
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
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

// ---------------------------------------------------------------------------
// Reading the written bitmaps back.
// ---------------------------------------------------------------------------

/// One bitmap that was read back from the disk.
struct Bitmap {
    width: u32,
    height: u32,
    bits: u16,
    top_down: bool,
    /// The colour of every pixel, red, green and blue, row after row from the top.
    colour: Vec<u8>,
    /// The alpha plane of every pixel, when the file carries one.
    alpha: Option<Vec<u8>>,
}

/// Read a bitmap file and pull it apart.
fn read_bitmap(path: &Path) -> Bitmap {
    let bytes = fs::read(path).expect("the bitmap is read");
    assert!(bytes.len() > 54, "the bitmap carries a header");
    assert_eq!(
        &bytes[0..2],
        b"BM",
        "the file starts with the bitmap signature"
    );
    let size = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize;
    assert_eq!(
        size,
        bytes.len(),
        "the file header names the size of the file"
    );
    let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let header = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    assert!(
        header == 40 || header == 108,
        "the information header is known"
    );
    let width = u32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let raw_height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bits = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    assert!(
        bits == 24 || bits == 32,
        "the file carries 24 or 32 bits a pixel"
    );
    let top_down = raw_height < 0;
    let height = raw_height.unsigned_abs();
    let bytes_per_pixel = usize::from(bits / 8);
    let stride = (width as usize * bytes_per_pixel + 3) & !3;
    let mut colour = Vec::with_capacity(width as usize * height as usize * 3);
    let mut alpha = if bits == 32 {
        Some(Vec::with_capacity(width as usize * height as usize))
    } else {
        None
    };
    for row in 0..height as usize {
        // A bottom-up file holds the last row of the picture first.
        let y = if top_down {
            row
        } else {
            height as usize - 1 - row
        };
        let start = offset + y * stride;
        for x in 0..width as usize {
            let pixel = &bytes[start + x * bytes_per_pixel..start + (x + 1) * bytes_per_pixel];
            colour.push(pixel[2]);
            colour.push(pixel[1]);
            colour.push(pixel[0]);
            if let Some(plane) = alpha.as_mut() {
                plane.push(pixel[3]);
            }
        }
    }
    Bitmap {
        width,
        height,
        bits,
        top_down,
        colour,
        alpha,
    }
}

/// The eight bit sample of a sixteen bit one.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The colour of one pixel of a fixture picture, as eight bit samples.
fn fixture_colour(frame: usize, x: u32) -> (u8, u8, u8) {
    let picture = fixture_picture(frame);
    let colour = picture.pixels()[(x as usize) % WIDTH as usize];
    (to_byte(colour.r), to_byte(colour.g), to_byte(colour.b))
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
    for name in [
        "DISC_LIBRARY_BMP_SEQUENCE",
        "DISC_LIBRARY_BMP_SEQUENCE_BIT_DEPTH",
        "DISC_LIBRARY_BMP_SEQUENCE_ROW_ORDER",
        "DISC_LIBRARY_BMP_SEQUENCE_ALPHA",
        "DISC_LIBRARY_BMP_SEQUENCE_FRAME_START",
        "DISC_LIBRARY_BMP_SEQUENCE_FRAME_END",
        "DISC_LIBRARY_BMP_SEQUENCE_FPS",
        "DISC_LIBRARY_BMP_SEQUENCE_DENOMINATOR",
        "DISC_LIBRARY_BMP_SEQUENCE_PREFIX",
        "DISC_LIBRARY_BMP_SEQUENCE_START_NUMBER",
        "DISC_LIBRARY_BMP_SEQUENCE_DIGITS",
        "DISC_LIBRARY_BMP_SEQUENCE_OVERWRITE",
        "DISC_LIBRARY_BMP_SEQUENCE_WORKERS",
    ] {
        command.env_remove(name);
    }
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
    cli_ok(data, &["--bmp-sequence", &payload])
}

/// The files a folder holds, sorted by name.
fn files_in(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .expect("the folder is read")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_one_bitmap_a_frame() {
    let scratch = Scratch::new("frames");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("out");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert_eq!(answer["bit_depth"], json!(24));
    assert_eq!(answer["row_order"], json!("bottom_up"));
    assert_eq!(answer["first_file"], json!("frame0001.bmp"));
    assert_eq!(answer["last_file"], json!("frame0004.bmp"));

    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "frame0001.bmp".to_owned(),
            "frame0002.bmp".to_owned(),
            "frame0003.bmp".to_owned(),
            "frame0004.bmp".to_owned()
        ],
        "the folder holds one bitmap a frame"
    );

    // Every bitmap carries the picture of its frame.
    for (index, name) in names.iter().enumerate() {
        let bitmap = read_bitmap(&output.join(name));
        assert_eq!(bitmap.width, WIDTH);
        assert_eq!(bitmap.height, HEIGHT);
        assert_eq!(bitmap.bits, 24);
        assert!(
            !bitmap.top_down,
            "the default order writes the rows from the bottom up"
        );
        assert!(
            bitmap.alpha.is_none(),
            "a 24-bit bitmap carries no alpha plane"
        );
        for x in 0..WIDTH {
            let expected = fixture_colour(index, x);
            let pixel = &bitmap.colour[(x as usize) * 3..(x as usize) * 3 + 3];
            assert_eq!(
                (pixel[0], pixel[1], pixel[2]),
                expected,
                "frame {index} column {x} keeps its colour"
            );
        }
    }
}

#[test]
fn the_export_writes_a_thirty_two_bit_bitmap_with_its_alpha() {
    let scratch = Scratch::new("alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("out");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 32,
        }),
    );
    assert_eq!(answer["bit_depth"], json!(32));
    assert_eq!(answer["source_has_alpha"], json!(true));

    for (index, name) in files_in(&output).iter().enumerate() {
        let bitmap = read_bitmap(&output.join(name));
        assert_eq!(bitmap.bits, 32, "the file carries 32 bits a pixel");
        let plane = bitmap
            .alpha
            .expect("a 32-bit bitmap carries an alpha plane");
        for x in 0..WIDTH {
            let expected = to_byte(fixture_alpha(index, x));
            assert_eq!(
                plane[x as usize], expected,
                "frame {index} column {x} keeps its alpha"
            );
        }
    }
}

#[test]
fn the_export_writes_a_mezzanine_master_with_its_alpha() {
    let scratch = Scratch::new("prores");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("master.mov");
    write_prores_4444(&source, &fixture_pictures());

    let output = root.join("out");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 32,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["source_has_alpha"], json!(true));

    for (index, name) in files_in(&output).iter().enumerate() {
        let bitmap = read_bitmap(&output.join(name));
        assert_eq!(bitmap.bits, 32, "the file carries 32 bits a pixel");
        let plane = bitmap
            .alpha
            .expect("a 32-bit bitmap carries an alpha plane");
        for x in 0..WIDTH {
            assert_eq!(
                plane[x as usize],
                to_byte(fixture_alpha(index, x)),
                "frame {index} column {x} keeps the alpha of the master"
            );
        }
        // The colour of a mezzanine master is carried through the transform
        // that made the master, so it arrives within a step or two of the
        // picture that went into it.
        let expected = fixture_colour(index, 0);
        let expected = [expected.0, expected.1, expected.2];
        let pixel = &bitmap.colour[0..3];
        for channel in 0..3 {
            let difference = i32::from(pixel[channel]) - i32::from(expected[channel]);
            assert!(
                difference.abs() <= 8,
                "frame {index} keeps its colour: {pixel:?} against {expected:?}"
            );
        }
    }
}

#[test]
fn the_row_order_and_the_naming_are_chosen_by_the_caller() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("out");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "row_order": "top_down",
            "prefix": "shot-",
            "start_number": 10,
            "digits": 3,
        }),
    );
    assert_eq!(answer["row_order"], json!("top_down"));
    assert_eq!(answer["first_file"], json!("shot-010.bmp"));
    assert_eq!(answer["last_file"], json!("shot-013.bmp"));

    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "shot-010.bmp".to_owned(),
            "shot-011.bmp".to_owned(),
            "shot-012.bmp".to_owned(),
            "shot-013.bmp".to_owned()
        ]
    );
    let bitmap = read_bitmap(&output.join("shot-010.bmp"));
    assert!(bitmap.top_down, "the rows are written from the top down");
}

#[test]
fn the_frame_range_and_the_frame_rate_are_chosen_by_the_caller() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Two frames of the four the source holds.
    let output = root.join("range");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_start": 1,
            "frame_end": 2,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["frame_start"], json!(1));
    assert_eq!(answer["frame_end"], json!(2));
    let names = files_in(&output);
    assert_eq!(names.len(), 2, "the range holds two frames");
    assert_eq!(
        names,
        vec!["frame0001.bmp".to_owned(), "frame0002.bmp".to_owned()],
        "the files are numbered from the start number"
    );
    // The range holds the second and the third picture of the source.
    for (index, name) in names.iter().enumerate() {
        let bitmap = read_bitmap(&output.join(name));
        let expected = fixture_colour(index + 1, 0);
        let pixel = &bitmap.colour[0..3];
        assert_eq!(
            (pixel[0], pixel[1], pixel[2]),
            expected,
            "{name} holds the picture of frame {}",
            index + 1
        );
    }

    // A sequence that runs at half the rate of the source takes every other
    // frame, so four frames of the source become two frames of the sequence.
    let output = root.join("half");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "fps": 12,
            "denominator": 1,
        }),
    );
    assert_eq!(answer["fps"], json!("12/1"));
    assert_eq!(
        answer["frames"],
        json!(2),
        "the half rate sequence holds two frames"
    );
    let names = files_in(&output);
    assert_eq!(names.len(), 2);
}

#[test]
fn the_timeline_writes_the_pictures_of_its_cut() {
    let scratch = Scratch::new("timeline");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A cut that holds the first three pictures of the source. The positions
    // of an interchange document are fractions of a second, so three frames
    // of a twenty-four frame a second source are an eighth of a second.
    let timeline = root.join("cut.xml");
    fs::write(
        &timeline,
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <timeline format=\"timeline.interchange\" title=\"Cut\" frame-rate=\"24/1\">\n\
             \x20 <track kind=\"video\" name=\"Picture\" timebase=\"24/1\">\n\
             \x20   <clip name=\"Scene\" reel=\"AX\" source-in=\"0/1\" source-out=\"1/8\" timeline-in=\"0/1\"/>\n\
             \x20 </track>\n\
             </timeline>\n"
        ),
    )
    .expect("the timeline is written");

    let output = root.join("out");
    let answer = export(
        &data,
        json!({
            "action": "export_timeline",
            "timeline": timeline.to_string_lossy(),
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("export_timeline"));
    assert_eq!(answer["frames"], json!(3), "the cut holds three pictures");
    assert_eq!(answer["timeline"], json!("Cut"));
    let names = files_in(&output);
    assert_eq!(
        names.len(),
        3,
        "the folder holds one bitmap a picture of the cut"
    );
    for (index, name) in names.iter().enumerate() {
        let bitmap = read_bitmap(&output.join(name));
        let expected = fixture_colour(index, 0);
        let pixel = &bitmap.colour[0..3];
        assert_eq!(
            (pixel[0], pixel[1], pixel[2]),
            expected,
            "picture {index} of the cut keeps its colour"
        );
    }
}

#[test]
fn the_settings_carry_the_shape_of_the_sequence() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // The saved setting supplies the bit depth when the request leaves it out.
    let answer = cli_ok(&data, &["--settings-set", "bmp_sequence.bit_depth=32"]);
    assert_eq!(answer["key"], json!("bmp_sequence.bit_depth"));
    assert_eq!(answer["value"], json!(32));

    // And the saved naming follows.
    let answer = cli_ok(&data, &["--settings-set", "bmp_sequence.prefix=still-"]);
    assert_eq!(answer["value"], json!("still-"));
    let answer = cli_ok(
        &data,
        &["--settings-set", "bmp_sequence.row_order=top_down"],
    );
    assert_eq!(answer["value"], json!("top_down"));

    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(
        result["bit_depth"],
        json!(32),
        "the saved bit depth is used"
    );
    assert_eq!(
        result["row_order"],
        json!("top_down"),
        "the saved row order is used"
    );
    assert_eq!(result["first_file"], json!("still-0001.bmp"));
    let names = files_in(&output);
    assert_eq!(
        names[0], "still-0001.bmp",
        "the saved prefix names the files"
    );
}

#[test]
fn a_refused_export_writes_nothing_and_leaves_the_product_working() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // A bit depth the format does not carry.
    let error = cli_fails(
        &data,
        &[
            "--bmp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "bit_depth": 16,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("bit_depth") && error.contains("bmp_sequence.bit_depth"),
        "the refusal names the depth it refused: {error}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // A frame range that reaches past the end of the source.
    let error = cli_fails(
        &data,
        &[
            "--bmp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_end": 40,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("the source holds"),
        "the refusal counts the frames the source holds: {error}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // A source that is not there.
    let error = cli_fails(
        &data,
        &[
            "--bmp-sequence",
            &json!({
                "source": root.join("missing.mov").to_string_lossy(),
                "output": output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("missing.mov"),
        "the refusal names the source it could not open: {error}"
    );

    // The product is still working after the refusals.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(files_in(&output).len(), FRAMES);
}

#[test]
fn a_file_that_is_already_there_is_not_written_over() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let error = cli_fails(
        &data,
        &[
            "--bmp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("already there"),
        "the refusal names the file that is in the way: {error}"
    );

    // The caller may ask for the files to be written again.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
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
fn the_served_surface_writes_the_bitmap_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("bmp_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "timeline",
        "timeline_text",
        "sources",
        "bit_depth",
        "row_order",
        "alpha",
        "frame_start",
        "frame_end",
        "fps",
        "denominator",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
        "workers",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["bit_depth"]["enum"], json!([24, 32]));
    assert_eq!(
        properties["row_order"]["enum"],
        json!(["top_down", "bottom_up"])
    );
    assert_eq!(properties["alpha"]["enum"], json!(["source", "opaque"]));
    assert_eq!(properties["sources"]["type"], json!("object"));

    let answer = server.call(
        "bmp_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 32,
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
    assert_eq!(result["frames"], json!(FRAMES as u64));
    assert_eq!(result["bit_depth"], json!(32));
    assert_eq!(
        files_in(&output).len(),
        FRAMES,
        "the served export wrote its bitmaps"
    );

    let bitmap = read_bitmap(&output.join("frame0001.bmp"));
    assert_eq!(bitmap.bits, 32, "the served export wrote 32 bit bitmaps");
}

#[test]
fn the_served_surface_refuses_a_bad_request_without_writing_a_file() {
    let scratch = Scratch::new("served-refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    let server = Server::start(&data);
    let answer = server.call(
        "bmp_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 16,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        text.contains("bit_depth") && text.contains("bmp_sequence.bit_depth"),
        "the refusal names the depth it refused: {text}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // The served product is still working.
    let answer = server.call(
        "bmp_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(text.contains("\"frames\":4"), "the export answers: {text}");
    assert_eq!(files_in(&output).len(), FRAMES);
}

#[test]
fn the_operations_widget_carries_the_bitmap_sequence_control_and_a_valid_digest() {
    use sha2::{Digest, Sha256};

    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(
        &fs::read_to_string(&ops_path).expect("read widget.disc-library.operations.dzv3"),
    )
    .expect("parse widget.disc-library.operations.dzv3");
    let controls = ops["controls"]
        .as_object()
        .expect("operations widget carries controls object");

    assert!(
        controls.contains_key("bmp_sequence"),
        "operations.dzv3 missing control bmp_sequence"
    );
    let control = &controls["bmp_sequence"];
    assert_eq!(
        control["actions"],
        json!(["export", "export_timeline", "status"]),
        "the control carries the actions of the operation"
    );
    let fields = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .map(|field| {
            field
                .as_str()
                .expect("a field is a string")
                .split(':')
                .next()
                .unwrap_or("")
                .to_owned()
        })
        .collect::<Vec<String>>();
    for field in [
        "source",
        "timeline",
        "sources",
        "output",
        "bit_depth",
        "row_order",
        "alpha",
        "frame_start",
        "frame_end",
        "fps",
        "denominator",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
        "workers",
    ] {
        assert!(
            fields.contains(&field.to_owned()),
            "the control is missing the {field} field"
        );
    }

    let declared = ops["content_digest"]
        .as_str()
        .expect("operations.dzv3 carries content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );
}

#[test]
fn frame_numbering_that_overflows_u64_is_refused_and_writes_nothing() {
    let scratch = Scratch::new("numbering-overflow");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    // More than one frame starting at the largest number would pass it.
    let error = cli_fails(
        &data,
        &[
            "--bmp-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "start_number": u64::MAX,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("largest frame number"),
        "the refusal explains the frame-number overflow: {error}"
    );
    assert!(
        !error.contains("panicked"),
        "the refusal is an error, not a panic: {error}"
    );
    assert!(
        !output.exists(),
        "the refused export creates no output folder and writes no file"
    );

    // Starting at the largest number is fine when only one frame is written.
    let single = root.join("single");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": single.to_string_lossy(),
            "frame_end": 0,
            "start_number": u64::MAX,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(
        files_in(&single),
        vec![format!("frame{}.bmp", u64::MAX)],
        "the single frame carries the largest number"
    );
}

#[test]
fn a_bit_depth_other_than_twenty_four_or_thirty_two_is_refused_by_the_settings() {
    let scratch = Scratch::new("bit-depth-settings");
    let data = scratch.data();
    for bad in [16, 28, 48] {
        let error = cli_fails(
            &data,
            &["--settings-set", &format!("bmp_sequence.bit_depth={bad}")],
        );
        assert!(
            error.contains("bmp_sequence.bit_depth") && error.contains("refused"),
            "bit depth {bad} is refused by the settings: {error}"
        );
    }
    for good in [24, 32] {
        let answer = cli_ok(
            &data,
            &["--settings-set", &format!("bmp_sequence.bit_depth={good}")],
        );
        assert_eq!(answer["value"], json!(good));
    }
}
