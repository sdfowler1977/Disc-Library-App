//!
//! The QOI image-sequence export end to end.
//!
//! The fixture is a real movie written by the product's own writer; the
//! exports are driven through the command line, the served RPC surface and
//! the settings registry, and every written file is read back with the
//! product's own QOI decoder, so the pictures are proved to survive the trip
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
use sha2::{Digest, Sha256};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::preview_stills::decode_qoi_bytes;
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The memory the decoder is told it may hold.
const DECODER_RESIDENT: usize = 64 * 1024 * 1024;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's own bloat tree, removed when the guard
/// drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("qoi-sequence-export-scratch")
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
// The fixture: a real movie written by the product's own writer.
// ---------------------------------------------------------------------------

/// The colour one fixture pixel carries.
fn fixture_colour(frame: usize, x: u32) -> Colour {
    let red = 0xE000u16
        .wrapping_add((frame as u16) * 0x0400)
        .wrapping_add((x as u16) * 0x0004);
    let green = 0x4000u16.wrapping_add((x as u16) * 0x0002);
    let blue = 0x8000u16.wrapping_add((frame as u16) * 0x0100);
    Colour::new(red, green, blue)
}

/// The alpha one fixture pixel carries.
fn fixture_alpha(frame: usize, x: u32) -> u16 {
    match frame {
        // A fully opaque picture.
        0 => 65_535,
        // A picture that fades across its width, so no two columns agree.
        1 => (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
        // A picture that fades the other way.
        _ => 65_535 - (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
    }
}

/// A fixture picture with its alpha plane.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| fixture_colour(frame, (index % WIDTH as usize) as u32))
        .collect();
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| fixture_alpha(frame, (index % WIDTH as usize) as u32))
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// Write a real uncompressed RGBA movie.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures the written pixels measures the export and nothing else.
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

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

// ---------------------------------------------------------------------------
// Reading the written files back with the product's own QOI decoder.
// ---------------------------------------------------------------------------

/// The eight-bit value of a sixteen-bit sample.
fn to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The linear-light value of a sixteen-bit sRGB sample.
///
/// The transfer function is the one IEC 61966-2-1 names.
fn srgb_to_linear(sample: u16) -> u16 {
    let value = f64::from(sample) / 65_535.0;
    let linear = if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    };
    (linear * 65_535.0).round().clamp(0.0, 65_535.0) as u16
}

/// One decoded QOI file.
struct Decoded {
    width: u32,
    height: u32,
    channels: u8,
    colorspace: u8,
    rgba16: Vec<u16>,
}

impl Decoded {
    fn sample(&self, index: usize) -> (u16, u16, u16, u16) {
        (
            self.rgba16[index * 4],
            self.rgba16[index * 4 + 1],
            self.rgba16[index * 4 + 2],
            self.rgba16[index * 4 + 3],
        )
    }
}

/// Read a written file with the product's own decoder.
fn read_qoi(path: &Path) -> Decoded {
    let bytes = fs::read(path).expect("the written file is read");
    let frame = decode_qoi_bytes(&bytes, DECODER_RESIDENT).expect("the written file decodes");
    Decoded {
        width: frame.width,
        height: frame.height,
        channels: bytes[12],
        colorspace: bytes[13],
        rgba16: frame.rgba16,
    }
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
    cli_ok(data, &["--qoi-sequence", &payload])
}

/// The written files of a folder, in name order.
fn written_files(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .expect("the output folder is read")
        .map(|entry| entry.expect("the folder entry is read").file_name())
        .map(|name| name.to_string_lossy().to_string())
        .collect();
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_a_sequence_the_decoder_reads_back() {
    let scratch = Scratch::new("plain");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames_written"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH as usize));
    assert_eq!(answer["height"], json!(HEIGHT as usize));
    assert_eq!(answer["channels"], json!(3));
    assert_eq!(answer["colorspace"], json!("srgb"));
    assert_eq!(answer["alpha"], json!("keep"));
    assert_eq!(answer["alpha_written"], json!(false));
    assert_eq!(answer["color_transform"], json!("none"));
    assert_eq!(answer["fps"], json!(FPS));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert_eq!(answer["first_file"], json!("frame0001.qoi"));
    assert_eq!(answer["last_file"], json!("frame0003.qoi"));
    assert_eq!(answer["source_frame_start"], json!(0));
    assert_eq!(answer["source_frame_end"], json!(FRAMES - 1));

    let names = written_files(&output);
    assert_eq!(
        names,
        vec!["frame0001.qoi", "frame0002.qoi", "frame0003.qoi"],
        "the export wrote one file per frame"
    );

    // Every frame reads back with the product's own decoder and carries the
    // samples the fixture held.
    for (index, name) in names.iter().enumerate() {
        let decoded = read_qoi(&output.join(name));
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        assert_eq!(decoded.channels, 3);
        assert_eq!(decoded.colorspace, 0, "the file declares sRGB colour");
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let colour = fixture_colour(index, (pixel % WIDTH as usize) as u32);
            let (red, green, blue, alpha) = decoded.sample(pixel);
            assert_eq!(
                red,
                u16::from(to_u8(colour.r)) * 257,
                "frame {index} pixel {pixel} keeps its red"
            );
            assert_eq!(
                green,
                u16::from(to_u8(colour.g)) * 257,
                "frame {index} pixel {pixel} keeps its green"
            );
            assert_eq!(
                blue,
                u16::from(to_u8(colour.b)) * 257,
                "frame {index} pixel {pixel} keeps its blue"
            );
            assert_eq!(
                alpha,
                u16::from(255u8) * 257,
                "frame {index} pixel {pixel} is fully opaque without an alpha channel"
            );
        }
    }
}

#[test]
fn the_rgba_layout_carries_the_alpha_channel() {
    let scratch = Scratch::new("rgba");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "channels": "rgba",
            "alpha": "keep",
        }),
    );
    assert_eq!(answer["channels"], json!(4));
    assert_eq!(answer["alpha_written"], json!(true));

    for (index, name) in written_files(&output).iter().enumerate() {
        let decoded = read_qoi(&output.join(name));
        assert_eq!(decoded.channels, 4, "the file declares four channels");
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let x = (pixel % WIDTH as usize) as u32;
            let (_, _, _, alpha) = decoded.sample(pixel);
            assert_eq!(
                alpha,
                u16::from(to_u8(fixture_alpha(index, x))) * 257,
                "frame {index} pixel {pixel} keeps its coverage"
            );
        }
    }
}

#[test]
fn the_linear_colour_space_is_declared_and_the_samples_are_linearised() {
    let scratch = Scratch::new("linear");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "colorspace": "linear",
        }),
    );
    assert_eq!(answer["colorspace"], json!("linear"));
    assert_eq!(answer["color_transform"], json!("srgb_to_linear"));

    for (index, name) in written_files(&output).iter().enumerate() {
        let decoded = read_qoi(&output.join(name));
        assert_eq!(decoded.colorspace, 1, "the file declares linear colour");
        for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
            let colour = fixture_colour(index, (pixel % WIDTH as usize) as u32);
            let (red, green, blue, _) = decoded.sample(pixel);
            assert_eq!(
                red,
                u16::from(to_u8(srgb_to_linear(colour.r))) * 257,
                "frame {index} pixel {pixel} carries linear red"
            );
            assert_eq!(
                green,
                u16::from(to_u8(srgb_to_linear(colour.g))) * 257,
                "frame {index} pixel {pixel} carries linear green"
            );
            assert_eq!(
                blue,
                u16::from(to_u8(srgb_to_linear(colour.b))) * 257,
                "frame {index} pixel {pixel} carries linear blue"
            );
        }
    }
}

#[test]
fn the_export_writes_a_timeline_the_decoder_reads_back() {
    let scratch = Scratch::new("timeline");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    // A timeline that takes the middle two frames of the source. The source
    // reads from the hour and the record reads from the start of the cut,
    // which is the convention the edit decision list format uses.
    let timeline = "TITLE: QOI cut\n\
         FCM: NON-DROP FRAME\n\
         \n\
         001  REEL01   V     C        01:00:00:01 01:00:00:03 00:00:00:00 00:00:00:02\n\
         * FROM CLIP NAME: middle\n\
         \n";

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "text": timeline,
            "fps": 24,
        }),
    );
    assert_eq!(answer["frames_from"], json!("timeline"));
    assert_eq!(answer["timeline"], json!("QOI cut"));
    assert_eq!(answer["timeline_frames"], json!(2));
    assert_eq!(answer["frames_written"], json!(2));
    assert_eq!(answer["fps"], json!(24));
    assert_eq!(answer["fps_denominator"], json!(1));
    assert_eq!(answer["source_frame_start"], json!(1));
    assert_eq!(answer["source_frame_end"], json!(2));

    let names = written_files(&output);
    assert_eq!(names, vec!["frame0001.qoi", "frame0002.qoi"]);
    // Every file carries the picture of the source frame the cut names.
    for (index, name) in names.iter().enumerate() {
        let decoded = read_qoi(&output.join(name));
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        let colour = fixture_colour(index + 1, 0);
        assert_eq!(
            decoded.sample(0).0,
            u16::from(to_u8(colour.r)) * 257,
            "the timeline draws the source frame the cut names"
        );
    }

    // The same cut written at twice the rate holds every source frame over
    // two files.
    let held = root.join("held");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": held.to_string_lossy(),
            "text": timeline,
            "fps": 24,
            "frame_rate": "48",
        }),
    );
    assert_eq!(answer["frames_written"], json!(4));
    assert_eq!(answer["fps"], json!(48));
    let names = written_files(&held);
    assert_eq!(
        names.len(),
        4,
        "the held cut wrote one file per output frame"
    );
    for (index, name) in names.iter().enumerate() {
        let decoded = read_qoi(&held.join(name));
        let colour = fixture_colour(index / 2 + 1, 0);
        assert_eq!(
            decoded.sample(0).0,
            u16::from(to_u8(colour.r)) * 257,
            "the held cut keeps every source frame over two files"
        );
    }

    // A clip placed later on the record leaves a hole, and the hole is
    // written as black frames.
    let gapped = root.join("gapped");
    let gap_timeline = "TITLE: QOI gap\n\
         FCM: NON-DROP FRAME\n\
         \n\
         001  REEL01   V     C        01:00:00:01 01:00:00:02 00:00:01:00 00:00:01:01\n";
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": gapped.to_string_lossy(),
            "text": gap_timeline,
            "fps": 24,
        }),
    );
    assert_eq!(answer["frames_written"], json!(25));
    let names = written_files(&gapped);
    assert_eq!(names.len(), 25, "the hole is written as frames of its own");
    let hole = read_qoi(&gapped.join(&names[0]));
    assert_eq!(
        hole.sample(0),
        (0, 0, 0, u16::from(255u8) * 257),
        "the hole in the record is written black"
    );
    let colour = fixture_colour(1, 0);
    let picture = read_qoi(&gapped.join(&names[24]));
    assert_eq!(
        picture.sample(0).0,
        u16::from(to_u8(colour.r)) * 257,
        "the clip sits where the record places it"
    );

    // A timeline that names a reel with no source is refused, and it writes
    // nothing.
    let refused = root.join("refused");
    let missing = "TITLE: Missing reel\n\
         FCM: NON-DROP FRAME\n\
         \n\
         001  NOSUCH   V     C        01:00:00:00 01:00:00:01 00:00:00:00 00:00:00:01\n";
    let error = cli_fails(
        &data,
        &[
            "--qoi-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": refused.to_string_lossy(),
                "text": missing,
                "fps": 24,
                "sources": json!({ "REEL01": source.to_string_lossy() }),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("NOSUCH"),
        "the refusal names the reel it cannot find: {error}"
    );
    assert!(
        !refused.exists() || written_files(&refused).is_empty(),
        "the refused export wrote no file"
    );
}

#[test]
fn the_alpha_handling_is_a_runtime_choice() {
    let scratch = Scratch::new("alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A discarded alpha channel leaves the colour alone and writes an opaque
    // coverage.
    let discarded = root.join("discarded");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": discarded.to_string_lossy(),
            "channels": "rgba",
            "alpha": "discard",
            "source_alpha": "straight",
        }),
    );
    assert_eq!(answer["alpha"], json!("discard"));
    let names = written_files(&discarded);
    let decoded = read_qoi(&discarded.join(&names[1]));
    for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
        let colour = fixture_colour(1, (pixel % WIDTH as usize) as u32);
        let (red, _, _, alpha) = decoded.sample(pixel);
        assert_eq!(
            red,
            u16::from(to_u8(colour.r)) * 257,
            "a discarded alpha leaves the colour alone"
        );
        assert_eq!(
            alpha,
            u16::from(255u8) * 257,
            "a discarded alpha writes an opaque coverage"
        );
    }

    // A premultiplied colour is multiplied by the coverage.
    let premultiplied = root.join("premultiplied");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": premultiplied.to_string_lossy(),
            "channels": "rgba",
            "alpha": "premultiplied",
            "source_alpha": "straight",
        }),
    );
    assert_eq!(answer["alpha"], json!("premultiplied"));
    let names = written_files(&premultiplied);
    let decoded = read_qoi(&premultiplied.join(&names[1]));
    for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
        let x = (pixel % WIDTH as usize) as u32;
        let colour = fixture_colour(1, x);
        let coverage = fixture_alpha(1, x);
        let scaled = (u32::from(colour.r) * u32::from(coverage) + 32_767) / 65_535;
        let (red, _, _, alpha) = decoded.sample(pixel);
        assert_eq!(
            red,
            u16::from(to_u8(scaled as u16)) * 257,
            "a premultiplied colour is multiplied by the coverage"
        );
        assert_eq!(
            alpha,
            u16::from(to_u8(coverage)) * 257,
            "a premultiplied colour keeps the coverage"
        );
    }

    // A straight colour is the source colour itself when the source stores
    // straight colour.
    let straight = root.join("straight");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": straight.to_string_lossy(),
            "channels": "rgba",
            "alpha": "straight",
            "source_alpha": "straight",
        }),
    );
    let names = written_files(&straight);
    let decoded = read_qoi(&straight.join(&names[1]));
    for pixel in 0..(WIDTH as usize * HEIGHT as usize) {
        let x = (pixel % WIDTH as usize) as u32;
        let colour = fixture_colour(1, x);
        let (red, _, _, _) = decoded.sample(pixel);
        assert_eq!(
            red,
            u16::from(to_u8(colour.r)) * 257,
            "a straight colour keeps the source colour"
        );
    }
}

#[test]
fn the_frame_range_and_the_rate_choose_the_frames() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A range that leaves out the first frame.
    let ranged = root.join("ranged");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": ranged.to_string_lossy(),
            "frame_start": 1,
            "frame_count": 2,
        }),
    );
    assert_eq!(answer["frames_written"], json!(2));
    assert_eq!(answer["source_frame_start"], json!(1));
    assert_eq!(answer["source_frame_end"], json!(2));
    let names = written_files(&ranged);
    assert_eq!(names, vec!["frame0001.qoi", "frame0002.qoi"]);
    // The first written file carries the second frame of the source.
    let decoded = read_qoi(&ranged.join(&names[0]));
    let colour = fixture_colour(1, 0);
    assert_eq!(
        decoded.sample(0).0,
        u16::from(to_u8(colour.r)) * 257,
        "the range starts at the second source frame"
    );

    // A count of zero covers every frame from the start to the end.
    let all = root.join("all");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": all.to_string_lossy(),
            "frame_start": 1,
            "frame_count": 0,
        }),
    );
    assert_eq!(answer["frames_written"], json!(FRAMES - 1));
    assert_eq!(answer["source_frame_start"], json!(1));
    assert_eq!(answer["source_frame_end"], json!(FRAMES - 1));

    // A count longer than the source stops at the last source frame.
    let long = root.join("long");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": long.to_string_lossy(),
            "frame_count": 99,
        }),
    );
    assert_eq!(answer["frames_written"], json!(FRAMES));
    assert_eq!(answer["source_frame_end"], json!(FRAMES - 1));

    // A rate half the source rate writes half as many frames.
    let halved = root.join("halved");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": halved.to_string_lossy(),
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["frames_written"], json!(2));
    assert_eq!(answer["fps"], json!(12));
    assert_eq!(written_files(&halved).len(), 2);

    // A rate twice the source rate writes twice as many frames.
    let doubled = root.join("doubled");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": doubled.to_string_lossy(),
            "frame_rate": "48",
        }),
    );
    assert_eq!(answer["frames_written"], json!(6));
    assert_eq!(answer["fps"], json!(48));
    assert_eq!(written_files(&doubled).len(), 6);

    // A fractional rate is read as a numerator over a denominator.
    let fractional = root.join("fractional");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": fractional.to_string_lossy(),
            "frame_rate": "48000/1001",
        }),
    );
    assert_eq!(answer["fps"], json!(48000));
    assert_eq!(answer["fps_denominator"], json!(1001));
    assert_eq!(answer["frames_written"], json!(6));
}

#[test]
fn the_naming_and_the_numbering_are_runtime_choices() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "name": "shot_{n}",
            "number_start": 7,
            "number_width": 3,
        }),
    );
    assert_eq!(answer["first_file"], json!("shot_007.qoi"));
    assert_eq!(answer["last_file"], json!("shot_009.qoi"));
    assert_eq!(
        written_files(&output),
        vec!["shot_007.qoi", "shot_008.qoi", "shot_009.qoi"]
    );

    // A name that does not name the number carries it after the name.
    let plain = root.join("plain");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": plain.to_string_lossy(),
            "name": "take",
            "number_width": 2,
        }),
    );
    assert_eq!(answer["first_file"], json!("take01.qoi"));
    assert_eq!(answer["last_file"], json!("take03.qoi"));
}

#[test]
fn the_settings_registry_carries_the_operation() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let answer = cli_ok(&data, &["--settings-set", "qoi_sequence.channels=rgba"]);
    assert_eq!(answer["key"], json!("qoi_sequence.channels"));
    assert_eq!(answer["value"], json!("rgba"));

    // The saved setting supplies the channel layout when the request leaves
    // it out.
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(result["channels"], json!(4));
    assert_eq!(result["alpha_written"], json!(true));
    for name in written_files(&output) {
        let decoded = read_qoi(&output.join(&name));
        assert_eq!(decoded.channels, 4, "the saved setting wrote four channels");
    }

    // The colour space is a runtime setting too.
    cli_ok(&data, &["--settings-set", "qoi_sequence.colorspace=linear"]);
    let linear = root.join("linear");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": linear.to_string_lossy(),
        }),
    );
    assert_eq!(result["colorspace"], json!("linear"));
    assert_eq!(result["color_transform"], json!("srgb_to_linear"));

    // A saved setting the request names is overridden by the request.
    let overridden = root.join("overridden");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": overridden.to_string_lossy(),
            "colorspace": "srgb",
        }),
    );
    assert_eq!(result["colorspace"], json!("srgb"));

    // The frame range is a runtime setting too.
    cli_ok(&data, &["--settings-set", "qoi_sequence.frame_count=2"]);
    let ranged = root.join("ranged");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": ranged.to_string_lossy(),
        }),
    );
    assert_eq!(result["frames_written"], json!(2));
    assert_eq!(result["source_frame_start"], json!(0));
    assert_eq!(result["source_frame_end"], json!(1));
    assert_eq!(written_files(&ranged).len(), 2);

    // The file naming is a runtime setting too.
    cli_ok(&data, &["--settings-set", "qoi_sequence.name=still"]);
    cli_ok(&data, &["--settings-set", "qoi_sequence.number_width=2"]);
    let named = root.join("named");
    let result = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": named.to_string_lossy(),
        }),
    );
    assert_eq!(result["first_file"], json!("still01.qoi"));
    assert_eq!(result["last_file"], json!("still02.qoi"));
    assert_eq!(
        written_files(&named),
        vec!["still01.qoi", "still02.qoi"],
        "the saved name and width named the written files"
    );
}

#[test]
fn a_scoped_failure_writes_nothing() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    // An unknown colour space is refused and names the value it refused.
    let error = cli_fails(
        &data,
        &[
            "--qoi-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "colorspace": "not_a_colour_space",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("not_a_colour_space"),
        "the refusal names the bad colour space: {error}"
    );
    assert!(
        !output.exists() || written_files(&output).is_empty(),
        "the refused export wrote no file"
    );

    // An unknown frame rate is refused too.
    let error = cli_fails(
        &data,
        &[
            "--qoi-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_rate": "not_a_rate",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("not_a_rate"),
        "the refusal names the bad frame rate: {error}"
    );

    // A source that is not there is refused without writing a file.
    let error = cli_fails(
        &data,
        &[
            "--qoi-sequence",
            &json!({
                "source": root.join("missing.mov").to_string_lossy(),
                "output": output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        !error.is_empty(),
        "the missing source is refused with a message"
    );
    assert!(
        !output.exists() || written_files(&output).is_empty(),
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

#[test]
fn the_served_surface_exports_the_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("frames");

    let server = Server::start(&data);

    // The operation is published with its fields.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("qoi_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "channels",
        "colorspace",
        "alpha",
        "source_alpha",
        "frame_rate",
        "frame_start",
        "frame_count",
        "name",
        "number_start",
        "number_width",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["channels"]["enum"], json!(["rgb", "rgba"]));
    assert_eq!(properties["colorspace"]["enum"], json!(["srgb", "linear"]));

    let answer = server.call(
        "qoi_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "channels": "rgba",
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
    assert_eq!(result["frames_written"], json!(FRAMES));
    assert_eq!(result["channels"], json!(4));

    let names = written_files(&output);
    assert_eq!(names.len(), FRAMES, "the served export wrote every frame");
    for name in names {
        let decoded = read_qoi(&output.join(&name));
        assert_eq!(decoded.channels, 4);
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
    }
}

#[test]
fn the_operations_widget_carries_the_control() {
    let scratch = Scratch::new("widget");
    let root = scratch.path();
    let _ = root;
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(raw).expect("the operations declaration parses");
    let control = &widget["controls"]["qoi_sequence"];
    assert!(control.is_object(), "the widget carries the control");
    assert_eq!(control["label"], json!("QOI image sequence"));
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for field in [
        "source:path",
        "output:path",
        "channels:choice:rgb|rgba",
        "colorspace:choice:srgb|linear",
        "alpha:choice:keep|premultiplied|straight|discard",
        "source_alpha:choice:auto|straight|premultiplied",
        "frame_rate:text",
        "frame_start:uint",
        "frame_count:uint",
        "name:text",
        "number_start:uint",
        "number_width:uint",
    ] {
        assert!(fields.contains(&field), "the {field} field is offered");
    }

    // The declaration still carries the digest of its own body.
    let declared = widget["content_digest"]
        .as_str()
        .expect("the digest is declared");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "the operations declaration digest is stale"
    );
}

#[test]
fn frame_numbering_that_overflows_u64_is_refused_and_writes_nothing() {
    let scratch = Scratch::new("numbering-overflow");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pictures: Vec<Picture> = (0..2).map(fixture_picture).collect();
    write_uncompressed_rgba(&source, &pictures);
    let output = root.join("frames");

    let error = cli_fails(
        &data,
        &[
            "--qoi-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "number_start": u64::MAX,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("overflows"),
        "the refusal explains the frame-number overflow: {error}"
    );
    assert!(
        !output.exists() || written_files(&output).is_empty(),
        "the refused export wrote no file"
    );

    // Starting at the largest number is fine when only one frame is written.
    let single = root.join("single");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": single.to_string_lossy(),
            "frame_count": 1,
            "number_start": u64::MAX,
        }),
    );
    assert_eq!(answer["frames_written"], json!(1));
    assert_eq!(written_files(&single).len(), 1);
}
