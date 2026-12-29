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

/// Read the standard 512-byte big-endian SGI header straight off the file.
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
    let storage = u64::from(bytes[2]);
    let bpc = u64::from(bytes[3]);
    let dimension = short(4);
    let width = short(6);
    let height = short(8);
    let channels = short(10);
    let pixmin = long(12);
    let pixmax = long(16);
    let name_slice = &bytes[24..104];
    let name_end = name_slice.iter().position(|&b| b == 0).unwrap_or(80);
    let image_name = String::from_utf8_lossy(&name_slice[..name_end]).into_owned();
    let colormap = long(104);
    let imasize = width * height * channels * bpc;
    let tablen = height * channels;
    let offset = if storage == 1 {
        SGI_HEADER_LEN + tablen * 8
    } else {
        SGI_HEADER_LEN
    };
    let datasize = if storage == 1 {
        (bytes.len() as u64).saturating_sub(offset)
    } else {
        0
    };
    json!({
        "magic": short(0),
        "storage": storage,
        "bpc": bpc,
        "bit_depth": bpc * 8,
        "dimension": dimension,
        "width": width,
        "height": height,
        "channels": channels,
        "pixmin": pixmin,
        "pixmax": pixmax,
        "image_name": image_name,
        "colormap": colormap,
        "imasize": imasize,
        "datasize": datasize,
        "offset": offset,
        "file_size": bytes.len() as u64,
    })
}

/// Independent spec-derived standard SGI decoder (does not call the product probe).
fn independent_decode_standard_sgi(path: &Path) -> Vec<u16> {
    let bytes = fs::read(path).expect("read standard SGI file");
    assert!(bytes.len() >= 512);
    assert_eq!(&bytes[0..2], &[0x01, 0xda]);
    let storage = bytes[2];
    let bpc = usize::from(bytes[3]);
    assert!(bpc == 1 || bpc == 2);
    let width = u16::from_be_bytes([bytes[6], bytes[7]]) as usize;
    let height = u16::from_be_bytes([bytes[8], bytes[9]]) as usize;
    let channels = u16::from_be_bytes([bytes[10], bytes[11]]) as usize;
    assert_eq!(u32::from_be_bytes([bytes[104], bytes[105], bytes[106], bytes[107]]), 0);

    let mut planes = vec![vec![0u16; width * height]; channels];
    if storage == 0 {
        let mut cursor = 512usize;
        for z in 0..channels {
            for y_bot in 0..height {
                for x in 0..width {
                    let v = if bpc == 2 {
                        let s = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]);
                        cursor += 2;
                        s
                    } else {
                        let s = u16::from(bytes[cursor]) * 257;
                        cursor += 1;
                        s
                    };
                    planes[z][y_bot * width + x] = v;
                }
            }
        }
        assert_eq!(cursor, bytes.len());
    } else {
        assert_eq!(storage, 1);
        let tablen = height * channels;
        let start_base = 512usize;
        let len_base = 512 + tablen * 4;
        for z in 0..channels {
            for y_bot in 0..height {
                let idx = z * height + y_bot;
                let off = u32::from_be_bytes([
                    bytes[start_base + idx * 4],
                    bytes[start_base + idx * 4 + 1],
                    bytes[start_base + idx * 4 + 2],
                    bytes[start_base + idx * 4 + 3],
                ]) as usize;
                let len = u32::from_be_bytes([
                    bytes[len_base + idx * 4],
                    bytes[len_base + idx * 4 + 1],
                    bytes[len_base + idx * 4 + 2],
                    bytes[len_base + idx * 4 + 3],
                ]) as usize;
                let slice = &bytes[off..off + len];
                let mut p = 0usize;
                let mut x = 0usize;
                loop {
                    let ctrl = if bpc == 2 {
                        let v = u16::from_be_bytes([slice[p], slice[p + 1]]);
                        p += 2;
                        v
                    } else {
                        let v = u16::from(slice[p]);
                        p += 1;
                        v
                    };
                    let cnt = (ctrl & 0x7f) as usize;
                    if cnt == 0 {
                        break;
                    }
                    if ctrl & 0x80 != 0 {
                        for _ in 0..cnt {
                            let v = if bpc == 2 {
                                let s = u16::from_be_bytes([slice[p], slice[p + 1]]);
                                p += 2;
                                s
                            } else {
                                let s = u16::from(slice[p]) * 257;
                                p += 1;
                                s
                            };
                            planes[z][y_bot * width + x] = v;
                            x += 1;
                        }
                    } else {
                        let v = if bpc == 2 {
                            let s = u16::from_be_bytes([slice[p], slice[p + 1]]);
                            p += 2;
                            s
                        } else {
                            let s = u16::from(slice[p]) * 257;
                            p += 1;
                            s
                        };
                        for _ in 0..cnt {
                            planes[z][y_bot * width + x] = v;
                            x += 1;
                        }
                    }
                }
                assert_eq!(x, width);
            }
        }
    }
    let mut out = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        let y_bot = height - 1 - y;
        for x in 0..width {
            for plane in &planes {
                out.push(plane[y_bot * width + x]);
            }
        }
    }
    out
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

    // The 512 byte standard SGI header carries the magic, 1-byte storage, 1-byte BPC,
    // 2-byte dimension, x/y/z sizes, pixmin/pixmax, 80-byte image name, and colormap.
    let header = read_header(sgi);
    assert_eq!(header["magic"], json!(SGI_MAGIC), "the header carries the SGI magic");
    assert_eq!(header["storage"], json!(0), "verbatim is storage method zero");
    assert_eq!(header["bpc"], json!(1), "8-bit is 1 byte per channel");
    assert_eq!(header["bit_depth"], json!(8));
    assert_eq!(header["dimension"], json!(3), "3-channel 2D image has dimension 3");
    assert_eq!(header["width"], json!(WIDTH));
    assert_eq!(header["height"], json!(HEIGHT));
    assert_eq!(header["channels"], json!(3));
    assert_eq!(header["pixmin"], json!(0));
    assert_eq!(header["pixmax"], json!(255));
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
    assert_eq!(
        independent_decode_standard_sgi(sgi),
        expected_samples(1, 3, 8),
        "independent spec decoder reads exported 8-bit verbatim SGI exactly"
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
        assert_eq!(
            header["dimension"],
            json!(if count > 1 { 3 } else { 2 }),
            "dimension matches standard SGI channel count"
        );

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
    assert_eq!(header["bpc"], json!(1), "8-bit RLE is 1 byte per channel");
    assert_eq!(
        header["offset"],
        json!(SGI_HEADER_LEN + (HEIGHT * 3 * 8) as u64),
        "RLE scanline data follows the standard offset and length tables"
    );
    assert!(
        header["datasize"].as_u64().expect("a data size") > 0,
        "the run-length data is recorded"
    );
    assert_eq!(
        independent_decode_standard_sgi(sgi),
        expected_samples(1, 3, 8),
        "independent spec decoder reads exported RLE SGI with offset/length tables"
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

    // Refusal applies to a regular frame inside an existing output directory, too.
    fs::write(first, b"keep this frame").unwrap();
    let error = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": source,
                "output_dir": out,
                "overwrite": false,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("already"), "{error}");
    assert_eq!(fs::read(first).unwrap(), b"keep this frame");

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
fn overwrite_replaces_a_symlink_without_writing_outside_the_sequence() {
    let scratch = Scratch::new("link-containment");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &[fixture_picture(0)]);
    let out = root.join("out");
    fs::create_dir(&out).unwrap();
    let outside = std::path::absolute(root.join("outside.sgi")).unwrap();
    let sentinel = b"outside the sequence";
    fs::write(&outside, sentinel).unwrap();
    let frame = out.join("escape.sgi");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, &frame).expect("create the file symlink");
    #[cfg(windows)]
    if let Err(err) = std::os::windows::fs::symlink_file(&outside, &frame) {
        assert_eq!(
            err.raw_os_error(),
            Some(1314),
            "create the file symlink: {err}"
        );
        eprintln!("Windows denied symlink creation (1314), exercising a hard link instead");
        fs::hard_link(&outside, &frame).expect("create the file hard link");
    }
    let is_symlink = fs::symlink_metadata(&frame).unwrap().is_symlink();
    #[cfg(unix)]
    assert!(is_symlink);
    if is_symlink {
        assert_eq!(fs::read_link(&frame).unwrap(), outside);
        eprintln!("Verified a file symlink from the output directory to the outside sentinel");
    }
    assert_eq!(fs::read(&frame).unwrap(), sentinel);

    let mut request = json!({
        "source": source,
        "output_dir": out,
        "name_pattern": "escape.sgi",
        "overwrite": false,
    });
    let error = cli_fails(&data, &["--sgi-rgb-sequence", &request.to_string()]);
    assert!(error.contains("escape.sgi"), "{error}");
    assert_eq!(fs::read(&outside).unwrap(), sentinel);
    assert_eq!(fs::symlink_metadata(&frame).unwrap().is_symlink(), is_symlink);

    request["overwrite"] = json!(true);
    let answer = export(&data, request);
    assert_eq!(answer["frames"], 1);
    assert!(
        fs::read(&outside).unwrap() == sentinel,
        "the outside sentinel changed"
    );
    assert!(fs::symlink_metadata(&frame).unwrap().is_file());
    assert_samples(
        &probe(&data, &frame),
        &expected_samples(0, 3, 8),
        "replacement",
    );
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    eprintln!("Outside sentinel unchanged, replacement is a regular SGI frame with every sample intact");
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
        "resource_mode",
        "memory_budget_bytes",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(properties["bit_depth"]["enum"], json!(["8", "16"]));
    assert_eq!(properties["channels"]["enum"], json!(["1", "2", "3", "4"]));
    assert_eq!(
        properties["compression"]["enum"],
        json!(["verbatim", "rle"])
    );
    assert_eq!(
        properties["resource_mode"]["enum"],
        json!(["auto", "standard", "performance", "yolo"])
    );
    assert_eq!(properties["memory_budget_bytes"]["type"], json!("integer"));
    assert_eq!(properties["frame_digits"]["minimum"], json!(1));
    assert_eq!(properties["frame_digits"]["maximum"], json!(u32::MAX));
    assert_eq!(properties["fps"]["minimum"], json!(0));
    assert_eq!(properties["fps"]["maximum"], json!(u32::MAX));
    assert_eq!(properties["denominator"]["minimum"], json!(1));
    assert_eq!(properties["denominator"]["maximum"], json!(u32::MAX));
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

    // The same server must refuse a collision and then replace only the
    // selected name when the caller explicitly enables overwrite.
    let outside = root.join("served-sentinel");
    fs::write(&outside, b"untouched").unwrap();
    let linked = out.join("linked.sgi");
    fs::hard_link(&outside, &linked).unwrap();
    let mut request = json!({
        "source": source,
        "output_dir": out,
        "name_pattern": "linked.sgi",
        "frame_start": 1,
        "frame_end": 1,
        "bit_depth": "16",
        "overwrite": false,
    });
    let (status, refused) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "sgi_rgb_sequence", "arguments": request},
    }));
    assert_eq!(status, 200);
    assert!(refused.get("error").is_some() || refused["result"]["isError"] == true);
    assert_eq!(fs::read(&linked).unwrap(), b"untouched");
    request["overwrite"] = json!(true);
    let replaced = server.call("sgi_rgb_sequence", request);
    assert_ne!(replaced["isError"], true, "{replaced}");
    assert_eq!(fs::read(&outside).unwrap(), b"untouched");
    assert_eq!(fs::read(&linked).unwrap(), fs::read(sgi).unwrap());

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

#[test]
fn probes_and_reexports_externally_crafted_standard_sgi_verbatim_and_rle_files() {
    let scratch = Scratch::new("external-standard-sgi");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Standard 1x1 8-bit 3-channel SGI verbatim file authored directly from spec bytes.
    let std_rgb = root.join("external-verbatim.sgi");
    let mut raw = vec![0u8; 512];
    raw[0..2].copy_from_slice(&474u16.to_be_bytes());
    raw[2] = 0; // storage = VERBATIM (1 byte at offset 2)
    raw[3] = 1; // bpc = 1 (1 byte at offset 3)
    raw[4..6].copy_from_slice(&3u16.to_be_bytes()); // dimension = 3 (offsets 4..6)
    raw[6..8].copy_from_slice(&1u16.to_be_bytes()); // xsize = 1
    raw[8..10].copy_from_slice(&1u16.to_be_bytes()); // ysize = 1
    raw[10..12].copy_from_slice(&3u16.to_be_bytes()); // zsize = 3
    raw[16..20].copy_from_slice(&255u32.to_be_bytes());
    raw[24..34].copy_from_slice(b"spec-1x1\0\0");
    raw.extend_from_slice(&[0x22, 0x77, 0xee]);
    fs::write(&std_rgb, &raw).expect("write standard verbatim SGI");

    let probed = probe(&data, &std_rgb);
    assert_eq!(probed["headered"], json!(true));
    assert_eq!(probed["storage"], json!("verbatim"));
    assert_eq!(probed["bpc"], json!(1));
    assert_eq!(probed["bit_depth"], json!(8));
    assert_eq!(probed["dimension"], json!(3));
    assert_eq!(probed["width"], json!(1));
    assert_eq!(probed["height"], json!(1));
    assert_eq!(probed["channel_count"], json!(3));
    assert_eq!(probed["image_name"], json!("spec-1x1"));
    assert_samples(&probed, &[0x22 * 257, 0x77 * 257, 0xee * 257], "external standard verbatim");

    // 2. Standard 2x2 8-bit 3-channel SGI RLE file with offset & length tables and shared scanline.
    let std_rle = root.join("external-rle.sgi");
    let mut rle = vec![0u8; 512];
    rle[0..2].copy_from_slice(&474u16.to_be_bytes());
    rle[2] = 1; // RLE
    rle[3] = 1; // BPC = 1
    rle[4..6].copy_from_slice(&3u16.to_be_bytes());
    rle[6..8].copy_from_slice(&2u16.to_be_bytes());
    rle[8..10].copy_from_slice(&2u16.to_be_bytes());
    rle[10..12].copy_from_slice(&3u16.to_be_bytes());
    rle[16..20].copy_from_slice(&255u32.to_be_bytes());
    rle[24..33].copy_from_slice(b"spec-rle\0");
    let row_r_bot = [0x82u8, 10, 20, 0x00];
    let row_r_top = [0x02u8, 30, 0x00];
    let row_g_shared = [0x82u8, 40, 50, 0x00];
    let row_b_shared = [0x02u8, 60, 0x00];
    let base = 512 + 2 * 3 * 8;
    let off0 = base;
    let off1 = off0 + row_r_bot.len();
    let off2 = off1 + row_r_top.len();
    let off3 = off2 + row_g_shared.len();
    for off in [off0, off1, off2, off2, off3, off3] {
        rle.extend_from_slice(&(off as u32).to_be_bytes());
    }
    for len in [
        row_r_bot.len(),
        row_r_top.len(),
        row_g_shared.len(),
        row_g_shared.len(),
        row_b_shared.len(),
        row_b_shared.len(),
    ] {
        rle.extend_from_slice(&(len as u32).to_be_bytes());
    }
    rle.extend_from_slice(&row_r_bot);
    rle.extend_from_slice(&row_r_top);
    rle.extend_from_slice(&row_g_shared);
    rle.extend_from_slice(&row_b_shared);
    fs::write(&std_rle, &rle).expect("write standard RLE SGI");

    let probed_rle = probe(&data, &std_rle);
    assert_eq!(probed_rle["storage"], json!("rle"));
    assert_eq!(probed_rle["width"], json!(2));
    assert_eq!(probed_rle["height"], json!(2));
    let want: Vec<u16> = [30u8, 40, 60, 30, 50, 60, 10, 40, 60, 20, 50, 60]
        .iter()
        .map(|&v| u16::from(v) * 257)
        .collect();
    assert_samples(&probed_rle, &want, "external standard RLE");

    // Re-export the external RLE file to 16-bit RLE and verify with independent spec parser.
    let out = root.join("reexported");
    let re = export(
        &data,
        json!({
            "source": std_rle.to_string_lossy(),
            "output_dir": out.to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
            "compression": "rle",
        }),
    );
    let out_file = Path::new(re["files"][0]["path"].as_str().expect("file path"));
    assert_eq!(independent_decode_standard_sgi(out_file), want);
}

#[test]
fn name_pattern_traversal_is_rejected_without_writing_outside_output_dir() {
    let scratch = Scratch::new("path-boundary");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let selected = root.join("selected-out");

    for bad_pattern in [
        "../escaped_{frame}",
        "../escaped_{frame}.sgi",
        "..\\escaped_{frame}.sgi",
        "nested/frame_{frame}.sgi",
    ] {
        let err = cli_fails(
            &data,
            &[
                "--sgi-rgb-sequence",
                &json!({
                    "source": source.to_string_lossy(),
                    "output_dir": selected.to_string_lossy(),
                    "name_pattern": bad_pattern,
                    "frame_start": 0,
                    "frame_end": 0,
                })
                .to_string(),
            ],
        );
        assert!(
            err.contains("name_pattern") || err.contains("output_dir"),
            "scoped error for {bad_pattern}: {err}"
        );
        assert!(!selected.exists(), "output_dir must not be created on rejected pattern");
        assert!(
            !root.join("escaped_0001.sgi").exists(),
            "no file may be written outside selected output_dir for {bad_pattern}"
        );
    }

    // Settings registry also rejects path-escaping name_pattern.
    let err = cli_fails(
        &data,
        &["--settings-set", "sgi_rgb_sequence.name_pattern=../escaped_{frame}"],
    );
    assert!(err.contains("name_pattern") || err.contains("output_dir"), "{err}");

    // Served RPC rejects "../escaped_{frame}" with a scoped error and stays healthy afterward.
    let server = Server::start(&data);
    let (status, bad_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "sgi_rgb_sequence",
            "arguments": {
                "source": source.to_string_lossy(),
                "output_dir": selected.to_string_lossy(),
                "name_pattern": "../escaped_{frame}",
                "frame_start": 0,
                "frame_end": 0,
            }
        }
    }));
    assert_eq!(status, 200);
    let is_scoped_error = bad_resp.get("error").is_some()
        || bad_resp["result"]["isError"] == json!(true);
    assert!(is_scoped_error, "served RPC must return a scoped error: {bad_resp}");
    assert!(!root.join("escaped_0001.sgi").exists(), "RPC must not write outside output_dir");
    assert!(!selected.exists(), "RPC must not create output_dir on rejected pattern");

    // Server remains healthy for subsequent tools/list and valid export.
    let tools = server.tools_list();
    assert!(tools["tools"].as_array().is_some());
    let ok = server.call(
        "sgi_rgb_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("valid-out").to_string_lossy(),
            "name_pattern": "clean_{frame}.sgi",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    let text = ok["content"][0]["text"].as_str().expect("valid RPC text");
    let parsed: Value = serde_json::from_str(text).expect("valid RPC JSON");
    assert_eq!(parsed["frames"], json!(1));
    assert!(root.join("valid-out").join("clean_0001.sgi").exists());
}

#[test]
fn streaming_folder_and_timeline_honor_standard_performance_and_yolo_memory_budgets() {
    let scratch = Scratch::new("memory-budget-streaming");
    let root = scratch.path();
    let data = scratch.data();
    let reel_a = root.join("reel_a.mov");
    write_uncompressed_rgba(&reel_a, &fixture_pictures());

    // Prepare a folder of 3 real standard SGI frames.
    let folder = root.join("folder-input");
    let seed = export(
        &data,
        json!({
            "source": reel_a.to_string_lossy(),
            "output_dir": folder.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
        }),
    );
    assert_eq!(seed["frames"], json!(FRAMES as u64));

    // 1. Folder streaming with a tight Standard budget (fits 1 frame at a time).
    let one_frame_budget = (WIDTH as u64 * HEIGHT as u64 * 8) + 512 + (WIDTH as u64 * HEIGHT as u64 * 3);
    let folder_std = export(
        &data,
        json!({
            "source": folder.to_string_lossy(),
            "output_dir": root.join("folder-std").to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "resource_mode": "standard",
            "memory_budget_bytes": one_frame_budget,
        }),
    );
    assert_eq!(folder_std["streaming"], json!(true));
    assert_eq!(folder_std["resource_mode"], json!("standard"));
    assert_eq!(folder_std["memory_budget_bytes"], json!(one_frame_budget));
    assert_eq!(folder_std["workers"], json!(1));
    assert_eq!(folder_std["frames"], json!(FRAMES as u64));
    let f0 = Path::new(folder_std["files"][0]["path"].as_str().unwrap());
    assert_eq!(independent_decode_standard_sgi(f0), expected_samples(0, 3, 8));

    let explicit = export(
        &data,
        json!({
            "source": folder,
            "output_dir": root.join("folder-explicit"),
            "resource_mode": "standard",
            "workers": 2,
            "memory_budget_bytes": one_frame_budget,
        }),
    );
    assert_eq!(explicit["workers"], 2);
    assert!(explicit["peak_resident_bytes"].as_u64().unwrap() <= one_frame_budget);
    assert_eq!(explicit["frames"], FRAMES);

    // 2. Budget smaller than one frame is refused in Standard and Performance modes...
    let too_small = 1024u64;
    for mode in ["standard", "performance"] {
        let out_refused = root.join(format!("refused-{mode}"));
        let err = cli_fails(
            &data,
            &[
                "--sgi-rgb-sequence",
                &json!({
                    "source": folder.to_string_lossy(),
                    "output_dir": out_refused.to_string_lossy(),
                    "resource_mode": mode,
                    "memory_budget_bytes": too_small,
                })
                .to_string(),
            ],
        );
        assert!(err.contains("memory budget") || err.contains("exceeding"), "{mode}: {err}");
        assert!(!out_refused.exists(), "no folder written when budget refused in {mode}");
    }

    // ...and YOLO mode lifts the software memory budget cap and succeeds!
    let folder_yolo = export(
        &data,
        json!({
            "source": folder.to_string_lossy(),
            "output_dir": root.join("folder-yolo").to_string_lossy(),
            "resource_mode": "yolo",
            "memory_budget_bytes": too_small,
        }),
    );
    assert_eq!(folder_yolo["resource_mode"], json!("yolo"));
    assert_eq!(folder_yolo["memory_budget_uncapped"], json!(true));
    assert_eq!(folder_yolo["yolo"], json!(true));
    assert_eq!(folder_yolo["frames"], json!(FRAMES as u64));

    // 3. Timeline streaming (`export_timeline`) under Performance mode and explicit budget
    //    (CMX 3600 EDL uses 01:00:00:00 as frame 0 origin; test two reels to verify LRU reader eviction).
    let reel_b = root.join("reel_b.mov");
    write_uncompressed_rgba(&reel_b, &fixture_pictures());
    let edl = "TITLE: STREAM_TEST\nFCM: NON-DROP FRAME\n001  AX       V     C        01:00:00:00 01:00:00:02 01:00:00:00 01:00:00:02\n002  BX       V     C        01:00:00:01 01:00:00:03 01:00:00:02 01:00:00:04\n";
    let tl_out = root.join("timeline-perf");
    let tl = export(
        &data,
        json!({
            "action": "export_timeline",
            "timeline_text": edl,
            "sources": { "AX": reel_a.to_string_lossy(), "BX": reel_b.to_string_lossy() },
            "output_dir": tl_out.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "resource_mode": "performance",
            "memory_budget_bytes": one_frame_budget * 2,
        }),
    );
    assert_eq!(tl["streaming"], json!(true));
    assert_eq!(tl["resource_mode"], json!("performance"));
    assert_eq!(tl["frames"], json!(4));
    // Verify timeline cut order: source frames 0, 1, 1, 2!
    for (idx, expected_src_frame) in [0usize, 1, 1, 2].iter().enumerate() {
        let p = Path::new(tl["files"][idx]["path"].as_str().unwrap());
        assert_eq!(
            independent_decode_standard_sgi(p),
            expected_samples(*expected_src_frame, 3, 8),
            "timeline streamed frame {idx}"
        );
    }

    // 4. Settings registry drives resource_mode and memory_budget_bytes.
    cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.resource_mode=performance"]);
    cli_ok(
        &data,
        &[
            "--settings-set",
            &format!("sgi_rgb_sequence.memory_budget_bytes={}", one_frame_budget * 2),
        ],
    );
    let from_settings = export(
        &data,
        json!({
            "source": folder.to_string_lossy(),
            "output_dir": root.join("folder-from-settings").to_string_lossy(),
        }),
    );
    assert_eq!(from_settings["resource_mode"], json!("performance"));
    assert_eq!(
        from_settings["configured_memory_budget_bytes"],
        json!(one_frame_budget * 2)
    );
}

#[test]
fn multi_frame_name_pattern_collision_is_refused_while_single_frame_pattern_succeeds() {
    let scratch = Scratch::new("name-collision");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Seed two real SGI frames in a folder (exact reproduction of audit finding 1).
    let folder = root.join("two-frames");
    let seed = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": folder.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 0,
            "frame_end": 1,
        }),
    );
    assert_eq!(seed["frames"], json!(2));

    // Multi-frame export with a static name_pattern and overwrite=true must fail cleanly.
    let collided = root.join("collided-out");
    let err = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": folder.to_string_lossy(),
                "output_dir": collided.to_string_lossy(),
                "name_pattern": "collision.sgi",
                "overwrite": true,
                "workers": 1,
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("collides") || err.contains("{frame}"),
        "collision must be refused clearly: {err}"
    );
    assert!(!collided.exists(), "colliding export must not create output_dir");

    // Multi-frame FPS upsampling with `{source_frame}` (maps multiple frames to the same source_frame)
    // must also be rejected instead of overwriting files.
    let upsampled = root.join("upsampled-collision");
    let err = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": upsampled.to_string_lossy(),
                "fps": FPS * 2,
                "name_pattern": "{name}-{source_frame}.sgi",
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("collides"), "duplicate source_frame names must fail: {err}");
    assert!(!upsampled.exists(), "upsampled collision must not create output_dir");

    // Single-frame export with a static filename pattern preserves valid single-frame behavior.
    let single_out = root.join("single-out");
    let single = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": single_out.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_start": 1,
            "frame_end": 1,
            "name_pattern": "single-frame.sgi",
            "overwrite": true,
        }),
    );
    assert_eq!(single["frames"], json!(1));
    assert_eq!(file_names(&single), vec!["single-frame.sgi"]);
    let probed = probe(&data, &single_out.join("single-frame.sgi"));
    assert_samples(&probed, &expected_samples(1, 3, 8), "single-frame literal pattern");
}

#[test]
fn probe_honors_runtime_resource_mode_memory_budget_sample_limit_and_yolo_across_cli_settings_and_rpc() {
    let scratch = Scratch::new("probe-budget-e2e");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Export both an 8-bit verbatim SGI and a 16-bit RLE SGI from real media.
    let verbatim_out = root.join("verbatim");
    let v_exp = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": verbatim_out.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "compression": "verbatim",
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    let v_sgi = PathBuf::from(v_exp["files"][0]["path"].as_str().unwrap());

    let rle_out = root.join("rle");
    let r_exp = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": rle_out.to_string_lossy(),
            "bit_depth": "16",
            "channels": "3",
            "compression": "rle",
            "frame_start": 2,
            "frame_end": 2,
        }),
    );
    let r_sgi = PathBuf::from(r_exp["files"][0]["path"].as_str().unwrap());

    // Baseline full probes for exact checksum and channel bounds comparison.
    let v_full = probe(&data, &v_sgi);
    let r_full = probe(&data, &r_sgi);

    // 1. Tight Standard budget refuses unbounded sample_limit=0 probe on real SGI files.
    for (label, sgi) in [("verbatim", &v_sgi), ("rle", &r_sgi)] {
        let err = cli_fails(
            &data,
            &[
                "--sgi-rgb-sequence",
                &json!({
                    "action": "probe",
                    "source": sgi.to_string_lossy(),
                    "resource_mode": "standard",
                    "memory_budget_bytes": 4096,
                    "sample_limit": 0,
                })
                .to_string(),
            ],
        );
        assert!(
            err.contains("exceeding") && err.contains("Standard"),
            "{label}: tight Standard probe must fail: {err}"
        );
    }

    // 2. Bounded sample_limit fits under a tight Standard budget while preserving exact
    //    full-image checksum and channel min/max bounds!
    let v_bounded = cli_ok(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "action": "probe",
                "source": v_sgi.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 4096,
                "sample_limit": 12,
            })
            .to_string(),
        ],
    );
    assert_eq!(v_bounded["resource_mode"], json!("standard"));
    assert_eq!(v_bounded["memory_budget_bytes"], json!(4096));
    assert_eq!(v_bounded["samples_count"], json!(WIDTH * HEIGHT * 3));
    assert_eq!(v_bounded["samples_omitted"], json!(WIDTH * HEIGHT * 3 - 12));
    assert_eq!(v_bounded["samples"].as_array().unwrap().len(), 12);
    assert_eq!(v_bounded["checksum"], v_full["checksum"]);
    assert_eq!(v_bounded["channels"], v_full["channels"]);
    assert!(v_bounded["peak_resident_bytes"].as_u64().unwrap() <= 4096);

    // 3. YOLO mode lifts the software memory budget cap even with tiny memory_budget_bytes.
    let r_yolo = cli_ok(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "action": "probe",
                "source": r_sgi.to_string_lossy(),
                "resource_mode": "yolo",
                "memory_budget_bytes": 128,
                "sample_limit": 0,
            })
            .to_string(),
        ],
    );
    assert_eq!(r_yolo["resource_mode"], json!("yolo"));
    assert_eq!(r_yolo["memory_budget_uncapped"], json!(true));
    assert_eq!(r_yolo["yolo"], json!(true));
    assert_eq!(r_yolo["checksum"], r_full["checksum"]);
    assert_samples(&r_yolo, &expected_samples(2, 3, 16), "YOLO full RLE probe");

    // 4. Settings registry drives probe resource_mode, memory_budget_bytes, and sample_limit.
    cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.resource_mode=performance"]);
    cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.memory_budget_bytes=8192"]);
    cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.sample_limit=15"]);
    let from_settings = probe(&data, &v_sgi);
    assert_eq!(from_settings["resource_mode"], json!("performance"));
    assert_eq!(from_settings["configured_memory_budget_bytes"], json!(8192));
    assert_eq!(from_settings["sample_limit"], json!(15));
    assert_eq!(from_settings["samples"].as_array().unwrap().len(), 15);
    assert_eq!(from_settings["checksum"], v_full["checksum"]);

    // 5. Served RPC enforces probe Standard budget (scoped error) and stays healthy afterward.
    let server = Server::start(&data);
    let (status, bad) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "sgi_rgb_sequence",
            "arguments": {
                "action": "probe",
                "source": v_sgi.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 256,
                "sample_limit": 0,
            }
        }
    }));
    assert_eq!(status, 200);
    assert!(
        bad.get("error").is_some() || bad["result"]["isError"] == json!(true),
        "RPC over-budget probe must return a scoped error: {bad}"
    );
    // Server stays healthy for subsequent YOLO probe.
    let ok_rpc = server.call(
        "sgi_rgb_sequence",
        json!({
            "action": "probe",
            "source": v_sgi.to_string_lossy(),
            "resource_mode": "yolo",
            "memory_budget_bytes": 128,
            "sample_limit": 0,
        }),
    );
    let text = ok_rpc["content"][0]["text"].as_str().expect("RPC YOLO text");
    let parsed: Value = serde_json::from_str(text).expect("RPC YOLO JSON");
    assert_eq!(parsed["resource_mode"], json!("yolo"));
    assert_eq!(parsed["memory_budget_uncapped"], json!(true));
    assert_samples(&parsed, &expected_samples(1, 3, 8), "RPC YOLO probe");
}

#[test]
fn explicit_workers_are_honored_and_yolo_auto_uses_available_cores() {
    let scratch = Scratch::new("workers-r16");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for mode in ["standard", "performance", "yolo"] {
        let answer = export(
            &data,
            json!({
                "source": source,
                "output_dir": root.join(mode),
                "resource_mode": mode,
                "workers": FRAMES + 1,
            }),
        );
        assert_eq!(answer["workers"], FRAMES + 1, "{mode}");
        assert_eq!(answer["frames"], FRAMES, "{mode}");
    }

    // Explicit workers=1 in YOLO is honored per R16 (not overridden).
    let explicit_one = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("yolo-one").to_string_lossy(),
            "resource_mode": "yolo",
            "workers": 1,
        }),
    );
    assert_eq!(explicit_one["resource_mode"], json!("yolo"));
    assert_eq!(explicit_one["workers"], json!(1));
    assert_eq!(explicit_one["frames"], json!(FRAMES as u64));

    // YOLO without explicit workers uses available host cores (up to frame count).
    let expected_auto = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(FRAMES)
        .max(1);
    let yolo_auto = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("yolo-auto").to_string_lossy(),
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo_auto["resource_mode"], json!("yolo"));
    assert_eq!(yolo_auto["workers"], json!(expected_auto));
    assert_eq!(yolo_auto["frames"], json!(FRAMES as u64));
}

#[test]
fn rle_export_and_probe_enforce_exact_memory_budgets_and_report_true_peaks() {
    let scratch = Scratch::new("rle-exact-budgets");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Create a solid-color 130x4 source SGI so RLE output compresses tiny compared to its
    //    pre-allocated single encode buffer, proving the worker reports true encode peak.
    let w = 130usize;
    let h = 4usize;
    let mut raw_sgi = vec![0u8; 512];
    raw_sgi[0..2].copy_from_slice(&474u16.to_be_bytes());
    raw_sgi[2] = 0; // VERBATIM
    raw_sgi[3] = 1; // BPC = 1
    raw_sgi[4..6].copy_from_slice(&3u16.to_be_bytes());
    raw_sgi[6..8].copy_from_slice(&(w as u16).to_be_bytes());
    raw_sgi[8..10].copy_from_slice(&(h as u16).to_be_bytes());
    raw_sgi[10..12].copy_from_slice(&3u16.to_be_bytes());
    raw_sgi[16..20].copy_from_slice(&255u32.to_be_bytes());
    raw_sgi.resize(512 + w * h * 3, 0x5a);
    let solid_src = root.join("solid-130x4.sgi");
    fs::write(&solid_src, &raw_sgi).expect("write solid source");

    // Old underestimated budget used raw_payload = w*h*3 instead of max RLE scanline + row scratch.
    let old_encoded_est = 512u64 + (h as u64 * 3 * 8) + (w as u64 * h as u64 * 3);
    let max_rle_row = (w as u64 + (w as u64).div_ceil(127) + 1) * 1;
    let true_encoded_peak =
        512u64 + (h as u64 * 3 * 8) + (h as u64 * 3 * max_rle_row) + (w as u64);
    let decoded_rgb = (w as u64) * (h as u64) * 6;
    let ledger = std::mem::size_of::<(u64, u64)>() as u64;
    let under_budget = decoded_rgb + old_encoded_est + ledger;
    let exact_budget = decoded_rgb + true_encoded_peak + ledger;

    // Under-budget Standard RLE export fails cleanly without creating output_dir.
    let refused = root.join("rle-refused");
    let err = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": solid_src.to_string_lossy(),
                "output_dir": refused.to_string_lossy(),
                "compression": "rle",
                "bit_depth": "8",
                "channels": "3",
                "resource_mode": "standard",
                "memory_budget_bytes": under_budget,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("exceeding"), "under-budget RLE export must fail: {err}");
    assert!(!refused.exists(), "refused RLE export must not create output_dir");

    // Exact-budget Standard RLE export succeeds and reports true peak during encode.
    let ok_dir = root.join("rle-exact");
    let rle_ok = export(
        &data,
        json!({
            "source": solid_src.to_string_lossy(),
            "output_dir": ok_dir.to_string_lossy(),
            "compression": "rle",
            "bit_depth": "8",
            "channels": "3",
            "resource_mode": "standard",
            "memory_budget_bytes": exact_budget,
        }),
    );
    assert_eq!(rle_ok["frames"], json!(1));
    assert_eq!(rle_ok["compression"], json!("rle"));
    let written_bytes = rle_ok["bytes"].as_u64().expect("bytes");
    let peak_bytes = rle_ok["peak_resident_bytes"].as_u64().expect("peak");
    assert!(written_bytes < true_encoded_peak, "solid RLE compresses smaller than working buffer");
    assert_eq!(peak_bytes, exact_budget, "reported peak must match true working peak");
    let out_sgi = PathBuf::from(rle_ok["files"][0]["path"].as_str().unwrap());
    let decoded = independent_decode_standard_sgi(&out_sgi);
    assert_eq!(decoded.len(), w * h * 3);
    assert!(decoded.iter().all(|&s| s == 0x5a * 257));

    // 2. Headered RLE file with an oversized padded scanline entry tests pre-allocation
    //    table + row buffer verification over both CLI and served RPC.
    let padded_sgi = root.join("padded-rle.sgi");
    let pad_len = 2_048usize;
    let mut padded = vec![0u8; 512];
    padded[0..2].copy_from_slice(&474u16.to_be_bytes());
    padded[2] = 1; // RLE
    padded[3] = 1; // BPC = 1
    padded[4..6].copy_from_slice(&2u16.to_be_bytes());
    padded[6..8].copy_from_slice(&2u16.to_be_bytes());
    padded[8..10].copy_from_slice(&1u16.to_be_bytes());
    padded[10..12].copy_from_slice(&1u16.to_be_bytes());
    padded[16..20].copy_from_slice(&255u32.to_be_bytes());
    let data_base = 520u32;
    let mut scanline = vec![0x82u8, 0x22, 0x88, 0x00];
    scanline.resize(pad_len, 0x00);
    padded.extend_from_slice(&data_base.to_be_bytes());
    padded.extend_from_slice(&(scanline.len() as u32).to_be_bytes());
    padded.extend_from_slice(&scanline);
    fs::write(&padded_sgi, &padded).expect("write padded RLE SGI");

    // CLI refuses when budget is below actual raw_tables + max_row_len + decode + samples.
    let err = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "action": "probe",
                "source": padded_sgi.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 512,
                "sample_limit": 2,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("exceeding"), "padded RLE probe must fail under tight budget: {err}");

    // Served RPC enforces the same pre-allocation check as a scoped failure and stays healthy.
    let server = Server::start(&data);
    let (status, bad_rpc) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 30,
        "method": "tools/call",
        "params": {
            "name": "sgi_rgb_sequence",
            "arguments": {
                "action": "probe",
                "source": padded_sgi.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 512,
                "sample_limit": 2,
            }
        }
    }));
    assert_eq!(status, 200);
    assert!(
        bad_rpc.get("error").is_some() || bad_rpc["result"]["isError"] == json!(true),
        "RPC over-budget padded RLE probe must return a scoped error: {bad_rpc}"
    );

    let exact_pad_peak = 8u64 + (pad_len as u64) + 4 + 4 + 2 * (std::mem::size_of::<Value>() as u64);
    let ok_rpc = server.call(
        "sgi_rgb_sequence",
        json!({
            "action": "probe",
            "source": padded_sgi.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": exact_pad_peak,
            "sample_limit": 2,
        }),
    );
    let text = ok_rpc["content"][0]["text"].as_str().expect("RPC text");
    let parsed: Value = serde_json::from_str(text).expect("RPC JSON");
    assert_eq!(parsed["peak_resident_bytes"], json!(exact_pad_peak));
    assert_samples(&parsed, &[0x22 * 257, 0x88 * 257], "RPC exact-budget padded RLE probe");
}

#[test]
fn frame_digits_above_twelve_exports_cleanly_and_narrowing_overflows_fail_across_cli_settings_and_rpc() {
    let scratch = Scratch::new("frame-digits-and-narrowing");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. CLI ordinary export with frame_digits=13 succeeds and writes a 13-digit filename.
    let out13 = root.join("out-13");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out13.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_digits": 13,
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(file_names(&answer), vec!["source_0000000000001.sgi"]);
    let sgi13 = out13.join("source_0000000000001.sgi");
    assert!(sgi13.is_file(), "13-digit SGI frame must be written");
    let probed13 = probe(&data, &sgi13);
    assert_samples(&probed13, &expected_samples(1, 3, 8), "13-digit CLI export");

    // 2. Settings registry accepts frame_digits=13 and drives an export with 13-digit padding.
    let set13 = cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.frame_digits=13"]);
    assert_eq!(set13["key"], json!("sgi_rgb_sequence.frame_digits"));
    let out_saved = root.join("out-saved-13");
    let saved_answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_saved.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 0,
        }),
    );
    assert_eq!(
        file_names(&saved_answer),
        vec![
            "source_0000000000001.sgi",
            "source_0000000000002.sgi",
            "source_0000000000003.sgi",
        ]
    );
    let _ = cli_fails(&data, &["--settings-set", "sgi_rgb_sequence.frame_digits=4294967297"]);
    let _ = cli_fails(&data, &["--settings-set", "sgi_rgb_sequence.frame_digits=0"]);
    cli_ok(&data, &["--settings-set", "sgi_rgb_sequence.frame_digits=4"]);

    // 3. CLI scoped failures: values > u32::MAX for frame_digits, fps, and denominator must
    //    never wrap via unchecked `as u32` casts, and >255-byte expanded filenames fail cleanly.
    for (label, field, value) in [
        ("wrap-digits", "frame_digits", json!(4_294_967_297u64)),
        ("zero-digits", "frame_digits", json!(0)),
        ("over-255-digits", "frame_digits", json!(250)),
        ("wrap-fps", "fps", json!(4_294_967_297u64)),
        ("wrap-den", "denominator", json!(4_294_967_297u64)),
    ] {
        let bad_out = root.join(format!("cli-bad-{label}"));
        let mut req = json!({
            "source": source.to_string_lossy(),
            "output_dir": bad_out.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 0,
        });
        req[field] = value;
        let err = cli_fails(&data, &["--sgi-rgb-sequence", &req.to_string()]);
        assert!(
            !err.is_empty(),
            "{label} must report an error"
        );
        assert!(
            !bad_out.exists(),
            "{label} must fail before creating output_dir"
        );
    }

    // 4. Served RPC refuses narrowing overflows cleanly and remains healthy for a subsequent
    //    13-digit export and probe on the same server process.
    let server = Server::start(&data);
    for (id, field, value) in [
        (41, "frame_digits", json!(4_294_967_297u64)),
        (42, "fps", json!(4_294_967_297u64)),
        (43, "denominator", json!(4_294_967_297u64)),
    ] {
        let bad_out = root.join(format!("rpc-bad-{field}"));
        let mut args = json!({
            "source": source.to_string_lossy(),
            "output_dir": bad_out.to_string_lossy(),
            "frame_start": 0,
            "frame_end": 0,
        });
        args[field] = value;
        let (status, resp) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": "sgi_rgb_sequence", "arguments": args},
        }));
        assert_eq!(status, 200);
        assert!(
            resp.get("error").is_some() || resp["result"]["isError"] == json!(true),
            "RPC {field} overflow must return a scoped error: {resp}"
        );
        assert!(!bad_out.exists(), "RPC {field} overflow must not create output_dir");
    }

    let rpc_out13 = root.join("rpc-out-13");
    let rpc_ok = server.call(
        "sgi_rgb_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": rpc_out13.to_string_lossy(),
            "bit_depth": "8",
            "channels": "3",
            "frame_digits": 13,
            "frame_start": 2,
            "frame_end": 2,
        }),
    );
    let rpc_text = rpc_ok["content"][0]["text"].as_str().expect("RPC text");
    let rpc_parsed: Value = serde_json::from_str(rpc_text).expect("RPC JSON");
    assert_eq!(file_names(&rpc_parsed), vec!["source_0000000000001.sgi"]);
    let rpc_sgi = rpc_out13.join("source_0000000000001.sgi");
    let rpc_probe = server.call(
        "sgi_rgb_sequence",
        json!({ "action": "probe", "source": rpc_sgi.to_string_lossy() }),
    );
    let probe_text = rpc_probe["content"][0]["text"].as_str().expect("RPC probe text");
    let probe_parsed: Value = serde_json::from_str(probe_text).expect("RPC probe JSON");
    assert_samples(&probe_parsed, &expected_samples(2, 3, 8), "13-digit RPC export");
}

#[test]
fn yolo_flag_overrides_explicit_standard_resource_mode_on_cli_and_rpc() {
    let scratch = Scratch::new("effective-resource-mode-precedence");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. CLI: resource_mode=standard with a tiny 128-byte budget and yolo=false fails cleanly.
    let cli_refused = root.join("cli-refused");
    let err = cli_fails(
        &data,
        &[
            "--sgi-rgb-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": cli_refused.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 128,
                "yolo": false,
                "frame_start": 0,
                "frame_end": 0,
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("exceeding"),
        "Standard mode with 128-byte budget must fail cleanly, got: {err}"
    );
    assert!(
        !cli_refused.exists(),
        "over-budget Standard export must fail before creating output_dir"
    );

    // 2. CLI: yolo=true overrides resource_mode=standard and lifts the 128-byte budget cap.
    let cli_yolo = root.join("cli-yolo-override");
    let cli_answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": cli_yolo.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": 128,
            "yolo": true,
            "frame_start": 1,
            "frame_end": 1,
        }),
    );
    assert_eq!(cli_answer["resource_mode"], json!("yolo"));
    assert_eq!(cli_answer["memory_budget_uncapped"], json!(true));
    assert_eq!(cli_answer["yolo"], json!(true));
    assert_eq!(cli_answer["frames"], json!(1));
    let cli_file = cli_yolo.join("source_0001.sgi");
    assert!(cli_file.is_file());
    let cli_probed = probe(&data, &cli_file);
    assert_samples(
        &cli_probed,
        &expected_samples(1, 3, 8),
        "CLI yolo override of standard mode",
    );

    // 3. Served RPC: same precedence check and healthy follow-up on the same server.
    let server = Server::start(&data);
    let rpc_refused = root.join("rpc-refused");
    let (status, resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 71,
        "method": "tools/call",
        "params": {
            "name": "sgi_rgb_sequence",
            "arguments": {
                "source": source.to_string_lossy(),
                "output_dir": rpc_refused.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 128,
                "yolo": false,
                "frame_start": 0,
                "frame_end": 0,
            }
        }
    }));
    assert_eq!(status, 200);
    assert!(
        resp.get("error").is_some() || resp["result"]["isError"] == json!(true),
        "RPC over-budget Standard export must return scoped error: {resp}"
    );
    assert!(
        !rpc_refused.exists(),
        "RPC over-budget export must not create output_dir"
    );

    let rpc_yolo = root.join("rpc-yolo-override");
    let rpc_ok = server.call(
        "sgi_rgb_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": rpc_yolo.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": 128,
            "yolo": true,
            "frame_start": 2,
            "frame_end": 2,
        }),
    );
    let rpc_text = rpc_ok["content"][0]["text"].as_str().expect("RPC text");
    let rpc_parsed: Value = serde_json::from_str(rpc_text).expect("RPC JSON");
    assert_eq!(rpc_parsed["resource_mode"], json!("yolo"));
    assert_eq!(rpc_parsed["memory_budget_uncapped"], json!(true));
    assert_eq!(rpc_parsed["yolo"], json!(true));
    let rpc_file = rpc_yolo.join("source_0001.sgi");
    assert!(rpc_file.is_file());
    let rpc_probe = server.call(
        "sgi_rgb_sequence",
        json!({
            "action": "probe",
            "source": rpc_file.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": 128,
            "yolo": true,
        }),
    );
    let probe_text = rpc_probe["content"][0]["text"].as_str().expect("RPC probe text");
    let probe_parsed: Value = serde_json::from_str(probe_text).expect("RPC probe JSON");
    assert_eq!(probe_parsed["resource_mode"], json!("yolo"));
    assert_eq!(probe_parsed["memory_budget_uncapped"], json!(true));
    assert_samples(
        &probe_parsed,
        &expected_samples(2, 3, 8),
        "RPC yolo override of standard mode",
    );
}
