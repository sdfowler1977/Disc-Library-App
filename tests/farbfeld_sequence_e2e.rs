//! The native farbfeld image sequence operation, end to end.
//!
//! The fixtures are real movies written by the product's own encoders, the
//! exports and the import are driven through the command line and the served
//! RPC surface, and the written farbfeld files are read back by this test's
//! own independent reader, so the samples are proved to survive the trip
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

// ---------------------------------------------------------------------------
// The product's own encoders, reached through the shipped library.
// ---------------------------------------------------------------------------

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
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
            .join("farbfeld-sequence-scratch")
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
// Fixtures: real movies written by the product's own encoder.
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
    // the fixture hold the same picture and a written file can be traced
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

/// A fixture picture whose colour is multiplied by its alpha, the way a
/// premultiplied picture carries it. The straight colours are even and no
/// larger than half the code range, so dividing them back is exact.
fn premultiplied_picture() -> Picture {
    let pixels = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|_| Colour::new(8_192, 4_096, 2_048))
        .collect();
    let alpha = vec![32_768u16; WIDTH as usize * HEIGHT as usize];
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the premultiplied picture is built")
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures a colour conversion measures the conversion and nothing else.
/// The movie is written at the size of the pictures it is given.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let first = pictures.first().expect("the movie carries a picture");
    let mut writer = Mp4Writer::create(
        path,
        first.width(),
        first.height(),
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

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

// ---------------------------------------------------------------------------
// The independent reader: a farbfeld file is pulled apart by hand.
// ---------------------------------------------------------------------------

/// One farbfeld file that was read back from the disk.
struct Farbfeld {
    width: u32,
    height: u32,
    /// The red, green, blue and alpha sample of every pixel, row after row
    /// from the top down.
    samples: Vec<u16>,
    /// The bytes of the zlib stream the file carries.
    stream: Vec<u8>,
}

/// A bit reader over a DEFLATE stream. DEFLATE packs its fields least
/// significant bit first and its Huffman codes most significant bit first.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl<'a> Bits<'a> {
    fn bit(&mut self) -> u32 {
        let value = u32::from(self.data[self.pos] >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.pos += 1;
            self.bit = 0;
        }
        value
    }

    fn bits(&mut self, count: u32) -> u32 {
        let mut value = 0u32;
        for index in 0..count {
            value |= self.bit() << index;
        }
        value
    }

    /// Reads a Huffman code most significant bit first and returns the symbol
    /// whose canonical code it is.
    fn code(&mut self, table: &[(u32, u32, usize)]) -> usize {
        let mut code = 0u32;
        for length in 1..=15u32 {
            code = (code << 1) | self.bit();
            if let Some(&(_, _, symbol)) = table.iter().find(|(l, c, _)| *l == length && *c == code)
            {
                return symbol;
            }
        }
        panic!("the DEFLATE stream holds an unknown Huffman code");
    }
}

/// The fixed Huffman table of RFC 1951: every (length, code, symbol) triple,
/// built by the canonical assignment the format prescribes.
fn fixed_huffman_table() -> Vec<(u32, u32, usize)> {
    let mut lengths = [0u8; 288];
    for symbol in 0..=143usize {
        lengths[symbol] = 8;
    }
    for symbol in 144..=255usize {
        lengths[symbol] = 9;
    }
    for symbol in 256..=279usize {
        lengths[symbol] = 7;
    }
    for symbol in 280..=287usize {
        lengths[symbol] = 8;
    }
    // The canonical assignment: within each code length the codes ascend and
    // follow the symbol order.
    let mut counts = [0u32; 16];
    for length in lengths {
        counts[usize::from(length)] += 1;
    }
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for length in 1..=15usize {
        code = (code + counts[length - 1]) << 1;
        next[length] = code;
    }
    let mut table: Vec<(u32, u32, usize)> = Vec::new();
    for symbol in 0..288usize {
        let length = usize::from(lengths[symbol]);
        if length == 0 {
            continue;
        }
        table.push((
            length as u32,
            next[length],
            symbol,
        ));
        next[length] += 1;
    }
    table.sort();
    table
}

/// The length of a match, the number of extra bits of its symbol and the value
/// of those extra bits, for the length a match of `length` bytes encodes as.
const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];

/// The extra bits a length symbol carries.
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// The shortest distance a distance symbol covers.
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// The extra bits a distance symbol carries.
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

/// The Adler-32 checksum of a byte stream, over the largest prime smaller
/// than 65_535 that RFC 1950 prescribes.
fn adler32(data: &[u8]) -> u32 {
    let mut one: u32 = 1;
    let mut zero: u32 = 0;
    for byte in data {
        one = (one + u32::from(*byte)) % 65_521;
        zero = (zero + one) % 65_521;
    }
    (zero << 16) | one
}

/// IEEE 802.3 CRC-32 for independent verification of RFC 1952 gzip frames.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Expand raw RFC 1951 DEFLATE bytes (stored and fixed-Huffman blocks).
fn inflate_deflate_raw(data: &[u8]) -> Vec<u8> {
    let table = fixed_huffman_table();
    let mut bits = Bits {
        data,
        pos: 0,
        bit: 0,
    };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let final_block = bits.bit() == 1;
        let block_type = bits.bits(2);
        match block_type {
            0 => {
                // Stored block: advance to next byte boundary if mid-byte.
                if bits.bit > 0 {
                    bits.pos += 1;
                    bits.bit = 0;
                }
                let length =
                    u16::from(bits.data[bits.pos]) | u16::from(bits.data[bits.pos + 1]) << 8;
                let complement =
                    u16::from(bits.data[bits.pos + 2]) | u16::from(bits.data[bits.pos + 3]) << 8;
                assert_eq!(length, !complement, "the stored block carries its complement");
                bits.pos += 4;
                out.extend_from_slice(&bits.data[bits.pos..bits.pos + usize::from(length)]);
                bits.pos += usize::from(length);
            }
            1 => {
                loop {
                    let symbol = bits.code(&table);
                    match symbol {
                        0..=255 => out.push(symbol as u8),
                        256 => break,
                        257..=285 => {
                            let slot = symbol - 257;
                            let length = LENGTH_BASE[slot] + bits.bits(LENGTH_EXTRA[slot]);
                            let distance = {
                                let mut code = 0u32;
                                for _ in 0..5 {
                                    code = (code << 1) | bits.bit();
                                }
                                let slot = code as usize;
                                assert!(slot < DIST_BASE.len(), "the distance symbol is known");
                                DIST_BASE[slot] as usize
                                    + bits.bits(DIST_EXTRA[slot]) as usize
                            };
                            assert!(
                                distance <= out.len(),
                                "the match reaches before the start of the block"
                            );
                            let start = out.len() - distance;
                            for step in 0..length as usize {
                                let byte = out[start + step];
                                out.push(byte);
                            }
                        }
                        other => panic!("the fixed-Huffman stream holds symbol {other}"),
                    }
                }
            }
            other => panic!(
                "the DEFLATE block type {other} is dynamic; the farbfeld writer does not produce one"
            ),
        }
        if final_block {
            break;
        }
    }
    out
}

/// Expand a complete RFC 1950 zlib stream and verify its header and Adler-32.
fn inflate_zlib(stream: &[u8]) -> Vec<u8> {
    assert!(stream.len() >= 6, "the zlib stream is whole");
    let cmf = stream[0];
    let flg = stream[1];
    assert_eq!(cmf & 0x0F, 8, "the zlib stream carries deflate");
    assert_eq!(
        (u16::from(cmf) * 256 + u16::from(flg)) % 31,
        0,
        "the zlib header is intact"
    );
    assert_eq!(flg & 0x20, 0, "the zlib stream carries no preset dictionary");
    let out = inflate_deflate_raw(&stream[2..stream.len() - 4]);
    let checksum = u32::from_be_bytes([
        stream[stream.len() - 4],
        stream[stream.len() - 3],
        stream[stream.len() - 2],
        stream[stream.len() - 1],
    ]);
    assert_eq!(adler32(&out), checksum, "the stream carries its Adler-32 checksum");
    out
}

/// Expand a complete RFC 1952 gzip stream and verify its header, CRC-32, and ISIZE.
fn inflate_gzip(stream: &[u8]) -> Vec<u8> {
    assert!(stream.len() >= 18, "the gzip stream is whole");
    assert_eq!(&stream[0..2], &[0x1F, 0x8B], "the gzip stream carries magic");
    assert_eq!(stream[2], 8, "the gzip stream carries deflate");
    assert_eq!(stream[3], 0, "the gzip header carries no unexpected flags");
    let out = inflate_deflate_raw(&stream[10..stream.len() - 8]);
    let expected_crc = u32::from_le_bytes([
        stream[stream.len() - 8],
        stream[stream.len() - 7],
        stream[stream.len() - 6],
        stream[stream.len() - 5],
    ]);
    let expected_isize = u32::from_le_bytes([
        stream[stream.len() - 4],
        stream[stream.len() - 3],
        stream[stream.len() - 2],
        stream[stream.len() - 1],
    ]);
    assert_eq!(crc32(&out), expected_crc, "the gzip stream carries its CRC-32");
    assert_eq!(out.len() as u32, expected_isize, "the gzip stream carries its ISIZE");
    out
}

/// Parse a complete standard raw farbfeld byte slice into `Farbfeld`.
fn parse_raw_farbfeld(bytes: &[u8], label: &str) -> Farbfeld {
    assert!(bytes.len() > 16, "{label} holds a header");
    assert_eq!(&bytes[0..8], b"farbfeld", "{label} opens with the magic");
    let width = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let height = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let expected = width as usize * height as usize * 8;
    let payload = &bytes[16..];
    assert_eq!(
        payload.len(),
        expected,
        "{label} must carry standard raw farbfeld RGBA16 payload ({expected} bytes, got {})",
        payload.len()
    );
    let samples = payload
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
        .collect();
    Farbfeld {
        width,
        height,
        samples,
        stream: payload.to_vec(),
    }
}

/// Read a standard raw `.ff` file and verify its header and raw RGBA16 payload.
fn read_farbfeld(path: &Path) -> Farbfeld {
    let bytes = fs::read(path).expect("the file is read");
    parse_raw_farbfeld(&bytes, &path.display().to_string())
}

/// Read a standard `.ff.gz` file by inflating its RFC 1952 gzip container and
/// verifying the decompressed bytes are a complete standard raw farbfeld file.
fn read_farbfeld_gzip(path: &Path) -> Farbfeld {
    let bytes = fs::read(path).expect("the gzip file is read");
    let raw = inflate_gzip(&bytes);
    let mut ff = parse_raw_farbfeld(&raw, &path.display().to_string());
    ff.stream = bytes;
    ff
}

/// Read a standard `.ff.zz` file by inflating its RFC 1950 zlib container and
/// verifying the decompressed bytes are a complete standard raw farbfeld file.
fn read_farbfeld_zlib(path: &Path) -> Farbfeld {
    let bytes = fs::read(path).expect("the zlib file is read");
    let raw = inflate_zlib(&bytes);
    let mut ff = parse_raw_farbfeld(&raw, &path.display().to_string());
    ff.stream = bytes;
    ff
}

/// The interleaved RGBA samples a fixture picture writes at sixteen bit depth.
fn fixture_samples(frame: usize) -> Vec<u16> {
    let picture = fixture_picture(frame);
    let mut samples = Vec::new();
    for (index, colour) in picture.pixels().iter().enumerate() {
        samples.push(colour.r);
        samples.push(colour.g);
        samples.push(colour.b);
        samples.push(
            picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(65_535),
        );
    }
    samples
}

/// The standard full-range 16-bit farbfeld sample produced by quantizing a
/// 16-bit sample to 8 bits and expanding via bit replication (`(v << 8) | v`).
fn narrow(sample: u16, shift: bool) -> u16 {
    let eight = if shift {
        (sample >> 8) as u8
    } else {
        ((u32::from(sample) * 255 + 32_767) / 65_535) as u8
    };
    (u16::from(eight) << 8) | u16::from(eight)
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
        "DISC_LIBRARY_FARBFELD_SEQUENCE",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_ENCODING",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_COMPRESSION",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_BIT_DEPTH",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_CONVERSION",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_ALPHA",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_FRAME_START",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_FRAME_END",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_FPS",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_DENOMINATOR",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_PREFIX",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_START_NUMBER",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_DIGITS",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_OVERWRITE",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_WORKERS",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_QUEUE_DEPTH",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_MEMORY_BUDGET_MB",
        "DISC_LIBRARY_FARBFELD_SEQUENCE_YOLO",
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

/// Run the operation through the command line.
fn farbfeld(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--farbfeld-sequence", &payload])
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
fn the_export_writes_one_farbfeld_a_frame() {
    let scratch = Scratch::new("frames");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let output = root.join("out");
    let answer = farbfeld(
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
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["alpha"], json!("source"));
    assert_eq!(answer["encoding"], json!("raw"));
    assert_eq!(answer["compression"], json!(0));
    assert_eq!(
        answer["bytes"],
        json!(FRAMES as u64 * (16 + WIDTH as u64 * HEIGHT as u64 * 8)),
        "default export writes exact standard raw farbfeld byte count"
    );
    assert_eq!(answer["first_file"], json!("frame0001.ff"));
    assert_eq!(answer["last_file"], json!("frame0004.ff"));

    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "frame0001.ff".to_owned(),
            "frame0002.ff".to_owned(),
            "frame0003.ff".to_owned(),
            "frame0004.ff".to_owned()
        ],
        "the folder holds one farbfeld a frame"
    );

    // Every file carries the picture of its frame, sample for sample.
    for (index, name) in names.iter().enumerate() {
        let file = read_farbfeld(&output.join(name));
        assert_eq!(file.width, WIDTH);
        assert_eq!(file.height, HEIGHT);
        assert_eq!(
            file.samples,
            fixture_samples(index),
            "frame {index} keeps every sample"
        );
    }
}

#[test]
fn every_compression_level_carries_every_sample() {
    let scratch = Scratch::new("levels");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for (encoding, ext) in [("gzip", "ff.gz"), ("zlib", "ff.zz")] {
        for level in 0..=9u32 {
            let output = root.join(format!("{encoding}-level-{level}"));
            let answer = farbfeld(
                &data,
                json!({
                    "source": source.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "encoding": encoding,
                    "compression": level,
                }),
            );
            assert_eq!(answer["encoding"], json!(encoding));
            assert_eq!(answer["compression"], json!(level));
            assert_eq!(answer["first_file"], json!(format!("frame0001.{ext}")));
            let names = files_in(&output);
            assert_eq!(
                names.len(),
                FRAMES,
                "{encoding} level {level} writes one file a frame"
            );
            for (index, name) in names.iter().enumerate() {
                assert!(
                    name.ends_with(&format!(".{ext}")),
                    "compressed output {name} must carry standard .{ext} suffix"
                );
                let file = if encoding == "gzip" {
                    read_farbfeld_gzip(&output.join(name))
                } else {
                    read_farbfeld_zlib(&output.join(name))
                };
                assert_eq!(
                    file.samples,
                    fixture_samples(index),
                    "{encoding} level {level} frame {index} keeps every sample"
                );
            }
        }

        // Storing the bytes writes the largest stream; compressing writes a
        // smaller one for a picture with runs like this fixture.
        let stored = fs::metadata(root.join(format!("{encoding}-level-0/frame0001.{ext}")))
            .expect("the stored file is measured")
            .len();
        let compressed = fs::metadata(root.join(format!("{encoding}-level-9/frame0001.{ext}")))
            .expect("the compressed file is measured")
            .len();
        assert!(
            compressed < stored,
            "{encoding} compressed stream ({compressed}) is smaller than stored ({stored})"
        );
    }
}

#[test]
fn the_eight_bit_depth_carries_the_chosen_conversion() {
    let scratch = Scratch::new("depth");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for (conversion, shift) in [("scale", false), ("shift", true)] {
        let output = root.join(format!("eight-{conversion}"));
        let answer = farbfeld(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "bit_depth": "8",
                "conversion": conversion,
            }),
        );
        assert_eq!(answer["bit_depth"], json!(8));
        assert_eq!(answer["pixel_format"], json!("rgba16"));
        assert_eq!(answer["conversion"], json!(conversion));
        for (index, name) in files_in(&output).iter().enumerate() {
            let file = read_farbfeld(&output.join(name));
            assert_eq!(file.samples.len(), fixture_samples(index).len());
            for (position, sample) in file.samples.iter().enumerate() {
                let expected = narrow(fixture_samples(index)[position], shift);
                assert_eq!(
                    *sample, expected,
                    "{name} sample {position} carries the {conversion} conversion in standard 16-bit range"
                );
                // Every 8-bit-quantized standard farbfeld sample replicates
                // its high and low byte (v * 257).
                assert_eq!(sample >> 8, sample & 0xFF);
            }
        }
        // Frame 0 has full-scale alpha (65535); it must remain 65535, never 255.
        let frame0 = read_farbfeld(&output.join("frame0001.ff"));
        assert_eq!(
            frame0.samples[3], 65_535,
            "{conversion} 8-bit mode must preserve full-scale 65535 alpha"
        );
    }

    // Confirm scale and shift produce distinct quantized levels on RED (0xE000).
    let scale_f0 = read_farbfeld(&root.join("eight-scale/frame0001.ff"));
    let shift_f0 = read_farbfeld(&root.join("eight-shift/frame0001.ff"));
    assert_eq!(scale_f0.samples[0], 0xDFDF);
    assert_eq!(shift_f0.samples[0], 0xE0E0);
}

#[test]
fn the_alpha_modes_choose_the_written_alpha() {
    let scratch = Scratch::new("alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The source's own alpha plane is carried unchanged.
    let output = root.join("source");
    let answer = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "alpha": "source",
        }),
    );
    assert_eq!(answer["alpha"], json!("source"));
    let file = read_farbfeld(&output.join("frame0001.ff"));
    assert!(
        file.samples.iter().step_by(4).all(|&sample| sample == RED),
        "the source frame keeps its colour"
    );
    assert_eq!(
        file.samples[3], 65_535,
        "the opaque picture carries a full alpha sample"
    );

    // Every pixel is written opaque.
    let output = root.join("opaque");
    let answer = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "alpha": "opaque",
        }),
    );
    assert_eq!(answer["alpha"], json!("opaque"));
    let file = read_farbfeld(&output.join("frame0002.ff"));
    for sample in file.samples.iter().skip(3).step_by(4) {
        assert_eq!(*sample, 65_535, "the opaque mode writes every alpha full");
    }

    // A premultiplied picture is divided back to straight alpha, and the
    // division is exact for the colours this fixture carries.
    let premultiplied = root.join("premultiplied.mov");
    write_uncompressed_rgba(&premultiplied, &[premultiplied_picture()]);
    let output = root.join("unpremultiply");
    let answer = farbfeld(
        &data,
        json!({
            "source": premultiplied.to_string_lossy(),
            "output": output.to_string_lossy(),
            "alpha": "unpremultiply",
        }),
    );
    assert_eq!(answer["alpha"], json!("unpremultiply"));
    let file = read_farbfeld(&output.join("frame0001.ff"));
    assert_eq!(
        file.samples[0..4],
        [16_384, 8_192, 4_096, 32_768],
        "the colour is divided back to its straight value"
    );

    // The same picture written with the source mode keeps the multiplied
    // colour, which is what a farbfeld reader expects of it.
    let output = root.join("kept");
    farbfeld(
        &data,
        json!({
            "source": premultiplied.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let file = read_farbfeld(&output.join("frame0001.ff"));
    assert_eq!(
        file.samples[0..4],
        [8_192, 4_096, 2_048, 32_768],
        "the source mode carries the picture unchanged"
    );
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
    let answer = farbfeld(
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
        vec!["frame0001.ff".to_owned(), "frame0002.ff".to_owned()],
        "the files are numbered from the start number"
    );
    // The range holds the second and the third picture of the source.
    for (index, name) in names.iter().enumerate() {
        let file = read_farbfeld(&output.join(name));
        assert_eq!(
            file.samples,
            fixture_samples(index + 1),
            "{name} holds the picture of frame {}",
            index + 1
        );
    }

    // A sequence that runs at half the rate of the source takes every other
    // frame, so four frames of the source become two frames of the sequence.
    let output = root.join("half");
    let answer = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "fps": 12,
            "denominator": 1,
        }),
    );
    assert_eq!(answer["fps"], json!("12/1"));
    assert_eq!(answer["frames"], json!(2), "the half rate sequence holds two frames");
    let names = files_in(&output);
    assert_eq!(names.len(), 2);
    // The half rate sequence holds the first and the third picture.
    for (index, expected) in [0usize, 2].into_iter().enumerate() {
        let file = read_farbfeld(&output.join(format!("frame000{}.ff", index + 1)));
        assert_eq!(
            file.samples,
            fixture_samples(expected),
            "the half rate frame {index} holds picture {expected}"
        );
    }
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
    let answer = farbfeld(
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
    assert_eq!(names.len(), 3, "the folder holds one file a picture of the cut");
    for (index, name) in names.iter().enumerate() {
        let file = read_farbfeld(&output.join(name));
        assert_eq!(
            file.samples,
            fixture_samples(index),
            "picture {index} of the cut keeps its samples"
        );
    }
}

// ---------------------------------------------------------------------------
// The import.
// ---------------------------------------------------------------------------

#[test]
fn the_import_writes_the_pictures_back_into_a_movie() {
    let scratch = Scratch::new("import");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let frames = root.join("frames");
    farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": frames.to_string_lossy(),
            "compression": 0,
        }),
    );

    // The folder is read back into a movie.
    let movie = root.join("roundtrip.mov");
    let answer = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": frames.to_string_lossy(),
            "output": movie.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert!(movie.is_file(), "the imported movie exists");

    // The movie is read back by the product's own reader through a second
    // export, and every file is byte for byte the file the first export
    // wrote, so no sample was lost or changed on the way.
    let again = root.join("again");
    let answer = farbfeld(
        &data,
        json!({
            "source": movie.to_string_lossy(),
            "output": again.to_string_lossy(),
            "compression": 0,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    let before = files_in(&frames);
    let after = files_in(&again);
    assert_eq!(before, after, "the re-export writes the same names");
    for name in &before {
        let first = fs::read(frames.join(name)).expect("the first file is read");
        let second = fs::read(again.join(name)).expect("the second file is read");
        assert_eq!(first, second, "{name} survives the round trip exactly");
    }

    // A single farbfeld file is read back on its own.
    let single = root.join("single.mov");
    let answer = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": frames.join("frame0002.ff").to_string_lossy(),
            "output": single.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert!(single.is_file(), "the single picture imports");
}

#[test]
fn the_settings_carry_the_shape_of_the_sequence() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // The saved settings supply the shape when the request leaves it out.
    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.encoding=raw"]);
    assert_eq!(answer["key"], json!("farbfeld_sequence.encoding"));
    assert_eq!(answer["value"], json!("raw"));
    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.compression=0"]);
    assert_eq!(answer["key"], json!("farbfeld_sequence.compression"));
    assert_eq!(answer["value"], json!(0));

    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.bit_depth=8"]);
    assert_eq!(answer["value"], json!("8"));
    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.conversion=shift"]);
    assert_eq!(answer["value"], json!("shift"));
    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.alpha=opaque"]);
    assert_eq!(answer["value"], json!("opaque"));
    let answer = cli_ok(&data, &["--settings-set", "farbfeld_sequence.prefix=still-"]);
    assert_eq!(answer["value"], json!("still-"));

    // The status answers with the shape the settings carry.
    let status = farbfeld(&data, json!({"action": "status"}));
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["encoding"], json!("raw"));
    assert_eq!(status["compression"], json!(0));
    assert_eq!(status["bit_depth"], json!(8));
    assert_eq!(status["conversion"], json!("shift"));
    assert_eq!(status["alpha"], json!("opaque"));
    assert_eq!(status["prefix"], json!("still-"));

    let result = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(result["bit_depth"], json!(8), "the saved depth is used");
    assert_eq!(result["conversion"], json!("shift"), "the saved conversion is used");
    assert_eq!(result["alpha"], json!("opaque"), "the saved alpha mode is used");
    assert_eq!(result["compression"], json!(0), "the saved compression is used");
    assert_eq!(result["first_file"], json!("still-0001.ff"));
    let names = files_in(&output);
    assert_eq!(names[0], "still-0001.ff", "the saved prefix names the files");
    let file = read_farbfeld(&output.join("still-0001.ff"));
    assert_eq!(file.samples.len(), (WIDTH * HEIGHT * 4) as usize);
    for sample in file.samples.iter().skip(3).step_by(4) {
        assert_eq!(
            *sample, 65_535,
            "the saved opaque mode writes every alpha full in standard 16-bit farbfeld"
        );
    }
}

// ---------------------------------------------------------------------------
// The refusals.
// ---------------------------------------------------------------------------

#[test]
fn a_refused_export_writes_nothing_and_leaves_the_product_working() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // A compression level the writer does not carry.
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "compression": 12,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("compression 12"),
        "the refusal names the level it refused: {error}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // A sample depth the format does not carry.
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "bit_depth": "12",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("Invalid bit_depth") && error.contains("12"),
        "the refusal names the depth it refused: {error}"
    );

    // A frame range that reaches past the end of the source.
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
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
            "--farbfeld-sequence",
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
    let answer = farbfeld(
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

    farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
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
    let answer = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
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
            "--farbfeld-sequence",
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
    let answer = farbfeld(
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
        vec![format!("frame{}.ff", u64::MAX)],
        "the single frame carries the largest number"
    );
}

#[test]
fn an_import_of_a_folder_that_mixed_sizes_is_refused() {
    let scratch = Scratch::new("mixed");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let frames = root.join("frames");
    farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": frames.to_string_lossy(),
        }),
    );

    // A picture of another size joins the folder. A movie holds one picture
    // size, so the import refuses the folder rather than padding it.
    let small_width = WIDTH / 2;
    let small_height = HEIGHT / 2;
    let small_picture = Picture::with_alpha(
        small_width,
        small_height,
        vec![Colour::new(RED, GREEN, BLUE); (small_width * small_height) as usize],
        Some(vec![65_535; (small_width * small_height) as usize]),
    )
    .expect("the small picture is built");
    let small_source = root.join("small.mov");
    write_uncompressed_rgba(&small_source, &[small_picture]);
    let answer = farbfeld(
        &data,
        json!({
            "source": small_source.to_string_lossy(),
            "output": frames.to_string_lossy(),
            "prefix": "small",
            "overwrite": true,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(small_width as u64));
    assert_eq!(answer["height"], json!(small_height as u64));

    let movie = root.join("mixed.mov");
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "import",
                "source": frames.to_string_lossy(),
                "output": movie.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains(&format!(
            "carries a {}x{} picture while the first carries {WIDTH}x{HEIGHT}",
            small_width, small_height
        )),
        "the refusal names the picture that broke the size: {error}"
    );
    assert!(!movie.exists(), "the refused import wrote no movie");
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
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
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
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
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
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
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
fn the_served_surface_writes_the_farbfeld_sequence() {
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
        .find(|tool| tool["name"] == json!("farbfeld_sequence"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "timeline",
        "timeline_text",
        "sources",
        "encoding",
        "compression",
        "alpha",
        "bit_depth",
        "conversion",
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
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(
        properties["encoding"]["enum"],
        json!(["raw", "gzip", "zlib"])
    );
    assert_eq!(properties["bit_depth"]["enum"], json!(["8", "16"]));
    assert_eq!(
        properties["alpha"]["enum"],
        json!(["source", "opaque", "unpremultiply"])
    );
    assert_eq!(
        properties["conversion"]["enum"],
        json!(["scale", "shift"])
    );
    assert_eq!(properties["sources"]["type"], json!("object"));
    assert_eq!(properties["timeline_text"]["format"], json!("multiline"));
    assert_eq!(properties["queue_depth"]["type"], json!("integer"));
    assert_eq!(properties["memory_budget_mb"]["type"], json!("integer"));
    assert_eq!(properties["yolo"]["type"], json!("boolean"));

    let answer = server.call(
        "farbfeld_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "queue_depth": 6,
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
    assert_eq!(result["encoding"], json!("raw"));
    assert_eq!(result["compression"], json!(0));
    assert_eq!(result["queue_depth"], json!(6));
    assert_eq!(result["queue_uncapped"], json!(false));
    assert_eq!(result["resource_mode"], json!("standard"));
    assert!(
        result["memory_budget_bytes"].as_u64().unwrap_or(0) > 0,
        "Standard mode reports measured 50% RAM ceiling"
    );
    assert_eq!(files_in(&output).len(), FRAMES, "the served export wrote its files");

    let file = read_farbfeld(&output.join("frame0001.ff"));
    assert_eq!(file.samples, fixture_samples(0), "the served export keeps every sample");

    let gzip_output = root.join("out-gzip");
    let gzip_answer = server.call(
        "farbfeld_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": gzip_output.to_string_lossy(),
            "encoding": "gzip",
            "compression": 6,
        }),
    );
    let gzip_text = gzip_answer["content"]
        .as_array()
        .expect("the gzip answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let gzip_result: Value = serde_json::from_str(&gzip_text).unwrap_or_else(|e| {
        panic!("the gzip answer is JSON: {e}: {gzip_text}");
    });
    assert_eq!(gzip_result["encoding"], json!("gzip"));
    assert_eq!(gzip_result["compression"], json!(6));
    assert_eq!(gzip_result["first_file"], json!("frame0001.ff.gz"));
    assert_eq!(
        read_farbfeld_gzip(&gzip_output.join("frame0001.ff.gz")).samples,
        fixture_samples(0),
        "the served gzip export writes standard .ff.gz and keeps every sample"
    );

    let zlib_output = root.join("out-zlib");
    let zlib_answer = server.call(
        "farbfeld_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": zlib_output.to_string_lossy(),
            "encoding": "zlib",
            "compression": 6,
        }),
    );
    let zlib_text = zlib_answer["content"]
        .as_array()
        .expect("the zlib answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let zlib_result: Value = serde_json::from_str(&zlib_text).unwrap_or_else(|e| {
        panic!("the zlib answer is JSON: {e}: {zlib_text}");
    });
    assert_eq!(zlib_result["encoding"], json!("zlib"));
    assert_eq!(zlib_result["compression"], json!(6));
    assert_eq!(zlib_result["first_file"], json!("frame0001.ff.zz"));
    assert_eq!(
        read_farbfeld_zlib(&zlib_output.join("frame0001.ff.zz")).samples,
        fixture_samples(0),
        "the served zlib export writes standard .ff.zz and keeps every sample"
    );

    let yolo_output = root.join("out-yolo");
    let yolo_answer = server.call(
        "farbfeld_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": yolo_output.to_string_lossy(),
            "yolo": true,
        }),
    );
    let yolo_text = yolo_answer["content"]
        .as_array()
        .expect("the yolo answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let yolo_result: Value = serde_json::from_str(&yolo_text).unwrap_or_else(|e| {
        panic!("the yolo answer is JSON: {e}: {yolo_text}");
    });
    assert_eq!(yolo_result["frames"], json!(FRAMES as u64));
    assert_eq!(yolo_result["yolo"], json!(true));
    assert_eq!(yolo_result["resource_mode"], json!("yolo"));
    assert_eq!(yolo_result["queue_uncapped"], json!(true));
    assert_eq!(yolo_result["queue_depth"], json!(null));
    assert_eq!(yolo_result["memory_budget_bytes"], json!(null));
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
        "farbfeld_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "compression": 42,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        text.contains("compression 42"),
        "the refusal names the level it refused: {text}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // The served product is still working.
    let answer = server.call(
        "farbfeld_sequence",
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

// ---------------------------------------------------------------------------
// The operations widget.
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_carries_the_farbfeld_sequence_control_and_a_valid_digest() {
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
        controls.contains_key("farbfeld_sequence"),
        "operations.dzv3 missing control farbfeld_sequence"
    );
    let control = &controls["farbfeld_sequence"];
    assert_eq!(
        control["actions"],
        json!(["export", "export_timeline", "import", "status"]),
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
        "encoding",
        "compression",
        "alpha",
        "bit_depth",
        "conversion",
        "frame_start",
        "frame_end",
        "fps",
        "denominator",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
        "workers",
        "queue_depth",
        "memory_budget_mb",
        "yolo",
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
fn yolo_setting_ram_budget_and_configurable_queue_work_end_to_end() {
    let scratch = Scratch::new("r16-yolo-ram-queue");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. Registering and toggling farbfeld_sequence.yolo, queue_depth, and
    // memory_budget_mb via CLI settings works and propagates to status.
    let set_queue = cli_ok(&data, &["--settings-set", "farbfeld_sequence.queue_depth=5"]);
    assert_eq!(set_queue["key"], json!("farbfeld_sequence.queue_depth"));
    assert_eq!(set_queue["value"], json!(5));

    let set_budget = cli_ok(
        &data,
        &["--settings-set", "farbfeld_sequence.memory_budget_mb=64"],
    );
    assert_eq!(
        set_budget["key"],
        json!("farbfeld_sequence.memory_budget_mb")
    );
    assert_eq!(set_budget["value"], json!(64));

    let standard_status = farbfeld(&data, json!({"action": "status"}));
    assert_eq!(standard_status["yolo"], json!(false));
    assert_eq!(standard_status["resource_mode"], json!("standard"));
    assert_eq!(standard_status["queue_depth"], json!(5));
    assert_eq!(standard_status["queue_uncapped"], json!(false));
    assert_eq!(standard_status["memory_budget_mb"], json!(64));
    assert_eq!(
        standard_status["memory_budget_bytes"],
        json!(64u64 << 20)
    );

    // 2. Standard export honors configured queue_depth and explicit worker count
    // without clamping.
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let requested_workers = host_cores + 2;
    let out_standard = root.join("out-standard");
    let exported = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_standard.to_string_lossy(),
            "workers": requested_workers,
        }),
    );
    assert_eq!(exported["frames"], json!(FRAMES as u64));
    assert_eq!(exported["workers"], json!(requested_workers));
    assert_eq!(exported["queue_depth"], json!(5));
    assert_eq!(exported["queue_uncapped"], json!(false));
    assert_eq!(exported["resource_mode"], json!("standard"));
    assert!(exported["reserved_bytes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(files_in(&out_standard).len(), FRAMES);

    // 3. Scoped RAM budget refusal: a tight resident ceiling refuses Standard
    // export cleanly without writing any files, while YOLO lifts the cap.
    let _ = cli_ok(
        &data,
        &["--settings-set", "farbfeld_sequence.memory_budget_mb=0"],
    );
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=4096"]);
    let out_refused = root.join("out-refused");
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_refused.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("memory budget"),
        "tight RAM ceiling refuses Standard export cleanly: {error}"
    );
    assert!(
        !out_refused.exists(),
        "refused export under RAM budget writes no folder or files"
    );

    // Enabling farbfeld_sequence.yolo via settings registry lifts memory and
    // queue caps and uses all available CPU cores when workers=0.
    let set_yolo = cli_ok(&data, &["--settings-set", "farbfeld_sequence.yolo=true"]);
    assert_eq!(set_yolo["key"], json!("farbfeld_sequence.yolo"));
    assert_eq!(set_yolo["value"], json!(true));

    let yolo_status = farbfeld(&data, json!({"action": "status"}));
    assert_eq!(yolo_status["yolo"], json!(true));
    assert_eq!(yolo_status["resource_mode"], json!("yolo"));
    assert_eq!(yolo_status["queue_uncapped"], json!(true));
    assert_eq!(yolo_status["memory_budget_bytes"], json!(null));
    assert_eq!(yolo_status["effective_workers"], json!(host_cores));

    let out_yolo = root.join("out-yolo");
    let yolo_exported = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_yolo.to_string_lossy(),
        }),
    );
    assert_eq!(yolo_exported["frames"], json!(FRAMES as u64));
    assert_eq!(yolo_exported["yolo"], json!(true));
    assert_eq!(yolo_exported["resource_mode"], json!("yolo"));
    assert_eq!(yolo_exported["queue_uncapped"], json!(true));
    assert_eq!(yolo_exported["queue_depth"], json!(null));
    assert_eq!(yolo_exported["memory_budget_bytes"], json!(null));
    assert_eq!(yolo_exported["workers"], json!(host_cores));
    assert_eq!(files_in(&out_yolo).len(), FRAMES);
    let first = read_farbfeld(&out_yolo.join("frame0001.ff"));
    assert_eq!(
        first.samples,
        fixture_samples(0),
        "YOLO export writes identical lossless samples"
    );
}

// ---------------------------------------------------------------------------
// Adjudicated defect regression tests.
// ---------------------------------------------------------------------------

#[test]
fn standard_raw_farbfeld_import_and_default_raw_export_interoperate() {
    let scratch = Scratch::new("raw-interop");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Hand-craft a standard raw farbfeld file directly from the published
    // specification (16-byte header + raw big-endian RGBA16 payload), with a
    // pixel whose first two bytes (0x789C) match a zlib header so we prove
    // standard raw input is never misclassified.
    let raw_dir = root.join("raw-in");
    fs::create_dir_all(&raw_dir).expect("raw input folder created");
    let w = 4u32;
    let h = 2u32;
    let mut expected_samples = Vec::with_capacity((w * h * 4) as usize);
    for idx in 0..(w * h) {
        expected_samples.push(if idx == 0 { 0x789C } else { 0x1000 + idx as u16 * 0x0500 });
        expected_samples.push(0x2200 + idx as u16 * 0x0300);
        expected_samples.push(0x9900 + idx as u16 * 0x0100);
        expected_samples.push(if idx % 2 == 0 { 0xFFFF } else { 0x8000 });
    }
    let mut raw_bytes = Vec::with_capacity(16 + (w * h * 8) as usize);
    raw_bytes.extend_from_slice(b"farbfeld");
    raw_bytes.extend_from_slice(&w.to_be_bytes());
    raw_bytes.extend_from_slice(&h.to_be_bytes());
    for s in &expected_samples {
        raw_bytes.extend_from_slice(&s.to_be_bytes());
    }
    let raw_file = raw_dir.join("frame0001.ff");
    fs::write(&raw_file, &raw_bytes).expect("hand-crafted raw farbfeld written");

    // 2. Import the standard raw farbfeld file into a movie.
    let imported = root.join("imported.mov");
    let import_ans = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": raw_file.to_string_lossy(),
            "output": imported.to_string_lossy(),
        }),
    );
    assert_eq!(import_ans["frames"], json!(1));
    assert_eq!(import_ans["width"], json!(w));
    assert_eq!(import_ans["height"], json!(h));

    // 3. Re-export with default settings and verify the exported file is
    // byte-for-byte identical standard raw farbfeld (no zlib framing).
    let reexported = root.join("reexported");
    let export_ans = farbfeld(
        &data,
        json!({
            "source": imported.to_string_lossy(),
            "output": reexported.to_string_lossy(),
        }),
    );
    assert_eq!(export_ans["encoding"], json!("raw"));
    assert_eq!(export_ans["compression"], json!(0));
    let out_bytes = fs::read(reexported.join("frame0001.ff")).expect("exported raw file read");
    assert_eq!(
        out_bytes, raw_bytes,
        "default export must write standard raw farbfeld identical to the specification"
    );

    // 4. Explicitly selecting standard gzip (.ff.gz) and zlib (.ff.zz) encoding
    // via CLI wraps the complete standard raw farbfeld file and imports back
    // losslessly into an identical raw re-export.
    let gzip_out = root.join("gzip-out");
    let gzip_ans = farbfeld(
        &data,
        json!({
            "source": imported.to_string_lossy(),
            "output": gzip_out.to_string_lossy(),
            "encoding": "gzip",
            "compression": 6,
        }),
    );
    assert_eq!(gzip_ans["encoding"], json!("gzip"));
    assert_eq!(gzip_ans["compression"], json!(6));
    assert_eq!(gzip_ans["first_file"], json!("frame0001.ff.gz"));
    let gzip_parsed = read_farbfeld_gzip(&gzip_out.join("frame0001.ff.gz"));
    assert_eq!(gzip_parsed.samples, expected_samples);
    let gzip_movie = root.join("gzip-imported.mov");
    let gzip_imp = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": gzip_out.to_string_lossy(),
            "output": gzip_movie.to_string_lossy(),
        }),
    );
    assert_eq!(gzip_imp["frames"], json!(1));

    let zlib_out = root.join("zlib-out");
    let zlib_ans = farbfeld(
        &data,
        json!({
            "source": imported.to_string_lossy(),
            "output": zlib_out.to_string_lossy(),
            "encoding": "zlib",
            "compression": 6,
        }),
    );
    assert_eq!(zlib_ans["encoding"], json!("zlib"));
    assert_eq!(zlib_ans["compression"], json!(6));
    assert_eq!(zlib_ans["first_file"], json!("frame0001.ff.zz"));
    let zlib_parsed = read_farbfeld_zlib(&zlib_out.join("frame0001.ff.zz"));
    assert_eq!(zlib_parsed.samples, expected_samples);
    let zlib_movie = root.join("zlib-imported.mov");
    let zlib_imp = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": zlib_out.to_string_lossy(),
            "output": zlib_movie.to_string_lossy(),
        }),
    );
    assert_eq!(zlib_imp["frames"], json!(1));
}

#[test]
fn unpadded_sequence_filenames_import_in_natural_chronological_order() {
    let scratch = Scratch::new("natural-sort");
    let root = scratch.path();
    let data = scratch.data();

    // Build a 12-frame movie where each frame carries a unique red channel
    // `(frame_index + 1) * 1000`.
    let total_frames = 12usize;
    let pictures: Vec<Picture> = (0..total_frames)
        .map(|index| {
            let red = ((index + 1) * 1000) as u16;
            Picture::with_alpha(
                8,
                4,
                vec![Colour::new(red, 2000, 3000); 8 * 4],
                Some(vec![65_535; 8 * 4]),
            )
            .expect("frame picture built")
        })
        .collect();
    let source = root.join("twelve.mov");
    write_uncompressed_rgba(&source, &pictures);

    // Export with unpadded filenames (`digits = 1`): frame1.ff .. frame12.ff.
    let unpadded = root.join("unpadded");
    let exported = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": unpadded.to_string_lossy(),
            "digits": 1,
        }),
    );
    assert_eq!(exported["frames"], json!(12));
    assert_eq!(exported["first_file"], json!("frame1.ff"));
    assert_eq!(exported["last_file"], json!("frame12.ff"));

    // Import the unpadded folder back into a movie and re-export with 4-digit
    // padding so every frame's chronological slot can be verified directly.
    let imported = root.join("imported.mov");
    let imp = farbfeld(
        &data,
        json!({
            "action": "import",
            "source": unpadded.to_string_lossy(),
            "output": imported.to_string_lossy(),
        }),
    );
    assert_eq!(imp["frames"], json!(12));

    let checked = root.join("checked");
    farbfeld(
        &data,
        json!({
            "source": imported.to_string_lossy(),
            "output": checked.to_string_lossy(),
            "digits": 4,
        }),
    );
    let reds: Vec<u16> = (1..=total_frames)
        .map(|n| read_farbfeld(&checked.join(format!("frame{n:04}.ff"))).samples[0])
        .collect();
    let expected_reds: Vec<u16> = (1..=total_frames).map(|n| (n * 1000) as u16).collect();
    assert_eq!(
        reds, expected_reds,
        "unpadded frames must import in chronological natural order 1..=12, not lexical order"
    );
}

#[test]
fn mixed_size_timeline_is_rejected_without_leaving_partial_output() {
    let scratch = Scratch::new("mixed-timeline");
    let root = scratch.path();
    let data = scratch.data();

    let clip_a = root.join("clip-a.mov");
    let pic_a = Picture::with_alpha(
        8,
        4,
        vec![Colour::new(10_000, 20_000, 30_000); 8 * 4],
        Some(vec![65_535; 8 * 4]),
    )
    .expect("8x4 picture built");
    write_uncompressed_rgba(&clip_a, &[pic_a]);

    let clip_b = root.join("clip-b.mov");
    let pic_b = Picture::with_alpha(
        4,
        2,
        vec![Colour::new(40_000, 50_000, 60_000); 4 * 2],
        Some(vec![65_535; 4 * 2]),
    )
    .expect("4x2 picture built");
    write_uncompressed_rgba(&clip_b, &[pic_b]);

    let timeline = root.join("mixed.xml");
    fs::write(
        &timeline,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <timeline format=\"timeline.interchange\" title=\"Mixed\" frame-rate=\"24/1\">\n\
           <track kind=\"video\" name=\"Picture\" timebase=\"24/1\">\n\
             <clip name=\"Large\" reel=\"REEL_A\" source-in=\"0/1\" source-out=\"1/24\" timeline-in=\"0/1\"/>\n\
             <clip name=\"Small\" reel=\"REEL_B\" source-in=\"0/1\" source-out=\"1/24\" timeline-in=\"1/24\"/>\n\
           </track>\n\
         </timeline>\n",
    )
    .expect("mixed timeline written");

    let output = root.join("mixed-out");
    let error = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "export_timeline",
                "timeline": timeline.to_string_lossy(),
                "sources": {
                    "REEL_A": clip_a.to_string_lossy(),
                    "REEL_B": clip_b.to_string_lossy(),
                },
                "output": output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("4x2") && error.contains("8x4"),
        "refusal must explain differing timeline source dimensions: {error}"
    );
    assert!(
        !output.exists(),
        "mixed-size timeline refusal must not create destination folder or leave frame0001.ff behind"
    );
}

#[test]
fn standard_memory_budget_accounts_for_decoder_cache_on_large_frames() {
    let scratch = Scratch::new("cache-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Create a 1024x1024 movie (8 MiB per decoded RGBA16 frame, 6 frames).
    let w = 1024u32;
    let h = 1024u32;
    let pictures: Vec<Picture> = (0..6u16)
        .map(|f| {
            Picture::with_alpha(
                w,
                h,
                vec![Colour::new(1000 + f * 500, 2000, 3000); (w * h) as usize],
                Some(vec![65_535; (w * h) as usize]),
            )
            .expect("1024x1024 picture built")
        })
        .collect();
    let source = root.join("large.mov");
    write_uncompressed_rgba(&source, &pictures);

    let output = root.join("out-64mb");
    let ans = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "memory_budget_mb": 64,
            "workers": 1,
            "queue_depth": 16,
        }),
    );
    assert_eq!(ans["frames"], json!(6));
    assert_eq!(ans["workers"], json!(1));
    assert_eq!(ans["queue_depth"], json!(3));
    assert_eq!(ans["reader_cache_frames"], json!(2));
    assert!(
        ans["reserved_bytes"].as_u64().unwrap() <= 64 * (1 << 20),
        "reserved bytes including decoder cache must fit within 64 MiB budget: {ans}"
    );
    let first = read_farbfeld(&output.join("frame0001.ff"));
    assert_eq!((first.width, first.height), (w, h));
    assert_eq!(first.samples[0], 1000);
}

#[test]
fn failed_overwrite_import_preserves_existing_destination_intact() {
    let scratch = Scratch::new("overwrite-preserve");
    let root = scratch.path();
    let data = scratch.data();

    let sentinel = b"PRIOR-DESTINATION-MOVIE-SENTINEL-BYTES";
    let dest = root.join("existing.mov");
    fs::write(&dest, sentinel).expect("sentinel destination written");

    // 1. Exact audit repro: 1x1 truncated farbfeld input with overwrite=true.
    let trunc_path = root.join("truncated.ff");
    let mut trunc = Vec::new();
    trunc.extend_from_slice(b"farbfeld");
    trunc.extend_from_slice(&1u32.to_be_bytes());
    trunc.extend_from_slice(&1u32.to_be_bytes());
    trunc.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00]); // 4 of 8 payload bytes
    fs::write(&trunc_path, &trunc).expect("truncated 1x1 farbfeld written");

    let err = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "import",
                "source": trunc_path.to_string_lossy(),
                "output": dest.to_string_lossy(),
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("truncated"), "refusal reports truncation: {err}");
    assert_eq!(
        fs::read(&dest).expect("existing destination must remain on disk"),
        sentinel,
        "failed overwrite import on truncated .ff must preserve existing destination"
    );

    // 2. Mid-import failure: export a valid 2-frame .ff.gz sequence, corrupt
    // frame 2's gzip CRC-32 so header inspection passes but decoding frame 2
    // fails, then import with overwrite=true.
    let src = root.join("two.mov");
    write_uncompressed_rgba(&src, &fixture_pictures()[..2]);
    let seq = root.join("gz-seq");
    farbfeld(
        &data,
        json!({
            "source": src.to_string_lossy(),
            "output": seq.to_string_lossy(),
            "encoding": "gzip",
            "compression": 6,
        }),
    );
    let f2 = seq.join("frame0002.ff.gz");
    let mut f2_bytes = fs::read(&f2).expect("frame 2 read");
    let crc_offset = f2_bytes.len() - 8;
    f2_bytes[crc_offset] ^= 0xFF;
    fs::write(&f2, &f2_bytes).expect("corrupted frame 2 written");

    let err2 = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "import",
                "source": seq.to_string_lossy(),
                "output": dest.to_string_lossy(),
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(err2.contains("CRC-32"), "refusal reports CRC-32 error: {err2}");
    assert_eq!(
        fs::read(&dest).expect("existing destination must remain after mid-import error"),
        sentinel,
        "mid-import overwrite failure must preserve existing destination"
    );
}

#[test]
fn oversized_input_with_trailing_bytes_is_refused_within_ram_budget() {
    let scratch = Scratch::new("oversized-import");
    let root = scratch.path();
    let data = scratch.data();

    // 1x1 raw .ff with 512 KiB of unexpected trailing bytes.
    let bloated_raw = root.join("bloated.ff");
    let mut raw = Vec::with_capacity(24 + 512 * 1024);
    raw.extend_from_slice(b"farbfeld");
    raw.extend_from_slice(&1u32.to_be_bytes());
    raw.extend_from_slice(&1u32.to_be_bytes());
    raw.extend_from_slice(&[0xFF; 8]);
    raw.resize(raw.len() + 512 * 1024, 0xCC);
    fs::write(&bloated_raw, &raw).expect("bloated raw file written");

    let out_raw = root.join("out-raw.mov");
    let err = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "import",
                "source": bloated_raw.to_string_lossy(),
                "output": out_raw.to_string_lossy(),
                "memory_budget_mb": 1,
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("trailing bytes"),
        "refusal reports excessive trailing bytes: {err}"
    );
    assert!(!out_raw.exists(), "refused import must write no movie");

    // 1x1 .ff.gz with 256 KiB of trailing bytes appended after the gzip trailer.
    let tiny_src = root.join("tiny.mov");
    let tiny_pic = Picture::with_alpha(
        1,
        1,
        vec![Colour::new(0xFFFF, 0x8000, 0x0000)],
        Some(vec![0xFFFF]),
    )
    .expect("1x1 picture");
    write_uncompressed_rgba(&tiny_src, &[tiny_pic]);
    let gz_dir = root.join("gz-tiny");
    farbfeld(
        &data,
        json!({
            "source": tiny_src.to_string_lossy(),
            "output": gz_dir.to_string_lossy(),
            "encoding": "gzip",
            "compression": 6,
        }),
    );
    let gz_file = gz_dir.join("frame0001.ff.gz");
    let mut gz_bytes = fs::read(&gz_file).expect("1x1 gzip read");
    gz_bytes.resize(gz_bytes.len() + 256 * 1024, 0xDD);
    fs::write(&gz_file, &gz_bytes).expect("bloated gzip written");

    let out_gz = root.join("out-gz.mov");
    let gz_err = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "import",
                "source": gz_file.to_string_lossy(),
                "output": out_gz.to_string_lossy(),
                "memory_budget_mb": 1,
            })
            .to_string(),
        ],
    );
    assert!(
        gz_err.contains("exceeding") || gz_err.contains("trailing"),
        "refusal reports oversized compressed input: {gz_err}"
    );
    assert!(!out_gz.exists(), "refused gzip import must write no movie");
}

#[test]
fn unbounded_digits_request_is_refused_before_allocating_filename() {
    let scratch = Scratch::new("huge-digits");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out_bad = root.join("bad-out");

    let err_export = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_bad.to_string_lossy(),
                "digits": u32::MAX,
            })
            .to_string(),
        ],
    );
    assert!(
        err_export.contains("255-byte"),
        "huge digits export refusal explains 255-byte limit: {err_export}"
    );
    assert!(!out_bad.exists(), "refused huge-digits export writes nothing");

    let err_status = cli_fails(
        &data,
        &[
            "--farbfeld-sequence",
            &json!({
                "action": "status",
                "digits": u32::MAX,
            })
            .to_string(),
        ],
    );
    assert!(
        err_status.contains("255-byte"),
        "huge digits status refusal explains 255-byte limit: {err_status}"
    );

    // Ordinary export still succeeds afterward.
    let out_ok = root.join("ok-out");
    let ok = farbfeld(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_ok.to_string_lossy(),
        }),
    );
    assert_eq!(ok["frames"], json!(FRAMES as u64));
}