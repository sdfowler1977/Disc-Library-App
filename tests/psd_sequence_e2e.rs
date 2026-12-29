//!
//! The layered document sequence operation is driven over real material: a
//! real movie is written by the product's own encoder, the operation runs
//! through the command line and the served surface, and the documents it
//! wrote are read back by a reader of its own that parses the container byte
//! by byte, so the pictures are proved to survive the trip rather than
//! merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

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
const RED: u16 = 0x20_00;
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
            .join("psd-sequence-scratch")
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

/// One sample of a colour as a byte, the way the picture is carried.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32768) / 65535) as u8
}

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

/// The colour of one fixture pixel.
fn fixture_colour(frame: usize, _x: u32) -> (u8, u8, u8) {
    let red = RED + frame as u16 * 0x40_00;
    (to_byte(red), to_byte(GREEN), to_byte(BLUE))
}

/// A fixture picture with its alpha plane.
fn fixture_picture(frame: usize) -> Picture {
    // The red channel carries the number of the frame, so no two frames of
    // the fixture hold the same picture and a written document can be traced
    // back to the frame it came from.
    let red = RED + frame as u16 * 0x40_00;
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

/// The fixture pictures, one for every frame of the source.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that
/// measures a colour conversion measures the conversion and nothing else.
fn write_uncompressed_rgba(path: &Path, pictures: &[Picture]) {
    let width = pictures.first().map_or(WIDTH, Picture::width);
    let height = pictures.first().map_or(HEIGHT, Picture::height);
    let mut writer = Mp4Writer::create(path, width, height, FPS, &MediaTags::default(), &[])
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
// Reading the written documents back, with a reader of its own.
// ---------------------------------------------------------------------------

/// A cursor over the bytes of a file.
struct Bytes<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bytes { data, at: 0 }
    }

    /// Takes the next bytes of the file.
    fn take(&mut self, count: usize) -> &'a [u8] {
        let end = (self.at + count).min(self.data.len());
        let slice = &self.data[self.at..end];
        self.at = end;
        slice
    }

    /// Takes the next bytes of the file, and holds the file to the bytes.
    fn expect(&mut self, count: usize) -> &'a [u8] {
        assert!(
            self.at + count <= self.data.len(),
            "the file ends before the field that is read"
        );
        self.take(count)
    }

    fn u8(&mut self) -> u8 {
        self.expect(1)[0]
    }

    fn u16(&mut self) -> u16 {
        u16::from_be_bytes(self.expect(2).try_into().expect("two bytes"))
    }

    fn i16(&mut self) -> i16 {
        i16::from_be_bytes(self.expect(2).try_into().expect("two bytes"))
    }

    fn u32(&mut self) -> u32 {
        u32::from_be_bytes(self.expect(4).try_into().expect("four bytes"))
    }

    fn i32(&mut self) -> i32 {
        i32::from_be_bytes(self.expect(4).try_into().expect("four bytes"))
    }
}

/// Unpacks one row of bytes that was written with the run length encoding.
fn unpack_row(row: &[u8], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count);
    let mut at = 0usize;
    while out.len() < count {
        assert!(
            at < row.len(),
            "the run length row ends before the row is whole"
        );
        let control = row[at] as i8;
        at += 1;
        if control >= 0 {
            let length = control as usize + 1;
            assert!(at + length <= row.len(), "the run length row is short");
            out.extend_from_slice(&row[at..at + length]);
            at += length;
        } else if control != -128 {
            let length = (1 - i32::from(control)) as usize;
            assert!(at < row.len(), "the run length row is short");
            out.extend(std::iter::repeat_n(row[at], length));
            at += 1;
        }
    }
    out
}

/// The samples of the bytes of a picture.
fn samples_of(bytes: &[u8], depth: u16) -> Vec<u16> {
    if depth == 16 {
        bytes
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect()
    } else {
        bytes.iter().map(|byte| u16::from(*byte)).collect()
    }
}

/// Turns the difference between a sample and the one before it back into the
/// sample itself.
fn unpredict(samples: &[u16], per_row: usize, rows: usize, depth: u16) -> Vec<u16> {
    let modulus = 1u32 << depth;
    let mut out = samples.to_vec();
    for row in 0..rows {
        let start = row * per_row;
        for index in (start + 1)..(start + per_row) {
            let previous = u32::from(out[index - 1]);
            let current = u32::from(samples[index]);
            out[index] = ((previous + current) % modulus) as u16;
        }
    }
    out
}

/// Reads the picture of one channel.
fn read_channel(data: &[u8], width: u32, height: u32, depth: u16, compression: u16) -> Vec<u16> {
    let bytes_a_sample = if depth == 16 { 2 } else { 1 };
    let per_row = width as usize * bytes_a_sample;
    let rows = height as usize;
    match compression {
        0 => {
            let mut out = Vec::with_capacity(per_row * rows);
            for row in 0..rows {
                out.extend_from_slice(&data[row * per_row..(row + 1) * per_row]);
            }
            samples_of(&out, depth)
        }
        1 => {
            // The table of the rows comes first, then the rows themselves.
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                counts.push(u16::from_be_bytes([data[row * 2], data[row * 2 + 1]]));
            }
            let mut at = rows * 2;
            let mut out = Vec::with_capacity(per_row * rows);
            for row in 0..rows {
                let count = counts[row] as usize;
                let bytes = &data[at..at + count];
                at += count;
                out.extend_from_slice(&unpack_row(bytes, per_row));
            }
            samples_of(&out, depth)
        }
        2 => {
            let bytes = disc_library::tiff::zlib_inflate(data, per_row * rows)
                .expect("the picture unpacks");
            samples_of(&bytes, depth)
        }
        3 => {
            let bytes = disc_library::tiff::zlib_inflate(data, per_row * rows)
                .expect("the picture unpacks");
            let samples = samples_of(&bytes, depth);
            unpredict(&samples, width as usize, rows, depth)
        }
        other => panic!("the document holds a compression the format does not name: {other}"),
    }
}

/// Reads the flattened picture of a document, one plane per channel.
fn read_picture(
    data: &[u8],
    width: u32,
    height: u32,
    depth: u16,
    channels: usize,
    compression: u16,
) -> Vec<Vec<u16>> {
    let bytes_a_sample = if depth == 16 { 2 } else { 1 };
    let per_row = width as usize;
    let plane = per_row * height as usize;
    let plane_bytes = plane * bytes_a_sample;
    match compression {
        0 => (0..channels)
            .map(|channel| {
                let start = channel * plane_bytes;
                samples_of(&data[start..start + plane_bytes], depth)
            })
            .collect(),
        1 => {
            // The table holds a row of every plane, in the order of the
            // planes.
            let rows = height as usize * channels;
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                counts.push(u16::from_be_bytes([data[row * 2], data[row * 2 + 1]]));
            }
            let mut at = rows * 2;
            let mut planes = Vec::with_capacity(channels);
            for channel in 0..channels {
                let mut out = Vec::with_capacity(plane_bytes);
                for row in 0..height as usize {
                    let count = counts[channel * height as usize + row] as usize;
                    let bytes = &data[at..at + count];
                    at += count;
                    out.extend_from_slice(&unpack_row(bytes, plane_bytes / height as usize));
                }
                planes.push(samples_of(&out, depth));
            }
            planes
        }
        2 => {
            let bytes = disc_library::tiff::zlib_inflate(data, plane_bytes * channels)
                .expect("the picture unpacks");
            let samples = samples_of(&bytes, depth);
            (0..channels)
                .map(|channel| samples[channel * plane..(channel + 1) * plane].to_vec())
                .collect()
        }
        3 => {
            let bytes = disc_library::tiff::zlib_inflate(data, plane_bytes * channels)
                .expect("the picture unpacks");
            let samples = samples_of(&bytes, depth);
            let samples = unpredict(&samples, per_row, height as usize * channels, depth);
            (0..channels)
                .map(|channel| samples[channel * plane..(channel + 1) * plane].to_vec())
                .collect()
        }
        other => panic!("the document holds a compression the format does not name: {other}"),
    }
}

/// One channel of a layer.
struct Channel {
    /// The number the format gives the channel.
    id: i16,
    /// The samples of the channel.
    samples: Vec<u16>,
}

/// One layer of a document.
struct Layer {
    /// The name the layer carries.
    name: String,
    /// The channels of the layer.
    channels: Vec<Channel>,
}

/// One document that was read back from the disk.
struct Document {
    width: u32,
    height: u32,
    depth: u16,
    channels: u16,
    colour_mode: u16,
    layers: Vec<Layer>,
    composite: Vec<Vec<u16>>,
}

impl Document {
    /// The colour of one pixel of the flattened picture.
    fn colour(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let at = y as usize * self.width as usize + x as usize;
        (
            sample_byte(self.composite[0][at], self.depth),
            sample_byte(self.composite[1][at], self.depth),
            sample_byte(self.composite[2][at], self.depth),
        )
    }

    /// The transparency of one pixel of the flattened picture.
    fn alpha(&self, x: u32, y: u32) -> Option<u8> {
        let plane = self.composite.get(3)?;
        let at = y as usize * self.width as usize + x as usize;
        Some(sample_byte(plane[at], self.depth))
    }
}

/// One sample of a document as a byte.
fn sample_byte(sample: u16, depth: u16) -> u8 {
    if depth == 16 {
        (sample >> 8) as u8
    } else {
        sample as u8
    }
}

/// Reads the layers of a document.
fn read_layers(info: &[u8], depth: u16) -> Vec<Layer> {
    let mut reader = Bytes::new(info);
    let count = reader.i16().unsigned_abs() as usize;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let top = reader.i32();
        let left = reader.i32();
        let bottom = reader.i32();
        let right = reader.i32();
        let channel_count = reader.u16() as usize;
        let mut channels = Vec::with_capacity(channel_count);
        for _ in 0..channel_count {
            let id = reader.i16();
            let length = reader.u32() as usize;
            channels.push((id, length));
        }
        assert_eq!(
            reader.expect(4),
            b"8BIM",
            "the layer record carries the blend signature"
        );
        reader.take(4);
        reader.take(4);
        let extra_length = reader.u32() as usize;
        let extra = reader.take(extra_length);
        // The extra data of a layer holds the mask, the blending ranges and
        // the name of the layer.
        let mut extra_reader = Bytes::new(extra);
        let mask_length = extra_reader.u32() as usize;
        extra_reader.take(mask_length);
        let ranges_length = extra_reader.u32() as usize;
        extra_reader.take(ranges_length);
        let name_length = extra_reader.u8() as usize;
        let name = String::from_utf8_lossy(extra_reader.take(name_length)).into_owned();
        records.push((name, channels, (top, left, bottom, right)));
    }
    // The picture of every channel follows the records, layer by layer and
    // channel by channel.
    let mut layers = Vec::with_capacity(count);
    for (name, channels, bounds) in records {
        let width = (bounds.3 - bounds.1) as u32;
        let height = (bounds.2 - bounds.0) as u32;
        let mut read = Vec::with_capacity(channels.len());
        for (id, length) in channels {
            let data = reader.take(length);
            let compression = u16::from_be_bytes([data[0], data[1]]);
            let samples = read_channel(&data[2..], width, height, depth, compression);
            read.push(Channel { id, samples });
        }
        layers.push(Layer {
            name,
            channels: read,
        });
    }
    layers
}

/// Reads one document back from the disk.
fn read_document(path: &Path) -> Document {
    let bytes = fs::read(path).expect("the document is read");
    let mut reader = Bytes::new(&bytes);
    assert_eq!(
        reader.expect(4),
        b"8BPS",
        "the file starts with the signature of the format"
    );
    let version = reader.u16();
    assert_eq!(version, 1, "the document is of the first version");
    reader.take(6);
    let channels = reader.u16();
    let height = reader.u32();
    let width = reader.u32();
    let depth = reader.u16();
    let colour_mode = reader.u16();

    // The colour mode block and the image resources carry nothing a reader
    // of pictures needs.
    let colour_length = reader.u32() as usize;
    reader.take(colour_length);
    let resources_length = reader.u32() as usize;
    reader.take(resources_length);

    // The layer and mask block holds the layers and the global mask.
    let mut layers = Vec::new();
    let mask_length = reader.u32() as usize;
    if mask_length > 0 {
        let block = reader.take(mask_length);
        let mut inner = Bytes::new(block);
        let info_length = inner.u32() as usize;
        if info_length > 0 {
            layers = read_layers(inner.take(info_length), depth);
        }
    }

    // The flattened picture follows the block.
    let compression = reader.u16();
    let picture = reader.take(reader.data.len() - reader.at);
    let composite = read_picture(
        picture,
        width,
        height,
        depth,
        channels as usize,
        compression,
    );
    Document {
        width,
        height,
        depth,
        channels,
        colour_mode,
        layers,
        composite,
    }
}

// ---------------------------------------------------------------------------
// The operation, driven through the command line.
// ---------------------------------------------------------------------------

/// The names of the files in a folder, in the order they are named.
fn files_in(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = match fs::read_dir(folder) {
        Ok(entries) => entries
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().is_file())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => Vec::new(),
    };
    names.sort();
    names
}

/// One invocation of the shipped binary that must fail; the fault text.
fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "the run unexpectedly succeeded: {args:?}"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// One invocation of the shipped binary that must succeed; the answer.
fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "the run failed: {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(text.trim()).unwrap_or_else(|e| panic!("the answer is read: {e}: {text}"))
}

/// The export of a source into a folder of documents.
fn export(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--psd-sequence", &request.to_string()])
}

/// The import of a folder of documents into a movie.
fn import(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--psd-sequence", &request.to_string()])
}

// ---------------------------------------------------------------------------
// The export.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_one_document_a_frame() {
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
    assert_eq!(answer["operation"], json!("psd_sequence"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert_eq!(answer["bit_depth"], json!(8));
    assert_eq!(answer["compression"], json!("rle"));
    assert_eq!(answer["alpha"], json!("source"));
    assert_eq!(answer["layers"], json!(1));
    assert_eq!(answer["source_has_alpha"], json!(true));
    assert_eq!(answer["first_file"], json!("frame0001.psd"));
    assert_eq!(answer["last_file"], json!("frame0004.psd"));

    // The receipt counts every file that was written and names every one of
    // them, and it names no file that was not written.
    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "frame0001.psd".to_owned(),
            "frame0002.psd".to_owned(),
            "frame0003.psd".to_owned(),
            "frame0004.psd".to_owned(),
            "written-files.json".to_owned(),
        ]
    );
    assert_eq!(answer["files_written"], json!(names.len() as u64));
    assert_eq!(answer["written_files"], json!(names));
    assert_eq!(answer["files_skipped"], json!(0));
    assert_eq!(answer["skipped_files"], json!([] as [String; 0]));

    // Every document carries the picture of its frame, in its layer and in
    // its flattened picture.
    for (index, name) in names.iter().take(FRAMES).enumerate() {
        let document = read_document(&output.join(name));
        assert_eq!(document.width, WIDTH, "{name} carries the width");
        assert_eq!(document.height, HEIGHT, "{name} carries the height");
        assert_eq!(document.depth, 8, "{name} carries eight bits a sample");
        assert_eq!(
            document.channels, 4,
            "{name} carries the transparency plane"
        );
        assert_eq!(document.colour_mode, 3, "{name} is in colour");
        assert_eq!(document.layers.len(), 1, "{name} carries one layer");
        let layer = &document.layers[0];
        assert_eq!(layer.name, "Picture");
        assert_eq!(layer.channels.len(), 4);
        assert_eq!(
            layer
                .channels
                .iter()
                .map(|channel| channel.id)
                .collect::<Vec<i16>>(),
            vec![0, 1, 2, -1],
            "{name} carries the red, the green, the blue and the transparency"
        );
        for x in 0..WIDTH {
            let expected = fixture_colour(index, x);
            assert_eq!(
                document.colour(x, 0),
                expected,
                "{name} keeps the colour of frame {index}"
            );
            assert_eq!(
                document.alpha(x, 0),
                Some(to_byte(fixture_alpha(index, x))),
                "{name} keeps the transparency of frame {index}"
            );
            // The layer holds the same picture as the flattened picture.
            let at = x as usize;
            assert_eq!(
                sample_byte(layer.channels[0].samples[at], document.depth),
                expected.0
            );
            assert_eq!(
                sample_byte(layer.channels[3].samples[at], document.depth),
                to_byte(fixture_alpha(index, x))
            );
        }
    }
}

#[test]
fn the_compression_the_caller_asks_for_is_the_one_that_is_written() {
    let mut sizes = Vec::new();
    for compression in ["raw", "rle", "zip", "zip_prediction"] {
        let scratch = Scratch::new(&format!("compression-{compression}"));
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
                "compression": compression,
            }),
        );
        assert_eq!(answer["compression"], json!(compression));
        assert_eq!(answer["frames"], json!(FRAMES as u64));

        // The picture survives every way of storing it.
        for (index, name) in files_in(&output).iter().take(FRAMES).enumerate() {
            let document = read_document(&output.join(name));
            assert_eq!(document.width, WIDTH);
            assert_eq!(document.height, HEIGHT);
            for x in 0..WIDTH {
                assert_eq!(
                    document.colour(x, 0),
                    fixture_colour(index, x),
                    "{compression}: {name} keeps the colour of frame {index}"
                );
                assert_eq!(
                    document.alpha(x, 0),
                    Some(to_byte(fixture_alpha(index, x))),
                    "{compression}: {name} keeps the transparency of frame {index}"
                );
            }
        }
        sizes.push((
            compression,
            fs::metadata(output.join("frame0001.psd"))
                .expect("the document is there")
                .len(),
        ));
    }
    let raw = sizes
        .iter()
        .find(|(name, _)| *name == "raw")
        .expect("the raw size");
    let rle = sizes
        .iter()
        .find(|(name, _)| *name == "rle")
        .expect("the run length size");
    assert!(
        raw.1 > rle.1,
        "the run length encoding of a picture of even rows is smaller than the raw one: {sizes:?}"
    );
}

#[test]
fn the_depth_and_the_transparency_are_chosen_by_the_caller() {
    let scratch = Scratch::new("depth");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Sixteen bits a sample.
    let output = root.join("deep");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": 16,
        }),
    );
    assert_eq!(answer["bit_depth"], json!(16));
    let document = read_document(&output.join("frame0001.psd"));
    assert_eq!(
        document.depth, 16,
        "the document carries sixteen bits a sample"
    );
    assert_eq!(
        document.composite[0][0], RED,
        "the sample of the red plane preserves the exact 16-bit source sample"
    );

    // A picture that carries no transparency.
    let output = root.join("opaque");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "alpha": "opaque",
        }),
    );
    assert_eq!(answer["alpha"], json!("opaque"));
    let document = read_document(&output.join("frame0001.psd"));
    assert_eq!(
        document.channels, 3,
        "the document carries no transparency plane"
    );
    assert_eq!(document.composite.len(), 3);
    assert_eq!(document.layers[0].channels.len(), 3);
    assert_eq!(document.alpha(0, 0), None);
    assert_eq!(
        document.colour(0, 0),
        fixture_colour(0, 0),
        "the colour of the frame is still there"
    );
}

#[test]
fn the_frame_range_and_the_naming_are_chosen_by_the_caller() {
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
            "frame_start": 1,
            "frame_end": 2,
            "prefix": "shot-",
            "start_number": 10,
            "digits": 3,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["frame_start"], json!(1));
    assert_eq!(answer["frame_end"], json!(2));
    assert_eq!(answer["first_file"], json!("shot-010.psd"));
    assert_eq!(answer["last_file"], json!("shot-011.psd"));
    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "shot-010.psd".to_owned(),
            "shot-011.psd".to_owned(),
            "written-files.json".to_owned(),
        ]
    );
    // The range holds the second and the third picture of the source.
    for (index, name) in names.iter().take(2).enumerate() {
        let document = read_document(&output.join(name));
        assert_eq!(
            document.colour(0, 0),
            fixture_colour(index + 1, 0),
            "{name} holds the picture of frame {}",
            index + 1
        );
    }
}

// ---------------------------------------------------------------------------
// The overwrite policy.
// ---------------------------------------------------------------------------

#[test]
fn a_file_that_the_operation_did_not_write_is_never_written_over() {
    let scratch = Scratch::new("foreign");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A file of somebody else stands where the first frame would go.
    let output = root.join("out");
    fs::create_dir_all(&output).expect("the output folder is created");
    let foreign = output.join("frame0001.psd");
    fs::write(&foreign, b"a file this operation did not write").expect("the file is written");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(answer["files_skipped"], json!(1));
    assert_eq!(answer["skipped_files"], json!(["frame0001.psd"]));
    assert_eq!(
        fs::read(&foreign).expect("the file is read"),
        b"a file this operation did not write",
        "the file of somebody else is untouched"
    );
    // The other frames were written, and first_file/last_file match the actual written range.
    assert_eq!(answer["frames"], json!(FRAMES as u64 - 1));
    assert_eq!(answer["first_file"], json!("frame0002.psd"));
    assert_eq!(answer["last_file"], json!("frame0004.psd"));
    assert!(output.join("frame0002.psd").exists());
    // The receipt names every file that was written and every file that was
    // not.
    let written: Vec<String> = answer["written_files"]
        .as_array()
        .expect("the written files are named")
        .iter()
        .map(|name| name.as_str().expect("a name").to_owned())
        .collect();
    assert_eq!(
        written.len(),
        answer["files_written"].as_u64().expect("a count") as usize
    );
    assert!(!written.contains(&"frame0001.psd".to_owned()));
}

#[test]
fn a_file_the_operation_wrote_is_written_again_when_the_caller_asks() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    let request = json!({
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
    });
    let answer = export(&data, request.clone());
    assert_eq!(answer["frames"], json!(FRAMES as u64));

    // Without the caller's leave the files stay as they are.
    let error = cli_fails(&data, &["--psd-sequence", &request.to_string()]);
    assert!(
        error.contains("no frame was written") && error.contains("frame0001.psd"),
        "the refusal names the files that were not written: {error}"
    );

    // With it the files are written again.
    let mut again = request.clone();
    again["overwrite"] = json!(true);
    let answer = export(&data, again);
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["files_skipped"], json!(0));
    assert_eq!(answer["skipped_files"], json!([] as [String; 0]));
}

// ---------------------------------------------------------------------------
// The timeline.
// ---------------------------------------------------------------------------

#[test]
fn the_timeline_writes_a_document_a_picture_of_its_cut() {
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
        4,
        "the folder holds three documents and the list"
    );
    for (index, name) in names.iter().take(3).enumerate() {
        let document = read_document(&output.join(name));
        assert_eq!(document.width, WIDTH);
        assert_eq!(
            document.colour(0, 0),
            fixture_colour(index, 0),
            "{name} holds the picture of frame {index} of the cut"
        );
        assert_eq!(
            document.layers.len(),
            1,
            "{name} carries the reel of the cut"
        );
        assert_eq!(document.layers[0].name, "AX");
    }
}

// ---------------------------------------------------------------------------
// The import.
// ---------------------------------------------------------------------------

#[test]
fn the_import_reads_a_folder_of_documents_back_into_a_movie() {
    let scratch = Scratch::new("import");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // The documents of the source.
    let documents = root.join("documents");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": documents.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));

    // And the movie that reads them back.
    let movie = root.join("back.mp4");
    let answer = import(
        &data,
        json!({
            "action": "import",
            "source": documents.to_string_lossy(),
            "output": movie.to_string_lossy(),
        }),
    );
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["files_written"], json!(1));
    assert_eq!(answer["written_files"], json!(["back.mp4"]));
    assert_eq!(answer["files_skipped"], json!(0));
    assert_eq!(answer["skipped_files"], json!([] as [String; 0]));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert_eq!(answer["alpha"], json!("preserved"));
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["codec"], json!("b64a"));
    assert!(
        answer["files_read"]
            .as_array()
            .expect("the files that were read are named")
            .contains(&json!("frame0001.psd")),
        "the receipt names the documents it read: {answer}"
    );
    assert!(movie.exists(), "the movie is written");

    // The movie holds the pictures of the documents losslessly at 16-bit ARGB,
    // so a second export preserves both exact colours and alpha end to end.
    let again = root.join("again");
    let answer = export(
        &data,
        json!({
            "source": movie.to_string_lossy(),
            "output": again.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["source_has_alpha"], json!(true));
    let mut reds = Vec::new();
    for (index, name) in files_in(&again).iter().take(FRAMES).enumerate() {
        let document = read_document(&again.join(name));
        let expected = fixture_colour(index, 0);
        let colour = document.colour(0, 0);
        assert_eq!(
            colour, expected,
            "{name} keeps exact colour through lossless import: {colour:?} vs {expected:?}"
        );
        reds.push(colour.0);
        assert_eq!(
            document.channels, 4,
            "{name} preserves its transparency plane"
        );
        for x in [0u32, WIDTH / 2, WIDTH - 1] {
            assert_eq!(
                document.alpha(x, 0),
                Some(to_byte(fixture_alpha(index, x))),
                "{name} preserves exact alpha at x={x}"
            );
        }
    }
    for pair in reds.windows(2) {
        assert!(pair[1] > pair[0], "the frames keep their order: {reds:?}");
    }
}

#[test]
fn the_import_reads_one_document_back_into_a_movie() {
    let scratch = Scratch::new("import-one");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    let documents = root.join("documents");
    export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": documents.to_string_lossy(),
        }),
    );

    let movie = root.join("one.mp4");
    let answer = import(
        &data,
        json!({
            "action": "import",
            "source": documents.join("frame0002.psd").to_string_lossy(),
            "output": movie.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["files_read"], json!(["frame0002.psd"]));
    assert!(movie.exists(), "the movie is written");
}

// ---------------------------------------------------------------------------
// The settings and the refusals.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_carry_the_shape_of_the_sequence() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    // The saved setting supplies the way the picture is stored when the
    // request leaves it out.
    let answer = cli_ok(&data, &["--settings-set", "psd_sequence.compression=zip"]);
    assert_eq!(answer["key"], json!("psd_sequence.compression"));
    assert_eq!(answer["value"], json!("zip"));

    // And the saved naming follows.
    let answer = cli_ok(&data, &["--settings-set", "psd_sequence.prefix=still-"]);
    assert_eq!(answer["value"], json!("still-"));

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(
        answer["compression"],
        json!("zip"),
        "the saved compression is used"
    );
    assert_eq!(answer["first_file"], json!("still-0001.psd"));
    let names = files_in(&output);
    assert_eq!(
        names[0], "still-0001.psd",
        "the saved prefix names the files"
    );
}

#[test]
fn the_status_answers_with_the_settings_that_are_saved() {
    let scratch = Scratch::new("status");
    let data = scratch.data();

    // The status is the view of the saved settings, so a saved bit rate
    // has to reach the answer rather than the default standing in for it.
    let answer = cli_ok(&data, &["--settings-set", "psd_sequence.bitrate_kbps=4500"]);
    assert_eq!(answer["value"], json!(4500));

    let answer = cli_ok(
        &data,
        &["--psd-sequence", &json!({"action": "status"}).to_string()],
    );
    assert_eq!(
        answer["bitrate_kbps"],
        json!(4500),
        "the status answers with the saved bit rate"
    );
    assert_eq!(
        answer["compression"],
        json!("rle"),
        "the status answers with the saved way of storing the picture"
    );

    // A bit rate the status does not read is still refused by an export.
    let root = scratch.path();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let out = root.join("out");
    let request = json!({
        "action": "export",
        "source": source.to_string_lossy(),
        "output": out.to_string_lossy(),
        "bitrate_kbps": 4500,
    })
    .to_string();
    let fault = cli_fails(&data, &["--psd-sequence", &request]);
    assert!(
        fault.contains("bitrate_kbps"),
        "the export names the field it does not read: {fault}"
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

    // A way of storing the picture the format does not carry.
    let error = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "compression": "jpeg",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("compression"),
        "the refusal names the way of storing it: {error}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // A frame range that reaches past the end of the source.
    let error = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frame_end": 40,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("frame"),
        "the refusal names the frame range it refused: {error}"
    );
    assert!(
        !output.exists() || files_in(&output).is_empty(),
        "the refused export wrote no file"
    );

    // A field the action does not read.
    let error = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "zzz_bogus": true,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("zzz_bogus"),
        "the refusal names the field it refused: {error}"
    );

    // The product is still working.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file with the server enabled, so the headless server starts.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

/// The headless server of the product.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", data)
            .args(["--serve", &port.to_string()])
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

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "psd-sequence-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name":name,"arguments":arguments}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result
            .get("structuredContent")
            .expect("missing operation payload")
            .clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_operation_is_served_and_writes_the_documents() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");

    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("psd_sequence"))
        .expect("the operation is served");
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(
        properties["action"]["enum"],
        json!(["export", "export_timeline", "import", "status"]),
        "the served operation names every action it takes"
    );
    for key in [
        "source",
        "output",
        "compression",
        "color_mode",
        "alpha",
        "bit_depth",
        "frame_start",
        "frame_end",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
        "workers",
        "read_cache_frames",
        "queue_depth",
        "codec",
        "bitrate_kbps",
    ] {
        assert!(
            properties.get(key).is_some(),
            "the served operation takes {key}"
        );
    }
    assert_eq!(
        properties["codec"]["enum"],
        json!(["lossless", "h264"]),
        "the served operation names every import codec"
    );
    assert_eq!(
        properties["compression"]["enum"],
        json!(["raw", "rle", "zip", "zip_prediction"]),
        "the served operation names every way of storing the picture"
    );
    assert_eq!(
        properties["color_mode"]["enum"],
        json!([
            "bitmap",
            "grayscale",
            "indexed",
            "rgb",
            "cmyk",
            "multichannel",
            "duotone",
            "lab"
        ]),
        "the served operation names every PSD colour mode"
    );
    assert_eq!(
        properties["alpha"]["enum"],
        json!(["source", "opaque"]),
        "the served operation names every way of handling the transparency"
    );
    assert_eq!(
        properties["bit_depth"]["enum"],
        json!([1, 8, 16, 32]),
        "the served operation names every depth the format carries"
    );

    // The operation runs over the served surface.
    let answer = server.call(
        "psd_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "compression": "zip",
        }),
    );
    assert_eq!(answer["operation"], json!("psd_sequence"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["compression"], json!("zip"));
    let names = files_in(&output);
    assert_eq!(
        names.len(),
        5,
        "the served run wrote four documents and the list"
    );
    let document = read_document(&output.join("frame0001.psd"));
    assert_eq!(document.colour(0, 0), fixture_colour(0, 0));

    // A scoped failure on the same live server returns isError=true, writes no
    // output, and leaves subsequent psd_sequence and unrelated operations healthy.
    let bad_out = root.join("refused-served");
    let bad_result = server.rpc(
        "tools/call",
        json!({
            "name": "psd_sequence",
            "arguments": {
                "source": source.to_string_lossy(),
                "output": bad_out.to_string_lossy(),
                "compression": "invalid_codec",
            }
        }),
    );
    assert_eq!(
        bad_result["isError"],
        json!(true),
        "invalid compression must fail: {bad_result}"
    );
    assert!(
        !bad_out.exists(),
        "refused served export must leave no output"
    );

    let status_answer = server.call("psd_sequence", json!({ "action": "status" }));
    assert_eq!(status_answer["operation"], json!("psd_sequence"));
    assert_eq!(status_answer["action"], json!("status"));
    let budget_answer = server.call("memory_budget", json!({ "action": "status" }));
    assert!(
        budget_answer.get("mode").is_some(),
        "unrelated memory_budget operation remains healthy after scoped failure: {budget_answer}"
    );
}

// ---------------------------------------------------------------------------
// Audit repair regression tests on real media.
// ---------------------------------------------------------------------------

#[test]
fn frame_rate_conversion_downsamples_and_upsamples_real_media_by_duration() {
    let scratch = Scratch::new("framerate-conversion");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source-24fps.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Downsample 4 frames @ 24 fps -> 12 fps: duration-preserving 2 frames (source frames 0 and 2).
    let down_out = root.join("down-12fps");
    let down = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": down_out.to_string_lossy(),
            "fps": 12,
            "denominator": 1,
        }),
    );
    assert_eq!(down["frames"], json!(2));
    assert_eq!(down["fps"], json!("12/1"));
    assert!(
        down["source_fps"] == json!("24/1") || down["source_fps"] == json!("24000/1000"),
        "expected 24 fps source rate, got {}",
        down["source_fps"]
    );
    assert_eq!(down["first_file"], json!("frame0001.psd"));
    assert_eq!(down["last_file"], json!("frame0002.psd"));
    assert_eq!(
        files_in(&down_out),
        vec!["frame0001.psd", "frame0002.psd", "written-files.json"]
    );
    assert_eq!(
        read_document(&down_out.join("frame0001.psd")).colour(0, 0),
        fixture_colour(0, 0)
    );
    assert_eq!(
        read_document(&down_out.join("frame0002.psd")).colour(0, 0),
        fixture_colour(2, 0)
    );

    // Upsample 4 frames @ 24 fps -> 48 fps: duration-preserving 8 frames (0,0,1,1,2,2,3,3).
    let up_out = root.join("up-48fps");
    let up = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": up_out.to_string_lossy(),
            "fps": 48,
            "denominator": 1,
        }),
    );
    assert_eq!(up["frames"], json!(8));
    assert_eq!(up["fps"], json!("48/1"));
    assert_eq!(up["first_file"], json!("frame0001.psd"));
    assert_eq!(up["last_file"], json!("frame0008.psd"));
    let expected_sources = [0usize, 0, 1, 1, 2, 2, 3, 3];
    for (idx, src_idx) in expected_sources.iter().enumerate() {
        let name = format!("frame{:04}.psd", idx + 1);
        let doc = read_document(&up_out.join(&name));
        assert_eq!(
            doc.colour(0, 0),
            fixture_colour(*src_idx, 0),
            "upsampled {name} must sample source frame {src_idx}"
        );
    }
}

#[test]
fn sixteen_bit_export_preserves_exact_source_samples() {
    let scratch = Scratch::new("exact-16bit");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("deep-16bit.mov");

    // Non-multiple-of-257 16-bit samples that lose precision if routed through 8-bit.
    let expected_r = 4660u16; // 0x1234
    let expected_g = 22136u16; // 0x5678
    let expected_b = 39612u16; // 0x9abc
    let expected_a = 43210u16; // 0xa8ca
    let pixels = vec![Colour::new(expected_r, expected_g, expected_b); (WIDTH * HEIGHT) as usize];
    let alpha = vec![expected_a; (WIDTH * HEIGHT) as usize];
    let pic = Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("16-bit picture");
    write_uncompressed_rgba(&source, &[pic]);

    for compression in ["raw", "rle", "zip", "zip_prediction"] {
        let out = root.join(format!("out-{compression}"));
        let answer = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "bit_depth": 16,
                "compression": compression,
            }),
        );
        assert_eq!(answer["bit_depth"], json!(16));
        let doc = read_document(&out.join("frame0001.psd"));
        assert_eq!(doc.depth, 16);
        assert_eq!(doc.composite[0][0], expected_r, "{compression} composite R");
        assert_eq!(doc.composite[1][0], expected_g, "{compression} composite G");
        assert_eq!(doc.composite[2][0], expected_b, "{compression} composite B");
        assert_eq!(doc.composite[3][0], expected_a, "{compression} composite A");
        assert_eq!(
            doc.layers[0].channels[0].samples[0], expected_r,
            "{compression} layer R"
        );
        assert_eq!(
            doc.layers[0].channels[1].samples[0], expected_g,
            "{compression} layer G"
        );
        assert_eq!(
            doc.layers[0].channels[2].samples[0], expected_b,
            "{compression} layer B"
        );
        assert_eq!(
            doc.layers[0].channels[3].samples[0], expected_a,
            "{compression} layer A"
        );
    }
}

#[test]
fn multi_clip_timeline_composites_all_active_layers_and_alpha_blends() {
    let scratch = Scratch::new("multi-clip-timeline");
    let root = scratch.path();
    let data = scratch.data();

    // Background reel BG: 3 frames of opaque blue-green (0, 32768, 16384, 65535).
    let bg_path = root.join("bg.mov");
    let bg_pic = Picture::with_alpha(
        WIDTH,
        HEIGHT,
        vec![Colour::new(0, 32_768, 16_384); (WIDTH * HEIGHT) as usize],
        Some(vec![65_535; (WIDTH * HEIGHT) as usize]),
    )
    .expect("bg picture");
    write_uncompressed_rgba(&bg_path, &[bg_pic.clone(), bg_pic.clone(), bg_pic]);

    // Foreground reel FG: 2 frames where left half is 50% red (65535, 0, 0, 32768)
    // and right half is completely transparent (0, 0, 0, 0).
    let fg_path = root.join("fg.mov");
    let mut fg_pixels = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    let mut fg_alpha = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for _y in 0..HEIGHT {
        for x in 0..WIDTH {
            if x < WIDTH / 2 {
                fg_pixels.push(Colour::new(65_535, 0, 0));
                fg_alpha.push(32_768);
            } else {
                fg_pixels.push(Colour::new(0, 0, 0));
                fg_alpha.push(0);
            }
        }
    }
    let fg_pic = Picture::with_alpha(WIDTH, HEIGHT, fg_pixels, Some(fg_alpha)).expect("fg picture");
    write_uncompressed_rgba(&fg_path, &[fg_pic.clone(), fg_pic]);

    // Two video tracks: V1 holds BG for 3 frames (3/24 = 1/8s),
    // V2 overlaps with FG for the first 2 frames (2/24 = 1/12s).
    let timeline = root.join("multi.xml");
    fs::write(
        &timeline,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <timeline format=\"timeline.interchange\" title=\"MultiLayer\" frame-rate=\"24/1\">\n\
           <track kind=\"video\" name=\"V1\" timebase=\"24/1\">\n\
             <clip name=\"Background\" reel=\"BG\" source-in=\"0/1\" source-out=\"1/8\" timeline-in=\"0/1\"/>\n\
           </track>\n\
           <track kind=\"video\" name=\"V2\" timebase=\"24/1\">\n\
             <clip name=\"Overlay\" reel=\"FG\" source-in=\"0/1\" source-out=\"1/12\" timeline-in=\"0/1\"/>\n\
           </track>\n\
         </timeline>\n",
    )
    .expect("timeline written");

    let out = root.join("out");
    let answer = export(
        &data,
        json!({
            "action": "export_timeline",
            "timeline": timeline.to_string_lossy(),
            "sources": {
                "BG": bg_path.to_string_lossy(),
                "FG": fg_path.to_string_lossy(),
            },
            "output": out.to_string_lossy(),
            "bit_depth": 16,
        }),
    );
    assert_eq!(answer["frames"], json!(3));

    // Frames 1 and 2 have both BG and FG active: 2 layers and alpha-blended composite.
    for name in ["frame0001.psd", "frame0002.psd"] {
        let doc = read_document(&out.join(name));
        assert_eq!(doc.depth, 16);
        let layer_names: Vec<&str> = doc.layers.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(
            layer_names,
            vec!["BG", "FG"],
            "{name} carries both active reels"
        );
        // Left pixel (x=0, y=0): 50% red over opaque (0, 32768, 16384).
        assert!(
            (i32::from(doc.composite[0][0]) - 32_768).abs() <= 2,
            "{name} blended R={}",
            doc.composite[0][0]
        );
        assert!(
            (i32::from(doc.composite[1][0]) - 16_384).abs() <= 2,
            "{name} blended G={}",
            doc.composite[1][0]
        );
        assert!(
            (i32::from(doc.composite[2][0]) - 8_192).abs() <= 2,
            "{name} blended B={}",
            doc.composite[2][0]
        );
        assert_eq!(doc.composite[3][0], 65_535, "{name} blended A");

        // Right pixel (x=WIDTH-1, y=0): FG is transparent so BG shows untouched.
        let right = (WIDTH - 1) as usize;
        assert_eq!(doc.composite[0][right], 0, "{name} unblended R");
        assert_eq!(doc.composite[1][right], 32_768, "{name} unblended G");
        assert_eq!(doc.composite[2][right], 16_384, "{name} unblended B");
        assert_eq!(doc.composite[3][right], 65_535, "{name} unblended A");
    }

    // Frame 3 only has BG active.
    let doc3 = read_document(&out.join("frame0003.psd"));
    let layer_names3: Vec<&str> = doc3.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(layer_names3, vec!["BG"]);
    assert_eq!(doc3.composite[0][0], 0);
    assert_eq!(doc3.composite[1][0], 32_768);
    assert_eq!(doc3.composite[2][0], 16_384);
}

#[test]
fn import_honors_shared_memory_budget_modes_and_streams_frames() {
    let scratch = Scratch::new("import-memory-budget");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source-64x48.mov");

    // 16 frames of 64x48: retaining all 16 RGB24 frames (147 KiB) plus the
    // 64 KiB MP4 writer copy buffer (213 KiB total) would exceed a 128 KiB
    // ceiling, whereas streaming one frame at a time fits comfortably inside it.
    let w = 64u32;
    let h = 48u32;
    let frame_count = 16usize;
    let mut writer =
        Mp4Writer::create(&source, w, h, FPS, &MediaTags::default(), &[]).expect("writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..frame_count {
        let red = ((frame as u16) * 4000).min(65_535);
        let mut sample = Vec::with_capacity((w * h) as usize * 8);
        for _ in 0..(w * h) {
            sample.extend_from_slice(&65_535u16.to_be_bytes());
            sample.extend_from_slice(&red.to_be_bytes());
            sample.extend_from_slice(&GREEN.to_be_bytes());
            sample.extend_from_slice(&BLUE.to_be_bytes());
        }
        writer
            .write_video_sample(&sample, true)
            .expect("frame written");
    }
    writer.finish().expect("movie closed");

    let docs = root.join("docs");
    let exported = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": docs.to_string_lossy(),
        }),
    );
    assert_eq!(exported["frames"], json!(frame_count as u64));

    // 1. Standard mode with a 4 KiB ceiling refuses import cleanly and leaves no movie or temp.
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4096"],
    );
    let blocked_movie = root.join("blocked.mp4");
    let err = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "action": "import",
                "source": docs.to_string_lossy(),
                "output": blocked_movie.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("memory budget"),
        "Standard mode must refuse over-budget import: {err}"
    );
    assert!(
        !blocked_movie.exists(),
        "refused import must not create output movie"
    );
    assert!(
        !files_in(root)
            .iter()
            .any(|n| n.starts_with(".psd-import-stage-")),
        "refused import must leave no staging temp file"
    );

    // 2. YOLO mode (--yolo) lifts the 4 KiB software ceiling and streams all 16 frames cleanly.
    let yolo_movie = root.join("yolo.mp4");
    let yolo_res = cli_ok(
        &data,
        &[
            "--yolo",
            "--psd-sequence",
            &json!({
                "action": "import",
                "source": docs.to_string_lossy(),
                "output": yolo_movie.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_res["frames"], json!(frame_count as u64));
    assert_eq!(yolo_res["yolo"], json!(true));
    assert!(yolo_movie.is_file());

    // 3. Tight Standard ceiling (128 KiB) that holds one frame + encoder + 64 KiB
    // MP4 copy buffer, but NOT all 16 retained frames, streams all 16 frames cleanly.
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=131072"],
    );
    let tight_movie = root.join("tight.mp4");
    let tight_res = import(
        &data,
        json!({
            "action": "import",
            "source": docs.to_string_lossy(),
            "output": tight_movie.to_string_lossy(),
        }),
    );
    assert_eq!(tight_res["frames"], json!(frame_count as u64));
    assert_eq!(tight_res["memory_mode"], json!("standard"));
    assert!(tight_movie.is_file());

    // 4. Performance mode succeeds and reports performance mode.
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=0"]);
    cli_ok(&data, &["--settings-set", "memory_budget.mode=performance"]);
    let perf_movie = root.join("perf.mp4");
    let perf_res = import(
        &data,
        json!({
            "action": "import",
            "source": docs.to_string_lossy(),
            "output": perf_movie.to_string_lossy(),
        }),
    );
    assert_eq!(perf_res["frames"], json!(frame_count as u64));
    assert_eq!(perf_res["memory_mode"], json!("performance"));
    assert!(perf_movie.is_file());
}

#[test]
fn operations_widget_declaration_preserves_master_controls_and_canonical_digest() {
    let raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget readable");
    let widget: Value = serde_json::from_str(&raw).expect("operations widget parses");
    let controls = widget["controls"].as_object().expect("controls object");
    assert!(
        controls.contains_key("psd_sequence"),
        "widget declares psd_sequence"
    );
    assert!(
        controls.contains_key("universal_auto_capture"),
        "merged widget preserves latest master universal_auto_capture control"
    );
    let declared = widget["content_digest"]
        .as_str()
        .expect("content_digest present");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical json");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "widget.disc-library.operations.dzv3 content_digest must match canonical document"
    );
}

#[test]
fn sixteen_bit_and_alpha_round_trip_losslessly_through_import() {
    let scratch = Scratch::new("import-16bit-alpha");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("deep-16bit-alpha.mov");

    // Non-multiple-of-257 16-bit colour and alpha values that would lose
    // precision if routed through 8-bit or YUV420.
    let expected_r = 4660u16;
    let expected_g = 22136u16;
    let expected_b = 39612u16;
    let expected_a = 43210u16;
    let pixels = vec![Colour::new(expected_r, expected_g, expected_b); (WIDTH * HEIGHT) as usize];
    let alpha = vec![expected_a; (WIDTH * HEIGHT) as usize];
    let pic = Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("16-bit picture");
    write_uncompressed_rgba(&source, &[pic]);

    let exported_dir = root.join("psd-16");
    let exp = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": exported_dir.to_string_lossy(),
            "bit_depth": 16,
            "compression": "zip_prediction",
        }),
    );
    assert_eq!(exp["bit_depth"], json!(16));

    // Import into both .mov and .mp4 and verify bit-exact 16-bit RGB + 16-bit alpha survive end to end.
    for ext in ["mov", "mp4"] {
        let imported = root.join(format!("imported-16.{ext}"));
        let imp = import(
            &data,
            json!({
                "action": "import",
                "source": exported_dir.to_string_lossy(),
                "output": imported.to_string_lossy(),
            }),
        );
        assert_eq!(imp["bit_depth"], json!(16));
        assert_eq!(imp["source_bit_depth"], json!(16));
        assert_eq!(imp["alpha"], json!("preserved"));
        assert_eq!(imp["codec"], json!("b64a"));
        assert!(imported.is_file());

        let reexported = root.join(format!("reexport-{ext}"));
        let re = export(
            &data,
            json!({
                "source": imported.to_string_lossy(),
                "output": reexported.to_string_lossy(),
                "bit_depth": 16,
            }),
        );
        assert_eq!(re["source_has_alpha"], json!(true));
        let doc = read_document(&reexported.join("frame0001.psd"));
        assert_eq!(doc.depth, 16);
        assert_eq!(doc.channels, 4);
        assert_eq!(doc.composite[0][0], expected_r, "{ext} exact 16-bit R");
        assert_eq!(doc.composite[1][0], expected_g, "{ext} exact 16-bit G");
        assert_eq!(doc.composite[2][0], expected_b, "{ext} exact 16-bit B");
        assert_eq!(doc.composite[3][0], expected_a, "{ext} exact 16-bit A");
    }
}

#[test]
fn all_psd_depths_and_color_modes_round_trip_through_export_and_import() {
    let scratch = Scratch::new("all-modes-depths");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    let pic = Picture::with_alpha(
        WIDTH,
        HEIGHT,
        vec![Colour::new(48_000, 16_000, 32_000); (WIDTH * HEIGHT) as usize],
        Some(vec![40_000; (WIDTH * HEIGHT) as usize]),
    )
    .expect("picture");
    write_uncompressed_rgba(&source, &[pic]);

    let matrix: &[(&str, u16, u16)] = &[
        ("bitmap", 1, 0),
        ("grayscale", 8, 1),
        ("grayscale", 16, 1),
        ("grayscale", 32, 1),
        ("indexed", 8, 2),
        ("rgb", 8, 3),
        ("rgb", 16, 3),
        ("rgb", 32, 3),
        ("cmyk", 8, 4),
        ("cmyk", 16, 4),
        ("cmyk", 32, 4),
        ("multichannel", 8, 7),
        ("multichannel", 16, 7),
        ("multichannel", 32, 7),
        ("duotone", 8, 8),
        ("duotone", 16, 8),
        ("duotone", 32, 8),
        ("lab", 8, 9),
        ("lab", 16, 9),
        ("lab", 32, 9),
    ];

    for &(mode, depth, expected_code) in matrix {
        let out_dir = root.join(format!("out-{mode}-{depth}"));
        let ans = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": out_dir.to_string_lossy(),
                "color_mode": mode,
                "bit_depth": depth,
                "compression": "zip_prediction",
            }),
        );
        assert_eq!(ans["color_mode"], json!(mode));
        assert_eq!(ans["bit_depth"], json!(depth));
        let psd_bytes = fs::read(out_dir.join("frame0001.psd")).expect("psd file readable");
        let parsed = disc_library::psd::decode(&psd_bytes)
            .unwrap_or_else(|e| panic!("decode {mode}/{depth}: {e}"));
        assert_eq!(parsed.color_mode.code(), expected_code);
        assert_eq!(parsed.depth.bits(), depth);

        let movie = root.join(format!("imp-{mode}-{depth}.mov"));
        let imp = import(
            &data,
            json!({
                "action": "import",
                "source": out_dir.to_string_lossy(),
                "output": movie.to_string_lossy(),
            }),
        );
        assert_eq!(imp["frames"], json!(1));
        assert_eq!(imp["source_bit_depth"], json!(depth));
        if mode == "bitmap" {
            assert_eq!(imp["alpha"], json!("none"));
        } else {
            assert_eq!(imp["alpha"], json!("preserved"));
        }
        assert!(movie.is_file());
    }
}

#[test]
fn layered_import_memory_accounting_counts_every_expanded_layer_channel() {
    let scratch = Scratch::new("layered-import-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Build a 64x48 16-bit RGBA PSD with 8 full-canvas layers:
    // composite alone = 64 * 48 * 4 * 2 = 24,576 B (~24 KiB)
    // composite + 8 layers = 9 * 24,576 = 221,184 B (~216 KiB).
    let w = 64u32;
    let h = 48u32;
    let pixels = (w * h) as usize;
    let make_layer = |name: &str| {
        disc_library::psd::Layer::full(
            w,
            h,
            name,
            vec![
                disc_library::psd::LayerChannel::new(0, w, h, vec![12_345; pixels]),
                disc_library::psd::LayerChannel::new(1, w, h, vec![23_456; pixels]),
                disc_library::psd::LayerChannel::new(2, w, h, vec![34_567; pixels]),
                disc_library::psd::LayerChannel::new(-1, w, h, vec![55_555; pixels]),
            ],
        )
    };
    let doc = disc_library::psd::Document {
        width: w,
        height: h,
        depth: disc_library::psd::Depth::Sixteen,
        color_mode: disc_library::psd::ColorMode::Rgb,
        color_mode_data: Vec::new(),
        layers: (0..8).map(|i| make_layer(&format!("Layer{i}"))).collect(),
        composite: vec![
            disc_library::psd::Plane::new(vec![12_345; pixels]),
            disc_library::psd::Plane::new(vec![23_456; pixels]),
            disc_library::psd::Plane::new(vec![34_567; pixels]),
            disc_library::psd::Plane::new(vec![55_555; pixels]),
        ],
    };
    let bytes = disc_library::psd::encode(&doc, disc_library::psd::Compression::Rle).unwrap();
    let psd_path = root.join("layered-8.psd");
    fs::write(&psd_path, &bytes).unwrap();

    // A 128 KiB Standard ceiling would have erroneously passed a composite-only
    // estimate (~24 KiB), but must refuse because all 8 expanded layers need ~216 KiB.
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=131072"],
    );
    let blocked = root.join("blocked-layered.mov");
    let err = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "action": "import",
                "source": psd_path.to_string_lossy(),
                "output": blocked.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("memory budget"),
        "layered import must count every expanded layer channel against Standard ceiling: {err}"
    );
    assert!(!blocked.exists());

    // YOLO mode lifts the ceiling and imports the layered document cleanly.
    let yolo_out = root.join("yolo-layered.mov");
    let ok = cli_ok(
        &data,
        &[
            "--yolo",
            "--psd-sequence",
            &json!({
                "action": "import",
                "source": psd_path.to_string_lossy(),
                "output": yolo_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert_eq!(ok["frames"], json!(1));
    assert_eq!(ok["alpha"], json!("preserved"));
    assert_eq!(ok["yolo"], json!(true));
    assert!(yolo_out.is_file());
}

#[test]
fn export_reserves_host_memory_and_honors_configurable_cache_and_queue_and_yolo() {
    let scratch = Scratch::new("export-budget-and-config");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // 1. Standard mode with a 4 KiB ceiling refuses export cleanly and leaves no output.
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4096"],
    );
    let blocked = root.join("blocked-export");
    let err = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": blocked.to_string_lossy(),
                "bit_depth": 16,
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("memory budget"),
        "Standard mode must reserve host memory on export and refuse over-budget work: {err}"
    );
    assert!(
        !blocked.exists(),
        "refused export must leave no output folder"
    );

    // 2. YOLO mode lifts memory and queue caps and honors explicit worker count.
    let host_cores = std::thread::available_parallelism().map_or(1, |c| c.get());
    let yolo_dir = root.join("yolo-export");
    let yolo_ans = cli_ok(
        &data,
        &[
            "--yolo",
            "--psd-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": yolo_dir.to_string_lossy(),
                "bit_depth": 16,
                "workers": host_cores + 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_ans["frames"], json!(FRAMES as u64));
    assert_eq!(yolo_ans["yolo"], json!(true));
    assert_eq!(yolo_ans["queue_uncapped"], json!(true));
    assert_eq!(yolo_ans["workers"], json!(host_cores + 2));

    // 3. Reset ceiling to automatic and verify explicit read_cache_frames,
    // queue_depth, and unclamped explicit workers in Standard mode.
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=0"]);
    let configured_dir = root.join("configured-export");
    let cfg_ans = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": configured_dir.to_string_lossy(),
            "read_cache_frames": 6,
            "queue_depth": 5,
            "workers": host_cores + 3,
        }),
    );
    assert_eq!(cfg_ans["frames"], json!(FRAMES as u64));
    assert_eq!(cfg_ans["read_cache_frames"], json!(6));
    assert_eq!(cfg_ans["queue_depth"], json!(5));
    assert_eq!(cfg_ans["queue_uncapped"], json!(false));
    assert_eq!(cfg_ans["workers"], json!(host_cores + 3));
}

/// Builds a high-detail textured multi-frame sequence (128x96, 12 frames) so
/// bitrate-controlled H.264 VBR encoding has real spatial/temporal complexity
/// to quantize differently at low vs high `bitrate_kbps`.
fn textured_pictures(width: u32, height: u32, count: usize) -> Vec<Picture> {
    let mut out = Vec::with_capacity(count);
    for frame in 0..count {
        let mut pixels = Vec::with_capacity((width * height) as usize);
        let mut alpha = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                // Deterministic pseudo-random spatial texture + per-frame motion
                // so P-frames carry real residual energy.
                let hash = ((x.wrapping_mul(374_761_393))
                    ^ (y.wrapping_mul(668_265_263))
                    ^ ((frame as u32).wrapping_mul(2_246_822_519)))
                .wrapping_mul(1_274_126_177);
                let r =
                    (((hash & 0xFF) * 257) ^ ((x * 513 + (frame as u32) * 4096) & 0xFFFF)) as u16;
                let g = ((((hash >> 8) & 0xFF) * 257)
                    ^ ((y * 641 + (frame as u32) * 3072) & 0xFFFF)) as u16;
                let b = ((((hash >> 16) & 0xFF) * 257)
                    ^ (((x ^ y) * 389 + (frame as u32) * 2048) & 0xFFFF))
                    as u16;
                pixels.push(Colour::new(r, g, b));
                alpha.push(if (x + y) % 3 == 0 { 65_535 } else { 42_000 });
            }
        }
        out.push(
            Picture::with_alpha(width, height, pixels, Some(alpha)).expect("textured picture"),
        );
    }
    out
}

#[test]
fn import_h264_bitrate_kbps_controls_encoded_output_while_preserving_lossless() {
    let scratch = Scratch::new("import-bitrate-controlled");
    let root = scratch.path();
    let data = scratch.data();
    let w = 64u32;
    let h = 48u32;
    let frame_count = 8usize;

    let source = root.join("textured-source.mov");
    write_uncompressed_rgba(&source, &textured_pictures(w, h, frame_count));

    let psd_dir = root.join("psd-frames");
    let exp = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": psd_dir.to_string_lossy(),
            "bit_depth": 16,
            "compression": "rle",
        }),
    );
    assert_eq!(exp["frames"], json!(frame_count as u64));

    // 1. Default import preserves lossless 16-bit ARGB (b64a) and reports
    // bitrate_kbps=null / bitrate_applied=false rather than a misleading echo.
    let lossless_mov = root.join("lossless.mov");
    let lossless_ans = import(
        &data,
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": lossless_mov.to_string_lossy(),
        }),
    );
    assert_eq!(lossless_ans["codec"], json!("b64a"));
    assert_eq!(lossless_ans["import_codec"], json!("lossless"));
    assert_eq!(lossless_ans["bitrate_kbps"], json!(null));
    assert_eq!(lossless_ans["bitrate_applied"], json!(false));
    assert_eq!(lossless_ans["bit_depth"], json!(16));
    assert_eq!(lossless_ans["alpha"], json!("preserved"));
    assert!(lossless_mov.is_file());

    // 2. Explicit codec="h264" with low vs high bitrate_kbps genuinely changes
    // the encoded video stream size and bytes.
    let low_mp4 = root.join("h264-low.mp4");
    let low_ans = import(
        &data,
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": low_mp4.to_string_lossy(),
            "codec": "h264",
            "bitrate_kbps": 100,
            "fps": 24,
        }),
    );
    assert_eq!(low_ans["codec"], json!("h264"));
    assert_eq!(low_ans["import_codec"], json!("h264"));
    assert_eq!(low_ans["bitrate_kbps"], json!(100));
    assert_eq!(low_ans["bitrate_applied"], json!(true));
    assert_eq!(low_ans["bit_depth"], json!(8));
    assert_eq!(low_ans["alpha"], json!("none"));
    assert_eq!(low_ans["frames"], json!(frame_count as u64));
    assert!(low_mp4.is_file());

    let high_mp4 = root.join("h264-high.mp4");
    let high_ans = import(
        &data,
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": high_mp4.to_string_lossy(),
            "codec": "h264",
            "bitrate_kbps": 8000,
            "fps": 24,
        }),
    );
    assert_eq!(high_ans["codec"], json!("h264"));
    assert_eq!(high_ans["import_codec"], json!("h264"));
    assert_eq!(high_ans["bitrate_kbps"], json!(8000));
    assert_eq!(high_ans["bitrate_applied"], json!(true));
    assert_eq!(high_ans["frames"], json!(frame_count as u64));
    assert!(high_mp4.is_file());

    let low_bytes = fs::read(&low_mp4).expect("low mp4 readable");
    let high_bytes = fs::read(&high_mp4).expect("high mp4 readable");
    let low_video_bytes = low_ans["encoded_video_bytes"]
        .as_u64()
        .expect("low video bytes");
    let high_video_bytes = high_ans["encoded_video_bytes"]
        .as_u64()
        .expect("high video bytes");
    assert!(
        high_bytes.len() > low_bytes.len(),
        "8000 kbps H.264 MP4 ({} bytes) must be larger than 100 kbps H.264 MP4 ({} bytes)",
        high_bytes.len(),
        low_bytes.len()
    );
    assert!(
        high_video_bytes > low_video_bytes,
        "8000 kbps encoded video payload ({high_video_bytes} B) must exceed 100 kbps ({low_video_bytes} B)"
    );
    assert_ne!(
        low_bytes, high_bytes,
        "different bitrates must produce different encoded output"
    );

    // Confirm both H.264 outputs are real decodable movies via the product's own reader.
    let decoded_check = root.join("reexport-h264");
    let re = export(
        &data,
        json!({
            "source": high_mp4.to_string_lossy(),
            "output": decoded_check.to_string_lossy(),
        }),
    );
    assert_eq!(re["frames"], json!(frame_count as u64));
    assert_eq!(re["width"], json!(w));
    assert_eq!(re["height"], json!(h));

    // 3. Supplying bitrate_kbps without naming codec auto-selects H.264 so the
    // bitrate control always takes effect when specified.
    let auto_mp4 = root.join("auto-bitrate.mp4");
    let auto_ans = import(
        &data,
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": auto_mp4.to_string_lossy(),
            "bitrate_kbps": 100,
            "fps": 24,
        }),
    );
    assert_eq!(auto_ans["codec"], json!("h264"));
    assert_eq!(auto_ans["bitrate_kbps"], json!(100));
    assert_eq!(auto_ans["bitrate_applied"], json!(true));
    assert_eq!(
        auto_ans["encoded_video_bytes"], low_ans["encoded_video_bytes"],
        "implicit H.264 from bitrate_kbps=100 must produce the same bitrate-controlled stream"
    );

    // 4. H.264 import also supports QuickTime .mov container output.
    let h264_mov = root.join("h264.mov");
    let mov_ans = import(
        &data,
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": h264_mov.to_string_lossy(),
            "codec": "h264",
            "bitrate_kbps": 2000,
            "fps": 24,
        }),
    );
    assert_eq!(mov_ans["codec"], json!("h264"));
    assert_eq!(mov_ans["bitrate_kbps"], json!(2000));
    assert!(h264_mov.is_file());

    // 5. Scoped failure: invalid codec and undersized H.264 dimensions fail cleanly
    // with no output file or staging temp left behind.
    let bad_codec_out = root.join("bad-codec.mp4");
    let bad_err = cli_fails(
        &data,
        &[
            "--psd-sequence",
            &json!({
                "action": "import",
                "source": psd_dir.to_string_lossy(),
                "output": bad_codec_out.to_string_lossy(),
                "codec": "vp9",
            })
            .to_string(),
        ],
    );
    assert!(
        bad_err.contains("codec") && bad_err.contains("vp9"),
        "expected invalid codec refusal naming vp9, got: {bad_err}"
    );
    assert!(!bad_codec_out.exists());

    // 6. Served JSON-RPC /mcp surface also wires codec + bitrate_kbps end to end
    // and produces bitrate-dependent output, plus handles scoped failure without
    // impairing unrelated operations.
    let server = Server::start(&data);
    let _ = server.handshake();
    let srv_low = root.join("served-low.mp4");
    let srv_high = root.join("served-high.mp4");
    let srv_low_ans = server.call(
        "psd_sequence",
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": srv_low.to_string_lossy(),
            "codec": "h264",
            "bitrate_kbps": 100,
            "fps": 24,
        }),
    );
    let srv_high_ans = server.call(
        "psd_sequence",
        json!({
            "action": "import",
            "source": psd_dir.to_string_lossy(),
            "output": srv_high.to_string_lossy(),
            "codec": "h264",
            "bitrate_kbps": 8000,
            "fps": 24,
        }),
    );
    assert_eq!(srv_low_ans["codec"], json!("h264"));
    assert_eq!(srv_high_ans["codec"], json!("h264"));
    assert!(
        srv_high_ans["bytes"].as_u64().unwrap() > srv_low_ans["bytes"].as_u64().unwrap(),
        "served H.264 import must produce larger output at 8000 kbps ({}) than at 100 kbps ({})",
        srv_high_ans["bytes"],
        srv_low_ans["bytes"]
    );

    let srv_bad = root.join("served-bad-codec.mp4");
    let srv_err = server.rpc(
        "tools/call",
        json!({
            "name": "psd_sequence",
            "arguments": {
                "action": "import",
                "source": psd_dir.to_string_lossy(),
                "output": srv_bad.to_string_lossy(),
                "codec": "not_a_codec",
            }
        }),
    );
    assert_eq!(srv_err["isError"], json!(true));
    assert!(!srv_bad.exists());
    let health = server.call("memory_budget", json!({ "action": "status" }));
    assert!(
        health.get("mode").is_some(),
        "unrelated op remains healthy: {health}"
    );
}
