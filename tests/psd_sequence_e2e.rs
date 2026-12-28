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
                counts.push(u16::from_be_bytes([
                    data[row * 2],
                    data[row * 2 + 1],
                ]));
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
                counts.push(u16::from_be_bytes([
                    data[row * 2],
                    data[row * 2 + 1],
                ]));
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
        assert_eq!(document.channels, 4, "{name} carries the transparency plane");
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
    let raw = sizes.iter().find(|(name, _)| *name == "raw").expect("the raw size");
    let rle = sizes.iter().find(|(name, _)| *name == "rle").expect("the run length size");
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
    assert_eq!(document.depth, 16, "the document carries sixteen bits a sample");
    assert_eq!(
        document.composite[0][0],
        u16::from(fixture_colour(0, 0).0) * 257,
        "the sample of the red plane carries the colour in sixteen bits"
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
    assert_eq!(document.channels, 3, "the document carries no transparency plane");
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
    // The other frames were written.
    assert_eq!(answer["frames"], json!(FRAMES as u64 - 1));
    assert!(output.join("frame0002.psd").exists());
    // The receipt names every file that was written and every file that was
    // not.
    let written: Vec<String> = answer["written_files"]
        .as_array()
        .expect("the written files are named")
        .iter()
        .map(|name| name.as_str().expect("a name").to_owned())
        .collect();
    assert_eq!(written.len(), answer["files_written"].as_u64().expect("a count") as usize);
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
    assert_eq!(names.len(), 4, "the folder holds three documents and the list");
    for (index, name) in names.iter().take(3).enumerate() {
        let document = read_document(&output.join(name));
        assert_eq!(document.width, WIDTH);
        assert_eq!(
            document.colour(0, 0),
            fixture_colour(index, 0),
            "{name} holds the picture of frame {index} of the cut"
        );
        assert_eq!(document.layers.len(), 1, "{name} carries the reel of the cut");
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
    assert_eq!(answer["alpha"], json!("dropped"));
    assert!(
        answer["files_read"]
            .as_array()
            .expect("the files that were read are named")
            .contains(&json!("frame0001.psd")),
        "the receipt names the documents it read: {answer}"
    );
    assert!(movie.exists(), "the movie is written");

    // The movie holds the pictures of the documents, so a second export of it
    // gives the same colours back.
    let again = root.join("again");
    let answer = export(
        &data,
        json!({
            "source": movie.to_string_lossy(),
            "output": again.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["source_has_alpha"], json!(false));
    // The movie carries the picture through the codec of the product, which
    // shifts a colour by a few levels, so the picture is measured against
    // the source with the room the codec takes. The frames of the fixture
    // differ far more than that, so the order of the frames still shows.
    let mut reds = Vec::new();
    for (index, name) in files_in(&again).iter().take(FRAMES).enumerate() {
        let document = read_document(&again.join(name));
        let expected = fixture_colour(index, 0);
        let colour = document.colour(0, 0);
        for (seen, wanted) in [colour.0, colour.1, colour.2].into_iter().zip([
            expected.0,
            expected.1,
            expected.2,
        ]) {
            let difference = i32::from(seen) - i32::from(wanted);
            assert!(
                difference.abs() <= 24,
                "{name} keeps its colour: {colour:?} against {expected:?}"
            );
        }
        reds.push(colour.0);
        assert_eq!(document.channels, 3, "{name} carries no transparency plane");
    }
    for pair in reds.windows(2) {
        assert!(
            pair[1] > pair[0],
            "the frames keep their order: {reds:?}"
        );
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
    assert_eq!(answer["compression"], json!("zip"), "the saved compression is used");
    assert_eq!(answer["first_file"], json!("still-0001.psd"));
    let names = files_in(&output);
    assert_eq!(names[0], "still-0001.psd", "the saved prefix names the files");
}

#[test]
fn the_status_answers_with_the_settings_that_are_saved() {
    let scratch = Scratch::new("status");
    let data = scratch.data();

    // The status is the view of the saved settings, so a saved bit rate
    // has to reach the answer rather than the default standing in for it.
    let answer = cli_ok(&data, &["--settings-set", "psd_sequence.bitrate_kbps=4500"]);
    assert_eq!(answer["value"], json!(4500));

    let answer = cli_ok(&data, &["--psd-sequence", &json!({"action": "status"}).to_string()]);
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
        "alpha",
        "bit_depth",
        "frame_start",
        "frame_end",
        "prefix",
        "start_number",
        "digits",
        "overwrite",
        "workers",
        "bitrate_kbps",
    ] {
        assert!(properties.get(key).is_some(), "the served operation takes {key}");
    }
    assert_eq!(
        properties["compression"]["enum"],
        json!(["raw", "rle", "zip", "zip_prediction"]),
        "the served operation names every way of storing the picture"
    );
    assert_eq!(
        properties["alpha"]["enum"],
        json!(["source", "opaque"]),
        "the served operation names every way of handling the transparency"
    );
    assert_eq!(
        properties["bit_depth"]["enum"],
        json!([8, 16]),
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
    assert_eq!(names.len(), 5, "the served run wrote four documents and the list");
    let document = read_document(&output.join("frame0001.psd"));
    assert_eq!(document.colour(0, 0), fixture_colour(0, 0));
}
