//! End-to-end tests for the PNG image-sequence export operation.
//!
//! The operation is driven exactly as a user drives it: through the product's
//! own command line and through its served MCP surface. Every assertion reads
//! the PNG files the product wrote, decoded by the product's own PNG decoder,
//! and compares them against the pixels of real movies written by the
//! product's own encoders, so the whole chain - reader, sample layout, PNG
//! encoder, file naming - is proved rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::jpeg2000::codestream::{ChannelRole, ColorSpace, Component, J2kImage};
use disc_library::jpeg2000::image_io::decode_png;
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// A scratch folder inside this lane's bloat directory.
// ---------------------------------------------------------------------------

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("png-sequence-scratch")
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
// The fixture material: real movies written by the product's own encoders.
// ---------------------------------------------------------------------------

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The red of each fixture frame; every frame carries a different one, so a
/// wrong frame range or a wrong frame order cannot pass unnoticed.
const FRAME_REDS: [u16; FRAMES] = [0xE0_00, 0x40_00, 0x80_00];

/// One fixture colour: the red names the frame, the green varies across the
/// row and the blue varies down the column, so no two pixels agree.
fn fixture_colour(frame: usize, x: u32, y: u32) -> Colour {
    Colour::new(FRAME_REDS[frame], (x * 512) as u16, (y * 1_379) as u16)
}

/// One fixture alpha: opaque, half transparent, then a gradient across the
/// width, so no two columns agree.
fn fixture_alpha(frame: usize, x: u32) -> u16 {
    match frame {
        0 => 65_535,
        1 => 32_768,
        _ => (((x + 1) * 65_535) / (WIDTH + 1)) as u16,
    }
}

/// One fixture picture at the given frame.
fn fixture_picture(frame: usize) -> Picture {
    let pixels = (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| fixture_colour(frame, x, y)))
        .collect();
    let alpha = (0..HEIGHT)
        .flat_map(|_y| (0..WIDTH).map(move |x| fixture_alpha(frame, x)))
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// Write a real QuickTime b64a movie whose frames carry the fixture
/// pictures. The b64a track keeps every sixteen-bit sample exactly and
/// carries an alpha plane, so it exercises the RGBA default path.
fn write_b64a(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the b64a writer starts");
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
            .expect("the b64a frame is written");
    }
    writer.finish().expect("the b64a movie is closed");
}

/// Write a real Y416 movie: a sixteen-bit 4:4:4 planar track with no alpha
/// channel, so it exercises the RGB default path. The yuv16 layout keeps
/// every sample exactly, so only the colour-matrix round trip is lossy.
fn write_y416(path: &Path, pictures: &[Picture]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the y416 writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"Y416", [0; 4], Vec::new());
    for picture in pictures {
        let yuv = YuvPicture::from_picture(
            picture,
            16,
            ChromaSubsampling::Yuv444,
            ColorMetadata::bt709(),
        );
        let mut sample = Vec::with_capacity(picture.pixels().len() * 6);
        for &value in yuv.y() {
            sample.extend_from_slice(&value.to_le_bytes());
        }
        for &value in yuv.cb() {
            sample.extend_from_slice(&value.to_le_bytes());
        }
        for &value in yuv.cr() {
            sample.extend_from_slice(&value.to_le_bytes());
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the y416 frame is written");
    }
    writer.finish().expect("the y416 movie is closed");
}

// ---------------------------------------------------------------------------
// Reading the written PNG files back with the product's own decoder.
// ---------------------------------------------------------------------------

/// The bytes of one written file.
fn file_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("{} is readable: {e}", path.display()))
}

/// The PNG signature of one written file.
fn assert_png_signature(path: &Path) {
    let bytes = file_bytes(path);
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "{} is a PNG",
        path.display()
    );
}

/// One IHDR field of a written PNG: offset 24 is the bit depth, offset 25
/// the colour type and offset 28 the interlace method.
fn ihdr_field(path: &Path, offset: usize) -> u8 {
    let bytes = file_bytes(path);
    assert_eq!(&bytes[12..16], b"IHDR", "{} carries IHDR", path.display());
    bytes[offset]
}

/// The product's own decoder reads one written PNG.
fn decode(path: &Path) -> J2kImage {
    let bytes = file_bytes(path);
    decode_png(&bytes).unwrap_or_else(|e| panic!("{} decodes as PNG: {e}", path.display()))
}

/// One component of a decoded image.
fn component(image: &J2kImage, index: usize) -> &Component {
    image
        .components
        .get(index)
        .unwrap_or_else(|| panic!("the image carries component {index}"))
}

/// The names in a directory, sorted.
fn directory_names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(directory)
        .unwrap_or_else(|e| panic!("{} exists: {e}", directory.display()))
        .map(|entry| {
            entry
                .expect("the entry reads")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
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
    command.env("CUDA_VISIBLE_DEVICES", "");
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
    cli_ok(data, &["--png-sequence", &payload])
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn the_cli_writes_a_numbered_png_sequence_and_every_pixel_matches() {
    let scratch = Scratch::new("cli-sequence");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );

    // The report describes exactly what ran.
    assert_eq!(report["directory"].as_str(), output.to_str());
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["width"], json!(WIDTH));
    assert_eq!(report["height"], json!(HEIGHT));
    // The source carries alpha, so the sequence keeps it by default, and a
    // sixteen-bit source exports at sixteen bits. The published built-in
    // defaults (rgb at eight bits) stay out of the request.
    assert_eq!(report["colour_type"], json!("rgba"));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["source_has_alpha"], json!(true));
    assert_eq!(report["interlace"], json!("none"));
    assert_eq!(report["row_filter"], json!("auto"));
    assert_eq!(report["compression_level"], json!(6));
    assert_eq!(report["frame_rate"], json!("24"));
    assert_eq!(report["first_frame"], json!(0));
    assert_eq!(report["last_frame"], json!(FRAMES as u64 - 1));

    assert_eq!(
        directory_names(&output),
        vec![
            "frame_00000.png".to_string(),
            "frame_00001.png".to_string(),
            "frame_00002.png".to_string(),
        ],
        "exactly the numbered files exist"
    );

    let mut total = 0u64;
    for frame in 0..FRAMES {
        let path = output.join(format!("frame_{frame:05}.png"));
        assert_png_signature(&path);
        let image = decode(&path);
        assert_eq!(image.width, WIDTH as usize);
        assert_eq!(image.height, HEIGHT as usize);
        assert_eq!(image.color_space, ColorSpace::Srgb);
        assert_eq!(image.components.len(), 4, "RGBA carries four components");
        let roles = [
            ChannelRole::Color(1),
            ChannelRole::Color(2),
            ChannelRole::Color(3),
            ChannelRole::Alpha,
        ];
        for (index, role) in roles.into_iter().enumerate() {
            let part = component(&image, index);
            assert_eq!(part.role, role, "component {index} carries its role");
            assert_eq!(part.bit_depth, 16, "component {index} is sixteen bits");
            assert_eq!(part.width, WIDTH as usize);
            assert_eq!(part.height, HEIGHT as usize);
        }
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let index = (y * WIDTH + x) as usize;
                let expected = fixture_colour(frame, x, y);
                let alpha = fixture_alpha(frame, x);
                assert_eq!(
                    component(&image, 0).samples[index],
                    i64::from(expected.r),
                    "red at {x},{y} of frame {frame}"
                );
                assert_eq!(
                    component(&image, 1).samples[index],
                    i64::from(expected.g),
                    "green at {x},{y} of frame {frame}"
                );
                assert_eq!(
                    component(&image, 2).samples[index],
                    i64::from(expected.b),
                    "blue at {x},{y} of frame {frame}"
                );
                assert_eq!(
                    component(&image, 3).samples[index],
                    i64::from(alpha),
                    "alpha at {x},{y} of frame {frame}"
                );
            }
        }
        total += file_bytes(&path).len() as u64;
    }
    assert_eq!(
        report["bytes"].as_u64(),
        Some(total),
        "the report sums the files it wrote"
    );
}

#[test]
fn an_eight_bit_rgb_request_truncates_the_samples() {
    let scratch = Scratch::new("eight-bit-rgb");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "colour_type": "rgb",
            "bit_depth": "8",
        }),
    );

    assert_eq!(report["colour_type"], json!("rgb"));
    assert_eq!(report["bit_depth"], json!(8));
    // The source still carries alpha; the request drops it.
    assert_eq!(report["source_has_alpha"], json!(true));

    let path = output.join("frame_00001.png");
    assert_png_signature(&path);
    // The IHDR colour type byte is 2 for truecolour RGB.
    assert_eq!(ihdr_field(&path, 25), 2, "the file is RGB");
    assert_eq!(ihdr_field(&path, 24), 8, "the file is eight bits");
    let image = decode(&path);
    assert_eq!(image.components.len(), 3, "RGB carries three components");
    for index in 0..3 {
        assert_eq!(component(&image, index).bit_depth, 8);
    }
    // Eight-bit samples are the top eight bits of the source samples.
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = (y * WIDTH + x) as usize;
            let expected = fixture_colour(1, x, y);
            assert_eq!(
                component(&image, 0).samples[index],
                i64::from(expected.r >> 8),
                "red at {x},{y}"
            );
            assert_eq!(
                component(&image, 1).samples[index],
                i64::from(expected.g >> 8),
                "green at {x},{y}"
            );
            assert_eq!(
                component(&image, 2).samples[index],
                i64::from(expected.b >> 8),
                "blue at {x},{y}"
            );
        }
    }
}

#[test]
fn the_frame_range_selects_pictures_and_the_pattern_names_the_files() {
    let scratch = Scratch::new("frame-range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "first_frame": 1,
            "last_frame": 2,
            "name_pattern": "shot_{frame:03}.png",
            "frame_rate": "24000/1001",
        }),
    );

    assert_eq!(report["first_frame"], json!(1));
    assert_eq!(report["last_frame"], json!(2));
    assert_eq!(report["frames"], json!(2));
    assert_eq!(report["frame_rate"], json!("24000/1001"));

    assert_eq!(
        directory_names(&output),
        vec!["shot_001.png".to_string(), "shot_002.png".to_string()],
        "exactly the selected frames are written"
    );

    // The first written file carries source frame 1, not frame 0.
    let path = output.join("shot_001.png");
    let image = decode(&path);
    assert_eq!(image.components.len(), 4);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = (y * WIDTH + x) as usize;
            let expected = fixture_colour(1, x, y);
            assert_eq!(component(&image, 0).samples[index], i64::from(expected.r));
            assert_eq!(
                component(&image, 3).samples[index],
                i64::from(fixture_alpha(1, x)),
                "alpha at {x},{y}"
            );
        }
    }

    // The second written file carries source frame 2.
    let path = output.join("shot_002.png");
    let image = decode(&path);
    let index = (0 * WIDTH + 0) as usize;
    assert_eq!(
        component(&image, 0).samples[index],
        i64::from(FRAME_REDS[2]),
        "the second file carries the third picture"
    );
}

#[test]
fn the_time_placeholder_names_files_by_presentation_time() {
    let scratch = Scratch::new("time-pattern");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "name_pattern": "t_{time}.png",
        }),
    );

    assert_eq!(report["frames"], json!(FRAMES));
    // At twenty-four frames a second the three pictures occupy 0, 42 and
    // 83 milliseconds: 1000/24 rounds to 42 and 2000/24 to 83.
    assert_eq!(
        directory_names(&output),
        vec![
            "t_00_00_00_000.png".to_string(),
            "t_00_00_00_042.png".to_string(),
            "t_00_00_00_083.png".to_string(),
        ],
        "the time placeholder names each file by its picture time"
    );

    // Each file still carries its own picture.
    for (name, frame) in [
        ("t_00_00_00_000.png", 0usize),
        ("t_00_00_00_042.png", 1),
        ("t_00_00_00_083.png", 2),
    ] {
        let image = decode(&output.join(name));
        let index = (0 * WIDTH + 0) as usize;
        assert_eq!(
            component(&image, 0).samples[index],
            i64::from(FRAME_REDS[frame]),
            "{name} carries picture {frame}"
        );
    }
}

#[test]
fn adam7_interlacing_round_trips_through_the_product_decoder() {
    let scratch = Scratch::new("adam7");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "interlace": "adam7",
        }),
    );

    assert_eq!(report["interlace"], json!("adam7"));

    let path = output.join("frame_00000.png");
    assert_png_signature(&path);
    // The IHDR interlace byte is 1 for Adam7.
    assert_eq!(ihdr_field(&path, 28), 1, "the file is interlaced");
    // The product's own decoder de-interlaces, and every pixel survives.
    let image = decode(&path);
    assert_eq!(image.components.len(), 4);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = (y * WIDTH + x) as usize;
            let expected = fixture_colour(0, x, y);
            assert_eq!(
                component(&image, 0).samples[index],
                i64::from(expected.r),
                "red at {x},{y}"
            );
            assert_eq!(
                component(&image, 1).samples[index],
                i64::from(expected.g),
                "green at {x},{y}"
            );
            assert_eq!(
                component(&image, 2).samples[index],
                i64::from(expected.b),
                "blue at {x},{y}"
            );
            assert_eq!(
                component(&image, 3).samples[index],
                i64::from(fixture_alpha(0, x)),
                "alpha at {x},{y}"
            );
        }
    }
}

#[test]
fn every_row_filter_keeps_the_pixels_and_changes_the_stream() {
    let scratch = Scratch::new("row-filters");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let mut streams: Vec<Vec<u8>> = Vec::new();
    for (index, filter) in ["none", "sub", "up", "avg", "paeth", "auto"]
        .into_iter()
        .enumerate()
    {
        let output = root.join(format!("filter-{index}"));
        let report = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "first_frame": 0,
                "last_frame": 0,
                "row_filter": filter,
            }),
        );
        assert_eq!(
            report["row_filter"],
            json!(filter),
            "the report echoes the {filter} filter"
        );
        let path = output.join("frame_00000.png");
        assert_png_signature(&path);
        let image = decode(&path);
        assert_eq!(image.components.len(), 4, "the {filter} file carries RGBA");
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let sample = (y * WIDTH + x) as usize;
                let expected = fixture_colour(0, x, y);
                assert_eq!(
                    component(&image, 0).samples[sample],
                    i64::from(expected.r),
                    "red at {x},{y} under the {filter} filter"
                );
                assert_eq!(
                    component(&image, 3).samples[sample],
                    i64::from(fixture_alpha(0, x)),
                    "alpha at {x},{y} under the {filter} filter"
                );
            }
        }
        streams.push(file_bytes(&path));
    }

    // The filter field is honoured, not ignored: at least two of the six
    // exports differ byte for byte.
    let distinct: std::collections::HashSet<&[u8]> = streams.iter().map(Vec::as_slice).collect();
    assert!(
        distinct.len() >= 2,
        "the row filters produce different streams, got {} distinct",
        distinct.len()
    );
}

#[test]
fn the_compression_level_changes_the_stream_but_not_the_pixels() {
    let scratch = Scratch::new("compression");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    let mut sizes = Vec::new();
    for (index, level) in [0u8, 9u8].into_iter().enumerate() {
        let output = root.join(format!("level-{index}"));
        let report = export(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "first_frame": 0,
                "last_frame": 0,
                "compression_level": level,
            }),
        );
        assert_eq!(report["compression_level"], json!(level));
        let path = output.join("frame_00000.png");
        assert_png_signature(&path);
        let image = decode(&path);
        assert_eq!(image.components.len(), 4);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let sample = (y * WIDTH + x) as usize;
                let expected = fixture_colour(0, x, y);
                assert_eq!(
                    component(&image, 0).samples[sample],
                    i64::from(expected.r),
                    "red at {x},{y} at level {level}"
                );
            }
        }
        sizes.push(file_bytes(&path).len());
    }

    // Level zero stores; level nine compresses the structured picture.
    assert!(
        sizes[0] > sizes[1],
        "stored level 0 ({} bytes) is larger than level 9 ({} bytes)",
        sizes[0],
        sizes[1]
    );
}

#[test]
fn a_source_without_alpha_exports_rgb_by_default() {
    let scratch = Scratch::new("no-alpha-source");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_y416(&source, &fixture_pictures());

    let output = root.join("frames");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );

    // The source carries no alpha, so the default drops to RGB, and its
    // sixteen-bit pictures export at sixteen bits.
    assert_eq!(report["colour_type"], json!("rgb"));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["source_has_alpha"], json!(false));
    assert_eq!(report["frames"], json!(FRAMES));

    let path = output.join("frame_00000.png");
    assert_png_signature(&path);
    assert_eq!(ihdr_field(&path, 25), 2, "the file is RGB");
    let image = decode(&path);
    assert_eq!(
        image.components.len(),
        3,
        "the export carries no alpha plane"
    );
    for index in 0..3 {
        assert_eq!(component(&image, index).bit_depth, 16);
        assert_eq!(
            component(&image, index).role,
            ChannelRole::Color(u16::try_from(index + 1).expect("the index fits")),
            "component {index} is colour channel {}",
            index + 1
        );
    }
    // The yuv16 layout keeps every sample exactly, so only the colour
    // matrix round trip is lossy, by at most a few samples.
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = (y * WIDTH + x) as usize;
            let expected = fixture_colour(0, x, y);
            assert!(
                component(&image, 0).samples[index].abs_diff(i64::from(expected.r)) <= 8,
                "red at {x},{y}: {} against {}",
                component(&image, 0).samples[index],
                expected.r
            );
            assert!(
                component(&image, 1).samples[index].abs_diff(i64::from(expected.g)) <= 8,
                "green at {x},{y}"
            );
            assert!(
                component(&image, 2).samples[index].abs_diff(i64::from(expected.b)) <= 8,
                "blue at {x},{y}"
            );
        }
    }
    // Every frame still carries its own colour identity.
    for frame in 1..FRAMES {
        let image = decode(&output.join(format!("frame_{frame:05}.png")));
        let index = (0 * WIDTH + 0) as usize;
        assert!(
            component(&image, 0).samples[index].abs_diff(i64::from(FRAME_REDS[frame])) <= 8,
            "frame {frame} carries its own red"
        );
    }
}

#[test]
fn a_bad_value_is_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    // Each refusal names the bad value and writes no file.
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"source": source.to_string_lossy(), "output": "out", "colour_type": "cmyk"}),
            "cmyk",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "bit_depth": "24"}),
            "24",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "row_filter": "diagonal"}),
            "diagonal",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "interlace": "line"}),
            "line",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "compression_level": 10}),
            "10",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "frame_rate": "abc"}),
            "abc",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "frame_rate": 0}),
            "frame_rate",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "name_pattern": "frame.png"}),
            "names no frame",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "name_pattern": "frames/frame_{index}.png"}),
            "file name",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "first_frame": 2, "last_frame": 1}),
            "empty",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "last_frame": 9}),
            "past the last picture",
        ),
        (
            json!({"source": source.to_string_lossy(), "output": "out", "bogus": true}),
            "bogus",
        ),
        (json!({"output": "out"}), "source"),
    ];

    for (index, (request, needle)) in cases.into_iter().enumerate() {
        let mut request = request;
        let output = root.join(format!("refused-{index}"));
        if let Some(object) = request.as_object_mut() {
            object.insert("output".to_string(), json!(output.to_string_lossy()));
        }
        let payload = request.to_string();
        let error = cli_fails(&data, &["--png-sequence", &payload]);
        assert!(
            error.contains(needle),
            "the refusal of {request} names {needle:?}: {error}"
        );
        assert!(
            !output.exists(),
            "the refused export wrote no directory for {request}"
        );
    }
}

// ---------------------------------------------------------------------------
// The settings registry.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_registry_carries_the_operation() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    // With nothing saved, the operation's own defaults govern: the source
    // decides the colour type and the bit depth, and the published
    // built-in defaults (rgb, eight bits) do not ride into the request.
    let plain = root.join("plain");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": plain.to_string_lossy(),
        }),
    );
    assert_eq!(report["colour_type"], json!("rgba"));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["compression_level"], json!(6));

    // The saved compression level supplies the request's level.
    let answer = cli_ok(
        &data,
        &["--settings-set", "png_sequence.compression_level=9"],
    );
    assert_eq!(answer["key"], json!("png_sequence.compression_level"));
    assert_eq!(answer["value"], json!(9));
    let output = root.join("saved-level");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["compression_level"], json!(9));

    // The saved colour type and bit depth override what the source carries.
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.colour_type=rgb"]);
    assert_eq!(answer["key"], json!("png_sequence.colour_type"));
    assert_eq!(answer["value"], json!("rgb"));
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.bit_depth=8"]);
    assert_eq!(answer["key"], json!("png_sequence.bit_depth"));
    assert_eq!(answer["value"], json!("8"));
    let output = root.join("saved-rgb");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["colour_type"], json!("rgb"));
    assert_eq!(report["bit_depth"], json!(8));
    let image = decode(&output.join("frame_00000.png"));
    assert_eq!(
        image.components.len(),
        3,
        "the saved RGB setting took effect"
    );
    assert_eq!(component(&image, 0).bit_depth, 8);

    // The filter, the interlacing, the pattern and the rate are saved too.
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.row_filter=paeth"]);
    assert_eq!(answer["key"], json!("png_sequence.row_filter"));
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.interlace=adam7"]);
    assert_eq!(answer["key"], json!("png_sequence.interlace"));
    let answer = cli_ok(
        &data,
        &[
            "--settings-set",
            "png_sequence.name_pattern=seq_{index}.png",
        ],
    );
    assert_eq!(answer["key"], json!("png_sequence.name_pattern"));
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.frame_rate=30"]);
    assert_eq!(answer["key"], json!("png_sequence.frame_rate"));
    let answer = cli_ok(&data, &["--settings-set", "png_sequence.workers=2"]);
    assert_eq!(answer["key"], json!("png_sequence.workers"));

    let output = root.join("saved-rest");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["row_filter"], json!("paeth"));
    assert_eq!(report["interlace"], json!("adam7"));
    assert_eq!(report["frame_rate"], json!("30"));
    assert_eq!(
        directory_names(&output),
        vec![
            "seq_0.png".to_string(),
            "seq_1.png".to_string(),
            "seq_2.png".to_string(),
        ],
        "the saved pattern names the files"
    );
    assert_eq!(ihdr_field(&output.join("seq_0.png"), 28), 1, "interlaced");

    // The registry refuses a value outside the published choices.
    let error = cli_fails(&data, &["--settings-set", "png_sequence.colour_type=cmyk"]);
    assert!(
        error.contains("use one of"),
        "the registry refuses cmyk: {error}"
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
fn the_served_surface_exports_a_png_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());
    let output = root.join("frames");

    let server = Server::start(&data);

    // The operation is published with every field of its widget.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("png_sequence"))
        .cloned()
        .expect("the operation is published");
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "the tool carries its description"
    );
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "colour_type",
        "bit_depth",
        "compression_level",
        "row_filter",
        "interlace",
        "workers",
        "read_cache_frames",
        "name_pattern",
        "first_frame",
        "last_frame",
        "frame_rate",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["colour_type"]["enum"], json!(["rgb", "rgba"]));
    assert_eq!(properties["bit_depth"]["enum"], json!(["8", "16"]));
    assert_eq!(
        properties["row_filter"]["enum"],
        json!(["auto", "none", "sub", "up", "avg", "paeth"])
    );
    assert_eq!(properties["interlace"]["enum"], json!(["none", "adam7"]));
    assert_eq!(properties["compression_level"]["type"], json!("integer"));
    assert_eq!(properties["workers"]["type"], json!("integer"));
    assert_eq!(properties["read_cache_frames"]["type"], json!("integer"));

    // The served call exports the sequence and the files land on disk.
    let answer = server.call(
        "png_sequence",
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
    let result: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("the answer is JSON: {e}: {text}");
    });
    assert_eq!(result["frames"], json!(FRAMES));
    assert_eq!(result["colour_type"], json!("rgba"));
    assert_eq!(result["bit_depth"], json!(16));
    assert!(output.exists(), "the served export wrote its directory");
    assert_eq!(
        directory_names(&output),
        vec![
            "frame_00000.png".to_string(),
            "frame_00001.png".to_string(),
            "frame_00002.png".to_string(),
        ]
    );
    let image = decode(&output.join("frame_00000.png"));
    assert_eq!(image.components.len(), 4);
    let index = (0 * WIDTH + 0) as usize;
    assert_eq!(
        component(&image, 0).samples[index],
        i64::from(FRAME_REDS[0]),
        "the served export carries the first picture"
    );

    // A bad choice is refused on the served surface too.
    let (code, refusal) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "png_sequence",
            "arguments": {
                "source": source.to_string_lossy(),
                "output": root.join("refused").to_string_lossy(),
                "colour_type": "cmyk",
            }
        }
    }));
    assert!(
        code >= 400
            || refusal.get("error").is_some()
            || refusal["result"]["isError"] == json!(true),
        "the refused request fails cleanly: {refusal}"
    );
}

#[test]
fn extreme_frame_rate_returns_scoped_error_over_cli_and_rpc_without_blocking_other_tools() {
    let scratch = Scratch::new("rate-overflow-isolation");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    // 1. CLI: an extreme but valid JSON decimal frame_rate must return a scoped
    // error, never exit 101 with an overflow panic.
    let cli_out_dir = root.join("cli-overflow");
    let raw_payload = format!(
        r#"{{"source":{},"output":{},"frame_rate":18446744073709551615.1}}"#,
        serde_json::to_string(&source.to_string_lossy()).unwrap(),
        serde_json::to_string(&cli_out_dir.to_string_lossy()).unwrap(),
    );
    let output = command(&data, &["--png-sequence", &raw_payload])
        .output()
        .expect("the CLI runs");
    assert!(!output.status.success(), "overflowing frame_rate must fail");
    assert_ne!(
        output.status.code(),
        Some(101),
        "overflowing frame_rate must not panic: {}",
        combined(&output)
    );
    let stderr_text = combined(&output);
    assert!(
        stderr_text.contains("frame_rate"),
        "expected scoped frame_rate refusal: {stderr_text}"
    );
    assert!(
        !stderr_text.contains("attempt to add with overflow")
            && !stderr_text.contains("panicked at"),
        "must not panic: {stderr_text}"
    );

    // 2. Served RPC: 28 consecutive overflowing requests (past the 24-connection
    // ceiling) must each return a scoped failure without leaking connections or
    // blocking unrelated tools or valid exports.
    let server = Server::start(&data);
    let rpc_refused_dir = root.join("rpc-overflow");
    let bad_rate_value: Value = serde_json::from_str("18446744073709551615.1").unwrap();
    for id in 10..38u64 {
        let (code, reply) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "png_sequence",
                "arguments": {
                    "source": source.to_string_lossy(),
                    "output": rpc_refused_dir.to_string_lossy(),
                    "frame_rate": bad_rate_value,
                }
            }
        }));
        assert!(
            code >= 400
                || reply.get("error").is_some()
                || reply["result"]["isError"] == json!(true),
            "request {id} must fail cleanly with a scoped error: code={code} reply={reply}"
        );
    }

    // Unrelated tools/list must still answer completely.
    let tools = server.tools_list();
    assert!(
        tools["tools"]
            .as_array()
            .is_some_and(|list| list.iter().any(|t| t["name"] == json!("png_sequence"))),
        "tools/list must still answer after 28 scoped failures"
    );

    // A valid export on real material must still succeed cleanly afterward.
    let valid_dir = root.join("rpc-after-overflow");
    let answer = server.call(
        "png_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": valid_dir.to_string_lossy(),
            "workers": 2,
            "read_cache_frames": 6,
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(result["frames"], json!(FRAMES));
    assert_eq!(result["read_cache_frames"], json!(6));
    let image = decode(&valid_dir.join("frame_00000.png"));
    assert_eq!(component(&image, 0).samples[0], i64::from(FRAME_REDS[0]));
}

#[test]
fn read_cache_frames_is_configurable_via_cli_settings_and_resource_modes() {
    let scratch = Scratch::new("read-cache-frames");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_b64a(&source, &fixture_pictures());

    // Explicit CLI request value overrides automatic mode sizing.
    let explicit_dir = root.join("explicit");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": explicit_dir.to_string_lossy(),
            "read_cache_frames": 7,
            "workers": 2,
        }),
    );
    assert_eq!(report["read_cache_frames"], json!(7));
    assert_eq!(report["frames"], json!(FRAMES));
    let image = decode(&explicit_dir.join("frame_00001.png"));
    assert_eq!(component(&image, 0).samples[0], i64::from(FRAME_REDS[1]));

    // Automatic sizing follows the active resource mode: Standard (4) < Performance (16) < YOLO (>=32).
    let std_dir = root.join("mode-standard");
    let std_payload = json!({
        "source": source.to_string_lossy(),
        "output": std_dir.to_string_lossy(),
    })
    .to_string();
    let std_report = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--png-sequence",
            &std_payload,
        ],
    );
    assert_eq!(std_report["read_cache_frames"], json!(4));

    let perf_dir = root.join("mode-performance");
    let perf_payload = json!({
        "source": source.to_string_lossy(),
        "output": perf_dir.to_string_lossy(),
    })
    .to_string();
    let perf_report = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "performance",
            "--png-sequence",
            &perf_payload,
        ],
    );
    assert_eq!(perf_report["read_cache_frames"], json!(16));

    let yolo_dir = root.join("mode-yolo");
    let yolo_payload = json!({
        "source": source.to_string_lossy(),
        "output": yolo_dir.to_string_lossy(),
    })
    .to_string();
    let yolo_report = cli_ok(&data, &["--yolo", "--png-sequence", &yolo_payload]);
    assert!(
        yolo_report["read_cache_frames"].as_u64().unwrap_or(0) >= 32,
        "YOLO mode lifts the reader cache cap: {yolo_report}"
    );

    // Persisted settings registry value applies to subsequent runs.
    let answer = cli_ok(
        &data,
        &["--settings-set", "png_sequence.read_cache_frames=10"],
    );
    assert_eq!(answer["key"], json!("png_sequence.read_cache_frames"));
    assert_eq!(answer["value"], json!(10));

    let saved_dir = root.join("saved-cache");
    let saved_report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": saved_dir.to_string_lossy(),
        }),
    );
    assert_eq!(saved_report["read_cache_frames"], json!(10));

    // Invalid read_cache_frames values are refused on both settings and CLI.
    let settings_err = cli_fails(
        &data,
        &["--settings-set", "png_sequence.read_cache_frames=-3"],
    );
    assert!(!settings_err.is_empty());

    let bad_payload = json!({
        "source": source.to_string_lossy(),
        "output": root.join("bad-cache").to_string_lossy(),
        "read_cache_frames": "many",
    })
    .to_string();
    let cli_err = cli_fails(&data, &["--png-sequence", &bad_payload]);
    assert!(
        cli_err.contains("read_cache_frames"),
        "expected read_cache_frames refusal: {cli_err}"
    );
}
