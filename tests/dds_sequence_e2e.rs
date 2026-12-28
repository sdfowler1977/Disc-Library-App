//! End-to-end DDS texture sequence import and export on real media.
//!
//! The fixtures are real movies written by the product's own encoders, the
//! exports and imports are driven through the command line, the settings and
//! the served RPC surface, and the written textures are taken apart by a
//! reader this file owns, so the files are proved to hold the pictures that
//! went in rather than merely reported to.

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
use disc_library::time_remap::{Colour, Picture};

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const FRAMES: usize = 3;
const FPS: u32 = 24;

// ---------------------------------------------------------------------------
// The shapes of the files this feature writes, written down here a second
// time so the test never asks the product to grade its own homework.
// ---------------------------------------------------------------------------

/// The four bytes every DDS file starts with.
const DDS_MAGIC: u32 = 0x2053_4444;
/// The size of the signature that precedes the classic header.
const DDS_MAGIC_SIZE: usize = 4;
/// The size of the classic header that follows the magic.
const DDS_HEADER_SIZE: u32 = 124;
/// The size of the DirectX 10 extension header.
const DDS_HEADER_DXT10_SIZE: u32 = 20;
/// The four character code a classic header uses to point at the extension.
const DX10_FOURCC: u32 = 0x3031_5844;
/// The four character codes of the block compressions.
const DXT1_FOURCC: u32 = 0x3154_5844;
const DXT3_FOURCC: u32 = 0x3354_5844;
const DXT5_FOURCC: u32 = 0x3554_5844;
const ATI1_FOURCC: u32 = 0x3149_5441;
const ATI2_FOURCC: u32 = 0x3249_5441;
/// The DXGI formats of the compressions this feature carries.
const DXGI_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_R16G16B16A16_UNORM: u32 = 11;
const DXGI_B8G8R8A8_UNORM: u32 = 87;
const DXGI_BC1_UNORM: u32 = 70;
const DXGI_BC2_UNORM: u32 = 74;
const DXGI_BC3_UNORM: u32 = 77;
const DXGI_BC4_UNORM: u32 = 80;
const DXGI_BC5_UNORM: u32 = 83;
const DXGI_BC6H_UF16: u32 = 95;
const DXGI_BC7_UNORM: u32 = 98;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("dds-sequence-scratch")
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

/// The colour of one texel of a fixture picture, as sixteen bit samples.
///
/// Every picture is built from the two pure primaries on a two by two
/// checkerboard, so a four by four block always holds exactly two colours.
/// Both primaries quantise exactly through five six five, which is what lets
/// a block compressed texture be measured without a tolerance.
fn fixture_colour(frame: usize, x: u32, y: u32) -> (u16, u16, u16) {
    if ((x / 2) + (y / 2) + frame as u32) % 2 == 0 {
        (0xFFFF, 0x0000, 0x0000)
    } else {
        (0x0000, 0x0000, 0xFFFF)
    }
}

/// The alpha value of one texel of a fixture picture.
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
    let mut pixels = Vec::with_capacity(WIDTH as usize * HEIGHT as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (r, g, b) = fixture_colour(frame, x, y);
            pixels.push(Colour::new(r, g, b));
        }
    }
    let alpha = (0..(WIDTH as usize * HEIGHT as usize))
        .map(|index| fixture_alpha(frame, (index % WIDTH as usize) as u32))
        .collect();
    Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("the fixture picture is built")
}

/// The fixture pictures, one per frame.
fn fixture_pictures() -> Vec<Picture> {
    (0..FRAMES).map(fixture_picture).collect()
}

/// The eight bit sample of a sixteen bit one.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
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
// Reading the written textures back.
// ---------------------------------------------------------------------------

/// One texture read back from the disk.
struct Dds {
    width: u32,
    height: u32,
    mip_count: u32,
    /// The four character code of the classic header, when it carries one.
    fourcc: Option<u32>,
    /// The masks of the classic header: red, green, blue then alpha.
    masks: [u32; 4],
    /// Whether the file carries a DirectX 10 extension header.
    dx10: bool,
    /// The DXGI format the extension header names, when there is one.
    dxgi_format: u32,
    /// The base level decoded to eight eight eight eight RGBA.
    rgba: Vec<u8>,
    /// The whole file, so a test can measure what it holds.
    bytes: Vec<u8>,
}

impl Dds {
    /// The eight bit colour of one texel of the base level.
    fn texel(&self, x: u32, y: u32) -> [u8; 4] {
        let at = (y * self.width + x) as usize * 4;
        [self.rgba[at], self.rgba[at + 1], self.rgba[at + 2], self.rgba[at + 3]]
    }
}

/// Expands a five six five endpoint into eight bit colour.
fn from_rgb565(value: u16) -> [u8; 3] {
    let red = (value >> 11) & 0x1f;
    let green = (value >> 5) & 0x3f;
    let blue = value & 0x1f;
    [
        ((red << 3) | (red >> 2)) as u8,
        ((green << 2) | (green >> 4)) as u8,
        ((blue << 3) | (blue >> 2)) as u8,
    ]
}

/// The four colour palette a block compression names its texels with.
fn colour_palette(first: [u8; 3], second: [u8; 3]) -> [[u8; 3]; 4] {
    let mix = |a: u32, b: u32| ((a + b) / 2) as u8;
    [
        first,
        second,
        [
            mix(u32::from(first[0]), u32::from(second[0])),
            mix(u32::from(first[1]), u32::from(second[1])),
            mix(u32::from(first[2]), u32::from(second[2])),
        ],
        [
            mix(u32::from(second[0]), u32::from(first[0])),
            mix(u32::from(second[1]), u32::from(first[1])),
            mix(u32::from(second[2]), u32::from(first[2])),
        ],
    ]
}

/// The eight alpha values a three bit selector of a block can name.
fn alpha_palette(alpha0: u8, alpha1: u8) -> [u8; 8] {
    let a0 = u32::from(alpha0);
    let a1 = u32::from(alpha1);
    let mut palette = [0u8; 8];
    palette[0] = alpha0;
    palette[1] = alpha1;
    if alpha0 > alpha1 {
        for (slot, weights) in [(2, (6, 1)), (3, (5, 2)), (4, (4, 3)), (5, (3, 4)), (6, (2, 5)), (7, (1, 6))] {
            palette[slot] = ((weights.0 * a0 + weights.1 * a1) / 7) as u8;
        }
    } else {
        for (slot, weights) in [(2, (4, 1)), (3, (3, 2)), (4, (2, 3)), (5, (1, 4))] {
            palette[slot] = ((weights.0 * a0 + weights.1 * a1) / 5) as u8;
        }
        palette[6] = 0;
        palette[7] = 255;
    }
    palette
}

/// Reads the eight byte colour block of a block compression.
fn read_colour_block(bytes: &[u8], at: usize) -> ([[u8; 3]; 4], u32) {
    let c0 = u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap());
    let c1 = u16::from_le_bytes(bytes[at + 2..at + 4].try_into().unwrap());
    let selectors = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
    let palette = colour_palette(from_rgb565(c0), from_rgb565(c1));
    (palette, selectors)
}

/// Reads one block compressed level into eight eight eight eight RGBA.
fn decode_blocks(
    bytes: &[u8],
    at: usize,
    width: u32,
    height: u32,
    fourcc: u32,
) -> Vec<u8> {
    let blocks_x = width.div_ceil(4) as usize;
    let blocks_y = height.div_ceil(4) as usize;
    let block_bytes = match fourcc {
        DXT1_FOURCC => 8,
        DXT3_FOURCC | DXT5_FOURCC => 16,
        other => panic!("the block format {other:08x} is not one this test knows"),
    };
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let base = at + (by * blocks_x + bx) * block_bytes;
            let colour_at = if block_bytes == 8 { base } else { base + 8 };
            let (palette, selectors) = read_colour_block(bytes, colour_at);
            // The explicit four bit alpha of a block three or block five.
            let explicit_alpha: Option<Vec<u8>> = match fourcc {
                DXT3_FOURCC => Some(
                    (0..16)
                        .map(|index| {
                            let nibble = if index % 2 == 0 {
                                bytes[base + index / 2] & 0x0f
                            } else {
                                bytes[base + index / 2] >> 4
                            };
                            (u32::from(nibble) * 255 / 15) as u8
                        })
                        .collect(),
                ),
                DXT5_FOURCC => {
                    let alpha0 = bytes[base];
                    let alpha1 = bytes[base + 1];
                    // The selectors are forty eight bits wide, which is six
                    // bytes rather than one whole word.
                    let mut packed = [0u8; 8];
                    packed[..6].copy_from_slice(&bytes[base + 2..base + 8]);
                    let packed = u64::from_le_bytes(packed);
                    let palette = alpha_palette(alpha0, alpha1);
                    Some(
                        (0..16)
                            .map(|index| {
                                let pick = ((packed >> (3 * index)) & 7) as usize;
                                palette[pick]
                            })
                            .collect(),
                    )
                }
                _ => None,
            };
            for index in 0..16 {
                let x = bx as u32 * 4 + (index % 4) as u32;
                let y = by as u32 * 4 + (index / 4) as u32;
                if x >= width || y >= height {
                    continue;
                }
                let pick = ((selectors >> (2 * index)) & 3) as usize;
                let colour = palette[pick];
                let to = (y * width + x) as usize * 4;
                rgba[to] = colour[0];
                rgba[to + 1] = colour[1];
                rgba[to + 2] = colour[2];
                rgba[to + 3] = explicit_alpha
                    .as_ref()
                    .map(|plane| plane[index])
                    .unwrap_or(255);
            }
        }
    }
    rgba
}

/// Reads one uncompressed level into eight eight eight eight RGBA.
fn decode_masks(
    bytes: &[u8],
    at: usize,
    width: u32,
    height: u32,
    masks: [u32; 4],
) -> Vec<u8> {
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let base = at + (y * width as usize + x) * 4;
            let raw = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
            let to = (y * width as usize + x) * 4;
            for (channel, mask) in masks.iter().enumerate() {
                assert_ne!(*mask, 0, "the header names a channel that is not there");
                let shift = mask.trailing_zeros();
                let bits = mask.count_ones();
                assert_eq!(shift % 8, 0, "a mask runs across whole bytes");
                let value = (raw & mask) >> shift;
                rgba[to + channel] = if bits >= 8 {
                    value as u8
                } else {
                    // Stretch a narrow field across a whole byte.
                    ((u32::from(value) * 255) / ((1u32 << bits) - 1)) as u8
                };
            }
        }
    }
    rgba
}

/// Read a texture file and pull it apart.
fn read_dds(path: &Path) -> Dds {
    let bytes = fs::read(path).expect("the texture is read");
    assert!(
        bytes.len() >= 128,
        "a texture carries at least a magic and a classic header"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        DDS_MAGIC,
        "the file starts with the DDS signature"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        DDS_HEADER_SIZE,
        "the header names its own size"
    );
    let height = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let width = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let mip_count = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    assert!(width > 0 && height > 0, "the texture has a shape");
    assert!(mip_count >= 1, "the texture carries at least its base level");
    // The pixel format sits at the tail of the classic header, which itself
    // sits behind the signature.
    let format_at = (DDS_MAGIC_SIZE + DDS_HEADER_SIZE as usize - 52);
    assert_eq!(
        u32::from_le_bytes(bytes[format_at..format_at + 4].try_into().unwrap()),
        32,
        "the pixel format is the size it claims"
    );
    let fourcc = u32::from_le_bytes(bytes[format_at + 8..format_at + 12].try_into().unwrap());
    let masks = [
        u32::from_le_bytes(bytes[format_at + 16..format_at + 20].try_into().unwrap()),
        u32::from_le_bytes(bytes[format_at + 20..format_at + 24].try_into().unwrap()),
        u32::from_le_bytes(bytes[format_at + 24..format_at + 28].try_into().unwrap()),
        u32::from_le_bytes(bytes[format_at + 28..format_at + 32].try_into().unwrap()),
    ];
    let dx10 = fourcc == DX10_FOURCC;
    let mut dxgi_format = 0;
    let extension_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE as usize;
    let mut data_at = extension_at;
    if dx10 {
        assert!(
            bytes.len() >= extension_at + DDS_HEADER_DXT10_SIZE as usize,
            "a DirectX 10 texture carries its extension header"
        );
        dxgi_format =
            u32::from_le_bytes(bytes[extension_at..extension_at + 4].try_into().unwrap());
        data_at = extension_at + DDS_HEADER_DXT10_SIZE as usize;
    }
    let rgba = if dx10 {
        match dxgi_format {
            DXGI_B8G8R8A8_UNORM => decode_masks(&bytes, data_at, width, height, masks),
            DXGI_BC1_UNORM => decode_blocks(&bytes, data_at, width, height, DXT1_FOURCC),
            DXGI_BC2_UNORM => decode_blocks(&bytes, data_at, width, height, DXT3_FOURCC),
            DXGI_BC3_UNORM => decode_blocks(&bytes, data_at, width, height, DXT5_FOURCC),
            other => panic!("the extension header names the unknown DXGI format {other}"),
        }
    } else if fourcc == 0 {
        decode_masks(&bytes, data_at, width, height, masks)
    } else {
        decode_blocks(&bytes, data_at, width, height, fourcc)
    };
    Dds {
        width,
        height,
        mip_count,
        fourcc: if fourcc == 0 { None } else { Some(fourcc) },
        masks,
        dx10,
        dxgi_format,
        rgba,
        bytes,
    }
}

/// The bytes one level of a texture of the given shape holds.
fn level_bytes(fourcc: Option<u32>, width: u32, height: u32) -> u64 {
    let blocks = |edge: u32| u64::from(edge.div_ceil(4));
    match fourcc {
        Some(DXT1_FOURCC) => blocks(width) * blocks(height) * 8,
        Some(DXT3_FOURCC) | Some(DXT5_FOURCC) => blocks(width) * blocks(height) * 16,
        _ => u64::from(width) * u64::from(height) * 4,
    }
}

/// The number of levels a whole mipmap chain of a texture holds.
fn mipmap_count(width: u32, height: u32) -> u32 {
    let mut levels = 1;
    let mut edge = width.max(height);
    while edge > 1 {
        edge /= 2;
        levels += 1;
    }
    levels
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
        "DISC_LIBRARY_DDS_SEQUENCE",
        "DISC_LIBRARY_DDS_SEQUENCE_COMPRESSION",
        "DISC_LIBRARY_DDS_SEQUENCE_HEADER",
        "DISC_LIBRARY_DDS_SEQUENCE_MIPMAPS",
        "DISC_LIBRARY_DDS_SEQUENCE_ALPHA",
        "DISC_LIBRARY_DDS_SEQUENCE_FRAME_START",
        "DISC_LIBRARY_DDS_SEQUENCE_FRAME_END",
        "DISC_LIBRARY_DDS_SEQUENCE_FPS",
        "DISC_LIBRARY_DDS_SEQUENCE_DENOMINATOR",
        "DISC_LIBRARY_DDS_SEQUENCE_PREFIX",
        "DISC_LIBRARY_DDS_SEQUENCE_START_NUMBER",
        "DISC_LIBRARY_DDS_SEQUENCE_DIGITS",
        "DISC_LIBRARY_DDS_SEQUENCE_OVERWRITE",
        "DISC_LIBRARY_DDS_SEQUENCE_WORKERS",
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
fn dds(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--dds-sequence", &payload])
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

/// Write a fixture movie and export it, returning the folder it wrote into.
fn export_fixture(label: &str, request: Value) -> (Scratch, PathBuf, PathBuf, Value) {
    let scratch = Scratch::new(label);
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");
    let mut request = request;
    let object = request.as_object_mut().expect("the request is an object");
    object.insert("source".to_owned(), json!(source.to_string_lossy().to_string()));
    object.insert("output".to_owned(), json!(output.to_string_lossy().to_string()));
    let answer = dds(&data, request);
    (scratch, root, output, answer)
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_one_texture_a_frame() {
    let (_scratch, _root, output, answer) = export_fixture("frames", json!({}));
    assert_eq!(answer["operation"], json!("dds_sequence"));
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert_eq!(answer["compression"], json!("uncompressed_rgba"));
    assert_eq!(answer["header"], json!("classic"));
    assert_eq!(answer["mipmaps"], json!(false));
    assert_eq!(answer["mip_levels"], json!(1));
    assert_eq!(answer["alpha"], json!("source"));
    assert_eq!(answer["first_file"], json!("frame0001.dds"));
    assert_eq!(answer["last_file"], json!("frame0003.dds"));

    let names = files_in(&output);
    assert_eq!(
        names,
        vec![
            "frame0001.dds".to_owned(),
            "frame0002.dds".to_owned(),
            "frame0003.dds".to_owned()
        ],
        "the folder holds one texture a frame"
    );

    for (index, name) in names.iter().enumerate() {
        let texture = read_dds(&output.join(name));
        assert_eq!(texture.width, WIDTH);
        assert_eq!(texture.height, HEIGHT);
        assert_eq!(texture.mip_count, 1, "no mipmap chain was asked for");
        assert!(!texture.dx10, "the default header is the classic one");
        assert_eq!(
            texture.fourcc,
            None,
            "an uncompressed texture describes itself with masks alone"
        );
        assert_eq!(
            texture.bytes.len() as u64,
            128 + level_bytes(None, WIDTH, HEIGHT),
            "the file holds a header and one uncompressed level"
        );
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let (r, g, b) = fixture_colour(index, x, y);
                let expected = [
                    to_byte(r),
                    to_byte(g),
                    to_byte(b),
                    to_byte(fixture_alpha(index, x)),
                ];
                assert_eq!(
                    texture.texel(x, y),
                    expected,
                    "frame {index} texel {x} by {y} keeps its picture"
                );
            }
        }
    }
}

#[test]
fn the_naming_and_the_frame_range_are_chosen_by_the_caller() {
    let (_scratch, _root, output, answer) = export_fixture(
        "naming",
        json!({
            "prefix": "shot-",
            "start_number": 10,
            "digits": 3,
            "frame_start": 1,
            "frame_end": 2,
        }),
    );
    assert_eq!(answer["prefix"], json!("shot-"));
    assert_eq!(answer["start_number"], json!(10));
    assert_eq!(answer["digits"], json!(3));
    assert_eq!(answer["frame_start"], json!(1));
    assert_eq!(answer["frame_end"], json!(2));
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["first_file"], json!("shot-010.dds"));
    assert_eq!(answer["last_file"], json!("shot-011.dds"));
    assert_eq!(
        files_in(&output),
        vec!["shot-010.dds".to_owned(), "shot-011.dds".to_owned()],
        "the folder holds exactly the frames that were asked for"
    );
    // The second frame of the source is the one written under the first name.
    let texture = read_dds(&output.join("shot-010.dds"));
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (r, g, b) = fixture_colour(1, x, y);
            assert_eq!(
                texture.texel(x, y),
                [to_byte(r), to_byte(g), to_byte(b), to_byte(fixture_alpha(1, x))],
                "the first file carries the second frame of the source"
            );
        }
    }
}

#[test]
fn the_block_compressions_write_their_own_blocks() {
    for (name, fourcc, block_bytes) in [
        ("bc1", DXT1_FOURCC, 8u64),
        ("bc2", DXT3_FOURCC, 16),
        ("bc3", DXT5_FOURCC, 16),
    ] {
        let (_scratch, _root, output, answer) =
            export_fixture(&format!("block-{name}"), json!({ "compression": name }));
        assert_eq!(answer["compression"], json!(name));
        assert_eq!(answer["mip_levels"], json!(1));
        let names = files_in(&output);
        assert_eq!(names.len(), FRAMES, "every frame is written");
        for (index, file) in names.iter().enumerate() {
            let texture = read_dds(&output.join(file));
            assert_eq!(
                texture.fourcc,
                Some(fourcc),
                "the classic header of {file} names {name}"
            );
            assert!(!texture.dx10, "the default header is the classic one");
            assert_eq!(
                texture.bytes.len() as u64,
                128 + level_bytes(Some(fourcc), WIDTH, HEIGHT),
                "the {name} file holds a header and one level of {block_bytes} byte blocks"
            );
            // Both primaries of every block survive the compression exactly.
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let (r, g, b) = fixture_colour(index, x, y);
                    let pixel = texture.texel(x, y);
                    assert_eq!(
                        [pixel[0], pixel[1], pixel[2]],
                        [to_byte(r), to_byte(g), to_byte(b)],
                        "the {name} texel {x} by {y} of frame {index} keeps its colour"
                    );
                }
            }
            // A block one carries no plane at all, so every texel comes back
            // fully covered. The other two carry a quantised plane: an opaque
            // frame keeps it exactly, and a frame that fades across its width
            // arrives close to the picture that went in.
            for x in 0..WIDTH {
                let expected = to_byte(fixture_alpha(index, x));
                let got = texture.texel(x, 0)[3];
                if name == "bc1" {
                    assert_eq!(
                        got, 255,
                        "the bc1 texel {x} of frame {index} has no plane to carry"
                    );
                } else if index == 0 {
                    assert_eq!(
                        got, expected,
                        "the {name} texel {x} of the opaque frame keeps its alpha"
                    );
                } else {
                    let difference = i32::from(got) - i32::from(expected);
                    assert!(
                        difference.abs() <= 32,
                        "the {name} texel {x} of frame {index} keeps its alpha: {got} against {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_dx10_header_names_the_format_it_carries() {
    for (name, dxgi) in [
        ("uncompressed_rgba", DXGI_B8G8R8A8_UNORM),
        ("bc1", DXGI_BC1_UNORM),
        ("bc2", DXGI_BC2_UNORM),
        ("bc3", DXGI_BC3_UNORM),
    ] {
        let (_scratch, _root, output, answer) = export_fixture(
            &format!("dx10-{name}"),
            json!({ "compression": name, "header": "dx10" }),
        );
        assert_eq!(answer["header"], json!("dx10"));
        assert_eq!(answer["compression"], json!(name));
        let texture = read_dds(&output.join("frame0001.dds"));
        assert!(texture.dx10, "the {name} texture carries an extension header");
        assert_eq!(
            texture.fourcc,
            Some(DX10_FOURCC),
            "the classic header of a {name} texture points at the extension"
        );
        assert_eq!(texture.dxgi_format, dxgi, "the extension header names {name}");
        assert_eq!(texture.width, WIDTH);
        assert_eq!(texture.height, HEIGHT);
        assert_eq!(texture.mip_count, 1);
        let fourcc = match name {
            "bc1" => DXT1_FOURCC,
            "bc2" => DXT3_FOURCC,
            "bc3" => DXT5_FOURCC,
            _ => 0,
        };
        assert_eq!(
            texture.bytes.len() as u64,
            128 + DDS_HEADER_DXT10_SIZE as u64 + level_bytes(
                if fourcc == 0 { None } else { Some(fourcc) },
                WIDTH,
                HEIGHT
            ),
            "the {name} texture holds both headers and one level"
        );
    }
}

#[test]
fn the_mipmap_chain_is_written_when_it_is_asked_for() {
    let (_scratch, _root, output, answer) =
        export_fixture("mipmaps", json!({ "mipmaps": true }));
    assert_eq!(answer["mipmaps"], json!(true));
    assert_eq!(answer["mip_levels"], json!(mipmap_count(WIDTH, HEIGHT)));

    let texture = read_dds(&output.join("frame0001.dds"));
    assert_eq!(texture.mip_count, mipmap_count(WIDTH, HEIGHT));
    // The chain holds every level down to a single texel, and each level is
    // half as wide and as tall as the one before it.
    let mut expected = 128u64;
    let mut width = WIDTH;
    let mut height = HEIGHT;
    loop {
        expected += level_bytes(None, width, height);
        if width == 1 && height == 1 {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    assert_eq!(
        texture.bytes.len() as u64,
        expected,
        "the file holds the whole chain and nothing else"
    );
    // Every frame of the sequence carries the chain, not only the first.
    assert_eq!(files_in(&output).len(), FRAMES);
    for name in files_in(&output) {
        assert_eq!(read_dds(&output.join(&name)).mip_count, texture.mip_count);
    }
}

#[test]
fn the_alpha_modes_write_what_they_promise() {
    // Opaque: every texel is fully covered whatever the source carried.
    let (_scratch, _root, output, answer) =
        export_fixture("opaque", json!({ "alpha": "opaque" }));
    assert_eq!(answer["alpha"], json!("opaque"));
    for (index, name) in files_in(&output).iter().enumerate() {
        let texture = read_dds(&output.join(name));
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let (r, g, b) = fixture_colour(index, x, y);
                assert_eq!(
                    texture.texel(x, y),
                    [to_byte(r), to_byte(g), to_byte(b), 255],
                    "frame {index} texel {x} by {y} is fully covered"
                );
            }
        }
    }

    // Premultiplied: the colour of every texel is scaled by its coverage.
    let (_scratch, _root, output, answer) =
        export_fixture("premultiplied", json!({ "alpha": "premultiplied" }));
    assert_eq!(answer["alpha"], json!("premultiplied"));
    for (index, name) in files_in(&output).iter().enumerate() {
        let texture = read_dds(&output.join(name));
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let (r, g, b) = fixture_colour(index, x, y);
                let coverage = u32::from(to_byte(fixture_alpha(index, x)));
                let pixel = texture.texel(x, y);
                assert_eq!(
                    u32::from(pixel[3]),
                    coverage,
                    "frame {index} texel {x} by {y} keeps its coverage"
                );
                for channel in 0..3 {
                    let source = [to_byte(r), to_byte(g), to_byte(b)][channel];
                    let expected = (u32::from(source) * coverage / 255) as u8;
                    assert_eq!(
                        pixel[channel], expected,
                        "frame {index} texel {x} by {y} channel {channel} is scaled by its coverage"
                    );
                }
            }
        }
    }
}

#[test]
fn the_import_reads_a_folder_of_textures_back_into_a_movie() {
    let scratch = Scratch::new("import");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Export the sequence first, so the import reads files this feature wrote.
    let folder = root.join("textures");
    let exported = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": folder.to_string_lossy(),
        }),
    );
    assert_eq!(exported["frames"], json!(FRAMES as u64));
    assert_eq!(files_in(&folder).len(), FRAMES);

    let movie = root.join("back.mov");
    let answer = dds(
        &data,
        json!({
            "action": "import",
            "folder": folder.to_string_lossy(),
            "output": movie.to_string_lossy(),
            "fps": 24_000,
            "denominator": 1_001,
        }),
    );
    assert_eq!(answer["operation"], json!("dds_sequence"));
    assert_eq!(answer["action"], json!("import"));
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(answer["width"], json!(WIDTH as u64));
    assert_eq!(answer["height"], json!(HEIGHT as u64));
    assert_eq!(answer["compression"], json!("uncompressed_rgba"));
    assert_eq!(answer["codec"], json!("uncompressed_rgba"));
    assert_eq!(answer["fps"], json!("24000/1001"));
    assert_eq!(answer["fps_num"], json!(24_000));
    assert_eq!(answer["fps_den"], json!(1_001));
    assert_eq!(answer["alpha_preserved"], json!(true));
    assert!(movie.is_file(), "the import wrote a movie");

    // The movie is read back by the product's own container reader, proving
    // exact dimensions, rational frame rate, and preserved alpha pixels.
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&movie)
        .expect("the imported movie is read back");
    let video = tracks
        .iter()
        .find(|track| track.handler == *b"vide")
        .expect("the imported movie carries a video track");
    assert_eq!(video.width, WIDTH, "default lossless import keeps exact texture width");
    assert_eq!(video.height, HEIGHT, "default lossless import keeps exact texture height");
    assert_eq!(video.sizes.len(), FRAMES, "the movie holds one sample a frame");
    assert_eq!(video.codec, "b64a", "default import preserves full RGBA precision and alpha");
    assert_eq!(video.timescale, 24_000, "rational fps numerator is preserved in timescale");
    assert_eq!(video.sample_delta, 1_001, "rational fps denominator is preserved in sample_delta");

    // Verify per-texel alpha and colour inside the written b64a samples!
    let mut file = fs::File::open(&movie).expect("movie opens");
    for frame_idx in 0..FRAMES {
        let sample = disc_library::media_pipeline::mp4::read_sample(&mut file, video, frame_idx)
            .expect("b64a sample reads");
        assert_eq!(sample.len(), (WIDTH * HEIGHT * 8) as usize);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let off = ((y * WIDTH + x) as usize) * 8;
                let a = u16::from_be_bytes([sample[off], sample[off + 1]]);
                let r = u16::from_be_bytes([sample[off + 2], sample[off + 3]]);
                let g = u16::from_be_bytes([sample[off + 4], sample[off + 5]]);
                let b = u16::from_be_bytes([sample[off + 6], sample[off + 7]]);
                let (er, eg, eb) = fixture_colour(frame_idx, x, y);
                let ea = to_byte(fixture_alpha(frame_idx, x));
                assert_eq!(to_byte(a), ea, "frame {frame_idx} ({x},{y}) alpha survived import");
                assert_eq!(to_byte(r), to_byte(er), "frame {frame_idx} ({x},{y}) red survived import");
                assert_eq!(to_byte(g), to_byte(eg), "frame {frame_idx} ({x},{y}) green survived import");
                assert_eq!(to_byte(b), to_byte(eb), "frame {frame_idx} ({x},{y}) blue survived import");
            }
        }
    }
}

#[test]
fn the_import_refuses_a_folder_that_is_not_there() {
    let scratch = Scratch::new("import-missing");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let movie = root.join("back.mp4");
    let error = cli_fails(
        &data,
        &[
            "--dds-sequence",
            &json!({
                "action": "import",
                "folder": root.join("nothing-here").to_string_lossy(),
                "output": movie.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("nothing-here") || error.contains("texture"),
        "the refusal says what is missing: {error}"
    );
    assert!(!movie.exists(), "a refused import writes no movie");
}

// ---------------------------------------------------------------------------
// Settings, the command line and the served surface.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_carry_the_shape_of_the_sequence() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();

    // Every field of the operation is a setting, and each one answers. A
    // choice or a name comes back as text and a count as a number, which is
    // the shape the surface reads it in.
    for (key, argument, expected) in [
        ("dds_sequence.compression", "uncompressed_rgba", json!("uncompressed_rgba")),
        ("dds_sequence.header", "classic", json!("classic")),
        ("dds_sequence.alpha", "source", json!("source")),
        ("dds_sequence.prefix", "frame", json!("frame")),
        ("dds_sequence.fps", "24", json!(24)),
        ("dds_sequence.denominator", "1001", json!(1001)),
        ("dds_sequence.start_number", "7", json!(7)),
        ("dds_sequence.digits", "4", json!(4)),
        ("dds_sequence.frame_start", "2", json!(2)),
        ("dds_sequence.workers", "3", json!(3)),
        // The last frame of a range is a name rather than a count, because an
        // empty one means "to the end of the source".
        ("dds_sequence.frame_end", "9", json!("9")),
    ] {
        let answer = cli_ok(&data, &["--settings-set", &format!("{key}={argument}")]);
        assert_eq!(answer["key"], json!(key), "{key} is a setting of the product");
        assert_eq!(answer["value"], expected, "{key} accepts {argument}");
        let read = cli_ok(&data, &["--settings-get", key]);
        assert_eq!(read["value"], expected, "{key} is read back");
    }
    for key in ["dds_sequence.mipmaps", "dds_sequence.overwrite"] {
        let answer = cli_ok(&data, &["--settings-set", &format!("{key}=true")]);
        assert_eq!(answer["value"], json!(true), "{key} accepts true");
        let read = cli_ok(&data, &["--settings-get", key]);
        assert_eq!(read["value"], json!(true), "{key} is read back");
    }

    // A value the format does not carry is refused, and the refusal names the
    // setting and the choices it has.
    for (key, value, choices) in [
        ("dds_sequence.compression", "bc9", "uncompressed_rgba, uncompressed_rgba16, uncompressed_rgba16f, bc1, bc2, bc3, bc4, bc5, bc6, bc7"),
        ("dds_sequence.header", "dx11", "classic, dx10"),
        ("dds_sequence.alpha", "additive", "source, opaque, premultiplied"),
        ("dds_sequence.import_codec", "vp9", "auto, uncompressed_rgba, prores_4444, prores_4444_xq, h264"),
    ] {
        let error = cli_fails(&data, &["--settings-set", &format!("{key}={value}")]);
        assert!(
            error.contains(key) && error.contains("refused") && error.contains(choices),
            "{key}={value} is refused with its choices: {error}"
        );
    }

    // The shape the settings hold is the shape the operation writes.
    cli_ok(&data, &["--settings-set", "dds_sequence.compression=bc1"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.header=dx10"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.mipmaps=true"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.prefix=shot"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.digits=2"]);
    // The rate and the range are settings of their own, and the values the
    // loop above proved are accepted are not the ones this export can carry:
    // twenty four over one thousand and one frames a second is far slower
    // than a three frame source runs, and a range that starts on the second
    // frame and reaches past the third holds nothing either. Both go back to
    // a rate and a range the fixture source really carries.
    cli_ok(&data, &["--settings-set", "dds_sequence.fps=24"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.denominator=1"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.frame_start=0"]);
    cli_ok(&data, &["--settings-set", "dds_sequence.frame_end="]);

    let root = scratch.path().to_path_buf();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");
    // The folder a sequence is written into is a request of its own rather
    // than a setting, so it is named here even though every other field of
    // the operation comes from the saved settings.
    let answer = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(
        answer["compression"], json!("bc1"),
        "the compression setting reaches the operation"
    );
    assert_eq!(answer["header"], json!("dx10"), "the header setting reaches the operation");
    assert_eq!(answer["mipmaps"], json!(true), "the mipmap setting reaches the operation");
    assert_eq!(answer["mip_levels"], json!(mipmap_count(WIDTH, HEIGHT)));
    assert_eq!(answer["prefix"], json!("shot"), "the naming setting reaches the operation");
    assert_eq!(answer["digits"], json!(2), "the naming setting reaches the operation");
    let names = files_in(&output);
    assert_eq!(names.len(), FRAMES);
    assert_eq!(
        names[0], "shot07.dds",
        "the files are named by the settings, from the number the settings hold"
    );
    let texture = read_dds(&output.join(&names[0]));
    assert!(texture.dx10, "the header setting reaches the file");
    assert_eq!(texture.dxgi_format, DXGI_BC1_UNORM);
    assert_eq!(texture.mip_count, mipmap_count(WIDTH, HEIGHT));
}

/// A served surface, started by the product itself on a port of its choosing.
struct Server {
    child: Child,
    address: String,
    key: String,
    id: AtomicU64,
}

impl Server {
    fn new(data: &Path) -> Server {
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the product serves");
        let address = {
            let stdout = child.stdout.as_mut().expect("the server's stdout");
            let mut line = String::new();
            BufReader::new(stdout)
                .read_line(&mut line)
                .expect("the served address is read");
            line.trim().to_string()
        };
        assert!(address.starts_with("http://"), "the server announces an address");
        let mut key_path = data.to_path_buf();
        key_path.push("server.key");
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            match fs::read_to_string(&key_path) {
                Ok(text) if !text.trim().is_empty() => break,
                _ => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the server writes its key"
                    );
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
        let key = fs::read_to_string(&key_path).expect("the key is read").trim().to_string();
        Server { child, address, key, id: AtomicU64::new(0) }
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let id = self.id.fetch_add(1, Ordering::SeqCst) + 1;
        let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}});
        self.post(&request)
    }

    fn tools_list(&self) -> Value {
        self.post(&json!({"jsonrpc":"2.0","id":0,"method":"tools/list","params":{}}))
    }

    fn post(&self, request: &Value) -> Value {
        let body = request.to_string();
        // The address the surface announces carries a scheme and may carry a
        // path; a socket takes the host and the port alone.
        let authority = self
            .address
            .trim_start_matches("http://")
            .split('/')
            .next()
            .unwrap_or_default()
            .to_owned();
        let url = format!("{authority}/mcp");
        let mut stream = TcpStream::connect(&authority)
            .unwrap_or_else(|e| panic!("the served surface answers on {authority}: {e}"));
        stream.set_read_timeout(Some(Duration::from_secs(600))).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            authority,
            self.key,
            body.len(),
            body
        )
        .expect("the request is written");
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .expect("the served surface answers");
        let text = String::from_utf8_lossy(&raw).replace("\r\n", "\n");
        let (_, payload) = text
            .split_once("\n\n")
            .unwrap_or_else(|| panic!("the served surface answers with a body: {text}"));
        serde_json::from_str(payload.trim())
            .unwrap_or_else(|e| panic!("the served surface answers with JSON: {e}: {payload}"))
    }

    fn result(&self, value: Value) -> Value {
        let structured = value["result"]["structuredContent"].clone();
        if !structured.is_null() {
            return structured;
        }
        value["result"]["content"]
            .as_array()
            .and_then(|content| content.first())
            .and_then(|text| text["text"].as_str())
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .unwrap_or_else(|| panic!("no structured content: {value}"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port is found");
    listener.local_addr().unwrap().port().to_string()
}

#[test]
fn the_served_surface_writes_the_dds_sequence() {
    let scratch = Scratch::new("served");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();

    // The line the first line of a settings file opens, so the surface is
    // served at all.
    let mut settings = data.clone();
    settings.push("settings");
    fs::write(
        &settings,
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings file is seeded");

    let server = Server::new(&data);

    // The operation is published, and what it publishes is what it reads.
    let tools = server.tools_list();
    let published = tools["result"]["tools"]
        .as_array()
        .expect("the tools are listed")
        .iter()
        .find(|tool| tool["name"] == json!("dds_sequence"))
        .unwrap_or_else(|| panic!("the tools list: {tools}"));
    let schema = &published["inputSchema"]["properties"];
    assert_eq!(
        schema["compression"]["enum"],
        json!([
            "uncompressed_rgba",
            "uncompressed_rgba16",
            "uncompressed_rgba16f",
            "bc1",
            "bc2",
            "bc3",
            "bc4",
            "bc5",
            "bc6",
            "bc7"
        ]),
        "the served surface publishes the compressions it carries"
    );
    assert_eq!(
        schema["import_codec"]["enum"],
        json!(["auto", "uncompressed_rgba", "prores_4444", "prores_4444_xq", "h264"]),
        "the served surface publishes the import codecs it carries"
    );
    assert_eq!(
        schema["header"]["enum"],
        json!(["classic", "dx10"]),
        "the served surface publishes the header styles it writes"
    );
    assert_eq!(
        schema["alpha"]["enum"],
        json!(["source", "opaque", "premultiplied"]),
        "the served surface publishes the alpha handling it offers"
    );
    assert_eq!(
        schema["action"]["enum"],
        json!(["export", "import", "status"]),
        "the served surface publishes the actions of the operation"
    );
    for key in ["source", "output", "folder", "compression", "header", "mipmaps", "alpha"] {
        assert!(
            schema[key].is_object(),
            "the served surface publishes {key}"
        );
    }

    // The status action answers over the wire without touching a file.
    let status = server.result(server.call("dds_sequence", json!({"action": "status"})));
    assert_eq!(status["operation"], json!("dds_sequence"));
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["compression"], json!("uncompressed_rgba"));

    // A real export over the wire writes real textures.
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());
    let output = root.join("out");
    let exported = server.result(
        server.call(
            "dds_sequence",
            json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "compression": "bc3",
                "header": "dx10",
            }),
        ),
    );
    assert_eq!(exported["frames"], json!(FRAMES as u64));
    assert_eq!(exported["compression"], json!("bc3"));
    assert_eq!(exported["header"], json!("dx10"));
    let names = files_in(&output);
    assert_eq!(names.len(), FRAMES, "the served export wrote the sequence");
    let texture = read_dds(&output.join(&names[0]));
    assert!(texture.dx10);
    assert_eq!(texture.dxgi_format, DXGI_BC3_UNORM);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (r, g, b) = fixture_colour(0, x, y);
            let pixel = texture.texel(x, y);
            assert_eq!(
                [pixel[0], pixel[1], pixel[2]],
                [to_byte(r), to_byte(g), to_byte(b)],
                "the served export kept the picture of the opaque frame"
            );
        }
    }

    // A request the operation does not carry is refused, and nothing is written.
    let refused = server.call(
        "dds_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("never").to_string_lossy(),
            "compression": "bc9",
        }),
    );
    let text = refused.to_string();
    assert!(
        text.contains("bc9") && text.contains("dds_sequence.compression"),
        "the refusal says what is wrong: {text}"
    );
    assert!(!root.join("never").exists(), "a refused export writes no folder");

    // An escaping filename prefix is refused over RPC without writing outside the folder,
    // and the server remains healthy afterwards.
    let escaped_out = root.join("rpc-escaped");
    let escaped = server.call(
        "dds_sequence",
        json!({
            "source": source.to_string_lossy(),
            "output": escaped_out.to_string_lossy(),
            "prefix": "../outside-",
        }),
    );
    let escaped_text = escaped.to_string();
    assert!(
        escaped_text.contains("prefix") || escaped_text.contains("traversal"),
        "RPC must refuse an escaping prefix with a scoped error: {escaped_text}"
    );
    assert!(!escaped_out.exists(), "refused RPC export creates no folder");
    assert!(
        !root.join("outside-0001.dds").exists(),
        "refused RPC export writes nothing outside the output folder"
    );
    let after_status = server.result(server.call("dds_sequence", json!({"action": "status"})));
    assert_eq!(after_status["action"], json!("status"));
}

// ---------------------------------------------------------------------------
// A scoped failure: the operation says what it will not do, and writes nothing.
// ---------------------------------------------------------------------------

#[test]
fn a_refused_export_writes_nothing_and_leaves_the_product_working() {
    let scratch = Scratch::new("refused");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // A compression the format does not carry.
    let error = cli_fails(
        &data,
        &[
            "--dds-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": root.join("bc9").to_string_lossy(),
                "compression": "bc9",
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("bc9") && error.contains("dds_sequence.compression"),
        "the refusal names the compression and the setting: {error}"
    );
    assert!(!root.join("bc9").exists(), "nothing was written");

    // A field the chosen action does not read.
    let error = cli_fails(
        &data,
        &[
            "--dds-sequence",
            &json!({
                "action": "import",
                "folder": root.join("textures").to_string_lossy(),
                "output": root.join("back.mp4").to_string_lossy(),
                "source": source.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("source") && error.contains("dds_sequence"),
        "the refusal names the field and the operation: {error}"
    );

    // An action the operation does not have.
    let error = cli_fails(&data, &["--dds-sequence", r#"{"action":"purge"}"#]);
    assert!(
        error.contains("purge"),
        "the refusal names the action it does not have: {error}"
    );

    // A frame range that reaches past the end of the source.
    let error = cli_fails(
        &data,
        &[
            "--dds-sequence",
            &json!({
                "source": source.to_string_lossy(),
                "output": root.join("range").to_string_lossy(),
                "frame_end": 99,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("99") || error.contains("frame range"),
        "the refusal says how far the source reaches: {error}"
    );
    assert!(
        !root.join("range").exists(),
        "a refused frame range writes no folder"
    );

    // A source that is not there at all.
    let error = cli_fails(
        &data,
        &[
            "--dds-sequence",
            &json!({
                "source": root.join("nothing-here.mov").to_string_lossy(),
                "output": root.join("ghost").to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("nothing-here.mov"),
        "the refusal names the source it could not open: {error}"
    );

    // The product is still working, and the refused runs left no debris.
    let output = root.join("out");
    let answer = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES as u64));
    assert_eq!(files_in(&output).len(), FRAMES);
    assert_eq!(
        files_in(&root),
        vec!["data".to_owned(), "out".to_owned(), "source.mov".to_owned()],
        "the refused runs created nothing of their own"
    );
}

// ---------------------------------------------------------------------------
// The control surface.
// ---------------------------------------------------------------------------

/// The digest of the widget document, which is its own content hash.
fn widget_digest(document: &Value) -> String {
    let mut canonical = document.as_object().expect("a widget is a document").clone();
    canonical.remove("content_digest");
    let encoded = serde_json::to_string(&canonical).expect("the document is encoded");
    format!("sha256:{:x}", Sha256::digest(encoded.as_bytes()))
}

/// Every field the operation could possibly read, so the control surface can
/// be measured against the operation rather than against a copy of itself.
const CANDIDATE_FIELDS: &[&str] = &[
    "source",
    "folder",
    "output",
    "compression",
    "header",
    "mipmaps",
    "alpha",
    "import_codec",
    "bitrate_kbps",
    "frame_start",
    "frame_end",
    "fps",
    "denominator",
    "prefix",
    "start_number",
    "digits",
    "overwrite",
    "read_cache_frames",
    "memory_budget_mb",
    "workers",
    "yolo",
];

/// A value of the shape one of those fields carries.
fn sample_value(name: &str) -> Value {
    match name {
        "compression" => json!("bc1"),
        "header" => json!("classic"),
        "alpha" => json!("source"),
        "import_codec" => json!("auto"),
        "mipmaps" | "overwrite" | "yolo" => json!(true),
        "fps" | "denominator" | "frame_start" | "frame_end" | "start_number" | "digits"
        | "bitrate_kbps" | "read_cache_frames" | "memory_budget_mb" | "workers" => json!(4),
        "prefix" => json!("frame"),
        _ => json!("/tmp/dds-probe"),
    }
}

/// Whether the command line refuses a field for the given action.
///
/// The refusal is the operation's own field gate reached through the command
/// line, so a control surface measured against it is measured against the
/// product and not against a description of it.
fn cli_refuses_field(data: &Path, action: &str, field: &str) -> bool {
    let mut request = serde_json::Map::new();
    request.insert("action".to_owned(), json!(action));
    request.insert(field.to_owned(), sample_value(field));
    let output = command(data, &["--dds-sequence", &json!(request).to_string()])
        .output()
        .expect("the product binary runs");
    combined(&output).contains(&format!("Unknown dds_sequence field \"{field}\""))
}

#[test]
fn the_operations_widget_carries_the_dds_sequence_control_and_a_valid_digest() {
    let scratch = Scratch::new("widget");
    let data = scratch.data();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design")
        .join("widgets")
        .join("widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("the widget reads")).expect("JSON");

    let control = &document["controls"]["dds_sequence"];
    assert!(control.is_object(), "the operations widget carries the DDS control");
    assert_eq!(control["label"], json!("DDS texture sequence"));
    assert_eq!(
        control["actions"],
        json!(["export", "import", "status"]),
        "the control offers the three actions of the operation"
    );

    let declared: Vec<String> = control["fields"]
        .as_array()
        .expect("the control declares its fields")
        .iter()
        .map(|field| field.as_str().expect("a field is text").to_owned())
        .collect();
    let offered = |name: &str| {
        declared
            .iter()
            .any(|field| field.starts_with(&format!("{name}:")))
    };

    // The control declares the fields of every action and the surface shows
    // only the ones the chosen action reads, so each declared field must be
    // read by at least one action of the operation.
    for field in &declared {
        let name = field.split(':').next().expect("a field carries a name");
        assert!(
            ["export", "import", "status"]
                .iter()
                .any(|action| !cli_refuses_field(&data, action, name)),
            "the control offers {field}, which no action of the operation reads"
        );
    }
    // Every field the export action reads is offered by the control.
    for candidate in CANDIDATE_FIELDS {
        if !cli_refuses_field(&data, "export", candidate) {
            assert!(
                offered(candidate),
                "the export action reads {candidate} but the control does not offer it"
            );
        }
    }

    // The import action reads a different set, and the control offers it the
    // fields of both rather than pretending they are the same operation.
    assert!(
        cli_refuses_field(&data, "import", "source"),
        "the import action does not read a source"
    );
    assert!(
        cli_refuses_field(&data, "import", "compression"),
        "the import action does not choose a compression"
    );
    assert!(
        !cli_refuses_field(&data, "import", "folder"),
        "the import action reads a folder"
    );
    assert!(offered("folder"), "the control offers the folder the import reads");

    // The status action reports the shape an export would write, so it reads
    // the shape fields and refuses the three that name a file.
    assert!(cli_refuses_field(&data, "status", "source"));
    assert!(cli_refuses_field(&data, "status", "output"));
    assert!(cli_refuses_field(&data, "status", "folder"));
    assert!(
        !cli_refuses_field(&data, "status", "compression"),
        "the status action reads the shape it reports"
    );

    // The compression, header and alpha choices are exactly the ones the
    // operation carries, in the order the widget publishes them.
    let choice = |name: &str| {
        let prefix = format!("{name}:choice:");
        declared
            .iter()
            .find_map(|field| field.strip_prefix(&prefix).map(str::to_owned))
            .unwrap_or_else(|| panic!("the control does not offer a choice for {name}"))
    };
    assert_eq!(
        choice("compression"),
        "uncompressed_rgba|uncompressed_rgba16|uncompressed_rgba16f|bc1|bc2|bc3|bc4|bc5|bc6|bc7"
    );
    assert_eq!(choice("header"), "classic|dx10");
    assert_eq!(choice("alpha"), "source|opaque|premultiplied");
    assert_eq!(
        choice("import_codec"),
        "auto|uncompressed_rgba|prores_4444|prores_4444_xq|h264"
    );

    // The digest is the hash of the document without it, so the control is
    // part of what is signed rather than sitting beside the signature.
    assert_eq!(
        document["content_digest"],
        json!(widget_digest(&document)),
        "the digest covers the DDS control"
    );
}

// ---------------------------------------------------------------------------
// Extended E2E verification for BC4-BC7, 16-bit precision, workers/YOLO,
// runtime import bitrate/codec, and prefix path-traversal rejection.
// ---------------------------------------------------------------------------

#[test]
fn bc4_bc5_bc6_bc7_and_16bit_uncompressed_round_trip_end_to_end() {
    let scratch = Scratch::new("bc4567-16bit");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();

    // Build a real 16-bit source movie with sub-8-bit channel values and alpha.
    let mut high_prec_frames = Vec::new();
    for f in 0..2u16 {
        let mut pixels = Vec::with_capacity((WIDTH * HEIGHT) as usize);
        let mut alpha = Vec::with_capacity((WIDTH * HEIGHT) as usize);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let r = 10_000u16 + (x as u16) * 1_500 + f * 37;
                let g = 20_000u16 + (y as u16) * 3_000 + f * 53;
                let b = 40_000u16 + ((x + y) as u16) * 500;
                let a = 15_000u16 + (x as u16) * 5_000;
                pixels.push(Colour::new(r, g, b));
                alpha.push(a);
            }
        }
        high_prec_frames.push(
            Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("16-bit picture"),
        );
    }
    let source = root.join("source16.mov");
    write_uncompressed_rgba(&source, &high_prec_frames);

    // 1. 16-bit uncompressed round-trip preserves exact 16-bit R, G, B, A through export AND import!
    let dir16 = root.join("dds16");
    let exp16 = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": dir16.to_string_lossy(),
            "compression": "uncompressed_rgba16",
            "header": "dx10",
        }),
    );
    assert_eq!(exp16["compression"], json!("uncompressed_rgba16"));
    assert_eq!(exp16["output_bit_depth"], json!(16));
    assert_eq!(exp16["source_bit_depth"], json!(16));
    let raw16 = fs::read(dir16.join("frame0001.dds")).expect("read 16-bit dds");
    assert_eq!(
        u32::from_le_bytes(raw16[128..132].try_into().unwrap()),
        DXGI_R16G16B16A16_UNORM
    );
    assert_eq!(raw16.len(), 148 + (WIDTH * HEIGHT * 8) as usize);

    let reimport16 = root.join("reimport16.mov");
    let imp16 = dds(
        &data,
        json!({
            "action": "import",
            "folder": dir16.to_string_lossy(),
            "output": reimport16.to_string_lossy(),
            "fps": 30_000,
            "denominator": 1_001,
        }),
    );
    assert_eq!(imp16["bit_depth"], json!(16));
    assert_eq!(imp16["alpha_preserved"], json!(true));
    assert_eq!(imp16["fps"], json!("30000/1001"));
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&reimport16).expect("read tracks");
    let video = tracks.iter().find(|t| t.handler == *b"vide").expect("vide");
    assert_eq!(video.timescale, 30_000);
    assert_eq!(video.sample_delta, 1_001);
    let mut f = fs::File::open(&reimport16).unwrap();
    let sample = disc_library::media_pipeline::mp4::read_sample(&mut f, video, 0).unwrap();
    // Exact 16-bit equality on pixel (1, 1) — impossible if truncated to 8-bit!
    let idx = (1 * WIDTH + 1) as usize;
    let off = idx * 8;
    assert_eq!(u16::from_be_bytes([sample[off], sample[off + 1]]), 20_000);
    assert_eq!(u16::from_be_bytes([sample[off + 2], sample[off + 3]]), 11_500);
    assert_eq!(u16::from_be_bytes([sample[off + 4], sample[off + 5]]), 23_000);
    assert_eq!(u16::from_be_bytes([sample[off + 6], sample[off + 7]]), 41_000);

    // 2. Export & import BC4, BC5, BC6, BC7, and RGBA16F on real media!
    for (name, expected_dxgi, expected_block_or_px_bytes) in [
        ("bc4", DXGI_BC4_UNORM, 2 * 1 * 8usize),
        ("bc5", DXGI_BC5_UNORM, 2 * 1 * 16),
        ("bc6", DXGI_BC6H_UF16, 2 * 1 * 16),
        ("bc7", DXGI_BC7_UNORM, 2 * 1 * 16),
        ("uncompressed_rgba16f", DXGI_R16G16B16A16_FLOAT, (WIDTH * HEIGHT * 8) as usize),
    ] {
        let out_dir = root.join(format!("out-{name}"));
        let exp = dds(
            &data,
            json!({
                "source": source.to_string_lossy(),
                "output": out_dir.to_string_lossy(),
                "compression": name,
                "header": "dx10",
            }),
        );
        assert_eq!(exp["compression"], json!(name));
        assert_eq!(exp["header"], json!("dx10"));
        assert_eq!(exp["frames"], json!(2));

        let dds_bytes = fs::read(out_dir.join("frame0001.dds")).expect("read written dds");
        assert_eq!(
            u32::from_le_bytes(dds_bytes[128..132].try_into().unwrap()),
            expected_dxgi,
            "{name} DXGI format code mismatch"
        );
        assert_eq!(
            dds_bytes.len(),
            148 + expected_block_or_px_bytes,
            "{name} DDS file byte length mismatch"
        );

        let movie = root.join(format!("import-{name}.mov"));
        let imp = dds(
            &data,
            json!({
                "action": "import",
                "folder": out_dir.to_string_lossy(),
                "output": movie.to_string_lossy(),
                "fps": 24_000,
                "denominator": 1_001,
            }),
        );
        assert_eq!(imp["frames"], json!(2));
        assert_eq!(imp["compression"], json!(name));
        assert!(movie.is_file(), "{name} imported movie written");
    }
}

#[test]
fn workers_yolo_and_runtime_import_codec_and_bitrate_control_execution() {
    let scratch = Scratch::new("workers-yolo-bitrate");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    // Explicit workers=1 vs workers=3 produce byte-identical DDS outputs and report real worker scheduling.
    let out_w1 = root.join("out-w1");
    let r1 = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_w1.to_string_lossy(),
            "compression": "bc7",
            "workers": 1,
            "yolo": false,
        }),
    );
    assert_eq!(r1["workers"], json!(1));
    assert_eq!(r1["frame_workers"], json!(1));
    assert_eq!(r1["yolo"], json!(false));
    assert_eq!(r1["resource_mode"], json!("standard"));

    let out_w3 = root.join("out-w3");
    let r3 = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": out_w3.to_string_lossy(),
            "compression": "bc7",
            "workers": 3,
            "yolo": true,
            "memory_budget_mb": 1,
        }),
    );
    assert_eq!(r3["workers"], json!(3));
    assert_eq!(r3["frame_workers"], json!(3));
    assert_eq!(r3["yolo"], json!(true));
    assert_eq!(r3["resource_mode"], json!("yolo"));
    assert!(
        r3["memory_ceiling_bytes"].is_null(),
        "YOLO mode lifts software memory ceiling: {r3}"
    );
    for name in files_in(&out_w1) {
        assert_eq!(
            fs::read(out_w1.join(&name)).unwrap(),
            fs::read(out_w3.join(&name)).unwrap(),
            "parallel worker export must be byte-identical to single-worker export for {name}"
        );
    }

    // Runtime-configurable H.264 import with custom bitrate_kbps, rational FPS, workers, and YOLO.
    let h264_movie = root.join("custom-h264.mp4");
    let imp_h264 = dds(
        &data,
        json!({
            "action": "import",
            "folder": out_w3.to_string_lossy(),
            "output": h264_movie.to_string_lossy(),
            "import_codec": "h264",
            "bitrate_kbps": 2500,
            "fps": 24_000,
            "denominator": 1_001,
            "workers": 2,
            "yolo": true,
        }),
    );
    assert_eq!(imp_h264["codec"], json!("h264"));
    assert_eq!(imp_h264["bitrate_kbps"], json!(2500));
    assert_eq!(imp_h264["fps"], json!("24000/1001"));
    assert_eq!(imp_h264["workers"], json!(2));
    assert_eq!(imp_h264["frame_workers"], json!(2));
    assert_eq!(imp_h264["yolo"], json!(true));
    assert!(imp_h264["memory_ceiling_bytes"].is_null());
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&h264_movie).expect("h264 tracks");
    let video = tracks.iter().find(|t| t.handler == *b"vide").expect("vide");
    assert_eq!(video.sizes.len(), FRAMES);
    assert_eq!(video.timescale, 24_000);
    assert_eq!(video.sample_delta, 1_001);

    // ProRes 4444 import preserves alpha and rational FPS.
    let prores_movie = root.join("custom-prores.mov");
    let imp_pr = dds(
        &data,
        json!({
            "action": "import",
            "folder": out_w3.to_string_lossy(),
            "output": prores_movie.to_string_lossy(),
            "import_codec": "prores_4444",
            "fps": 30_000,
            "denominator": 1_001,
            "workers": 2,
        }),
    );
    assert_eq!(imp_pr["codec"], json!("prores_4444"));
    assert_eq!(imp_pr["alpha_preserved"], json!(true));
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&prores_movie).expect("prores tracks");
    let video = tracks.iter().find(|t| t.handler == *b"vide").expect("vide");
    assert_eq!(video.codec, "ap4h");
    assert_eq!(video.timescale, 30_000);
    assert_eq!(video.sample_delta, 1_001);
}

#[test]
fn escaping_filename_prefixes_are_rejected_through_cli_and_settings() {
    let scratch = Scratch::new("prefix-escape");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_uncompressed_rgba(&source, &fixture_pictures());

    for bad in ["../outside-", "..\\outside-", "nested/frame", "C:outside"] {
        let out_dir = root.join("contained");
        let err = cli_fails(
            &data,
            &[
                "--dds-sequence",
                &json!({
                    "source": source.to_string_lossy(),
                    "output": out_dir.to_string_lossy(),
                    "prefix": bad,
                })
                .to_string(),
            ],
        );
        assert!(
            err.contains("prefix") || err.contains("traversal"),
            "CLI must reject escaping prefix {bad:?}: {err}"
        );
        assert!(!out_dir.exists(), "refused export creates no folder");
        assert!(
            !root.join("outside-0001.dds").exists(),
            "refused export writes nothing outside output folder"
        );

        let set_err = cli_fails(&data, &["--settings-set", &format!("dds_sequence.prefix={bad}")]);
        assert!(
            set_err.contains("prefix") || set_err.contains("refused"),
            "settings-set must reject escaping prefix {bad:?}: {set_err}"
        );
    }

    // Ordinary valid export still succeeds right afterwards.
    let valid_out = root.join("valid");
    let ok = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": valid_out.to_string_lossy(),
            "prefix": "safe_",
        }),
    );
    assert_eq!(ok["frames"], json!(FRAMES as u64));
    assert!(valid_out.join("safe_0001.dds").is_file());
}

#[test]
fn import_preserves_frame_order_across_digit_width_boundaries() {
    let scratch = Scratch::new("digit-width-boundary");
    let root = scratch.path().to_path_buf();
    let data = scratch.data();

    // Four frames with distinct, unambiguous solid colours and alpha levels so
    // any frame reordering during import is immediately detected per sample.
    let expected_frames: [(u16, u16, u16, u16); 4] = [
        (0xFFFF, 0x0000, 0x0000, 0xFFFF), // frame 0 -> frame998.dds (red, opaque)
        (0x0000, 0xFFFF, 0x0000, 0xC000), // frame 1 -> frame999.dds (green, 75% alpha)
        (0x0000, 0x0000, 0xFFFF, 0x8000), // frame 2 -> frame1000.dds (blue, 50% alpha)
        (0xFFFF, 0xFFFF, 0x0000, 0x4000), // frame 3 -> frame1001.dds (yellow, 25% alpha)
    ];
    let pictures: Vec<Picture> = expected_frames
        .iter()
        .map(|&(r, g, b, a)| {
            let pixels = vec![Colour::new(r, g, b); (WIDTH * HEIGHT) as usize];
            let alpha = vec![a; (WIDTH * HEIGHT) as usize];
            Picture::with_alpha(WIDTH, HEIGHT, pixels, Some(alpha)).expect("distinct frame")
        })
        .collect();

    let source = root.join("source-4frames.mov");
    write_uncompressed_rgba(&source, &pictures);

    // 1. Cross the 3-digit -> 4-digit boundary (998 -> 999 -> 1000 -> 1001).
    let folder = root.join("boundary-998");
    let exported = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": folder.to_string_lossy(),
            "compression": "uncompressed_rgba16",
            "header": "dx10",
            "prefix": "frame",
            "digits": 3,
            "start_number": 998,
        }),
    );
    assert_eq!(exported["frames"], json!(4));
    assert_eq!(exported["first_file"], json!("frame998.dds"));
    assert_eq!(exported["last_file"], json!("frame1001.dds"));
    // Verify the exact files on disk (lexical sort would put frame1000 before frame998).
    assert_eq!(
        files_in(&folder),
        vec![
            "frame1000.dds".to_owned(),
            "frame1001.dds".to_owned(),
            "frame998.dds".to_owned(),
            "frame999.dds".to_owned(),
        ]
    );

    let reimported = root.join("reimported-998.mov");
    let imported = dds(
        &data,
        json!({
            "action": "import",
            "folder": folder.to_string_lossy(),
            "output": reimported.to_string_lossy(),
            "fps": 24,
            "denominator": 1,
        }),
    );
    assert_eq!(imported["frames"], json!(4));
    assert_eq!(imported["first_file"], json!("frame998.dds"));
    assert_eq!(imported["last_file"], json!("frame1001.dds"));

    let tracks = disc_library::media_pipeline::mp4::read_tracks(&reimported)
        .expect("reimported movie tracks read");
    let video = tracks
        .iter()
        .find(|t| t.handler == *b"vide")
        .expect("reimported video track");
    assert_eq!(video.sizes.len(), 4);
    let mut movie_file = fs::File::open(&reimported).expect("reimported movie opens");
    for (idx, &(er, eg, eb, ea)) in expected_frames.iter().enumerate() {
        let sample = disc_library::media_pipeline::mp4::read_sample(&mut movie_file, video, idx)
            .expect("frame sample reads");
        let a = u16::from_be_bytes([sample[0], sample[1]]);
        let r = u16::from_be_bytes([sample[2], sample[3]]);
        let g = u16::from_be_bytes([sample[4], sample[5]]);
        let b = u16::from_be_bytes([sample[6], sample[7]]);
        assert_eq!(
            (r, g, b, a),
            (er, eg, eb, ea),
            "imported frame {idx} must preserve chronological order across 998 -> 1001 boundary"
        );
    }

    // 2. Also cross 1-digit -> 2-digit boundary with a digit-bearing prefix
    //    (tex_01_8.dds -> tex_01_9.dds -> tex_01_10.dds -> tex_01_11.dds).
    let folder_multi = root.join("boundary-multi-digit-prefix");
    let exp_multi = dds(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": folder_multi.to_string_lossy(),
            "compression": "uncompressed_rgba16",
            "header": "dx10",
            "prefix": "tex_01_",
            "digits": 1,
            "start_number": 8,
        }),
    );
    assert_eq!(exp_multi["first_file"], json!("tex_01_8.dds"));
    assert_eq!(exp_multi["last_file"], json!("tex_01_11.dds"));
    assert_eq!(
        files_in(&folder_multi),
        vec![
            "tex_01_10.dds".to_owned(),
            "tex_01_11.dds".to_owned(),
            "tex_01_8.dds".to_owned(),
            "tex_01_9.dds".to_owned(),
        ]
    );

    let reimported_multi = root.join("reimported-multi-digit-prefix.mov");
    let imp_multi = dds(
        &data,
        json!({
            "action": "import",
            "folder": folder_multi.to_string_lossy(),
            "output": reimported_multi.to_string_lossy(),
            "fps": 24,
            "denominator": 1,
        }),
    );
    assert_eq!(imp_multi["frames"], json!(4));
    assert_eq!(imp_multi["first_file"], json!("tex_01_8.dds"));
    assert_eq!(imp_multi["last_file"], json!("tex_01_11.dds"));

    let tracks_multi = disc_library::media_pipeline::mp4::read_tracks(&reimported_multi)
        .expect("multi-digit-prefix movie tracks read");
    let video_multi = tracks_multi
        .iter()
        .find(|t| t.handler == *b"vide")
        .expect("multi-digit-prefix video track");
    let mut movie_multi = fs::File::open(&reimported_multi).expect("multi-digit-prefix movie opens");
    for (idx, &(er, eg, eb, ea)) in expected_frames.iter().enumerate() {
        let sample =
            disc_library::media_pipeline::mp4::read_sample(&mut movie_multi, video_multi, idx)
                .expect("multi-digit-prefix sample reads");
        let a = u16::from_be_bytes([sample[0], sample[1]]);
        let r = u16::from_be_bytes([sample[2], sample[3]]);
        let g = u16::from_be_bytes([sample[4], sample[5]]);
        let b = u16::from_be_bytes([sample[6], sample[7]]);
        assert_eq!(
            (r, g, b, a),
            (er, eg, eb, ea),
            "multi-digit-prefix imported frame {idx} must preserve order across 8 -> 11 boundary"
        );
    }
}
