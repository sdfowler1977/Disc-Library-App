//! End-to-end tests for the DPX image-sequence export.
//!
//! The tests drive the shipped `disc-library` command line and the served RPC
//! surface, then read the written files back with the product's own DPX
//! decoder (`disc_library::preview_stills::decode_dpx_bytes`) and the product's
//! own source reader (`disc_library::preview_media_io::read_source_frame`), so
//! the assertions measure the product against the product.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::dpx_codec::{
    self, Colorimetric, Descriptor, DpxHeader, DpxImage, DpxVersion, Endianness, HdrExtended,
    HdrMetadata, Raster, SampleFormat, Transfer,
};
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::mezzanine_codecs::{ProResProfile, encode_prores_rgba16};
use disc_library::preview_media_io::{
    encode_png_rgba, read_source_frame, ColorMetadata, FrameData, FrameSelector, MediaMetadata,
};
use disc_library::preview_stills::decode_dpx_bytes;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 24;
const FRAMES: u32 = 3;
const FPS: u32 = 24;
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

// ---------------------------------------------------------------------------
// Scratch space inside the project tree.
// ---------------------------------------------------------------------------

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    root: PathBuf,
    data: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SCRATCH_COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir()
            .join("dpx-sequence-export-scratch")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let data = root.join("data");
        fs::create_dir_all(&data).expect("the scratch directory exists");
        Self { root, data }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn data(&self) -> &Path {
        &self.data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------
// The real-material fixtures.
// ---------------------------------------------------------------------------

/// One picture of a fixture movie: four well separated 16-bit samples per
/// pixel so a swapped channel shows up as a large difference.
fn fixture_rgba(frame: u32) -> Vec<u16> {
    let mut rgba = Vec::with_capacity(PIXELS * 4);
    for x in 0..PIXELS {
        let r = (4_096 + frame * 8_192 + (x as u32) * 64).min(60_000);
        let g = 20_000 + (x as u32) * 512;
        let b = (45_000 + frame * 5_000 + (x as u32) * 32).min(60_000);
        let a = 58_000 + frame * 2_000;
        rgba.extend_from_slice(&[r as u16, g as u16, b as u16, a as u16]);
    }
    rgba
}

/// Write a real ProRes 4444 movie that carries an alpha channel.
fn write_prores_4444(path: &Path, frames: u32) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the ProRes writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
    for frame in 0..frames {
        let sample = encode_prores_rgba16(
            &fixture_rgba(frame),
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

/// Write a real 16-bit RGBA PNG still with the same well separated pattern.
fn write_png_still(path: &Path) {
    let frame = FrameData::from_rgba16(
        WIDTH,
        HEIGHT,
        fixture_rgba(0),
        16,
        true,
        ColorMetadata { target_transfer: "bt709".into(), ..ColorMetadata::default() },
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .expect("the fixture picture builds");
    fs::write(path, encode_png_rgba(&frame, 16)).expect("the PNG still is written");
}

/// Read one frame of a real source with the product's own reader.
fn source_frame(path: &Path, index: u64) -> FrameData {
    read_source_frame(
        path,
        &FrameSelector {
            frame: Some(index),
            ..FrameSelector::default()
        },
        0,
    )
    .unwrap_or_else(|e| panic!("the product reads frame {index} of {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// The product's own sample scalings, mirrored for the expected values.
// ---------------------------------------------------------------------------

/// The ITU-R BT.709 luma matching colorimetric code 6, on 16-bit samples.
fn luma709(r: u16, g: u16, b: u16) -> u16 {
    let weighted = u32::from(r) * 2_126 + u32::from(g) * 7_152 + u32::from(b) * 722;
    ((weighted + 5_000) / 10_000).min(65_535) as u16
}

/// The sample the exporter writes for a 16-bit sample at one bit depth,
/// mirroring the product's own rounding.
fn scale_sample(value: u16, depth: u8) -> u32 {
    let v = u32::from(value);
    match depth {
        8 => (v * 255 + 32_768) / 65_535,
        10 => (v * 1_023 + 32_767) / 65_535,
        12 => (v * 4_095 + 32_767) / 65_535,
        16 => v,
        other => panic!("the bit depth {other} is not published"),
    }
}

/// The 16-bit sample the product's decoder reads back for a quantised value.
fn decode_sample(quantised: u32, depth: u8) -> u16 {
    match depth {
        8 => (quantised * 257) as u16,
        10 => ((quantised * 65_535 + 511) / 1_023) as u16,
        12 => ((quantised * 65_535 + 2_047) / 4_095) as u16,
        16 => quantised as u16,
        other => panic!("the bit depth {other} is not published"),
    }
}

/// The tolerance one round trip through the quantiser may spend.
fn tolerance(depth: u8) -> u16 {
    match depth {
        8 => 130,
        10 => 34,
        12 => 10,
        _ => 0,
    }
}

/// The SMPTE 268M-2003 generic header size in bytes.
const DPX_HEADER_SIZE: usize = 1_664;

/// Number of components per pixel for one DPX descriptor code.
fn descriptor_channels(descriptor_code: u8) -> usize {
    match descriptor_code {
        6 => 1,
        50 => 3,
        51 | 52 => 4,
        other => panic!("the descriptor code {other} is not published"),
    }
}

/// The raster byte length per SMPTE 268M-2003 for one frame shape, depth and descriptor.
fn raster_bytes(width: u32, height: u32, depth: u8, descriptor_code: u8) -> usize {
    let datums_per_line = (width as usize) * descriptor_channels(descriptor_code);
    let line_bytes = match depth {
        8 => datums_per_line.div_ceil(4) * 4,
        10 => datums_per_line.div_ceil(3) * 4,
        12 | 16 => datums_per_line.div_ceil(2) * 4,
        other => panic!("the bit depth {other} is not published"),
    };
    (height as usize) * line_bytes
}

/// Independent SMPTE 268M-2003 raw-byte header check (does not call the product decoder).
fn assert_smpte_header(
    bytes: &[u8],
    big_endian: bool,
    width: u32,
    height: u32,
    descriptor_code: u8,
    transfer_code: u8,
    bit_depth: u8,
) {
    assert!(
        bytes.len() >= DPX_HEADER_SIZE,
        "DPX file must hold at least the 1664-byte generic header, got {} bytes",
        bytes.len()
    );
    let expected_magic = if big_endian { b"SDPX" } else { b"XPDS" };
    assert_eq!(&bytes[0..4], expected_magic, "DPX magic must match endianness");
    let r16 = |offset: usize| -> u16 {
        if big_endian {
            u16::from_be_bytes([bytes[offset], bytes[offset + 1]])
        } else {
            u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
        }
    };
    let r32 = |offset: usize| -> u32 {
        if big_endian {
            u32::from_be_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        } else {
            u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        }
    };
    let data_offset = r32(4) as usize;
    assert_eq!(data_offset, DPX_HEADER_SIZE, "offset 4 must point past the 1664-byte generic header");
    assert_eq!(&bytes[8..16], b"V2.0\0\0\0\0", "offset 8 must hold the 8-byte ASCII V2.0 version");
    assert_eq!(r32(16) as usize, bytes.len(), "offset 16 must equal total file size");
    assert_eq!(r32(24) as usize, DPX_HEADER_SIZE, "offset 24 must report 1664-byte generic header");
    assert_eq!(r32(660), 0xFFFF_FFFF, "offset 660 must declare unencrypted (0xFFFFFFFF)");
    assert_eq!(r16(768), 0, "offset 768 orientation must be left-to-right, top-to-bottom (0)");
    assert_eq!(r16(770), 1, "offset 770 image-element count must be 1");
    assert_eq!(r32(772), width, "offset 772 must hold width");
    assert_eq!(r32(776), height, "offset 776 must hold height");
    assert_eq!(bytes[800], descriptor_code, "offset 800 must hold descriptor code");
    assert_eq!(bytes[801], transfer_code, "offset 801 must hold transfer code");
    assert_eq!(bytes[802], 6, "offset 802 must declare ITU-R BT.709 colorimetric (6)");
    assert_eq!(bytes[803], bit_depth, "offset 803 must hold bit depth");
    let expected_packing = match bit_depth {
        10 | 12 => 1,
        _ => 0,
    };
    assert_eq!(r16(804), expected_packing, "offset 804 packing must match bit depth layout");
    assert_eq!(r16(806), 0, "offset 806 encoding must be uncompressed (0)");
    assert_eq!(r32(808) as usize, DPX_HEADER_SIZE, "offset 808 image-element offset must equal 1664");
    assert_eq!(r32(812), 0, "offset 812 end-of-line padding must be 0");
    assert_eq!(r32(816), 0, "offset 816 end-of-image padding must be 0");
    assert_eq!(
        bytes.len(),
        DPX_HEADER_SIZE + raster_bytes(width, height, bit_depth, descriptor_code),
        "file length must equal 1664-byte header plus SMPTE raster length"
    );
}

/// Independent SMPTE 268M-2003 pixel reader that verifies padding bits and
/// interoperable channel order directly from raw bytes.
fn independent_smpte_read_rgba16(bytes: &[u8]) -> Vec<u16> {
    assert!(bytes.len() >= DPX_HEADER_SIZE, "DPX header must be at least 1664 bytes");
    let big = match &bytes[0..4] {
        b"SDPX" => true,
        b"XPDS" => false,
        other => panic!("unexpected DPX magic {other:?}"),
    };
    let r16 = |o: usize| -> u16 {
        if big {
            u16::from_be_bytes([bytes[o], bytes[o + 1]])
        } else {
            u16::from_le_bytes([bytes[o], bytes[o + 1]])
        }
    };
    let r32 = |o: usize| -> u32 {
        if big {
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        } else {
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        }
    };
    let start = r32(808) as usize;
    assert!(start >= DPX_HEADER_SIZE, "raster must not start inside generic header");
    let width = r32(772) as usize;
    let height = r32(776) as usize;
    let descriptor = bytes[800];
    let bit_depth = bytes[803];
    let packing = r16(804);
    let channels = descriptor_channels(descriptor);
    let raster = &bytes[start..];
    let mut out = Vec::with_capacity(width * height * 4);

    let push_pixel = |out: &mut Vec<u16>, datums: &[u16]| match descriptor {
        6 => out.extend_from_slice(&[datums[0], datums[0], datums[0], 65_535]),
        50 => out.extend_from_slice(&[datums[0], datums[1], datums[2], 65_535]), // R,G,B
        51 => out.extend_from_slice(&[datums[0], datums[1], datums[2], datums[3]]), // R,G,B,A
        52 => out.extend_from_slice(&[datums[3], datums[2], datums[1], datums[0]]), // A,B,G,R -> R,G,B,A
        other => panic!("unexpected descriptor {other}"),
    };

    for row in 0..height {
        match bit_depth {
            8 => {
                assert_eq!(packing, 0, "8-bit must declare packing 0");
                let raw_line = width * channels;
                let stride = raw_line.div_ceil(4) * 4;
                let line = &raster[row * stride..(row + 1) * stride];
                for &pad in &line[raw_line..] {
                    assert_eq!(pad, 0, "8-bit end-of-line word padding must be zero");
                }
                for col in 0..width {
                    let mut d = [0u16; 4];
                    for c in 0..channels {
                        d[c] = u16::from(line[col * channels + c]) * 257;
                    }
                    push_pixel(&mut out, &d);
                }
            }
            16 => {
                assert_eq!(packing, 0, "16-bit must declare packing 0");
                let stride = (width * channels).div_ceil(2) * 4;
                let line = &raster[row * stride..(row + 1) * stride];
                for col in 0..width {
                    let mut d = [0u16; 4];
                    for c in 0..channels {
                        let o = (col * channels + c) * 2;
                        d[c] = if big {
                            u16::from_be_bytes([line[o], line[o + 1]])
                        } else {
                            u16::from_le_bytes([line[o], line[o + 1]])
                        };
                    }
                    push_pixel(&mut out, &d);
                }
            }
            12 => {
                assert_eq!(packing, 1, "12-bit must declare packing 1 (Method A)");
                let stride = (width * channels).div_ceil(2) * 4;
                let line = &raster[row * stride..(row + 1) * stride];
                for col in 0..width {
                    let mut d = [0u16; 4];
                    for c in 0..channels {
                        let o = (col * channels + c) * 2;
                        let container = if big {
                            u16::from_be_bytes([line[o], line[o + 1]])
                        } else {
                            u16::from_le_bytes([line[o], line[o + 1]])
                        };
                        assert_eq!(container & 0xf000, 0, "12-bit Method A has four leading zeros");
                        d[c] = decode_sample(u32::from(container), 12);
                    }
                    push_pixel(&mut out, &d);
                }
            }
            10 => {
                assert_eq!(packing, 1, "10-bit must declare packing 1 (Method A)");
                let datums_per_line = width * channels;
                let words_per_line = datums_per_line.div_ceil(3);
                let stride = words_per_line * 4;
                let line = &raster[row * stride..(row + 1) * stride];
                let mut datums = Vec::with_capacity(words_per_line * 3);
                for word_idx in 0..words_per_line {
                    let o = word_idx * 4;
                    let w = if big {
                        u32::from_be_bytes([line[o], line[o + 1], line[o + 2], line[o + 3]])
                    } else {
                        u32::from_le_bytes([line[o], line[o + 1], line[o + 2], line[o + 3]])
                    };
                    assert_eq!(w >> 30, 0, "10-bit Method A has two leading zeros");
                    let shifts = if descriptor == 6 { [0, 10, 20] } else { [20, 10, 0] };
                    for shift in shifts {
                        datums.push(decode_sample((w >> shift) & 0x3ff, 10));
                    }
                }
                for col in 0..width {
                    push_pixel(&mut out, &datums[col * channels..(col + 1) * channels]);
                }
            }
            other => panic!("unexpected bit depth {other}"),
        }
    }
    out
}

/// Decode one written DPX file with the product's own decoder.
fn decode_dpx(path: &Path) -> FrameData {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("the file {} reads: {e}", path.display()));
    decode_dpx_bytes(&bytes, 0)
        .unwrap_or_else(|e| panic!("the product decodes {}: {e}", path.display()))
}

/// Assert one decoded picture against the expected samples.
fn assert_round_trip(decoded: &FrameData, expected: &[u16], tolerance: u16, context: &str) {
    assert_eq!(
        decoded.rgba16.len(),
        expected.len(),
        "{context}: the decoded picture carries every sample"
    );
    for index in 0..expected.len() {
        let difference = u32::from(decoded.rgba16[index]).abs_diff(u32::from(expected[index]));
        assert!(
            difference <= u32::from(tolerance),
            "{context}: sample {index} differs by {difference}: {} against {}",
            decoded.rgba16[index],
            expected[index]
        );
    }
}

/// The expected samples the product's decoder must read back for one source
/// picture written at one bit depth with one descriptor.
fn expected_samples(source: &FrameData, depth: u8, descriptor_code: u8) -> Vec<u16> {
    let mut expected = Vec::with_capacity(PIXELS * 4);
    for pixel in source.rgba16.chunks_exact(4) {
        let (r, g, b, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
        match descriptor_code {
            6 => {
                let luma = luma709(r, g, b);
                let value = decode_sample(scale_sample(luma, depth), depth);
                expected.extend_from_slice(&[value, value, value, 65_535]);
            }
            50 => {
                for sample in [r, g, b] {
                    expected.push(decode_sample(scale_sample(sample, depth), depth));
                }
                expected.push(65_535);
            }
            51 => {
                for sample in [r, g, b, a] {
                    expected.push(decode_sample(scale_sample(sample, depth), depth));
                }
            }
            _ => {
                for sample in [r, g, b, a] {
                    expected.push(decode_sample(scale_sample(sample, depth), depth));
                }
            }
        }
    }
    expected
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    command
}

fn combined(output: &std::process::Output) -> String {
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
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--dpx-sequence-export", &payload])
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

#[test]
fn a_prores_sequence_exports_and_reads_back_at_sixteen_bits() {
    let scratch = Scratch::new("prores");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    let output = root.join("dpx-out");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "rgba",
        }),
    );
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["width"], json!(WIDTH));
    assert_eq!(report["height"], json!(HEIGHT));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["endianness"], json!("big"));
    assert_eq!(report["descriptor"], json!("rgba"));
    assert_eq!(report["descriptor_code"], json!(51));
    assert_eq!(report["first"], json!(0));
    assert_eq!(report["last"], json!(FRAMES as i64 - 1));
    assert_eq!(
        report["bytes_written"],
        json!((DPX_HEADER_SIZE + raster_bytes(WIDTH, HEIGHT, 16, 51)) * FRAMES as usize)
    );

    for frame in 0..FRAMES {
        let file = output.with_file_name(format!("dpx-out_{frame:04}.dpx"));
        assert!(file.is_file(), "the export wrote frame {frame}");
        let bytes = fs::read(&file).expect("the frame reads");
        assert_smpte_header(&bytes, true, WIDTH, HEIGHT, 51, 6, 16);
        let independent = independent_smpte_read_rgba16(&bytes);
        let decoded = decode_dpx(&file);
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        assert!(decoded.has_alpha, "an RGBA descriptor keeps its alpha flag");
        let expected = source_frame(&source, frame as u64);
        assert_eq!(independent, expected.rgba16, "independent SMPTE reader matches frame {frame}");
        assert_round_trip(&decoded, &expected.rgba16, 0, &format!("frame {frame}"));
    }
}

#[test]
fn every_bit_depth_endianness_and_descriptor_round_trips() {
    let scratch = Scratch::new("matrix");
    let root = scratch.path();
    let data = scratch.data();
    let still = root.join("still.png");
    write_png_still(&still);
    let source = source_frame(&still, 0);

    for depth in [8_u8, 10, 12, 16] {
        for endianness in ["big", "little"] {
            for (descriptor, descriptor_code) in
                [("luma", 6_u8), ("rgb", 50), ("rgba", 51), ("abgr", 52)]
            {
                let output = root.join(format!("matrix-{depth}-{endianness}-{descriptor}"));
                let report = export(
                    &data,
                    json!({
                        "source": still.to_string_lossy(),
                        "output": output.to_string_lossy(),
                        "bit_depth": depth.to_string(),
                        "endianness": endianness,
                        "descriptor": descriptor,
                    }),
                );
                assert_eq!(report["bit_depth"], json!(depth), "the report names the depth");
                assert_eq!(report["endianness"], json!(endianness));
                assert_eq!(report["descriptor_code"], json!(descriptor_code));
                assert_eq!(report["frames"], json!(1));

                let file = output.with_file_name(format!(
                    "matrix-{depth}-{endianness}-{descriptor}_0000.dpx"
                ));
                let bytes = fs::read(&file).expect("the frame reads");
                assert_smpte_header(
                    &bytes,
                    endianness == "big",
                    WIDTH,
                    HEIGHT,
                    descriptor_code,
                    6,
                    depth,
                );
                let independent = independent_smpte_read_rgba16(&bytes);

                let decoded = decode_dpx(&file);
                assert_eq!(decoded.width, WIDTH);
                assert_eq!(decoded.height, HEIGHT);
                let expected = expected_samples(&source, depth, descriptor_code);
                assert_eq!(
                    independent, expected,
                    "independent SMPTE reader matches {depth}-bit {endianness} {descriptor}"
                );
                assert_round_trip(
                    &decoded,
                    &expected,
                    tolerance(depth),
                    &format!("{depth}-bit {endianness} {descriptor}"),
                );
            }
        }
    }

    // The automatic descriptor resolves to RGBA for a source that carries one.
    let output = root.join("matrix-auto");
    let report = export(
        &data,
        json!({
            "source": still.to_string_lossy(),
            "output": output.to_string_lossy(),
            "descriptor": "auto",
        }),
    );
    assert_eq!(report["descriptor"], json!("rgba"));
    assert_eq!(report["descriptor_code"], json!(51));
    let file = output.with_file_name("matrix-auto_0000.dpx");
    let decoded = decode_dpx(&file);
    let expected = expected_samples(&source, report["bit_depth"].as_u64().unwrap_or(16) as u8, 51);
    assert_round_trip(&decoded, &expected, 0, "the automatic descriptor");
}

#[test]
fn the_transfer_characteristic_is_written_and_reported() {
    let scratch = Scratch::new("transfer");
    let root = scratch.path();
    let data = scratch.data();
    let still = root.join("still.png");
    write_png_still(&still);

    let output = root.join("bt709");
    let report = export(
        &data,
        json!({
            "source": still.to_string_lossy(),
            "output": output.to_string_lossy(),
            "transfer": "bt709",
        }),
    );
    assert_eq!(report["transfer"], json!("bt709"));
    assert_eq!(report["transfer_code"], json!(6));
    let decoded = decode_dpx(&output.with_file_name("bt709_0000.dpx"));
    assert_eq!(decoded.color.transfer, "bt709", "the file names its transfer");

    let linear = root.join("linear");
    let report = export(
        &data,
        json!({
            "source": still.to_string_lossy(),
            "output": linear.to_string_lossy(),
            "transfer": "linear",
        }),
    );
    assert_eq!(report["transfer"], json!("linear"));
    assert_eq!(report["transfer_code"], json!(2));
    let decoded = decode_dpx(&linear.with_file_name("linear_0000.dpx"));
    assert_eq!(decoded.color.transfer, "linear", "the file names its transfer");
}

#[test]
fn frame_ranges_select_exactly_the_planned_pictures() {
    let scratch = Scratch::new("ranges");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    // An explicit first frame starts the sequence there.
    let first = root.join("range-first");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": first.to_string_lossy(),
            "first": 1,
            "bit_depth": "16",
        }),
    );
    assert_eq!(report["frames"], json!(2));
    assert_eq!(report["first"], json!(1));
    assert_eq!(report["last"], json!(2));
    assert!(first.with_file_name("range-first_0000.dpx").is_file());
    assert!(first.with_file_name("range-first_0001.dpx").is_file());
    assert!(!first.with_file_name("range-first_0002.dpx").exists());
    let decoded = decode_dpx(&first.with_file_name("range-first_0000.dpx"));
    assert_round_trip(
        &decoded,
        &source_frame(&source, 1).rgba16,
        0,
        "the first frame is the requested one",
    );

    // A count stops the sequence after that many pictures.
    let count = root.join("range-count");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": count.to_string_lossy(),
            "count": 2,
        }),
    );
    assert_eq!(report["frames"], json!(2));
    assert_eq!(report["last"], json!(1));
    assert!(count.with_file_name("range-count_0000.dpx").is_file());
    assert!(count.with_file_name("range-count_0001.dpx").is_file());
    assert!(!count.with_file_name("range-count_0002.dpx").exists());

    // An explicit last frame ends the sequence there.
    let last = root.join("range-last");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": last.to_string_lossy(),
            "last": 1,
        }),
    );
    assert_eq!(report["frames"], json!(2));
    assert_eq!(report["last"], json!(1));

    // A single picture in the middle of the source.
    let middle = root.join("range-middle");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": middle.to_string_lossy(),
            "first": 1,
            "count": 1,
        }),
    );
    assert_eq!(report["frames"], json!(1));
    assert_eq!(report["first"], json!(1));
    assert_eq!(report["last"], json!(1));
    let decoded = decode_dpx(&middle.with_file_name("range-middle_0000.dpx"));
    assert_round_trip(
        &decoded,
        &source_frame(&source, 1).rgba16,
        0,
        "the middle frame is the requested one",
    );
}

#[test]
fn output_naming_covers_every_mode() {
    let scratch = Scratch::new("naming");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    // A template in the output path places every picture.
    let template = root.join("seq_%04d.dpx");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": template.to_string_lossy(),
            "first": 0,
            "last": 1,
        }),
    );
    assert_eq!(report["frames"], json!(2));
    assert!(root.join("seq_0000.dpx").is_file());
    assert!(root.join("seq_0001.dpx").is_file());

    // A name template names the pictures inside the output directory.
    let directory = root.join("named");
    fs::create_dir_all(&directory).expect("the output directory exists");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": directory.to_string_lossy(),
            "name_template": "frame_%03d",
            "name_start": 10,
            "first": 0,
            "last": 1,
        }),
    );
    assert_eq!(report["frames"], json!(2));
    assert!(directory.join("frame_010.dpx").is_file());
    assert!(directory.join("frame_011.dpx").is_file());
    assert_eq!(report["name_start"], json!(10));

    // A trailing slash writes into the directory under the source stem.
    let into = root.join("into");
    fs::create_dir_all(&into).expect("the directory exists");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}{}", into.to_string_lossy(), "/"),
        }),
    );
    assert_eq!(report["frames"], json!(FRAMES));
    assert!(into.join("source_0000.dpx").is_file());
    assert!(into.join("source_0002.dpx").is_file());

    // A plain base path names the pictures next to it.
    let base = root.join("base");
    let report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": base.to_string_lossy(),
            "first": 0,
            "last": 0,
        }),
    );
    assert_eq!(report["frames"], json!(1));
    assert!(root.join("base_0000.dpx").is_file());
}

#[test]
fn a_timeline_exports_every_segment_in_order() {
    let scratch = Scratch::new("timeline");
    let root = scratch.path();
    let data = scratch.data();
    let first = root.join("first.mov");
    let second = root.join("second.mov");
    write_prores_4444(&first, FRAMES);
    write_prores_4444(&second, FRAMES);

    let timeline = root.join("timeline.json");
    fs::write(
        &timeline,
        json!({
            "segments": [
                {"source": first.to_string_lossy(), "first": 0, "last": 1},
                {"source": second.to_string_lossy(), "first": 1},
            ]
        })
        .to_string(),
    )
    .expect("the timeline document is written");

    let output = root.join("timeline-out");
    let report = export(
        &data,
        json!({
            "timeline": timeline.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": "16",
        }),
    );
    assert_eq!(report["frames"], json!(4));

    let expected: [(PathBuf, u64); 4] = [
        (output.with_file_name("timeline-out_0000.dpx"), 0),
        (output.with_file_name("timeline-out_0001.dpx"), 1),
        (output.with_file_name("timeline-out_0002.dpx"), 1),
        (output.with_file_name("timeline-out_0003.dpx"), 2),
    ];
    let sources = [&first, &second];
    for (index, (file, source_index)) in expected.iter().enumerate() {
        assert!(file.is_file(), "the timeline wrote picture {index}");
        let decoded = decode_dpx(file);
        let baseline = source_frame(
            if index < 2 { &first } else { &second },
            *source_index,
        );
        assert_round_trip(
            &decoded,
            &baseline.rgba16,
            0,
            &format!("timeline picture {index}"),
        );
    }
    let _ = sources;
}

#[test]
fn settings_drive_the_export() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let still = root.join("still.png");
    write_png_still(&still);
    let source = source_frame(&still, 0);

    let answer = cli_ok(&data, &["--settings-set", "dpx_sequence_export.bit_depth=12"]);
    assert_eq!(answer["key"], json!("dpx_sequence_export.bit_depth"));
    assert_eq!(answer["value"], json!("12"));
    let answer = cli_ok(&data, &["--settings-set", "dpx_sequence_export.endianness=little"]);
    assert_eq!(answer["key"], json!("dpx_sequence_export.endianness"));
    let answer = cli_ok(&data, &["--settings-set", "dpx_sequence_export.descriptor=abgr"]);
    assert_eq!(answer["key"], json!("dpx_sequence_export.descriptor"));
    let answer = cli_ok(
        &data,
        &["--settings-set", "dpx_sequence_export.name_template=frame_%04d"],
    );
    assert_eq!(answer["key"], json!("dpx_sequence_export.name_template"));
    let answer = cli_ok(&data, &["--settings-set", "dpx_sequence_export.name_start=5"]);
    assert_eq!(answer["key"], json!("dpx_sequence_export.name_start"));

    let output = root.join("settings-out");
    let report = export(
        &data,
        json!({
            "source": still.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["bit_depth"], json!(12));
    assert_eq!(report["endianness"], json!("little"));
    assert_eq!(report["descriptor"], json!("abgr"));
    assert_eq!(report["descriptor_code"], json!(52));
    assert_eq!(report["name_start"], json!(5));

    let file = root.join("frame_0005.dpx");
    assert!(file.is_file(), "the named settings wrote the picture");
    let decoded = decode_dpx(&file);
    let expected = expected_samples(&source, 12, 52);
    assert_round_trip(&decoded, &expected, tolerance(12), "the settings-driven export");

    for setting in [
        "dpx_sequence_export.mastering_white_point=0.31,0.32",
        "dpx_sequence_export.mastering_min_luminance=0.005",
        "dpx_sequence_export.mastering_luminance=4000",
    ] {
        cli_ok(data, &["--settings-set", setting]);
    }
    let report = export(data, json!({"source": still, "output": output, "name_start": 6}));
    assert_eq!(report["header_version"], "V2.0HDR");
    let bytes = fs::read(root.join("frame_0006.dpx")).unwrap();
    let volume = dpx_codec::read_header(&bytes).unwrap().hdr.extended.unwrap();
    assert_eq!(volume.mastering_white_point, [0.31, 0.32]);
    assert_eq!(volume.mastering_min_luminance, 0.005);
    assert_eq!(volume.mastering_luminance, 4000.0);
    assert_round_trip(&decode_dpx_bytes(&bytes, 0).unwrap(), &expected, tolerance(12), "HDR from settings");
}

#[test]
fn bad_requests_are_refused_without_writing_a_file() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    // A bit depth the product does not publish.
    let output = root.join("refused-depth");
    let error = cli_fails(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "bit_depth": "11",
            })
            .to_string(),
        ],
    );
    assert!(error.contains("11"), "the refusal names the bad depth: {error}");
    assert!(!output.with_file_name("refused-depth_0000.dpx").exists());

    // A field the operation does not publish.
    let output = root.join("refused-field");
    let error = cli_fails(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "bogus": true,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("bogus"),
        "the refusal names the unknown field: {error}"
    );

    // Neither a source nor a timeline.
    let output = root.join("refused-empty");
    let error = cli_fails(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({"output": output.to_string_lossy()}).to_string(),
        ],
    );
    assert!(
        error.contains("source"),
        "the refusal names the missing source: {error}"
    );

    // A first frame past the end of the source.
    let output = root.join("refused-range");
    let error = cli_fails(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "first": 99,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("past the last frame") || error.contains("outside"),
        "the refusal explains the range: {error}"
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
        seed_settings(data);
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(data)
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg-data"))
            .env("XDG_CONFIG_HOME", data.join("xdg-config"))
            .env("XDG_CACHE_HOME", data.join("xdg-cache"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the served product starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server pipe exists"));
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
        let mut server = Self {
            port,
            key: key.trim().to_string(),
            child,
        };
        server.wait_for_child();
        server
    }

    fn wait_for_child(&mut self) {
        for _ in 0..200 {
            if let Ok(stream) = TcpStream::connect(("127.0.0.1", self.port)) {
                stream
                    .set_write_timeout(Some(Duration::from_secs(5)))
                    .expect("the socket takes a write timeout");
                return;
            }
            match self.child.try_wait() {
                Ok(Some(status)) => panic!("the served product exited early: {status}"),
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(e) => panic!("the served product is watched: {e}"),
            }
        }
        panic!("the served product never opened port {}", self.port);
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .unwrap_or_else(|e| panic!("the server accepts the connection: {e}"));
        stream
            .set_write_timeout(Some(Duration::from_secs(10)))
            .expect("the socket takes a write timeout");
        let body = body.to_string();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.port,
            self.key,
            body.len()
        )
        .expect("the request is written");
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .expect("the response is read to the end");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let split = text
            .find("\r\n\r\n")
            .unwrap_or_else(|| panic!("the response carries a header block: {text}"));
        let status: u16 = text[..split]
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body_start = split + 4;
        let body = &text[body_start..];
        let value = serde_json::from_str(body)
            .unwrap_or_else(|e| panic!("the response parses: {e}: {body}"));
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
fn the_served_surface_lists_and_exports_the_operation() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);
    let output = root.join("served-out");

    let server = Server::start(&data);

    // The operation is published with every field it accepts.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("dpx_sequence_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "timeline",
        "output",
        "first",
        "last",
        "count",
        "bit_depth",
        "endianness",
        "descriptor",
        "version",
        "sample_format",
        "transfer",
        "colorimetric",
        "hdr_metadata",
        "mastering_primaries",
        "mastering_white_point",
        "mastering_min_luminance",
        "mastering_luminance",
        "max_content_light_level",
        "max_frame_average_light_level",
        "name_template",
        "name_start",
        "resource_mode",
        "workers",
        "read_cache_frames",
        "probe_cache_frames",
        "memory_budget_mb",
    ] {
        assert!(properties.get(field).is_some(), "the {field} field is published");
    }
    assert_eq!(
        properties["bit_depth"]["enum"],
        json!(["8", "10", "12", "16"]),
        "the bit depth choice carries every depth"
    );
    assert_eq!(
        properties["endianness"]["enum"],
        json!(["big", "little"])
    );
    assert_eq!(
        properties["descriptor"]["enum"],
        json!(["auto", "luma", "rgb", "rgba", "abgr"])
    );
    assert_eq!(
        properties["transfer"]["enum"],
        json!(["inherit", "linear", "bt709", "pq", "hlg"])
    );
    assert_eq!(
        properties["colorimetric"]["enum"],
        json!(["inherit", "bt709", "bt2020"])
    );
    assert_eq!(
        properties["version"]["enum"],
        json!(["v1", "v2"])
    );
    assert_eq!(
        properties["sample_format"]["enum"],
        json!(["integer", "bit1", "float16", "float32", "float64"])
    );
    assert_eq!(
        properties["hdr_metadata"]["enum"],
        json!(["preserve", "replace"])
    );
    assert_eq!(
        properties["resource_mode"]["enum"],
        json!(["auto", "standard", "performance", "yolo"])
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the schema refuses unpublished fields"
    );

    // The served export writes the sequence and answers with its report.
    let result = server.call(
        "dpx_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "rgba",
        }),
    );
    assert_ne!(result["isError"], json!(true), "the served export succeeds: {result}");
    let text = result["content"][0]["text"]
        .as_str()
        .expect("the answer carries text");
    let report: Value = serde_json::from_str(text).expect("the answer is JSON");
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["endianness"], json!("big"));
    assert_eq!(report["descriptor"], json!("rgba"));
    assert!(
        output.with_file_name("served-out_0000.dpx").is_file(),
        "the served export wrote the first frame"
    );
    let decoded = decode_dpx(&output.with_file_name("served-out_0000.dpx"));
    assert_round_trip(
        &decoded,
        &source_frame(&source, 0).rgba16,
        0,
        "the served export round trips",
    );

    // The served surface refuses an unpublished field the same way.
    let refused = server.call(
        "dpx_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("served-refused").to_string_lossy(),
            "bogus": true,
        }),
    );
    assert_eq!(refused["isError"], json!(true), "the refused call fails: {refused}");
    let text = refused["content"][0]["text"]
        .as_str()
        .expect("the refusal carries text");
    assert!(text.contains("bogus"), "the refusal names the field: {text}");
}

#[test]
fn the_alpha_channel_export_still_works() {
    let scratch = Scratch::new("alpha-regression");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    let output = root.join("alpha.png");
    let answer = cli_ok(
        &data,
        &[
            "--alpha-channel-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "format": "uncompressed_rgba",
            })
            .to_string(),
        ],
    );
    assert_eq!(answer["alpha_written"], json!(true), "the alpha export still carries its plane");
    assert!(output.is_file(), "the alpha export wrote its still");
}

// ---------------------------------------------------------------------------
// SMPTE 268M-2003 conformance regression tests (header, channel order,
// packing Method A, BT.709 luma, and small 2x1 frame interoperability).
// ---------------------------------------------------------------------------

#[test]
fn small_2x1_frame_emits_full_smpte_header_and_round_trips_as_source() {
    let scratch = Scratch::new("small-2x1");
    let root = scratch.path();
    let data = scratch.data();

    // Real 2x1 PPM: pixel 0 = pure red (255, 0, 0), pixel 1 = pure green (0, 255, 0).
    let ppm = root.join("two_by_one.ppm");
    fs::write(&ppm, b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00").expect("the 2x1 PPM writes");

    let out16 = root.join("small16");
    let report = export(
        &data,
        json!({
            "source": ppm.to_string_lossy(),
            "output": out16.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(report["frames"], json!(1));
    assert_eq!(report["width"], json!(2));
    assert_eq!(report["height"], json!(1));
    assert_eq!(report["bytes_written"], json!(1_664 + 12));

    let file16 = out16.with_file_name("small16_0000.dpx");
    let bytes = fs::read(&file16).expect("the 2x1 DPX reads");
    assert_smpte_header(&bytes, true, 2, 1, 50, 6, 16);

    // Exact on-disk R,G,B order for descriptor 50:
    // pixel 0 = pure red  -> R=0xFFFF, G=0x0000, B=0x0000
    // pixel 1 = pure green -> R=0x0000, G=0xFFFF, B=0x0000
    assert_eq!(
        &bytes[DPX_HEADER_SIZE..],
        &[
            0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
        ],
        "descriptor 50 16-bit big-endian must store R,G,B on disk for interoperable readers"
    );

    // Product's own DPX reader must decode the 2x1 file cleanly.
    let decoded = decode_dpx(&file16);
    assert_eq!((decoded.width, decoded.height), (2, 1));
    assert_eq!(
        decoded.rgba16,
        vec![65_535, 0, 0, 65_535, 0, 65_535, 0, 65_535]
    );

    // Independent SMPTE byte reader must agree.
    assert_eq!(
        independent_smpte_read_rgba16(&bytes),
        vec![65_535, 0, 0, 65_535, 0, 65_535, 0, 65_535]
    );

    // Passing that 2x1 DPX back into the CLI as a source must succeed (regression for F1).
    let reexport = root.join("small16-reexport");
    let re_report = export(
        &data,
        json!({
            "source": file16.to_string_lossy(),
            "output": reexport.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "little",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(re_report["frames"], json!(1));
    assert_eq!(re_report["bytes_written"], json!(1_664 + 12));
    let re_file = reexport.with_file_name("small16-reexport_0000.dpx");
    let re_bytes = fs::read(&re_file).expect("the re-exported 2x1 DPX reads");
    assert_smpte_header(&re_bytes, false, 2, 1, 50, 6, 16);
    assert_eq!(
        independent_smpte_read_rgba16(&re_bytes),
        vec![65_535, 0, 0, 65_535, 0, 65_535, 0, 65_535]
    );

    // A truncated 1024-byte-header 2x1 file (1036 bytes) must be rejected by the DPX decoder.
    let mut legacy_bad = vec![0u8; 1036];
    legacy_bad[0..4].copy_from_slice(b"SDPX");
    legacy_bad[4..8].copy_from_slice(&1024u32.to_be_bytes());
    legacy_bad[772..776].copy_from_slice(&2u32.to_be_bytes());
    legacy_bad[776..780].copy_from_slice(&1u32.to_be_bytes());
    legacy_bad[800] = 50;
    legacy_bad[803] = 16;
    assert!(
        decode_dpx_bytes(&legacy_bad, 0).is_err(),
        "a 1024-byte-header 2x1 file (1036 bytes) must be rejected"
    );
}

#[test]
fn raw_bytes_match_smpte_channel_order_and_method_a_packing() {
    let scratch = Scratch::new("smpte-packing");
    let root = scratch.path();
    let data = scratch.data();

    // Real 2x1 16-bit RGBA PNG with well-separated channels:
    // pixel 0: R=65535, G=16384, B=0,     A=32768
    // pixel 1: R=0,     G=65535, B=49152, A=16384
    let png = root.join("two_rgba.png");
    let src_rgba = vec![
        65_535u16, 16_384, 0, 32_768,
        0, 65_535, 49_152, 16_384,
    ];
    let frame = FrameData::from_rgba16(
        2,
        1,
        src_rgba.clone(),
        16,
        true,
        ColorMetadata { target_transfer: "bt709".into(), ..ColorMetadata::default() },
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .expect("the 2x1 RGBA fixture builds");
    fs::write(&png, encode_png_rgba(&frame, 16)).expect("the 2x1 PNG writes");

    // 1. 16-bit RGBA (descriptor 51) -> R, G, B, A on disk, packing = 0.
    let rgba16 = root.join("rgba16");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": rgba16.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "rgba",
        }),
    );
    let b = fs::read(rgba16.with_file_name("rgba16_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 51, 6, 16);
    assert_eq!(
        &b[DPX_HEADER_SIZE..DPX_HEADER_SIZE + 8],
        &[
            0xFF, 0xFF, // R = 65535
            0x40, 0x00, // G = 16384
            0x00, 0x00, // B = 0
            0x80, 0x00, // A = 32768
        ],
        "descriptor 51 must store R,G,B,A on disk"
    );

    // 2. 16-bit ABGR (descriptor 52) -> A, B, G, R on disk, packing = 0.
    let abgr16 = root.join("abgr16");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": abgr16.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "abgr",
        }),
    );
    let b = fs::read(abgr16.with_file_name("abgr16_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 52, 6, 16);
    assert_eq!(
        &b[DPX_HEADER_SIZE..DPX_HEADER_SIZE + 8],
        &[
            0x80, 0x00, // A = 32768
            0x00, 0x00, // B = 0
            0x40, 0x00, // G = 16384
            0xFF, 0xFF, // R = 65535
        ],
        "descriptor 52 must store A,B,G,R on disk"
    );

    // 10-bit Method A RGB has leading fill followed by R, G, B.
    let rgb10 = root.join("rgb10");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": rgb10.to_string_lossy(),
            "bit_depth": "10",
            "endianness": "big",
            "descriptor": "rgb",
        }),
    );
    let b = fs::read(rgb10.with_file_name("rgb10_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 50, 6, 10);
    let w0 = u32::from_be_bytes(b[DPX_HEADER_SIZE..DPX_HEADER_SIZE + 4].try_into().unwrap());
    assert_eq!(w0, 0x3ff4_0000, "two leading zeros, red 1023, green 256, blue 0");

    // 8 datums span three 32-bit words.
    let rgba10 = root.join("rgba10");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": rgba10.to_string_lossy(),
            "bit_depth": "10",
            "endianness": "big",
            "descriptor": "rgba",
        }),
    );
    let b = fs::read(rgba10.with_file_name("rgba10_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 51, 6, 10);
    assert_eq!(
        b.len() - DPX_HEADER_SIZE,
        12,
        "2x1 10-bit Method A RGBA must occupy 3 32-bit words (12 bytes)"
    );
    let words: Vec<u32> = b[DPX_HEADER_SIZE..]
        .chunks_exact(4)
        .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
        .collect();
    // Word 0 = (R0, G0, B0), Word 1 = (A0, R1, G1), Word 2 = (B1, A1, 0).
    assert_eq!(words, [
        (1023 << 20) | (256 << 10),
        (512 << 20) | 1023,
        (scale_sample(49_152, 10) << 20) | (256 << 10),
    ]);

    // 12-bit Method A has four leading zeros per halfword.
    let rgb12 = root.join("rgb12");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": rgb12.to_string_lossy(),
            "bit_depth": "12",
            "endianness": "big",
            "descriptor": "rgb",
        }),
    );
    let b = fs::read(rgb12.with_file_name("rgb12_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 50, 6, 12);
    let s_r = u16::from_be_bytes([b[DPX_HEADER_SIZE], b[DPX_HEADER_SIZE + 1]]);
    let s_g = u16::from_be_bytes([b[DPX_HEADER_SIZE + 2], b[DPX_HEADER_SIZE + 3]]);
    let s_b = u16::from_be_bytes([b[DPX_HEADER_SIZE + 4], b[DPX_HEADER_SIZE + 5]]);
    assert_eq!(s_r, 0x0fff);
    assert_eq!(s_g, scale_sample(16_384, 12) as u16);
    assert_eq!(s_b, 0);

    // 6. 8-bit RGB (descriptor 50) -> packing = 0, R,G,B order, 2x1 line (6 bytes) padded to 8 bytes.
    let rgb8 = root.join("rgb8");
    export(
        &data,
        json!({
            "source": png.to_string_lossy(),
            "output": rgb8.to_string_lossy(),
            "bit_depth": "8",
            "endianness": "big",
            "descriptor": "rgb",
        }),
    );
    let b = fs::read(rgb8.with_file_name("rgb8_0000.dpx")).unwrap();
    assert_smpte_header(&b, true, 2, 1, 50, 6, 8);
    assert_eq!(
        &b[DPX_HEADER_SIZE..],
        &[
            scale_sample(65_535, 8) as u8,
            scale_sample(16_384, 8) as u8,
            scale_sample(0, 8) as u8,
            scale_sample(0, 8) as u8,
            scale_sample(65_535, 8) as u8,
            scale_sample(49_152, 8) as u8,
            0,
            0,
        ],
        "8-bit descriptor 50 must store R,G,B with 32-bit scanline padding"
    );
}

#[test]
fn luma_samples_match_declared_bt709_colorimetric_specification() {
    let scratch = Scratch::new("bt709-luma");
    let root = scratch.path();
    let data = scratch.data();

    // Real 3x1 PPM with pure primaries: Red, Green, Blue.
    // BT.709 (0.2126, 0.7152, 0.0722) vs Rec. 601 (0.299, 0.587, 0.114) differ by >2700 codes at 16-bit.
    let ppm = root.join("primaries.ppm");
    fs::write(&ppm, b"P6\n3 1\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff")
        .expect("the 3x1 PPM writes");

    let out16 = root.join("luma16");
    export(
        &data,
        json!({
            "source": ppm.to_string_lossy(),
            "output": out16.to_string_lossy(),
            "bit_depth": "16",
            "endianness": "big",
            "descriptor": "luma",
        }),
    );
    let b16 = fs::read(out16.with_file_name("luma16_0000.dpx")).unwrap();
    assert_smpte_header(&b16, true, 3, 1, 6, 6, 16);
    assert_eq!(b16[802], 6, "header colorimetric specification must be ITU-R BT.709 (6)");

    let y_red = u16::from_be_bytes([b16[DPX_HEADER_SIZE], b16[DPX_HEADER_SIZE + 1]]);
    let y_green = u16::from_be_bytes([b16[DPX_HEADER_SIZE + 2], b16[DPX_HEADER_SIZE + 3]]);
    let y_blue = u16::from_be_bytes([b16[DPX_HEADER_SIZE + 4], b16[DPX_HEADER_SIZE + 5]]);

    assert_eq!(y_red, 13_933, "pure red BT.709 luma must be round(65535 * 0.2126) = 13933 (not Rec. 601 19594)");
    assert_eq!(y_green, 46_871, "pure green BT.709 luma must be round(65535 * 0.7152) = 46871 (not Rec. 601 38469)");
    assert_eq!(y_blue, 4_732, "pure blue BT.709 luma must be round(65535 * 0.0722) = 4732 (not Rec. 601 7470)");

    // Luma starts in the low slot with two leading zero fill bits.
    let out10 = root.join("luma10");
    export(
        &data,
        json!({
            "source": ppm.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "bit_depth": "10",
            "endianness": "big",
            "descriptor": "luma",
        }),
    );
    let b10 = fs::read(out10.with_file_name("luma10_0000.dpx")).unwrap();
    assert_smpte_header(&b10, true, 3, 1, 6, 6, 10);
    assert_eq!(b10.len() - DPX_HEADER_SIZE, 4, "3 luma pixels at 10-bit Method A fit in 1 32-bit word");
    let w = u32::from_be_bytes(b10[DPX_HEADER_SIZE..DPX_HEADER_SIZE + 4].try_into().unwrap());
    assert_eq!(w >> 30, 0);
    assert_eq!(w & 0x3FF, scale_sample(13_933, 10));
    assert_eq!((w >> 10) & 0x3FF, scale_sample(46_871, 10));
    assert_eq!((w >> 20) & 0x3FF, scale_sample(4_732, 10));

    let decoded10 = decode_dpx(&out10.with_file_name("luma10_0000.dpx"));
    assert_eq!(decoded10.rgba16, independent_smpte_read_rgba16(&b10));
}

// ---------------------------------------------------------------------------
// Independent SMPTE 268M-2003 color fidelity, single-frame multicore
// parallelization, and R16 runtime resource settings regression tests.
// ---------------------------------------------------------------------------

fn rgba16_to_rgba8_pixels(samples: &[u16]) -> Vec<[u8; 4]> {
    assert_eq!(
        samples.len() % 4,
        0,
        "decoded RGBA16 sample count must be a multiple of 4"
    );
    samples
        .chunks_exact(4)
        .map(|px| {
            [
                ((u32::from(px[0]) * 255 + 32_768) / 65_535) as u8,
                ((u32::from(px[1]) * 255 + 32_768) / 65_535) as u8,
                ((u32::from(px[2]) * 255 + 32_768) / 65_535) as u8,
                ((u32::from(px[3]) * 255 + 32_768) / 65_535) as u8,
            ]
        })
        .collect()
}

fn assert_primary_rgb_order(px: &[[u8; 4]], label: &str) {
    assert_eq!(px.len(), 3, "{label}: pixel count must be 3");
    assert!(
        px[0][0] >= 250 && px[0][1] <= 5 && px[0][2] <= 5,
        "{label}: pixel 0 must be RED (no R/B swap), got {:?}",
        px[0]
    );
    assert!(
        px[1][0] <= 5 && px[1][1] >= 250 && px[1][2] <= 5,
        "{label}: pixel 1 must be GREEN, got {:?}",
        px[1]
    );
    assert!(
        px[2][0] <= 5 && px[2][1] <= 5 && px[2][2] >= 250,
        "{label}: pixel 2 must be BLUE (no R/B swap), got {:?}",
        px[2]
    );
}

fn assert_primary_rgba_order(px: &[[u8; 4]], label: &str) {
    assert_eq!(px.len(), 3, "{label}: pixel count must be 3");
    assert!(
        px[0][0] >= 250 && px[0][1] <= 5 && px[0][2] <= 5 && px[0][3].abs_diff(128) <= 2,
        "{label}: pixel 0 RGBA mismatch: {:?}",
        px[0]
    );
    assert!(
        px[1][0] <= 5 && px[1][1] >= 250 && px[1][2] <= 5 && px[1][3].abs_diff(191) <= 2,
        "{label}: pixel 1 RGBA mismatch: {:?}",
        px[1]
    );
    assert!(
        px[2][0] <= 5 && px[2][1] <= 5 && px[2][2] >= 250 && px[2][3] >= 250,
        "{label}: pixel 2 RGBA mismatch: {:?}",
        px[2]
    );
}

#[test]
fn independent_readers_decode_exported_dpx_without_red_blue_swap() {
    let scratch = Scratch::new("independent-readers");
    let root = scratch.path();
    let data = scratch.data();

    // Real 3x1 PPM with pure primaries: Red, Green, Blue.
    let ppm = root.join("primaries.ppm");
    fs::write(&ppm, b"P6\n3 1\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff")
        .expect("the 3x1 PPM writes");

    // Real 3x1 16-bit RGBA PNG with pure primaries + distinct alpha levels.
    let png = root.join("primaries_rgba.png");
    let rgba_src = vec![
        65_535u16, 0, 0, 32_768,
        0, 65_535, 0, 49_152,
        0, 0, 65_535, 65_535,
    ];
    let frame = FrameData::from_rgba16(
        3,
        1,
        rgba_src,
        16,
        true,
        ColorMetadata { target_transfer: "bt709".into(), ..ColorMetadata::default() },
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .expect("the 3x1 RGBA PNG builds");
    fs::write(&png, encode_png_rgba(&frame, 16)).expect("the 3x1 RGBA PNG writes");

    // Test every RGB bit depth (8, 10, 12, 16) in both big and little endianness
    // against both the independent SMPTE 268M-2003 wire reader and the product decoder.
    for depth in [8_u8, 10, 12, 16] {
        for endianness in ["big", "little"] {
            let output = root.join(format!("interop-rgb-{depth}-{endianness}"));
            export(
                &data,
                json!({
                    "source": ppm.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "bit_depth": depth.to_string(),
                    "endianness": endianness,
                    "descriptor": "rgb",
                }),
            );
            let file = output.with_file_name(format!("interop-rgb-{depth}-{endianness}_0000.dpx"));
            let bytes = fs::read(&file).unwrap();
            assert_smpte_header(&bytes, endianness == "big", 3, 1, 50, 6, depth);

            let smpte_rgba16 = independent_smpte_read_rgba16(&bytes);
            let product = decode_dpx(&file);
            assert_eq!(
                product.rgba16, smpte_rgba16,
                "product decoder and independent SMPTE 268M-2003 reader must match for {depth}-bit {endianness} RGB"
            );
            assert_primary_rgb_order(
                &rgba16_to_rgba8_pixels(&smpte_rgba16),
                &format!("independent SMPTE {depth}-bit {endianness} RGB"),
            );
            assert_primary_rgb_order(
                &rgba16_to_rgba8_pixels(&product.rgba16),
                &format!("product decoder {depth}-bit {endianness} RGB"),
            );
        }
    }

    // Verify RGBA (8, 10, 12, 16-bit) preserves R, G, B, and A without channel swap.
    for depth in [8_u8, 10, 12, 16] {
        for endianness in ["big", "little"] {
            let output = root.join(format!("interop-rgba-{depth}-{endianness}"));
            export(
                &data,
                json!({
                    "source": png.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "bit_depth": depth.to_string(),
                    "endianness": endianness,
                    "descriptor": "rgba",
                }),
            );
            let file = output.with_file_name(format!("interop-rgba-{depth}-{endianness}_0000.dpx"));
            let bytes = fs::read(&file).unwrap();
            assert_smpte_header(&bytes, endianness == "big", 3, 1, 51, 6, depth);

            let smpte_rgba16 = independent_smpte_read_rgba16(&bytes);
            let product = decode_dpx(&file);
            assert_eq!(
                product.rgba16, smpte_rgba16,
                "product decoder and independent SMPTE 268M-2003 reader must match for {depth}-bit {endianness} RGBA"
            );
            assert_primary_rgba_order(
                &rgba16_to_rgba8_pixels(&smpte_rgba16),
                &format!("independent SMPTE {depth}-bit {endianness} RGBA"),
            );
            assert_primary_rgba_order(
                &rgba16_to_rgba8_pixels(&product.rgba16),
                &format!("product decoder {depth}-bit {endianness} RGBA"),
            );
        }
    }
}

#[test]
fn single_frame_export_parallelizes_across_multicore_cpu_and_matches_single_worker_bytes() {
    let scratch = Scratch::new("single-frame-parallel");
    let root = scratch.path();
    let data = scratch.data();

    // Real 64x64 16-bit RGBA PNG still so every worker receives a non-empty band of scanlines.
    let w = 64u32;
    let h = 64u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 1023) % 65_536) as u16;
            let g = ((y * 1023) % 65_536) as u16;
            let b = (((x + y) * 511) % 65_536) as u16;
            let a = (32_768 + ((x * 256) % 32_768)) as u16;
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    let still = root.join("still64.png");
    let frame = FrameData::from_rgba16(
        w,
        h,
        rgba,
        16,
        true,
        ColorMetadata { target_transfer: "bt709".into(), ..ColorMetadata::default() },
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .expect("the 64x64 still builds");
    fs::write(&still, encode_png_rgba(&frame, 16)).expect("the 64x64 still writes");

    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    for (depth, descriptor) in [(8, "rgb"), (10, "rgb"), (10, "luma"), (12, "rgba"), (16, "abgr")] {
        let out_parallel = root.join(format!("par-{depth}-{descriptor}"));
        let par_report = export(
            &data,
            json!({
                "source": still.to_string_lossy(),
                "output": out_parallel.to_string_lossy(),
                "bit_depth": depth.to_string(),
                "endianness": "big",
                "descriptor": descriptor,
            }),
        );
        assert_eq!(par_report["frames"], json!(1));
        assert_eq!(par_report["frame_workers"], json!(1));
        if host_cores > 1 {
            assert!(
                par_report["row_workers"].as_u64().unwrap_or(0) > 1,
                "single-frame export must parallelize scanlines across multicore CPU on a {host_cores}-core host: {par_report}"
            );
            assert!(
                par_report["workers"].as_u64().unwrap_or(0) > 1,
                "default worker budget must use multicore CPU: {par_report}"
            );
        }

        let out_serial = root.join(format!("ser-{depth}-{descriptor}"));
        let ser_report = export(
            &data,
            json!({
                "source": still.to_string_lossy(),
                "output": out_serial.to_string_lossy(),
                "bit_depth": depth.to_string(),
                "endianness": "big",
                "descriptor": descriptor,
                "workers": 1,
            }),
        );
        assert_eq!(ser_report["workers"], json!(1));
        assert_eq!(ser_report["frame_workers"], json!(1));
        assert_eq!(ser_report["row_workers"], json!(1));

        let par_bytes = fs::read(out_parallel.with_file_name(format!("par-{depth}-{descriptor}_0000.dpx"))).unwrap();
        let ser_bytes = fs::read(out_serial.with_file_name(format!("ser-{depth}-{descriptor}_0000.dpx"))).unwrap();
        assert_eq!(
            par_bytes, ser_bytes,
            "parallel single-frame DPX export must be byte-for-byte identical to single-worker export ({depth}-bit {descriptor})"
        );
    }
}

#[test]
fn runtime_resource_settings_and_memory_budget_govern_dpx_export() {
    let scratch = Scratch::new("resource-settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_prores_4444(&source, FRAMES);

    // 1. Standard vs Performance vs YOLO resource modes adjust default cache and worker sizing.
    let std_report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("mode-std").to_string_lossy(),
            "resource_mode": "standard",
        }),
    );
    assert_eq!(std_report["resource_mode"], json!("standard"));
    assert_eq!(std_report["yolo"], json!(false));
    assert_eq!(std_report["read_cache_frames"], json!(4));
    assert_eq!(std_report["probe_cache_frames"], json!(2));

    let perf_report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("mode-perf").to_string_lossy(),
            "resource_mode": "performance",
        }),
    );
    assert_eq!(perf_report["resource_mode"], json!("performance"));
    assert_eq!(perf_report["yolo"], json!(false));
    assert_eq!(perf_report["read_cache_frames"], json!(8));
    assert_eq!(perf_report["probe_cache_frames"], json!(4));

    let yolo_report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("mode-yolo").to_string_lossy(),
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo_report["resource_mode"], json!("yolo"));
    assert_eq!(yolo_report["yolo"], json!(true));
    let yolo_read_cache = yolo_report["read_cache_frames"].as_u64().unwrap_or(0);
    let yolo_probe_cache = yolo_report["probe_cache_frames"].as_u64().unwrap_or(0);
    let host_mem = disc_library::memory_budget::measure_system();
    let host_avail = if host_mem.system_available > 0 {
        host_mem.system_available
    } else {
        host_mem.system_total
    };
    if host_avail > 512 * 1024 * 1024 {
        assert!(
            yolo_read_cache > 16,
            "automatic YOLO read_cache_frames must scale from available memory beyond fixed 16: {yolo_report}"
        );
        assert!(
            yolo_probe_cache > 8,
            "automatic YOLO probe_cache_frames must scale from available memory beyond fixed 8: {yolo_report}"
        );
    } else {
        assert!(yolo_read_cache >= 2 && yolo_probe_cache >= 2);
    }
    assert_eq!(yolo_report["memory_ceiling_bytes"], Value::Null);
    assert!(
        yolo_report["workers"].as_u64().unwrap_or(0) >= std_report["workers"].as_u64().unwrap_or(0),
        "YOLO worker budget must be at least Standard worker budget"
    );

    // Automatic YOLO read_cache_frames scales inversely with decoded frame footprint
    // from live available host memory (not a fixed constant).
    let still_small = root.join("yolo-small-32x24.png");
    write_png_still(&still_small);
    let still_large = root.join("yolo-large-128x128.png");
    let large_rgba = vec![32_768u16; 128 * 128 * 4];
    let large_frame = FrameData::from_rgba16(
        128,
        128,
        large_rgba,
        16,
        true,
        ColorMetadata { target_transfer: "bt709".into(), ..ColorMetadata::default() },
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .expect("the 128x128 still builds");
    fs::write(&still_large, encode_png_rgba(&large_frame, 16)).expect("the 128x128 still writes");

    let yolo_small = export(
        &data,
        json!({
            "source": still_small.to_string_lossy(),
            "output": root.join("yolo-scale-small").to_string_lossy(),
            "resource_mode": "yolo",
            "workers": 1,
        }),
    );
    let yolo_large = export(
        &data,
        json!({
            "source": still_large.to_string_lossy(),
            "output": root.join("yolo-scale-large").to_string_lossy(),
            "resource_mode": "yolo",
            "workers": 1,
        }),
    );
    if host_avail > 512 * 1024 * 1024 {
        let small_cache = yolo_small["read_cache_frames"].as_u64().unwrap_or(0);
        let large_cache = yolo_large["read_cache_frames"].as_u64().unwrap_or(0);
        assert!(
            small_cache > large_cache * 10,
            "automatic YOLO read_cache_frames must scale with available memory / frame size (32x24={small_cache}, 128x128={large_cache})"
        );
    }

    // Explicit cache overrides in YOLO mode remain respected verbatim.
    let yolo_explicit = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("mode-yolo-explicit").to_string_lossy(),
            "resource_mode": "yolo",
            "read_cache_frames": 12,
            "probe_cache_frames": 5,
        }),
    );
    assert_eq!(yolo_explicit["read_cache_frames"], json!(12));
    assert_eq!(yolo_explicit["probe_cache_frames"], json!(5));

    // 2. Explicit dpx_sequence_export.* settings drive workers, cache sizes, and resource mode.
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.resource_mode=performance"]);
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.workers=2"]);
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.read_cache_frames=6"]);
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.probe_cache_frames=3"]);
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.memory_budget_mb=256"]);
    let cfg_report = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": root.join("mode-cfg").to_string_lossy(),
        }),
    );
    assert_eq!(cfg_report["resource_mode"], json!("performance"));
    assert_eq!(cfg_report["workers"], json!(2));
    assert_eq!(cfg_report["read_cache_frames"], json!(6));
    assert_eq!(cfg_report["probe_cache_frames"], json!(3));
    assert!(
        cfg_report["memory_ceiling_bytes"].as_u64().unwrap_or(u64::MAX) <= 256 * 1024 * 1024,
        "explicit memory_budget_mb must cap memory_ceiling_bytes: {cfg_report}"
    );

    // 3. Global memory_budget.mode & memory_budget.ceiling_bytes govern auto DPX runs:
    //    a tight ceiling smaller than one frame refuses cleanly in standard mode,
    //    while YOLO lifts software caps and completes the export cleanly.
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.resource_mode=auto"]);
    cli_ok(&data, &["--settings-set", "dpx_sequence_export.memory_budget_mb=0"]);
    cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=1024"]);

    let tight_out = root.join("tight-std");
    let err = cli_fails(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": tight_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("memory budget") || err.contains("resident memory"),
        "tight memory_budget.ceiling_bytes must produce a truthful budget error: {err}"
    );
    assert!(
        !tight_out.with_file_name("tight-std_0000.dpx").exists(),
        "budget refusal must not write partial output files"
    );

    let yolo_override_out = root.join("tight-yolo");
    let yolo_override = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": yolo_override_out.to_string_lossy(),
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo_override["yolo"], json!(true));
    assert_eq!(yolo_override["frames"], json!(FRAMES));
    assert!(yolo_override_out.with_file_name("tight-yolo_0000.dpx").is_file());
}

#[test]
fn unicode_name_and_output_templates_succeed_over_cli_and_rpc() {
    let scratch = Scratch::new("unicode-templates");
    let root = scratch.path();
    let data = scratch.data();

    let ppm = root.join("primaries.ppm");
    fs::write(&ppm, b"P6\n3 1\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff")
        .expect("the 3x1 PPM writes");

    // 1. CLI with UTF-8 multi-byte name_template whose len - 4 falls inside 'é'.
    let cli_dir = root.join("cli-unicode");
    fs::create_dir_all(&cli_dir).expect("cli-unicode directory exists");
    let report = export(
        &data,
        json!({
            "source": ppm.to_string_lossy(),
            "output": format!("{}/", cli_dir.to_string_lossy()),
            "name_template": "café_%d",
            "bit_depth": "16",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(report["frames"], json!(1));
    let cli_file = cli_dir.join("café_0.dpx");
    assert!(cli_file.is_file(), "CLI must write café_0.dpx without panicking");
    let bytes = fs::read(&cli_file).unwrap();
    assert_smpte_header(&bytes, true, 3, 1, 50, 6, 16);
    assert_primary_rgb_order(
        &rgba16_to_rgba8_pixels(&independent_smpte_read_rgba16(&bytes)),
        "CLI Unicode café_%d",
    );

    // 2. CLI with multi-byte Unicode template that already carries .DPX extension and CJK stem.
    let cjk_report = export(
        &data,
        json!({
            "source": ppm.to_string_lossy(),
            "output": format!("{}/", cli_dir.to_string_lossy()),
            "name_template": "映像_%04d.DPX",
            "bit_depth": "10",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(cjk_report["frames"], json!(1));
    let cjk_file = cli_dir.join("映像_0000.DPX");
    assert!(cjk_file.is_file(), "CLI must preserve existing case-insensitive .DPX extension");

    // 3. Served RPC with the exact UTF-8 name_template "café_%d" must succeed with HTTP 200
    //    and leave the request worker and server healthy.
    let rpc_dir = root.join("rpc-unicode");
    fs::create_dir_all(&rpc_dir).expect("rpc-unicode directory exists");
    let server = Server::start(&data);
    let rpc_result = server.call(
        "dpx_sequence_export",
        json!({
            "source": ppm.to_string_lossy(),
            "output": format!("{}/", rpc_dir.to_string_lossy()),
            "name_template": "café_%d",
            "bit_depth": "16",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(
        rpc_result["isError"],
        json!(false),
        "RPC Unicode template must succeed: {rpc_result}"
    );
    let rpc_file = rpc_dir.join("café_0.dpx");
    assert!(rpc_file.is_file(), "RPC must write café_0.dpx without panicking its worker");
    let rpc_bytes = fs::read(&rpc_file).unwrap();
    assert_smpte_header(&rpc_bytes, true, 3, 1, 50, 6, 16);
    assert_primary_rgb_order(
        &rgba16_to_rgba8_pixels(&decode_dpx(&rpc_file).rgba16),
        "RPC Unicode café_%d",
    );

    // Follow-up RPC request confirms server remains healthy.
    let tools = server.tools_list();
    assert!(
        tools["tools"].as_array().is_some_and(|a| !a.is_empty()),
        "server remains healthy after Unicode DPX export"
    );
}

#[test]
fn relative_output_templates_write_into_requested_directory_once() {
    let scratch = Scratch::new("relative-templates");
    let root = scratch.path();
    let data = scratch.data();

    let source = root.join("source.mov");
    write_prores_4444(&source, 2);

    // 1. CLI with relative output template "relative/shot_%04d" from working dir `root`.
    let output = command(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": "relative/shot_%04d",
                "bit_depth": "16",
                "descriptor": "rgb",
            })
            .to_string(),
        ],
    )
    .current_dir(root)
    .output()
    .expect("the product binary runs");
    assert!(
        output.status.success(),
        "relative output template must succeed: {}",
        combined(&output)
    );
    let report: Value = serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim())
        .expect("CLI answers with JSON");
    assert_eq!(report["frames"], json!(2));
    assert_eq!(report["directory"], json!("relative"));

    let frame0 = root.join("relative").join("shot_0000.dpx");
    let frame1 = root.join("relative").join("shot_0001.dpx");
    assert!(frame0.is_file(), "frame 0 must exist at relative/shot_0000.dpx");
    assert!(frame1.is_file(), "frame 1 must exist at relative/shot_0001.dpx");
    assert!(
        !root.join("relative").join("relative").exists(),
        "relative directory must never be duplicated"
    );
    let decoded0 = decode_dpx(&frame0);
    assert_eq!((decoded0.width, decoded0.height), (WIDTH, HEIGHT));

    // 2. Nested relative Unicode output template with explicit extension.
    let nested_out = command(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": "nested/sub/café_%03d.dpx",
                "first": 0,
                "count": 1,
                "bit_depth": "10",
                "descriptor": "rgb",
            })
            .to_string(),
        ],
    )
    .current_dir(root)
    .output()
    .expect("the product binary runs");
    assert!(
        nested_out.status.success(),
        "nested relative Unicode output template must succeed: {}",
        combined(&nested_out)
    );
    assert!(root.join("nested").join("sub").join("café_000.dpx").is_file());
    assert!(!root.join("nested").join("sub").join("nested").exists());

    // 3. Placeholder in parent directory rather than file name returns a scoped error.
    let bad_dir_out = command(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": "dir_%04d/frame.dpx",
            })
            .to_string(),
        ],
    )
    .current_dir(root)
    .output()
    .expect("the product binary runs");
    assert!(
        !bad_dir_out.status.success(),
        "placeholder outside file name must be refused: {}",
        combined(&bad_dir_out)
    );
    assert!(
        !root.join("dir_%04d").exists(),
        "refused directory-placeholder template must not create directories"
    );
}

#[test]
fn name_start_overflow_returns_scoped_error_without_panic_or_partial_output() {
    let scratch = Scratch::new("name-start-overflow");
    let root = scratch.path();
    let data = scratch.data();

    let ppm = root.join("still.ppm");
    fs::write(&ppm, b"P6\n3 1\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff")
        .expect("the 3x1 PPM writes");
    let timeline = root.join("two_frames.json");
    fs::write(
        &timeline,
        json!({
            "segments": [
                { "source": ppm.to_string_lossy() },
                { "source": ppm.to_string_lossy() },
            ]
        })
        .to_string(),
    )
    .expect("the two-frame timeline writes");

    // 1. CLI two-frame timeline with name_start = i64::MAX must exit cleanly (not panic 101)
    //    and write no files or directories.
    let overflow_dir = root.join("overflow-out");
    let cli_out = command(
        &data,
        &[
            "--dpx-sequence-export",
            &json!({
                "timeline": timeline.to_string_lossy(),
                "output": format!("{}/", overflow_dir.to_string_lossy()),
                "name_start": i64::MAX,
            })
            .to_string(),
        ],
    )
    .output()
    .expect("the product binary runs");
    assert!(
        !cli_out.status.success(),
        "name_start overflow must fail: {}",
        combined(&cli_out)
    );
    assert_ne!(
        cli_out.status.code(),
        Some(101),
        "name_start overflow must return a scoped error, never panic with exit 101: {}",
        combined(&cli_out)
    );
    let err_text = combined(&cli_out);
    assert!(
        err_text.contains("overflow") && err_text.contains("name_start"),
        "scoped error must explain name_start overflow: {err_text}"
    );
    assert!(
        !overflow_dir.exists(),
        "name_start overflow must refuse before creating output directory or writing frame 0"
    );

    // 2. Served RPC with the same overflowing name_start returns HTTP 200 scoped error
    //    without killing its worker, and a subsequent valid export succeeds.
    let server = Server::start(&data);
    let (status, body) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "dpx_sequence_export",
            "arguments": {
                "timeline": timeline.to_string_lossy(),
                "output": format!("{}/", overflow_dir.to_string_lossy()),
                "name_start": i64::MAX,
            }
        }
    }));
    assert_eq!(status, 200, "overflow RPC must return HTTP 200: {body}");
    let is_scoped_error = body.get("error").is_some()
        || body
            .pointer("/result/isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    assert!(
        is_scoped_error,
        "overflow RPC must return a scoped error: {body}"
    );
    assert!(!overflow_dir.exists());

    // 3. Valid boundary cases: single frame at i64::MAX and two frames at i64::MAX - 1 succeed.
    let max_single_dir = root.join("max-single");
    let single_ok = server.call(
        "dpx_sequence_export",
        json!({
            "source": ppm.to_string_lossy(),
            "output": format!("{}/", max_single_dir.to_string_lossy()),
            "name_template": "f_%d",
            "name_start": i64::MAX,
            "bit_depth": "16",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(single_ok["isError"], json!(false), "single frame at i64::MAX succeeds: {single_ok}");
    assert!(max_single_dir.join(format!("f_{}.dpx", i64::MAX)).is_file());

    let max_two_dir = root.join("max-two");
    let two_ok = export(
        &data,
        json!({
            "timeline": timeline.to_string_lossy(),
            "output": format!("{}/", max_two_dir.to_string_lossy()),
            "name_template": "f_%d",
            "name_start": i64::MAX - 1,
            "bit_depth": "16",
            "descriptor": "rgb",
        }),
    );
    assert_eq!(two_ok["frames"], json!(2));
    assert!(max_two_dir.join(format!("f_{}.dpx", i64::MAX - 1)).is_file());
    assert!(max_two_dir.join(format!("f_{}.dpx", i64::MAX)).is_file());
}

/// Write a real multi-frame ProRes 4444 movie of arbitrary dimensions so
/// concurrent RPC exports run substantial overlapping decode/encode work.
fn write_prores_4444_sized(path: &Path, width: u32, height: u32, frames: u32) {
    let mut writer = Mp4Writer::create(path, width, height, FPS, &MediaTags::default(), &[])
        .expect("the sized ProRes writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
    let pixels = (width * height) as usize;
    for frame in 0..frames {
        let mut rgba = Vec::with_capacity(pixels * 4);
        for p in 0..pixels {
            let r = (4_096 + frame * 2_048 + (p as u32 % 256) * 128).min(60_000) as u16;
            let g = (16_000 + ((p as u32 / 16) % 256) * 128).min(60_000) as u16;
            let b = (40_000 + frame * 1_024 + (p as u32 % 64) * 64).min(60_000) as u16;
            let a = (50_000 + frame * 512).min(65_535) as u16;
            rgba.extend_from_slice(&[r, g, b, a]);
        }
        let sample = encode_prores_rgba16(
            &rgba,
            width as usize,
            height as usize,
            true,
            ProResProfile::Yuv4444,
            1,
            1,
            1,
        )
        .expect("the sized ProRes frame encodes");
        writer
            .write_video_sample(&sample, true)
            .expect("the sized ProRes frame writes");
    }
    writer.finish().expect("the sized ProRes movie finishes");
}

#[test]
fn concurrent_rpc_requests_isolate_per_request_resource_mode_and_memory_overrides() {
    use std::sync::{Arc, Barrier};

    // Part 1: Tight process-wide Standard budget (1024 bytes) on one served process.
    // Overlapping YOLO and explicit memory_budget_mb requests MUST succeed locally
    // while simultaneous "auto" requests MUST continue observing the untouched
    // 1024-byte process-wide ceiling and refuse cleanly with zero partial output.
    {
        let scratch = Scratch::new("rpc-concurrent-tight");
        let root = scratch.path();
        let data = scratch.data();
        let source = root.join("overlap.mov");
        write_prores_4444_sized(&source, 64, 48, 12);

        cli_ok(&data, &["--settings-set", "dpx_sequence_export.resource_mode=auto"]);
        cli_ok(&data, &["--settings-set", "dpx_sequence_export.memory_budget_mb=0"]);
        cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
        cli_ok(&data, &["--settings-set", "memory_budget.ceiling_bytes=1024"]);

        let server = Arc::new(Server::start(&data));
        let rounds = 3usize;
        let workers_per_round = 6usize; // 2 yolo + 2 explicit-mb + 2 auto

        for round in 0..rounds {
            let barrier = Arc::new(Barrier::new(workers_per_round));
            std::thread::scope(|scope| {
                for slot in 0..workers_per_round {
                    let server = Arc::clone(&server);
                    let barrier = Arc::clone(&barrier);
                    let source = source.clone();
                    let root = root.to_path_buf();
                    scope.spawn(move || {
                        barrier.wait();
                        match slot % 3 {
                            0 => {
                                let out = root.join(format!("r{round}-yolo-{slot}"));
                                let result = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "bit_depth": "16",
                                        "descriptor": "rgba",
                                        "resource_mode": "yolo",
                                    }),
                                );
                                assert_ne!(
                                    result["isError"],
                                    json!(true),
                                    "concurrent YOLO request r{round}/{slot} must succeed: {result}"
                                );
                                let report: Value = serde_json::from_str(
                                    result["content"][0]["text"].as_str().unwrap(),
                                )
                                .unwrap();
                                assert_eq!(report["resource_mode"], json!("yolo"));
                                assert_eq!(report["yolo"], json!(true));
                                assert_eq!(report["memory_ceiling_bytes"], Value::Null);
                                assert_eq!(report["frames"], json!(12));
                                let first_file =
                                    out.with_file_name(format!("r{round}-yolo-{slot}_0000.dpx"));
                                assert!(first_file.is_file());
                                let decoded = decode_dpx(&first_file);
                                assert_eq!((decoded.width, decoded.height), (64, 48));
                            }
                            1 => {
                                let out = root.join(format!("r{round}-mb-{slot}"));
                                let result = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "bit_depth": "10",
                                        "descriptor": "rgb",
                                        "resource_mode": "standard",
                                        "memory_budget_mb": 64,
                                    }),
                                );
                                assert_ne!(
                                    result["isError"],
                                    json!(true),
                                    "concurrent memory_budget_mb request r{round}/{slot} must succeed: {result}"
                                );
                                let report: Value = serde_json::from_str(
                                    result["content"][0]["text"].as_str().unwrap(),
                                )
                                .unwrap();
                                assert_eq!(report["resource_mode"], json!("standard"));
                                assert_eq!(report["yolo"], json!(false));
                                assert!(
                                    report["memory_ceiling_bytes"].as_u64().unwrap_or(u64::MAX)
                                        <= 64 * 1024 * 1024,
                                    "per-request 64 MiB override must stay bounded: {report}"
                                );
                                assert_eq!(report["frames"], json!(12));
                                let first_file =
                                    out.with_file_name(format!("r{round}-mb-{slot}_0000.dpx"));
                                assert!(first_file.is_file());
                            }
                            _ => {
                                let out = root.join(format!("r{round}-auto-{slot}"));
                                let result = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "resource_mode": "auto",
                                    }),
                                );
                                assert_eq!(
                                    result["isError"],
                                    json!(true),
                                    "concurrent auto request r{round}/{slot} must still observe untouched 1024-byte process ceiling: {result}"
                                );
                                let text = result["content"][0]["text"].as_str().unwrap_or("");
                                assert!(
                                    text.contains("memory budget")
                                        || text.contains("resident memory")
                                        || text.contains("ceiling"),
                                    "auto refusal must explain memory budget: {text}"
                                );
                                assert!(
                                    !out.with_file_name(format!("r{round}-auto-{slot}_0000.dpx"))
                                        .exists(),
                                    "refused auto request must write no output files"
                                );
                            }
                        }
                    });
                }
            });
        }

        // Post-concurrency sanity check: untouched 1024-byte process ceiling still enforces on auto.
        let after_out = root.join("after-auto");
        let after = server.call(
            "dpx_sequence_export",
            json!({
                "source": source.to_string_lossy(),
                "output": after_out.to_string_lossy(),
            }),
        );
        assert_eq!(
            after["isError"],
            json!(true),
            "process-wide 1024-byte ceiling must remain intact after concurrent overrides: {after}"
        );
    }

    // Part 2: Default automatic Standard mode on one served process.
    // Concurrent YOLO, Performance+128MiB, and auto requests MUST each report
    // their own isolated resource_mode, caches, and memory_ceiling_bytes without
    // cross-request bleed.
    {
        let scratch = Scratch::new("rpc-concurrent-mixed");
        let root = scratch.path();
        let data = scratch.data();
        let source = root.join("mixed.mov");
        write_prores_4444_sized(&source, 64, 48, 8);
        let expected_frame0 = source_frame(&source, 0);

        let server = Arc::new(Server::start(&data));

        // Capture the baseline automatic Standard ceiling before launching concurrent requests.
        let baseline_res = server.call(
            "dpx_sequence_export",
            json!({
                "source": source.to_string_lossy(),
                "output": root.join("baseline").to_string_lossy(),
                "first": 0,
                "count": 1,
            }),
        );
        assert_ne!(baseline_res["isError"], json!(true), "{baseline_res}");
        let baseline: Value =
            serde_json::from_str(baseline_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(baseline["resource_mode"], json!("standard"));
        let baseline_ceiling = baseline["memory_ceiling_bytes"].clone();

        let workers = 6usize;
        for round in 0..3usize {
            let barrier = Arc::new(Barrier::new(workers));
            std::thread::scope(|scope| {
                for slot in 0..workers {
                    let server = Arc::clone(&server);
                    let barrier = Arc::clone(&barrier);
                    let source = source.clone();
                    let root = root.to_path_buf();
                    let baseline_ceiling = baseline_ceiling.clone();
                    let expected_rgba = expected_frame0.rgba16.clone();
                    scope.spawn(move || {
                        barrier.wait();
                        match slot % 3 {
                            0 => {
                                let out = root.join(format!("m{round}-yolo-{slot}"));
                                let res = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "bit_depth": "16",
                                        "descriptor": "rgba",
                                        "resource_mode": "yolo",
                                    }),
                                );
                                assert_ne!(res["isError"], json!(true), "{res}");
                                let report: Value = serde_json::from_str(
                                    res["content"][0]["text"].as_str().unwrap(),
                                )
                                .unwrap();
                                assert_eq!(report["resource_mode"], json!("yolo"));
                                assert_eq!(report["yolo"], json!(true));
                                assert_eq!(report["memory_ceiling_bytes"], Value::Null);
                                let decoded = decode_dpx(
                                    &out.with_file_name(format!("m{round}-yolo-{slot}_0000.dpx")),
                                );
                                assert_round_trip(&decoded, &expected_rgba, 0, "concurrent yolo");
                            }
                            1 => {
                                let out = root.join(format!("m{round}-perf-{slot}"));
                                let res = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "bit_depth": "16",
                                        "descriptor": "rgba",
                                        "resource_mode": "performance",
                                        "memory_budget_mb": 128,
                                    }),
                                );
                                assert_ne!(res["isError"], json!(true), "{res}");
                                let report: Value = serde_json::from_str(
                                    res["content"][0]["text"].as_str().unwrap(),
                                )
                                .unwrap();
                                assert_eq!(report["resource_mode"], json!("performance"));
                                assert_eq!(report["yolo"], json!(false));
                                assert_eq!(report["read_cache_frames"], json!(8));
                                assert_eq!(report["probe_cache_frames"], json!(4));
                                assert!(
                                    report["memory_ceiling_bytes"].as_u64().unwrap_or(u64::MAX)
                                        <= 128 * 1024 * 1024,
                                    "concurrent perf+128MiB must keep its own ceiling: {report}"
                                );
                                let decoded = decode_dpx(
                                    &out.with_file_name(format!("m{round}-perf-{slot}_0000.dpx")),
                                );
                                assert_round_trip(&decoded, &expected_rgba, 0, "concurrent perf");
                            }
                            _ => {
                                let out = root.join(format!("m{round}-auto-{slot}"));
                                let res = server.call(
                                    "dpx_sequence_export",
                                    json!({
                                        "source": source.to_string_lossy(),
                                        "output": out.to_string_lossy(),
                                        "bit_depth": "16",
                                        "descriptor": "rgba",
                                    }),
                                );
                                assert_ne!(res["isError"], json!(true), "{res}");
                                let report: Value = serde_json::from_str(
                                    res["content"][0]["text"].as_str().unwrap(),
                                )
                                .unwrap();
                                assert_eq!(
                                    report["resource_mode"],
                                    json!("standard"),
                                    "concurrent auto request must never observe YOLO/Performance bleed: {report}"
                                );
                                assert_eq!(report["yolo"], json!(false));
                                assert_eq!(report["read_cache_frames"], json!(4));
                                assert_eq!(report["probe_cache_frames"], json!(2));
                                assert_eq!(
                                    report["memory_ceiling_bytes"],
                                    baseline_ceiling,
                                    "concurrent auto request must keep process-wide Standard ceiling: {report}"
                                );
                                let decoded = decode_dpx(
                                    &out.with_file_name(format!("m{round}-auto-{slot}_0000.dpx")),
                                );
                                assert_round_trip(&decoded, &expected_rgba, 0, "concurrent auto");
                            }
                        }
                    });
                }
            });
        }
    }
}

// ---------------------------------------------------------------------------
// The extended DPX formats: one-bit, the floating-point families and the
// V2.0 HDR metadata.
// ---------------------------------------------------------------------------

/// Write a DPX still with the product's own in-house codec.
///
/// The picture carries the well separated fixture pattern so a swapped
/// channel or a lost sample shows up as a large difference.
fn write_dpx_still(path: &Path, header: DpxHeader, raster: Raster) {
    let image = DpxImage { header, raster };
    let bytes = dpx_codec::write(&image).expect("the in-house codec writes the DPX file");
    fs::write(path, bytes).expect("the DPX still is written");
}

/// The RGBA fixture pattern as floating-point values.
fn fixture_rgba_f32(frame: u32) -> Vec<f32> {
    fixture_rgba(frame)
        .iter()
        .map(|sample| f32::from(*sample) / 65_535.0)
        .collect()
}

#[test]
fn every_sample_format_family_round_trips_through_the_export() {
    let scratch = Scratch::new("sample-formats");
    let source = scratch.data().join("source.png");
    write_png_still(&source);

    // The one-bit layout writes a bilevel picture and the floating-point
    // layouts keep the sample values.
    for (layout, bit_size, data_sign) in [
        ("integer", 16u8, 0u32),
        ("bit1", 1, 0),
        ("float16", 16, 0),
        ("float32", 32, 0),
        ("float64", 64, 0),
    ] {
        let out = scratch.data().join(format!("out-{layout}"));
        let report = export(
            scratch.data(),
            json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "sample_format": layout,
                "descriptor": "rgba",
            }),
        );
        assert_eq!(report["sample_layout"], json!(layout), "{layout}: the layout is reported");
        assert_eq!(report["sample_bit_depth"], bit_size);

        let path = out.with_file_name(format!("out-{layout}_0000.dpx"));
        let bytes = fs::read(&path).expect("the exported file reads");
        assert_eq!(
            &bytes[0..4],
            b"SDPX",
            "{layout}: the file opens with the DPX magic"
        );
        assert_eq!(
            bytes[803], if layout == "float16" { 253 } else { bit_size },
            "{layout}: the header declares the sample size"
        );
        assert_eq!(
            u32::from_be_bytes([bytes[780], bytes[781], bytes[782], bytes[783]]),
            data_sign,
            "{layout}: the header declares the data sign"
        );

        // The in-house codec reads the file back and keeps the picture.
        let image = dpx_codec::read(&bytes).expect("the in-house codec reads the file back");
        assert_eq!(image.header.width, WIDTH, "{layout}: the width survives");
        assert_eq!(image.header.height, HEIGHT, "{layout}: the height survives");
        assert_eq!(
            image.header.format.bit_size(),
            bit_size,
            "{layout}: the format survives"
        );

        // The product's own decoder reads the file back too.
        let decoded = decode_dpx(&path);
        assert_eq!(decoded.width, WIDTH, "{layout}: the decoder sees the width");
        assert_eq!(decoded.height, HEIGHT, "{layout}: the decoder sees the height");
    }

    // A floating-point export keeps the sample values to the precision the
    // format carries.
    for (layout, tolerance) in [("float16", 0.002_f32), ("float32", 0.0001_f32)] {
        let out = scratch.data().join(format!("values-{layout}"));
        export(
            scratch.data(),
            json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "sample_format": layout,
                "descriptor": "rgba",
            }),
        );
        let path = out.with_file_name(format!("values-{layout}_0000.dpx"));
        let bytes = fs::read(&path).expect("the exported file reads");
        let image = dpx_codec::read(&bytes).expect("the in-house codec reads the file back");
        let want = fixture_rgba_f32(0);
        for index in 0..want.len() {
            let got = image
                .raster
                .normalised(index, image.header.format)
                .unwrap_or(0.0) as f32;
            assert!(
                (got - want[index]).abs() <= tolerance,
                "{layout}: sample {index} is {got} against {}",
                want[index]
            );
        }
    }
}

#[test]
fn a_one_bit_export_writes_a_bilevel_raster() {
    let scratch = Scratch::new("one-bit");
    let source = scratch.data().join("source.png");
    write_png_still(&source);

    let out = scratch.data().join("out");
    export(
        scratch.data(),
        json!({
            "source": source.to_string_lossy(),
            "output": out.to_string_lossy(),
            "sample_format": "bit1",
            "descriptor": "rgba",
        }),
    );
    let path = out.with_file_name("out_0000.dpx");
    let bytes = fs::read(&path).expect("the exported file reads");

    // Eight datums share a byte and the raster holds one byte per eight
    // component datums, rounded up to a four byte boundary.
    let datums_per_line = WIDTH as usize * 4;
    let line_bytes = datums_per_line.div_ceil(8).div_ceil(4) * 4;
    assert_eq!(
        bytes.len(),
        DPX_HEADER_SIZE + HEIGHT as usize * line_bytes,
        "the one-bit raster holds eight datums to a byte"
    );

    let image = dpx_codec::read(&bytes).expect("the in-house codec reads the file back");
    for pixel in 0..PIXELS {
        for channel in 0..4 {
            let value = image
                .raster
                .normalised(pixel * 4 + channel, image.header.format)
                .unwrap_or(0.0);
            assert!(
                (0.0..=1.0).contains(&value),
                "the one-bit sample {value} is inside the binary range"
            );
        }
    }
}

#[test]
fn the_dpx_version_is_chosen_at_runtime() {
    let scratch = Scratch::new("versions");
    let source = scratch.data().join("source.png");
    write_png_still(&source);

    // A V1.0 file carries the 1664-byte generic header and no user-defined
    // header.
    let v1_out = scratch.data().join("v1");
    let report = export(
        scratch.data(),
        json!({
            "source": source.to_string_lossy(),
            "output": v1_out.to_string_lossy(),
            "version": "v1",
        }),
    );
    assert_eq!(report["version"], json!("v1"));
    let v1_bytes = fs::read(v1_out.with_file_name("v1_0000.dpx")).expect("the V1 file reads");
    assert_eq!(&v1_bytes[8..16], b"V1.0\0\0\0\0", "the V1 file names its revision");
    assert_eq!(v1_bytes.len(), DPX_HEADER_SIZE + 24 * 32 * 4 * 2);

    // A V2.0 file without the extended block keeps the same 1664-byte
    // header, so the default export stays byte-for-byte what it was.
    let v2_out = scratch.data().join("v2");
    let report = export(
        scratch.data(),
        json!({
            "source": source.to_string_lossy(),
            "output": v2_out.to_string_lossy(),
            "version": "v2",
        }),
    );
    assert_eq!(report["version"], json!("v2"));
    let v2_bytes = fs::read(v2_out.with_file_name("v2_0000.dpx")).expect("the V2 file reads");
    assert_eq!(&v2_bytes[8..16], b"V2.0\0\0\0\0", "the V2 file names its revision");
    assert_eq!(v2_bytes.len(), v1_bytes.len() - 0, "the plain V2 file keeps the generic header");
}

#[test]
fn hdr_metadata_survives_a_conversion_and_can_be_edited_at_runtime() {
    let scratch = Scratch::new("hdr-metadata");
    let source = scratch.data().join("hdr-source.dpx");
    let header = DpxHeader {
        version: DpxVersion::V2,
        endianness: Endianness::Big,
        width: WIDTH,
        height: HEIGHT,
        descriptor: Descriptor::Rgba,
        format: SampleFormat::Float32,
        hdr: HdrMetadata {
            transfer: Transfer::St2084,
            colorimetric: Colorimetric::Bt2020,
            reference_high_quantity: 100.0,
            extended: Some(HdrExtended {
                mastering_luminance: 4000.0,
                max_content_light_level: 4000,
                max_frame_average_light_level: 800,
                ..HdrExtended::default()
            }),
            ..HdrMetadata::default()
        },
    };
    let raster = Raster::Singles(fixture_rgba_f32(0));
    write_dpx_still(&source, header, raster);

    // Preserve mode carries the source metadata into the converted file.
    let preserved_out = scratch.data().join("preserved");
    let report = export(
        scratch.data(),
        json!({
            "source": source.to_string_lossy(),
            "output": preserved_out.to_string_lossy(),
            "sample_format": "float32",
            "hdr_metadata": "preserve",
        }),
    );
    assert_eq!(report["transfer"], json!("pq"));
    assert_eq!(report["colorimetric"], json!("bt2020"));
    assert_eq!(report["hdr_metadata"], json!("preserve"));
    assert_eq!(report["hdr_extended"], json!(true));
    assert_eq!(report["max_content_light_level"], json!(4000));
    assert_eq!(report["max_frame_average_light_level"], json!(800));

    let preserved = fs::read(preserved_out.with_file_name("preserved_0000.dpx"))
        .expect("the preserved file reads");
    let image = dpx_codec::read(&preserved).expect("the in-house codec reads the file back");
    assert_eq!(image.header.hdr.transfer, Transfer::St2084);
    assert_eq!(image.header.hdr.colorimetric, Colorimetric::Bt2020);
    let extended = image
        .header
        .hdr
        .extended
        .expect("the extended block survives the conversion");
    assert_eq!(extended.max_content_light_level, 4000);
    assert_eq!(extended.max_frame_average_light_level, 800);
    assert_eq!(extended.mastering_luminance, 4000.0);
    assert_eq!(
        image.header.hdr.reference_high_quantity, 100.0,
        "the floating-point output keeps the source light range"
    );

    // Replace mode drops the source metadata and writes the request's values.
    let replaced_out = scratch.data().join("replaced");
    let report = export(
        scratch.data(),
        json!({
            "source": source.to_string_lossy(),
            "output": replaced_out.to_string_lossy(),
            "sample_format": "float32",
            "hdr_metadata": "replace",
            "transfer": "hlg",
            "colorimetric": "bt709",
            "max_content_light_level": 1000,
            "max_frame_average_light_level": 400,
            "mastering_luminance": 1000.0,
        }),
    );
    assert_eq!(report["transfer"], json!("hlg"));
    assert_eq!(report["colorimetric"], json!("bt709"));
    assert_eq!(report["max_content_light_level"], json!(1000));
    assert_eq!(report["max_frame_average_light_level"], json!(400));

    let replaced =
        fs::read(replaced_out.with_file_name("replaced_0000.dpx")).expect("the file reads");
    let image = dpx_codec::read(&replaced).expect("the in-house codec reads the file back");
    assert_eq!(image.header.hdr.transfer, Transfer::Bt2100);
    assert_eq!(image.header.hdr.colorimetric, Colorimetric::Bt709);
    let extended = image
        .header
        .hdr
        .extended
        .expect("the extended block the request names is written");
    assert_eq!(extended.max_content_light_level, 1000);
    assert_eq!(extended.max_frame_average_light_level, 400);
    assert_eq!(extended.mastering_luminance, 1000.0);
}

#[test]
fn a_v1_export_refuses_the_extended_hdr_metadata_it_cannot_hold() {
    let scratch = Scratch::new("v1-hdr");
    let source = scratch.data().join("source.png");
    write_png_still(&source);

    let out = scratch.data().join("out");
    let error = cli_fails(
        scratch.data(),
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "version": "v1",
                "hdr_metadata": "replace",
                "max_content_light_level": 4000,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("V1.0") && error.contains("v2 version"),
        "the refusal names the revision that cannot hold the block: {error}"
    );
    assert!(
        !out.with_file_name("out_0000.dpx").exists(),
        "the refused export writes no file"
    );
}

#[test]
fn a_malformed_dpx_source_is_refused_with_a_clear_error() {
    let scratch = Scratch::new("malformed");
    let source = scratch.data().join("broken.dpx");

    // A file that opens with the DPX magic but carries no header.
    let mut bytes = b"SDPX".to_vec();
    bytes.extend_from_slice(&[0u8; 64]);
    fs::write(&source, bytes).expect("the broken file is written");

    let out = scratch.data().join("out");
    let error = cli_fails(
        scratch.data(),
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("truncated") || error.contains("cannot read"),
        "the refusal explains what is wrong with the file: {error}"
    );
    assert!(
        !out.with_file_name("out_0000.dpx").exists(),
        "the refused export writes no file"
    );

    // A file whose magic is right but whose header lies about the picture.
    let mut header = vec![0u8; DPX_HEADER_SIZE];
    header[0..4].copy_from_slice(b"SDPX");
    header[772..776].copy_from_slice(&0u32.to_be_bytes());
    fs::write(&source, header).expect("the broken file is written");
    let error = cli_fails(
        scratch.data(),
        &[
            "--dpx-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("dimensions") || error.contains("cannot read"),
        "the refusal explains what is wrong with the file: {error}"
    );
}

#[test]
fn the_served_surface_accepts_the_extended_dpx_choices() {
    let scratch = Scratch::new("served-extended");
    let source = scratch.data().join("source.png");
    write_png_still(&source);
    let server = Server::start(scratch.data());

    let out = scratch.data().join("served");
    let res = server.call(
        "dpx_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": out.to_string_lossy(),
            "version": "v2",
            "sample_format": "float32",
            "transfer": "pq",
            "colorimetric": "bt2020",
            "hdr_metadata": "replace",
            "max_content_light_level": 4000,
            "max_frame_average_light_level": 800,
            "mastering_luminance": 4000.0,
            "mastering_white_point": "0.31,0.32",
            "mastering_min_luminance": 0.005,
        }),
    );
    assert_ne!(res["isError"], json!(true), "{res}");
    let report: Value =
        serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).expect("the report parses");
    assert_eq!(report["version"], json!("v2"));
    assert_eq!(report["sample_format"], json!("float32"));
    assert_eq!(report["sample_layout"], json!("float32"));
    assert_eq!(report["transfer"], json!("pq"));
    assert_eq!(report["colorimetric"], json!("bt2020"));
    assert_eq!(report["hdr_extended"], json!(true));
    assert_eq!(report["max_content_light_level"], json!(4000));

    let written = fs::read(out.with_file_name("served_0000.dpx")).expect("the file reads");
    assert_eq!(report["header_version"], "V2.0HDR");
    assert_eq!(report["transfer_code"], 17);
    assert_eq!(report["colorimetric_code"], 14);
    assert_eq!(&written[8..16], b"V2.0HDR\0");
    assert_eq!(&written[801..804], &[17,14,32]);
    assert_eq!(report["descriptor_code"], written[800]);
    let image = dpx_codec::read(&written).expect("the in-house codec reads the file back");
    let volume = image.header.hdr.extended.as_ref().unwrap();
    assert_eq!(volume.mastering_white_point, [0.31, 0.32]);
    assert_eq!(volume.mastering_min_luminance, 0.005);
    assert_eq!(image.header.format, SampleFormat::Float32);
    assert_eq!(image.header.hdr.transfer, Transfer::St2084);
    assert_eq!(image.header.hdr.colorimetric, Colorimetric::Bt2020);
    assert_eq!(
        image
            .header
            .hdr
            .extended
            .expect("the extended block is written")
            .max_content_light_level,
        4000
    );
}

#[test]
fn odd_rgb_scanlines_have_the_expected_bytes_and_independent_padding() {
    let scratch = Scratch::new("wire");
    let source = scratch.path().join("primaries.ppm");
    fs::write(&source, b"P6\n1 2\n255\n\xff\x00\x00\x00\x00\xff").unwrap();
    for (family, depth, red, blue) in [
        ("bit1", "16", &[1, 0, 0, 0][..], &[4, 0, 0, 0][..]),
        ("integer", "10", &[0x3f, 0xf0, 0, 0], &[0, 0, 3, 0xff]),
        (
            "integer",
            "12",
            &[0x0f, 0xff, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0x0f, 0xff, 0, 0],
        ),
        (
            "integer",
            "16",
            &[0xff, 0xff, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0xff, 0xff, 0, 0],
        ),
        (
            "float16",
            "16",
            &[0x3c, 0, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0x3c, 0, 0, 0],
        ),
    ] {
        let output = scratch.path().join(format!("{family}-{depth}"));
        let report = export(
            scratch.data(),
            json!({
                "source": source, "output": output, "sample_format": family,
                "descriptor": "rgb", "bit_depth": depth, "workers": 2
            }),
        );
        let bytes = fs::read(report["files"][0].as_str().unwrap()).unwrap();
        let offset = u32::from_be_bytes(bytes[808..812].try_into().unwrap()) as usize;
        assert_eq!(&bytes[offset..], [red, blue].concat(), "{family} {depth}");
        assert_eq!(report["bytes_written"], bytes.len());
        assert_eq!(
            decode_dpx_bytes(&bytes, 0).unwrap().rgba16,
            [65535, 0, 0, 65535, 0, 0, 65535, 65535]
        );
    }
}

#[test]
fn raw_packed_inputs_keep_cross_word_samples_in_preview_and_export() {
    let scratch = Scratch::new("packed-input");
    for (depth, words, codes) in [
        (
            10u8,
            &[0xa5548f45u32, 0x0ffc0fea][..],
            [837, 291, 597, 938, 15, 1023],
        ),
        (
            12,
            &[0x5548dd15, 0xd03dea99, 0xff],
            [3349, 1165, 2389, 3753, 61, 4093],
        ),
    ] {
        let mut file = vec![0u8; 1664];
        file[0..4].copy_from_slice(b"SDPX");
        file[4..8].copy_from_slice(&1664u32.to_be_bytes());
        file[8..12].copy_from_slice(b"V2.0");
        file[24..28].copy_from_slice(&1664u32.to_be_bytes());
        file[660..664].fill(0xff);
        file[771] = 1;
        file[775] = 2;
        file[779] = 1;
        file[800..804].copy_from_slice(&[50, 6, 6, depth]);
        file[808..812].copy_from_slice(&1664u32.to_be_bytes());
        for word in words {
            file.extend(word.to_be_bytes());
        }
        let len = file.len() as u32;
        file[16..20].copy_from_slice(&len.to_be_bytes());
        let source = scratch.path().join(format!("packed-{depth}.dpx"));
        fs::write(&source, &file).unwrap();
        let preview = decode_dpx_bytes(&file, 0).unwrap();
        let report = export(
            scratch.data(),
            json!({
                "source": source, "output": scratch.path().join(format!("filled-{depth}")),
                "descriptor": "rgb", "bit_depth": depth.to_string(),
            }),
        );
        let filled = fs::read(report["files"][0].as_str().unwrap()).unwrap();
        assert_eq!(&filled[804..806], &[0, 1]);
        assert_eq!(independent_smpte_read_rgba16(&filled), preview.rgba16);
        for (i, code) in codes.into_iter().enumerate() {
            assert_eq!(
                preview.rgba16[i / 3 * 4 + i % 3],
                decode_sample(code, depth)
            );
        }
    }
}

#[test]
fn malformed_metadata_and_unsupported_layouts_stay_local_to_the_request() {
    let scratch = Scratch::new("scoped");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("red.ppm");
    fs::write(&source, b"P6\n1 1\n255\n\xff\x00\x00").unwrap();
    let server = Server::start(data);
    let ordinary = json!({"source": source, "output": root.join("ordinary"), "descriptor": "rgb"});
    let report = export(data, ordinary.clone());
    let good = fs::read(report["files"][0].as_str().unwrap()).unwrap();
    assert_eq!(&good[1664..], &[255, 255, 0, 0, 0, 0, 0, 0]);
    let served = server.call(
        "dpx_sequence_export",
        json!({
            "source": source, "output": root.join("served"), "descriptor": "rgb",
        }),
    );
    assert_ne!(served["isError"], true, "{served}");
    assert_eq!(fs::read(root.join("served_0000.dpx")).unwrap(), good);

    let refused = |input: &Path, field: &str, value: Option<&str>| {
        let mut request = json!({"source": input, "output": root.join("refused")});
        if let Some(text) = value {
            request[field] = json!(text);
        }
        let error = cli_fails(data, &["--dpx-sequence-export", &request.to_string()]);
        assert!(error.contains(field), "{error}");
        assert!(!root.join("refused_0000.dpx").exists());
        let rpc = server.call("dpx_sequence_export", request);
        assert_eq!(rpc["isError"], true, "{rpc}");
        assert!(
            rpc["content"][0]["text"].as_str().unwrap().contains(field),
            "{rpc}"
        );
        assert!(!root.join("refused_0000.dpx").exists());
    };
    for bad in ["NaN", "inf", "-0.001", "1.000001"] {
        refused(
            &source,
            "mastering_primaries",
            Some(&format!("0.64,0.33,0.30,0.60,0.15,{bad}")),
        );
    }
    refused(&source, "mastering_white_point", Some("0.3127,NaN"));
    let malformed = root.join("malformed.dpx");
    for (offset, value, field) in [
        (769, 1, "orientation"),
        (771, 2, "element"),
        (807, 1, "encoding"),
        (800, 101, "descriptor"),
    ] {
        let mut bytes = good.clone();
        bytes[offset] = value;
        fs::write(&malformed, &bytes).unwrap();
        assert!(decode_dpx_bytes(&bytes, 0).unwrap_err().contains(field));
        refused(&malformed, field, None);
    }
    let status = server.call("memory_budget", json!({"action": "status"}));
    assert_ne!(status["isError"], true, "{status}");
    let details: Value =
        serde_json::from_str(status["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(details["mode"].is_string(), "{details}");
    let again = server.call(
        "dpx_sequence_export",
        json!({
            "source": source, "output": root.join("recovery"), "descriptor": "rgb",
        }),
    );
    assert_ne!(again["isError"], true, "{again}");
    assert_eq!(fs::read(root.join("recovery_0000.dpx")).unwrap(), good);
}

#[test]
fn still_video_and_timeline_preserve_their_own_colour_signalling() {
    let scratch = Scratch::new("source-colour");
    let root = scratch.path();
    let still = root.join("hlg.png");
    let frame = FrameData::from_rgba16(
        WIDTH,
        HEIGHT,
        fixture_rgba(1),
        16,
        true,
        ColorMetadata {
            target_transfer: "hlg".into(),
            target_space: "bt2020".into(),
            ..ColorMetadata::default()
        },
        MediaMetadata::default(),
    )
    .unwrap();
    fs::write(&still, encode_png_rgba(&frame, 16)).unwrap();

    let movie = root.join("tagged.mov");
    let embedded = root.join("frame-tags.mov");
    for path in [&movie, &embedded] {
        let mut writer =
            Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
        if path == &movie {
            writer.set_color_info(9, 16, 9, false);
            let mut volume = Vec::new();
            for n in [35400u16, 14600, 8500, 39850, 6550, 2300, 15635, 16450] {
                volume.extend(n.to_be_bytes());
            }
            volume.extend(40_000_001u32.to_be_bytes());
            volume.extend(50u32.to_be_bytes());
            writer.set_hdr_boxes(vec![
                (*b"mdcv", volume),
                (*b"clli", vec![0x0f, 0xa0, 0x03, 0x20]),
            ]);
        }
        for (frame, transfer) in [18, 16].into_iter().enumerate() {
            let sample = encode_prores_rgba16(
                &fixture_rgba(frame as u32),
                WIDTH as usize,
                HEIGHT as usize,
                true,
                ProResProfile::Yuv4444,
                9,
                transfer,
                9,
            )
            .unwrap();
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let timeline = root.join("shots.json");
    fs::write(
        &timeline,
        json!({"segments": [
            {"source": movie, "first": 0, "last": 0},
            {"source": still},
            {"source": embedded},
            {"source": embedded, "first": 0, "last": 0},
        ]})
        .to_string(),
    )
    .unwrap();
    let report = export(
        scratch.data(),
        json!({
            "timeline": timeline, "output": root.join("shots"), "workers": 1,
            "endianness": "little", "bit_depth": "12",
        }),
    );
    assert_eq!(report["frames"], 5);
    assert_eq!(report["transfer"], "pq");
    assert_eq!(report["colorimetric"], "bt2020");
    for (i, transfer) in [17, 19, 19, 17, 19].into_iter().enumerate() {
        let file = fs::read(report["files"][i].as_str().unwrap()).unwrap();
        assert_eq!(&file[8..16], b"V2.0HDR\0");
        assert_eq!(&file[801..804], &[transfer, 14, 12], "segment {i}");
        let decoded = decode_dpx_bytes(&file, 0).unwrap();
        assert!(decoded.color.hdr);
        assert_eq!(decoded.color.primaries, "bt2020");
        assert_eq!(
            decoded.color.transfer,
            if transfer == 17 { "pq" } else { "hlg" }
        );
        if i == 0 {
            let extended = dpx_codec::read_header(&file).unwrap().hdr.extended.unwrap();
            assert_eq!(extended.mastering_white_point, [0.3127, 0.329]);
            assert_eq!(extended.mastering_min_luminance, 0.005);
            assert_eq!(extended.mastering_luminance, 4000.0001);
            assert_eq!(decoded.color.max_cll, Some(4000));
            assert_eq!(decoded.color.max_fall, Some(800));
        }
    }

    let plain = export(
        scratch.data(),
        json!({
            "source": movie, "output": root.join("override"), "hdr_metadata": "replace",
            "transfer": "linear", "colorimetric": "bt709",
        }),
    );
    let file = fs::read(plain["files"][0].as_str().unwrap()).unwrap();
    assert_eq!(&file[8..16], b"V2.0\0\0\0\0");
    assert_eq!(&file[801..803], &[2, 6]);
    assert_eq!(plain["hdr_extended"], false);
}
