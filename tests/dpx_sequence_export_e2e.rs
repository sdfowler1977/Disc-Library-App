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
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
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
        ColorMetadata::default(),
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

/// The Rec. 601 luma the exporter writes for a pixel, on 16-bit samples.
fn luma601(r: u16, g: u16, b: u16) -> u16 {
    let weighted = u32::from(r) * 2_990 + u32::from(g) * 5_870 + u32::from(b) * 1_140;
    (weighted / 10_000).min(65_535) as u16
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

/// The bytes per pixel the exporter writes for one descriptor at one depth.
fn bytes_per_pixel(depth: u8, descriptor_code: u8) -> usize {
    match (depth, descriptor_code) {
        (8, 6) => 1,
        (8, 50) => 3,
        (8, 51) | (8, 52) => 4,
        (10, 6) | (10, 50) => 4,
        (10, 51) | (10, 52) => 5,
        (12, 6) => 2,
        (12, 50) => 6,
        (12, 51) | (12, 52) => 8,
        (16, 6) => 2,
        (16, 50) => 6,
        (16, 51) | (16, 52) => 8,
        other => panic!("the depth/descriptor pair {other:?} is not published"),
    }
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
                let luma = luma601(r, g, b);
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
        json!((1_024 + PIXELS * 8) * FRAMES as usize)
    );

    for frame in 0..FRAMES {
        let file = output.with_file_name(format!("dpx-out_{frame:04}.dpx"));
        assert!(file.is_file(), "the export wrote frame {frame}");
        let bytes = fs::read(&file).expect("the frame reads");
        assert_eq!(&bytes[0..4], b"SDPX", "a big-endian file opens with the SDPX magic");
        let decoded = decode_dpx(&file);
        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        assert!(decoded.has_alpha, "an RGBA descriptor keeps its alpha flag");
        let expected = source_frame(&source, frame as u64);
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
                let expected_size = 1_024 + PIXELS * bytes_per_pixel(depth, descriptor_code);
                assert_eq!(bytes.len(), expected_size, "the file carries exactly one raster");
                let magic = if endianness == "big" { &b"SDPX"[..] } else { &b"XPDS"[..] };
                assert_eq!(&bytes[0..4], magic, "the magic names the byte order");

                let decoded = decode_dpx(&file);
                assert_eq!(decoded.width, WIDTH);
                assert_eq!(decoded.height, HEIGHT);
                let expected = expected_samples(&source, depth, descriptor_code);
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
        "transfer",
        "name_template",
        "name_start",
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
        json!(["linear", "bt709"])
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