//! End-to-end high dynamic range signalling on real media.
//!
//! The fixture is a real MP4 written by the product's own writer: an AVC
//! track whose sample entry carries the colour description of a high dynamic
//! range picture, the colour volume of the display the picture was mastered
//! on, the light the picture reaches and the records of a Dolby Vision
//! picture. The pictures carry the dynamic metadata of the high dynamic
//! range volume inside their own bitstream.
//!
//! The copies are driven through the command line, the settings registry
//! and the served surface. Every file that is written is read back with the
//! product's own readers and searched for the bytes of the standard, so the
//! signalling is proved to survive the trip rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use disc_library::hdr_metadata::Signalling;
use disc_library::media_pipeline::mp4::{self, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;

#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use movie_rpc::*;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
const FRAMES: usize = 3;
const FPS: u32 = 24;

/// The colour description of a high dynamic range picture, exactly as the
/// standard gives it: the `nclx` form, the wide primaries of the cinema
/// light, the perceptual quantiser and the matrix of the cinema light.
const COLOUR_BODY: [u8; 11] = [
    b'n', b'c', b'l', b'x', 0x00, 0x09, 0x00, 0x10, 0x00, 0x09, 0x00,
];

/// The colour volume of the display the picture was mastered on: the three
/// primaries, the white point, the highest light and the lowest light.
///
/// The values are the ones a cinema light carries: the wide primaries of
/// the cinema light and the white point of the daylight colour, in units of
/// one ten thousandth.
const MASTERING_BODY: [u8; 24] = [
    0x33, 0xc2, 0x86, 0xc4, 0x1d, 0x4c, 0x0b, 0xb8, 0x84, 0xd0, 0x3e, 0x80, 0x3d, 0x13, 0x40, 0x42,
    0x00, 0x00, 0x03, 0xe8, 0x00, 0x00, 0x00, 0x01,
];

/// The light the picture reaches: the brightest frame and the brightest
/// average frame, in candelas per square metre.
const LIGHT_BODY: [u8; 4] = [0x03, 0xe8, 0x01, 0x90];

/// The configuration record of a Dolby Vision picture: the version of the
/// specification, the profile of the picture and the flags that say which
/// layers of the picture are there.
const DOLBY_BODY: [u8; 24] = [
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x08, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// The payload of the dynamic metadata, as the application defines it.
const DYNAMIC_PAYLOAD: [u8; 4] = [0x0a, 0x0b, 0x0c, 0x0d];

/// A folder of scratch files, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let root = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!("hdr-metadata-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("the scratch folder is created");
        Scratch(root)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One invocation of the shipped binary.
///
/// The data folder of the run is its own, so the settings of one run never
/// reach another.
fn cli(data: &Path, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("the binary spawns");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The answer of a successful command line run.
fn cli_json(data: &Path, args: &[&str]) -> Value {
    let (ok, stdout, stderr) = cli(data, args);
    assert!(ok, "{args:?} failed: {stderr}");
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("the answer is not JSON: {e}: {stdout}"))
}

/// The failure of a command line run that must not succeed.
fn cli_failure(data: &Path, args: &[&str]) -> String {
    let (ok, _stdout, stderr) = cli(data, args);
    assert!(!ok, "{args:?} unexpectedly succeeded");
    stderr
}

/// The decoder configuration record of the fixture's AVC track.
///
/// The record names one sequence parameter set and one picture parameter
/// set, as the standard gives them.
fn avcc_record() -> Vec<u8> {
    let sps = [
        0x67, 0x64, 0x00, 0x1f, 0xac, 0xd9, 0x40, 0xa0, 0x00, 0x00, 0x03, 0x00, 0x40, 0x00, 0x00, 0x0c,
        0x03, 0xc6, 0x0c, 0x65, 0x80,
    ];
    let pps = [0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
    let mut record = Vec::new();
    record.push(1);
    record.push(100);
    record.push(0);
    record.push(40);
    record.push(0xff);
    record.push(0xe1);
    record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    record.extend_from_slice(&sps);
    record.push(1);
    record.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    record.extend_from_slice(&pps);
    record
}

/// The registration of the dynamic metadata of a high dynamic range volume.
///
/// The registration names the country of the standard, the provider of the
/// application and the application itself, and the application payload
/// follows.
fn dynamic_registration() -> Vec<u8> {
    let mut registration = vec![0xb5, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x01];
    registration.extend_from_slice(&4u32.to_be_bytes());
    registration.extend_from_slice(&DYNAMIC_PAYLOAD);
    registration
}

/// One picture of the fixture.
///
/// The dynamic metadata travels in a supplemental information unit, which
/// the picture carries as a network abstraction layer unit. The coded
/// picture follows it.
fn fixture_sample() -> Vec<u8> {
    let registration = dynamic_registration();
    let mut unit = vec![0x06u8];
    unit.push(4);
    unit.push(registration.len() as u8);
    unit.extend_from_slice(&registration);
    unit.push(0x80);
    let slice = [0x65u8, 0x88, 0x84, 0x00];
    let mut sample = Vec::new();
    sample.extend_from_slice(&(unit.len() as u32).to_be_bytes());
    sample.extend_from_slice(&unit);
    sample.extend_from_slice(&(slice.len() as u32).to_be_bytes());
    sample.extend_from_slice(&slice);
    sample
}

/// Write the high dynamic range fixture.
///
/// The signalling is written into the sample entry as the bytes of the
/// standard, so the reader is measured against the standard and not against
/// the writer of this product.
fn write_hdr_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).expect("the writer starts");
    writer.set_video_codec(*b"avc1", *b"avcC", avcc_record());
    writer.set_hdr_boxes(vec![
        (*b"colr", COLOUR_BODY.to_vec()),
        (*b"mdcv", MASTERING_BODY.to_vec()),
        (*b"clli", LIGHT_BODY.to_vec()),
        (*b"dvcC", DOLBY_BODY.to_vec()),
    ]);
    for _ in 0..FRAMES {
        writer
            .write_video_sample(&fixture_sample(), true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

/// Write a fixture whose Dolby Vision records no codec can carry.
///
/// The track is an AV1 picture, so the records of a Dolby Vision picture
/// have nowhere to go.
fn write_unsupported_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).expect("the writer starts");
    writer.set_video_codec(*b"av01", *b"av1C", Vec::new());
    writer.set_hdr_boxes(vec![(*b"dvcC", DOLBY_BODY.to_vec())]);
    for _ in 0..FRAMES {
        let mut sample = Vec::new();
        sample.extend_from_slice(&4u32.to_be_bytes());
        sample.extend_from_slice(&[0x12, 0x00, 0x10, 0x00]);
        writer
            .write_video_sample(&sample, true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

/// The signalling a file carries, read back with the product's own reader.
fn read_signalling(path: &Path) -> Signalling {
    let tracks = mp4::read_tracks(path).expect("the file reads");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the file has a picture track");
    Signalling::from_boxes(&video.hdr_boxes)
}

/// Whether a file holds a run of bytes.
fn file_holds(path: &Path, bytes: &[u8]) -> bool {
    let data = fs::read(path).expect("the file reads");
    data.windows(bytes.len()).any(|window| window == bytes)
}

#[test]
fn the_command_line_reads_the_signalling_of_a_high_dynamic_range_movie() {
    let scratch = Scratch::new("inspect");
    let source = scratch.path().join("hdr-source.mp4");
    write_hdr_source(&source);

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "inspect", "source": source}).to_string(),
        ],
    );

    assert_eq!(answer["operation"], "hdr_metadata");
    assert_eq!(answer["action"], "inspect");
    assert_eq!(answer["high_dynamic_range"], true);
    assert_eq!(answer["signalling"]["colour"]["primaries"], 9);
    assert_eq!(answer["signalling"]["colour"]["transfer"], 16);
    assert_eq!(answer["signalling"]["colour"]["matrix"], 9);
    assert_eq!(answer["signalling"]["colour"]["transfer_name"], "smpte2084");
    assert_eq!(answer["signalling"]["mastering_display"]["max_luminance"], 1000);
    assert_eq!(answer["signalling"]["mastering_display"]["min_luminance"], 1);
    assert_eq!(
        answer["signalling"]["mastering_display"]["white_point"],
        json!([15635, 16450])
    );
    assert_eq!(
        answer["signalling"]["content_light"]["max_content_light_level"],
        1000
    );
    assert_eq!(
        answer["signalling"]["content_light"]["max_frame_average_light_level"],
        400
    );
    assert_eq!(answer["signalling"]["dolby_vision"]["profile"], 8);
    assert_eq!(answer["boxes"], json!(["colr", "mdcv", "clli", "dvcC"]));
    assert_eq!(answer["dynamic_metadata"]["bytes"], 4);
    assert_eq!(answer["dynamic_metadata"]["messages"], 1);
}

#[test]
fn the_command_line_copies_a_movie_and_keeps_its_signalling() {
    let scratch = Scratch::new("preserve");
    let source = scratch.path().join("hdr-source.mp4");
    let output = scratch.path().join("hdr-copy.mp4");
    write_hdr_source(&source);

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": output}).to_string(),
        ],
    );

    assert_eq!(answer["action"], "preserve");
    assert_eq!(answer["high_dynamic_range"], true);
    assert_eq!(answer["dynamic_metadata"]["preserved"], true);
    assert_eq!(answer["carried"], json!(["colr", "mdcv", "clli", "dvcC"]));

    // The file itself carries the bytes of the standard.
    assert!(file_holds(&output, &COLOUR_BODY), "the colour description");
    assert!(file_holds(&output, &MASTERING_BODY), "the colour volume");
    assert!(file_holds(&output, &LIGHT_BODY), "the light level");
    assert!(file_holds(&output, &DOLBY_BODY), "the Dolby Vision records");

    // And the product's own reader reads them back the same way.
    let signalling = read_signalling(&output);
    assert!(signalling.is_high_dynamic_range());
    let colour = signalling.colour.expect("the colour description reads");
    assert_eq!(colour.primaries, 9);
    assert_eq!(colour.transfer, 16);
    assert_eq!(colour.matrix, 9);
    assert!(colour.ranged);
    let mastering = signalling
        .mastering
        .expect("the colour volume reads");
    assert_eq!(mastering.white_point, (15635, 16450));
    assert_eq!(mastering.max_luminance, 1000);
    assert_eq!(mastering.min_luminance, 1);
    let light = signalling.content_light.expect("the light level reads");
    assert_eq!(light.max_content_light_level, 1000);
    assert_eq!(light.max_frame_average_light_level, 400);
    let dolby = signalling
        .dolby_vision
        .expect("the Dolby Vision records read");
    assert_eq!(dolby.configuration, DOLBY_BODY.to_vec());

    // The dynamic metadata travelled in the pictures themselves.
    let metadata = disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
        .expect("the copy reads")
        .expect("the copy carries the dynamic metadata");
    assert_eq!(metadata.payload, DYNAMIC_PAYLOAD.to_vec());
}

#[test]
fn a_standard_dynamic_range_movie_is_copied_without_any_signalling() {
    let scratch = Scratch::new("sdr");
    let source = scratch.path().join("sdr-source.mp4");
    let output = scratch.path().join("sdr-copy.mp4");
    write_sdr_source(&source);

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": output}).to_string(),
        ],
    );

    // A standard dynamic range picture keeps no signalling, exactly as it
    // did before the high dynamic range signalling was carried across.
    assert_eq!(answer["high_dynamic_range"], false);
    assert_eq!(answer["boxes"], json!([]));
    assert!(read_signalling(&output).is_empty());
    let tracks = mp4::read_tracks(&output).expect("the copy reads");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the copy has a picture track");
    assert!(video.hdr_boxes.is_empty(), "the copy carries no signalling");
}

/// Write a fixture of a standard dynamic range picture.
///
/// The picture carries no colour description at all, so the copy has nothing
/// to carry across.
fn write_sdr_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).expect("the writer starts");
    writer.set_video_codec(*b"avc1", *b"avcC", avcc_record());
    for _ in 0..FRAMES {
        writer
            .write_video_sample(&fixture_sample(), true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

#[test]
fn the_off_mode_leaves_the_signalling_out() {
    let scratch = Scratch::new("off");
    let source = scratch.path().join("hdr-source.mp4");
    let output = scratch.path().join("hdr-stripped.mp4");
    write_hdr_source(&source);

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": output, "mode": "off"}).to_string(),
        ],
    );

    assert_eq!(answer["mode"], "off");
    assert_eq!(answer["boxes"], json!(["colr", "mdcv", "clli", "dvcC"]));
    // The mode decides what the file holds: the signalling is left out.
    assert_eq!(answer["carried"], json!([]));
    assert!(read_signalling(&output).is_empty());
    assert!(!file_holds(&output, &COLOUR_BODY), "the colour description");
    assert!(!file_holds(&output, &MASTERING_BODY), "the colour volume");
}

#[test]
fn the_strict_mode_refuses_a_source_whose_signalling_the_file_cannot_hold() {
    let scratch = Scratch::new("strict");
    let source = scratch.path().join("unsupported-source.mp4");
    let output = scratch.path().join("never-written.mp4");
    write_unsupported_source(&source);

    let failure = cli_failure(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": output, "mode": "strict"}).to_string(),
        ],
    );

    assert!(failure.contains("Dolby Vision"), "{failure}");
    // The refusal is scoped: nothing was written and the source is intact.
    assert!(!output.exists(), "the refused copy was not written");
    assert!(source.is_file(), "the source is untouched");

    // The same source is copied without complaint when the mode allows a
    // picture to lose what its codec cannot hold.
    let relaxed = scratch.path().join("relaxed.mp4");
    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": relaxed}).to_string(),
        ],
    );
    assert_eq!(answer["high_dynamic_range"], true);
    assert_eq!(answer["boxes"], json!([]));
    assert_eq!(answer["carried"], json!([]));
}

#[test]
fn the_setting_names_the_mode_the_product_keeps_the_signalling_in() {
    let scratch = Scratch::new("setting");
    let source = scratch.path().join("hdr-source.mp4");
    let output = scratch.path().join("hdr-copy.mp4");
    write_hdr_source(&source);

    // The setting is read at runtime: the copy follows it.
    let (ok, _stdout, stderr) = cli(
        scratch.path(),
        &["--settings-set", "hdr_metadata.mode=off"],
    );
    assert!(ok, "the setting is saved: {stderr}");

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": output}).to_string(),
        ],
    );
    assert_eq!(answer["mode"], "off");
    assert!(read_signalling(&output).is_empty());

    // And the setting is turned back on.
    let (ok, _stdout, stderr) = cli(
        scratch.path(),
        &["--settings-set", "hdr_metadata.mode=preserve"],
    );
    assert!(ok, "the setting is saved: {stderr}");
    let second = scratch.path().join("hdr-copy-2.mp4");
    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "preserve", "source": source, "output": second}).to_string(),
        ],
    );
    assert_eq!(answer["mode"], "preserve");
    assert!(read_signalling(&second).is_high_dynamic_range());
}

#[test]
fn the_served_surface_reproduces_the_command_line_result() {
    let scratch = Scratch::new("rpc");
    let source = scratch.path().join("hdr-source.mp4");
    let output = scratch.path().join("hdr-copy.mp4");
    write_hdr_source(&source);

    let data = scratch.path().join("data");
    fs::create_dir_all(&data).expect("the data folder is created");
    enable_mcp_settings(&data);
    let (_guard, port, key) = start_serve(&data);

    let answer = tool_call(
        port,
        &key,
        "hdr_metadata",
        json!({"action": "preserve", "source": source, "output": output}),
    );

    assert_eq!(answer["operation"], "hdr_metadata");
    assert_eq!(answer["high_dynamic_range"], true);
    assert_eq!(answer["dynamic_metadata"]["preserved"], true);
    assert!(file_holds(&output, &COLOUR_BODY), "the colour description");
    let signalling = read_signalling(&output);
    assert_eq!(signalling.colour.expect("the colour reads").transfer, 16);
    assert!(signalling.mastering.is_some());
    assert!(signalling.content_light.is_some());
    assert!(signalling.dolby_vision.is_some());
}

#[test]
fn the_operations_widget_declares_the_high_dynamic_range_control() {
    let document: Value = serde_json::from_slice(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("design/widgets/widget.disc-library.operations.dzv3"),
        )
        .expect("the operations widget reads"),
    )
    .expect("the operations widget parses");
    let control = &document["controls"]["hdr_metadata"];
    assert_eq!(control["label"], "HDR metadata");
    assert_eq!(control["actions"], json!(["inspect", "preserve"]));
    assert_eq!(
        control["fields"],
        json!([
            "action:choice:inspect|preserve",
            "source:path",
            "output:path",
            "mode:choice:off|preserve|strict",
            "overwrite:bool"
        ])
    );

    // The declared digest still covers the document it ships in.
    let stored = document["content_digest"].as_str().expect("the digest is there").to_owned();
    let body = serde_json::Map::from_iter(
        document
            .as_object()
            .expect("the document is an object")
            .iter()
            .filter(|(key, _)| key.as_str() != "content_digest")
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    let digest = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&body).expect("the body writes").as_bytes())
    );
    assert_eq!(stored, digest, "the operations widget digest drifted");
}
