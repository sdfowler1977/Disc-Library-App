//! End-to-end high dynamic range signalling on real media.
//!
//! Fixtures are real MP4 movies written by the product's own encoders and
//! writer: AVC tracks whose sample entries carry the colour description of a
//! high dynamic range picture, the colour volume of the display the picture
//! was mastered on, the light the picture reaches and the HDR configuration
//! records (`dvcC`/`dvvC`). Video samples carry standard SMPTE ST 2094-40
//! ITU-T T.35 dynamic metadata inside their bitstream, alongside multiple
//! real AAC-LC audio tracks and timed-text subtitles.
//!
//! Copies are driven through the command line, the settings registry and the
//! served RPC surface. Every written file is read back with the product's own
//! readers and checked byte-for-byte, proving that static boxes, standard
//! dynamic metadata across all frames, and every source track survive intact.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use disc_library::hdr_metadata::Signalling;
use disc_library::hevc_av1::insert_emulation_prevention;
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer, SubtitleTrackSpec};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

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

/// The colour description of a BT.2020 wide-colour-gamut SDR picture
/// (ITU-T H.Sup19 §7.2.4, Table 6): `nclx`, primaries 9 (BT.2020),
/// transfer 14 (BT.2020 10-bit SDR), matrix 9 (BT.2020 NCL), limited range.
const BT2020_SDR_COLOUR_BODY: [u8; 11] = [
    b'n', b'c', b'l', b'x', 0x00, 0x09, 0x00, 0x0e, 0x00, 0x09, 0x00,
];

/// The colour volume of the display the picture was mastered on: the three
/// primaries, the white point, the highest light and the lowest light.
const MASTERING_BODY: [u8; 24] = [
    0x33, 0xc2, 0x86, 0xc4, 0x1d, 0x4c, 0x0b, 0xb8, 0x84, 0xd0, 0x3e, 0x80, 0x3d, 0x13, 0x40, 0x42,
    0x00, 0x00, 0x03, 0xe8, 0x00, 0x00, 0x00, 0x01,
];

/// The light the picture reaches: the brightest frame and the brightest
/// average frame, in candelas per square metre.
const LIGHT_BODY: [u8; 4] = [0x03, 0xe8, 0x01, 0x90];

/// The ISO BMFF HDR configuration record (`dvcC`): specification version,
/// profile and compatibility flags.
const HDR_CONFIG_BODY: [u8; 24] = [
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
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("the answer is not JSON: {e}: {stdout}"))
}

/// The failure of a command line run that must not succeed.
fn cli_failure(data: &Path, args: &[&str]) -> String {
    let (ok, _stdout, stderr) = cli(data, args);
    assert!(!ok, "{args:?} unexpectedly succeeded");
    stderr
}

/// The decoder configuration record of the fixture's AVC track.
fn avcc_record() -> Vec<u8> {
    let sps = [
        0x67, 0x64, 0x00, 0x1f, 0xac, 0xd9, 0x40, 0xa0, 0x00, 0x00, 0x03, 0x00, 0x40, 0x00, 0x00,
        0x0c, 0x03, 0xc6, 0x0c, 0x65, 0x80,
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

/// Standard SMPTE ST 2094-40 ITU-T T.35 registration payload:
/// - `0xB5`: country code (USA)
/// - `0x00 0x3C`: 16-bit terminal provider code
/// - `0x00 0x01`: 16-bit provider-oriented code
/// - `0x04`: 8-bit application identifier
/// - `app_version`: 8-bit application version
/// - `payload`: application payload bytes
fn standard_dynamic_registration(app_version: u8, payload: &[u8]) -> Vec<u8> {
    let mut registration = vec![0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04, app_version];
    registration.extend_from_slice(payload);
    registration
}

/// Wrap a T.35 registration in a length-prefixed AVC SEI NAL unit.
fn avc_t35_sei_nal(registration: &[u8]) -> Vec<u8> {
    let mut rbsp = vec![4u8]; // user_data_registered_itu_t_t35
    let mut remaining = registration.len();
    while remaining >= 255 {
        rbsp.push(0xff);
        remaining -= 255;
    }
    rbsp.push(remaining as u8);
    rbsp.extend_from_slice(registration);
    rbsp.push(0x80);
    let ebsp = insert_emulation_prevention(&rbsp);
    let mut unit = Vec::with_capacity(1 + ebsp.len());
    unit.push(0x06); // AVC SEI NAL header
    unit.extend_from_slice(&ebsp);
    let mut framed = Vec::with_capacity(4 + unit.len());
    framed.extend_from_slice(&(unit.len() as u32).to_be_bytes());
    framed.extend_from_slice(&unit);
    framed
}

/// One picture of the lightweight AVC fixture carrying standard ST 2094-40 SEI.
fn fixture_sample() -> Vec<u8> {
    let registration = standard_dynamic_registration(0x01, &DYNAMIC_PAYLOAD);
    let mut sample = avc_t35_sei_nal(&registration);
    let slice = [0x65u8, 0x88, 0x84, 0x00];
    sample.extend_from_slice(&(slice.len() as u32).to_be_bytes());
    sample.extend_from_slice(&slice);
    sample
}

/// Write the high dynamic range fixture.
fn write_hdr_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
    writer.set_video_codec(*b"avc1", *b"avcC", avcc_record());
    writer.set_hdr_boxes(vec![
        (*b"colr", COLOUR_BODY.to_vec()),
        (*b"mdcv", MASTERING_BODY.to_vec()),
        (*b"clli", LIGHT_BODY.to_vec()),
        (*b"dvcC", HDR_CONFIG_BODY.to_vec()),
    ]);
    for _ in 0..FRAMES {
        writer
            .write_video_sample(&fixture_sample(), true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

/// Write a real H.264 encoded MP4 using `RealH264Encoder`, carrying static
/// HDR boxes, optional standard ST 2094-40 SEI on selected frame indices,
/// optional multiple AAC-LC audio tracks, and an optional timed-text subtitle track.
fn write_real_encoded_hdr_movie(
    path: &Path,
    frame_count: usize,
    dynamic_from_frame: usize,
    app_version: u8,
    dynamic_payload: &[u8],
    audio_freqs_hz: &[(&str, [u8; 3], f32)],
    with_subtitle: bool,
) {
    let width = 64usize;
    let height = 48usize;
    let fps = 24u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(width, height, fps, 600);
    config.rate_control = RateControlMode::Cqp { qp: 18 };
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(fps);

    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("real movie writer starts");
    writer.set_video_config(encoder.avcc_record());
    writer.set_hdr_boxes(vec![
        (*b"colr", COLOUR_BODY.to_vec()),
        (*b"mdcv", MASTERING_BODY.to_vec()),
        (*b"clli", LIGHT_BODY.to_vec()),
        (*b"dvcC", HDR_CONFIG_BODY.to_vec()),
    ]);

    let mut audio_tracks = Vec::new();
    for &(name, lang, freq) in audio_freqs_hz {
        let aac = AacEncoder::new(48_000, 2, 128);
        let id = writer.add_audio(AudioTrackSpec::aac(
            name,
            lang,
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));
        audio_tracks.push((id, aac, freq));
    }

    let subtitle_id = if with_subtitle {
        Some(writer.add_text_subtitle(SubtitleTrackSpec {
            name: "English Subtitles".to_string(),
            language_iso639_2: *b"eng",
            width: width as u32,
            height: height as u32,
            palette_yuv: [0u8; 64],
            enabled: true,
        }))
    } else {
        None
    };

    let chroma = vec![128u8; (width / 2) * (height / 2)];
    let registration = standard_dynamic_registration(app_version, dynamic_payload);
    let sei_nal = avc_t35_sei_nal(&registration);
    for index in 0..frame_count {
        let level = (24 + (index as u32 * 9) % 200) as u8;
        let luma = vec![level; width * height];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "frame {index} encoded");
        for (coded, _) in &batch {
            let mut sample = Vec::new();
            if index >= dynamic_from_frame {
                sample.extend_from_slice(&sei_nal);
            }
            sample.extend_from_slice(&coded.avcc_sample);
            writer
                .write_video_sample(&sample, coded.keyframe)
                .expect("video sample written");
        }
    }

    let total_audio_frames = ((frame_count * 48_000) / fps as usize).div_ceil(1024) * 1024;
    for (track_id, aac, freq) in audio_tracks {
        let mut pcm = Vec::with_capacity(total_audio_frames * 2);
        for n in 0..total_audio_frames {
            let sample = ((2.0 * std::f32::consts::PI * freq * (n as f32) / 48_000.0).sin()
                * 8192.0) as i16;
            pcm.push(sample);
            pcm.push(sample);
        }
        for encoded in aac.encode_pcm(&pcm, 0) {
            writer
                .write_audio_sample(track_id, &encoded.data)
                .expect("audio sample written");
        }
    }

    if let Some(sub_id) = subtitle_id {
        let cue1 = b"\x00\x05Hello";
        let cue2 = b"\x00\x05World";
        writer
            .write_subtitle_sample(sub_id, 0, 500, cue1)
            .expect("subtitle cue 1 written");
        writer
            .write_subtitle_sample(sub_id, 500, 500, cue2)
            .expect("subtitle cue 2 written");
    }

    writer.finish().expect("real movie closed");
}

/// Write a real H.264 encoded MP4 carrying BT.2020 wide-colour-gamut SDR
/// `colr` signalling (CICP 9/14/9, limited range) and no HDR boxes or dynamic
/// metadata, alongside an optional AAC-LC audio track.
fn write_real_encoded_bt2020_sdr_movie(
    path: &Path,
    frame_count: usize,
    audio_freqs_hz: &[(&str, [u8; 3], f32)],
) {
    let width = 64usize;
    let height = 48usize;
    let fps = 24u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(width, height, fps, 600);
    config.rate_control = RateControlMode::Cqp { qp: 18 };
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(fps);

    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("BT.2020 SDR movie writer starts");
    writer.set_video_config(encoder.avcc_record());
    writer.set_hdr_boxes(vec![(*b"colr", BT2020_SDR_COLOUR_BODY.to_vec())]);

    let mut audio_tracks = Vec::new();
    for &(name, lang, freq) in audio_freqs_hz {
        let aac = AacEncoder::new(48_000, 2, 128);
        let id = writer.add_audio(AudioTrackSpec::aac(
            name,
            lang,
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));
        audio_tracks.push((id, aac, freq));
    }

    let chroma = vec![128u8; (width / 2) * (height / 2)];
    for index in 0..frame_count {
        let level = (32 + (index as u32 * 11) % 190) as u8;
        let luma = vec![level; width * height];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "BT.2020 SDR frame {index} encoded");
        for (coded, _) in &batch {
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .expect("BT.2020 SDR video sample written");
        }
    }

    let total_audio_frames = ((frame_count * 48_000) / fps as usize).div_ceil(1024) * 1024;
    for (track_id, aac, freq) in audio_tracks {
        let mut pcm = Vec::with_capacity(total_audio_frames * 2);
        for n in 0..total_audio_frames {
            let sample = ((2.0 * std::f32::consts::PI * freq * (n as f32) / 48_000.0).sin()
                * 8192.0) as i16;
            pcm.push(sample);
            pcm.push(sample);
        }
        for encoded in aac.encode_pcm(&pcm, 0) {
            writer
                .write_audio_sample(track_id, &encoded.data)
                .expect("BT.2020 SDR audio sample written");
        }
    }

    writer.finish().expect("BT.2020 SDR movie closed");
}

/// Write a fixture whose HDR configuration records no AV1 codec can carry.
fn write_unsupported_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
    writer.set_video_codec(*b"av01", *b"av1C", Vec::new());
    writer.set_hdr_boxes(vec![(*b"dvcC", HDR_CONFIG_BODY.to_vec())]);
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
    assert_eq!(
        answer["signalling"]["mastering_display"]["max_luminance"],
        1000
    );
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
    assert_eq!(answer["signalling"]["hdr_configuration"]["profile"], 8);
    let mut signalling_keys: Vec<&str> = answer["signalling"]
        .as_object()
        .expect("signalling is an object")
        .keys()
        .map(String::as_str)
        .collect();
    signalling_keys.sort_unstable();
    assert_eq!(
        signalling_keys,
        vec![
            "colour",
            "content_light",
            "hdr_configuration",
            "high_dynamic_range",
            "mastering_display",
        ],
        "output signalling schema must expose only neutral R15 keys: {answer}"
    );
    assert_eq!(answer["boxes"], json!(["colr", "mdcv", "clli", "dvcC"]));
    assert_eq!(answer["dynamic_metadata"]["bytes"], 4);
    assert_eq!(answer["dynamic_metadata"]["messages"], FRAMES);
    assert_eq!(answer["dynamic_metadata"]["pictures"], FRAMES);
    assert_eq!(answer["dynamic_metadata"]["first_picture"], 0);
    assert_eq!(answer["dynamic_metadata"]["application_version"], 1);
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
    assert_eq!(answer["dynamic_metadata"]["messages"], FRAMES);
    assert_eq!(answer["carried"], json!(["colr", "mdcv", "clli", "dvcC"]));
    let mut preserve_keys: Vec<&str> = answer["signalling"]
        .as_object()
        .expect("signalling is an object")
        .keys()
        .map(String::as_str)
        .collect();
    preserve_keys.sort_unstable();
    assert_eq!(
        preserve_keys,
        vec![
            "colour",
            "content_light",
            "hdr_configuration",
            "high_dynamic_range",
            "mastering_display",
        ],
        "preserve signalling schema must expose only neutral R15 keys: {answer}"
    );

    // The file itself carries the bytes of the standard.
    assert!(file_holds(&output, &COLOUR_BODY), "the colour description");
    assert!(file_holds(&output, &MASTERING_BODY), "the colour volume");
    assert!(file_holds(&output, &LIGHT_BODY), "the light level");
    assert!(
        file_holds(&output, &HDR_CONFIG_BODY),
        "the HDR configuration records"
    );

    // And the product's own reader reads them back the same way.
    let signalling = read_signalling(&output);
    assert!(signalling.is_high_dynamic_range());
    let colour = signalling.colour.expect("the colour description reads");
    assert_eq!(colour.primaries, 9);
    assert_eq!(colour.transfer, 16);
    assert_eq!(colour.matrix, 9);
    assert!(colour.ranged);
    let mastering = signalling.mastering.expect("the colour volume reads");
    assert_eq!(mastering.white_point, (15635, 16450));
    assert_eq!(mastering.max_luminance, 1000);
    assert_eq!(mastering.min_luminance, 1);
    let light = signalling.content_light.expect("the light level reads");
    assert_eq!(light.max_content_light_level, 1000);
    assert_eq!(light.max_frame_average_light_level, 400);
    let hdr_cfg = signalling
        .hdr_configuration
        .expect("the HDR configuration records read");
    assert_eq!(hdr_cfg.configuration, HDR_CONFIG_BODY.to_vec());

    // The dynamic metadata travelled in the pictures themselves.
    let metadata = disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
        .expect("the copy reads")
        .expect("the copy carries the dynamic metadata");
    assert_eq!(metadata.payload, DYNAMIC_PAYLOAD.to_vec());
    assert_eq!(metadata.messages, FRAMES);
}

#[test]
fn real_encoded_movie_with_late_dynamic_metadata_beyond_16_pictures_is_parsed_and_preserved() {
    let scratch = Scratch::new("late-dynamic");
    let source = scratch.path().join("real-late-hdr.mp4");
    let output = scratch.path().join("real-late-hdr-copy.mp4");
    let late_payload = [0x01, 0x04, 0x20, 0x80, 0x0F, 0xAA];

    // 24 real encoded H.264 frames; frames 0..19 carry NO dynamic metadata,
    // and frames 20..23 carry standard ST 2094-40 T.35 dynamic metadata (past 16).
    write_real_encoded_hdr_movie(&source, 24, 20, 0x00, &late_payload, &[], false);

    let inspected = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "inspect", "source": source}).to_string(),
        ],
    );
    assert_eq!(inspected["high_dynamic_range"], true);
    assert_eq!(inspected["dynamic_metadata"]["bytes"], late_payload.len());
    assert_eq!(inspected["dynamic_metadata"]["messages"], 4);
    assert_eq!(inspected["dynamic_metadata"]["pictures"], 4);
    assert_eq!(inspected["dynamic_metadata"]["first_picture"], 20);
    assert_eq!(inspected["dynamic_metadata"]["application_version"], 0);

    let preserved = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": output,
                "mode": "strict"
            })
            .to_string(),
        ],
    );
    assert_eq!(preserved["mode"], "strict");
    assert_eq!(preserved["dynamic_metadata"]["preserved"], true);
    assert_eq!(preserved["dynamic_metadata"]["first_picture"], 20);
    assert_eq!(preserved["dynamic_metadata"]["messages"], 4);

    // Every single encoded video sample must be byte-identical after preserve.
    let src_tracks = mp4::read_tracks(&source).unwrap();
    let dst_tracks = mp4::read_tracks(&output).unwrap();
    let src_vid = src_tracks.iter().find(|t| t.is_video()).unwrap();
    let dst_vid = dst_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(src_vid.sizes.len(), 24);
    assert_eq!(dst_vid.sizes.len(), 24);
    let mut src_f = fs::File::open(&source).unwrap();
    let mut dst_f = fs::File::open(&output).unwrap();
    for idx in 0..24 {
        let a = mp4::read_sample(&mut src_f, src_vid, idx).unwrap();
        let b = mp4::read_sample(&mut dst_f, dst_vid, idx).unwrap();
        assert_eq!(a, b, "video sample {idx} differed");
    }

    let readback = disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
        .unwrap()
        .expect("late dynamic metadata must survive in output");
    assert_eq!(readback.first_picture_index, 20);
    assert_eq!(readback.pictures_with_metadata, 4);
    assert_eq!(readback.messages, 4);
    assert_eq!(readback.application_version, 0);
    assert_eq!(readback.payload, late_payload.to_vec());
}

#[test]
fn preserve_keeps_all_audio_and_subtitle_tracks_alongside_hdr_video() {
    let scratch = Scratch::new("multitrack");
    let source = scratch.path().join("multitrack-hdr.mp4");
    let output = scratch.path().join("multitrack-hdr-copy.mp4");
    let payload = [0x02, 0x10, 0x30, 0x50, 0x70];

    write_real_encoded_hdr_movie(
        &source,
        20,
        0,
        0x01,
        &payload,
        &[("English", *b"eng", 440.0), ("Commentary", *b"spa", 880.0)],
        true,
    );

    let src_tracks = mp4::read_tracks(&source).unwrap();
    assert_eq!(src_tracks.len(), 4, "source has 1 video + 2 audio + 1 subtitle");

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": output,
                "mode": "strict"
            })
            .to_string(),
        ],
    );
    assert_eq!(answer["tracks"], 4);
    assert_eq!(answer["audio_tracks"], 2);
    assert_eq!(answer["subtitle_tracks"], 1);
    assert_eq!(answer["dynamic_metadata"]["preserved"], true);
    assert_eq!(answer["dynamic_metadata"]["messages"], 20);

    let dst_tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(dst_tracks.len(), 4, "all 4 source tracks must survive");

    let src_audio: Vec<_> = src_tracks.iter().filter(|t| t.is_audio()).collect();
    let dst_audio: Vec<_> = dst_tracks.iter().filter(|t| t.is_audio()).collect();
    assert_eq!(dst_audio.len(), 2, "both AAC audio tracks must survive");
    assert_eq!(dst_audio[0].name, "English");
    assert_eq!(dst_audio[0].language, *b"eng");
    assert_eq!(dst_audio[1].name, "Commentary");
    assert_eq!(dst_audio[1].language, *b"spa");

    let mut src_f = fs::File::open(&source).unwrap();
    let mut dst_f = fs::File::open(&output).unwrap();
    for track_idx in 0..2 {
        assert_eq!(
            src_audio[track_idx].sizes.len(),
            dst_audio[track_idx].sizes.len(),
            "audio track {track_idx} sample count must match"
        );
        for s in 0..src_audio[track_idx].sizes.len() {
            let a = mp4::read_sample(&mut src_f, src_audio[track_idx], s).unwrap();
            let b = mp4::read_sample(&mut dst_f, dst_audio[track_idx], s).unwrap();
            assert_eq!(a, b, "audio track {track_idx} sample {s} must be byte-identical");
        }
    }

    let src_subs: Vec<_> = src_tracks.iter().filter(|t| t.is_subtitle()).collect();
    let dst_subs: Vec<_> = dst_tracks.iter().filter(|t| t.is_subtitle()).collect();
    assert_eq!(dst_subs.len(), 1, "subtitle track must survive");
    assert_eq!(dst_subs[0].name, "English Subtitles");
    assert_eq!(dst_subs[0].language, *b"eng");
    assert_eq!(src_subs[0].sizes.len(), dst_subs[0].sizes.len());
    for s in 0..src_subs[0].sizes.len() {
        let a = mp4::read_sample(&mut src_f, src_subs[0], s).unwrap();
        let b = mp4::read_sample(&mut dst_f, dst_subs[0], s).unwrap();
        assert_eq!(a, b, "subtitle sample {s} must be byte-identical");
    }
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

#[test]
fn bt2020_sdr_wide_gamut_9_14_9_is_classified_as_sdr_across_cli_and_served_rpc() {
    let scratch = Scratch::new("bt2020-sdr-9-14-9");
    let source = scratch.path().join("bt2020-sdr-9-14-9.mp4");
    let preserved_out = scratch.path().join("bt2020-sdr-preserved.mp4");
    let strict_out = scratch.path().join("bt2020-sdr-strict.mp4");
    let off_out = scratch.path().join("bt2020-sdr-off.mp4");
    let rpc_out = scratch.path().join("bt2020-sdr-rpc.mp4");

    write_real_encoded_bt2020_sdr_movie(&source, 12, &[("English", *b"eng", 440.0)]);

    // 1. CLI inspect classifies BT.2020 9/14/9 as SDR (not HDR).
    let inspected = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "inspect", "source": source}).to_string(),
        ],
    );
    assert_eq!(inspected["operation"], "hdr_metadata");
    assert_eq!(inspected["action"], "inspect");
    assert_eq!(
        inspected["high_dynamic_range"], false,
        "BT.2020 SDR 9/14/9 must not report high_dynamic_range=true: {inspected}"
    );
    assert_eq!(inspected["signalling"]["high_dynamic_range"], false);
    assert_eq!(inspected["signalling"]["colour"]["primaries"], 9);
    assert_eq!(inspected["signalling"]["colour"]["primaries_name"], "bt2020");
    assert_eq!(inspected["signalling"]["colour"]["transfer"], 14);
    assert_eq!(
        inspected["signalling"]["colour"]["transfer_name"],
        "bt2020-10"
    );
    assert_eq!(inspected["signalling"]["colour"]["matrix"], 9);
    assert_eq!(inspected["signalling"]["colour"]["matrix_name"], "bt2020nc");
    assert_eq!(inspected["signalling"]["colour"]["full_range"], false);
    assert_eq!(inspected["signalling"]["colour"]["range_named"], true);
    assert_eq!(inspected["boxes"], json!(["colr"]));
    assert!(inspected["dynamic_metadata"].is_null());

    // 2. CLI preserve keeps the 9/14/9 colr box intact while classifying as SDR.
    let preserved = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": preserved_out,
                "mode": "preserve"
            })
            .to_string(),
        ],
    );
    assert_eq!(preserved["high_dynamic_range"], false);
    assert_eq!(preserved["signalling"]["high_dynamic_range"], false);
    assert_eq!(preserved["boxes"], json!(["colr"]));
    assert_eq!(preserved["carried"], json!(["colr"]));
    assert_eq!(preserved["audio_tracks"], 1);
    assert!(
        file_holds(&preserved_out, &BT2020_SDR_COLOUR_BODY),
        "preserved output must keep the BT.2020 SDR 9/14/9 colr box"
    );
    let preserved_sig = read_signalling(&preserved_out);
    assert!(!preserved_sig.is_high_dynamic_range());
    let preserved_colour = preserved_sig.colour.expect("preserved colr reads");
    assert_eq!(
        (
            preserved_colour.primaries,
            preserved_colour.transfer,
            preserved_colour.matrix
        ),
        (9, 14, 9)
    );

    // 3. CLI strict mode also succeeds and keeps SDR classification.
    let strict = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": strict_out,
                "mode": "strict"
            })
            .to_string(),
        ],
    );
    assert_eq!(strict["mode"], "strict");
    assert_eq!(strict["high_dynamic_range"], false);
    assert_eq!(strict["carried"], json!(["colr"]));

    // 4. CLI off mode omits the colr box and remains SDR.
    let off = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": off_out,
                "mode": "off"
            })
            .to_string(),
        ],
    );
    assert_eq!(off["mode"], "off");
    assert_eq!(off["high_dynamic_range"], false);
    assert_eq!(off["carried"], json!([]));
    assert!(read_signalling(&off_out).is_empty());

    // 5. Served RPC surface reproduces SDR classification on inspect and preserve,
    //    and the preserved BT.2020 SDR movie decodes cleanly via contact_sheet.
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).expect("data folder created");
    enable_mcp_settings(&data);
    let (_guard, port, key) = start_serve(&data);

    let rpc_inspect = tool_call(
        port,
        &key,
        "hdr_metadata",
        json!({"action": "inspect", "source": source}),
    );
    assert_eq!(rpc_inspect["high_dynamic_range"], false);
    assert_eq!(rpc_inspect["signalling"]["high_dynamic_range"], false);
    assert_eq!(rpc_inspect["signalling"]["colour"]["primaries"], 9);
    assert_eq!(rpc_inspect["signalling"]["colour"]["transfer"], 14);
    assert_eq!(rpc_inspect["signalling"]["colour"]["matrix"], 9);

    let rpc_preserve = tool_call(
        port,
        &key,
        "hdr_metadata",
        json!({
            "action": "preserve",
            "source": source,
            "output": rpc_out,
            "mode": "strict"
        }),
    );
    assert_eq!(rpc_preserve["high_dynamic_range"], false);
    assert_eq!(rpc_preserve["signalling"]["high_dynamic_range"], false);
    assert_eq!(rpc_preserve["carried"], json!(["colr"]));
    assert!(!read_signalling(&rpc_out).is_high_dynamic_range());

    let sheet_dir = scratch.path().join("sheets");
    fs::create_dir_all(&sheet_dir).unwrap();
    let sheet = tool_call(
        port,
        &key,
        "contact_sheet",
        json!({
            "action": "export",
            "source": rpc_out,
            "output_dir": sheet_dir,
            "sampling": "count",
            "frame_count": 2,
            "rows": 1,
            "columns": 2,
            "format": "png"
        }),
    );
    assert_eq!(sheet["operation"], "contact_sheet");
    assert_eq!(sheet["sampled_frames"], 2);
}

/// Write a fixture of a standard dynamic range picture.
fn write_sdr_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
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
            &json!({"action": "preserve", "source": source, "output": output, "mode": "off"})
                .to_string(),
        ],
    );

    assert_eq!(answer["mode"], "off");
    assert_eq!(answer["boxes"], json!(["colr", "mdcv", "clli", "dvcC"]));
    assert_eq!(answer["carried"], json!([]));
    assert_eq!(answer["dynamic_metadata"]["preserved"], false);
    assert!(read_signalling(&output).is_empty());
    assert!(!file_holds(&output, &COLOUR_BODY), "the colour description");
    assert!(!file_holds(&output, &MASTERING_BODY), "the colour volume");
    assert!(
        disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
            .expect("the stripped copy reads")
            .is_none(),
        "off mode must strip dynamic ST 2094-40 HDR metadata from coded video samples"
    );
    assert!(
        !file_holds(&output, &DYNAMIC_PAYLOAD),
        "dynamic ST 2094-40 payload bytes must not remain in off-mode output"
    );

    let inspected = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "inspect", "source": output}).to_string(),
        ],
    );
    assert_eq!(inspected["high_dynamic_range"], false);
    assert_eq!(inspected["boxes"], json!([]));
    assert!(
        inspected["dynamic_metadata"].is_null(),
        "inspect on off-mode output must report no dynamic metadata: {inspected}"
    );
}

#[test]
fn off_mode_strips_dynamic_st2094_40_metadata_from_real_encoded_movie_and_stays_playable() {
    let scratch = Scratch::new("off-real");
    let source = scratch.path().join("real-hdr-source.mp4");
    let output = scratch.path().join("real-hdr-off.mp4");
    let sheet_dir = scratch.path().join("sheets");
    fs::create_dir_all(&sheet_dir).unwrap();
    let payload = [0x01, 0x05, 0x19, 0x42, 0x77, 0x99];

    write_real_encoded_hdr_movie(
        &source,
        24,
        0,
        0x01,
        &payload,
        &[("English", *b"eng", 440.0)],
        false,
    );

    // Confirm the source carries all 24 dynamic messages before off-mode copy.
    let before = disc_library::hdr_metadata::dynamic_metadata_in_movie(&source)
        .unwrap()
        .expect("real source carries dynamic metadata");
    assert_eq!(before.messages, 24);

    let answer = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({
                "action": "preserve",
                "source": source,
                "output": output,
                "mode": "off"
            })
            .to_string(),
        ],
    );
    assert_eq!(answer["mode"], "off");
    assert_eq!(answer["carried"], json!([]));
    assert_eq!(answer["audio_tracks"], 1);
    assert_eq!(answer["dynamic_metadata"]["messages"], 24);
    assert_eq!(answer["dynamic_metadata"]["preserved"], false);

    assert!(read_signalling(&output).is_empty());
    assert!(
        disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
            .unwrap()
            .is_none(),
        "real-encoded off-mode output must have zero ST 2094-40 dynamic messages"
    );

    let inspected = cli_json(
        scratch.path(),
        &[
            "--hdr-metadata",
            &json!({"action": "inspect", "source": output}).to_string(),
        ],
    );
    assert_eq!(inspected["high_dynamic_range"], false);
    assert_eq!(inspected["boxes"], json!([]));
    assert!(inspected["dynamic_metadata"].is_null());

    // Confirm the stripped H.264 stream still decodes cleanly via contact_sheet.
    let sheet = cli_json(
        scratch.path(),
        &[
            "--contact-sheet",
            &json!({
                "action": "export",
                "source": output,
                "output_dir": sheet_dir,
                "sampling": "count",
                "frame_count": 3,
                "rows": 1,
                "columns": 3,
                "format": "png"
            })
            .to_string(),
        ],
    );
    assert_eq!(sheet["operation"], "contact_sheet");
    assert_eq!(sheet["sampled_frames"], 3);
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
            &json!({"action": "preserve", "source": source, "output": output, "mode": "strict"})
                .to_string(),
        ],
    );

    assert!(
        failure.contains("the source carries HDR configuration records that a av01 track cannot hold"),
        "{failure}"
    );
    assert!(!output.exists(), "the refused copy was not written");
    assert!(source.is_file(), "the source is untouched");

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

    let (ok, _stdout, stderr) = cli(scratch.path(), &["--settings-set", "hdr_metadata.mode=off"]);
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
    assert!(
        disc_library::hdr_metadata::dynamic_metadata_in_movie(&output)
            .expect("the off-mode copy reads")
            .is_none(),
        "setting hdr_metadata.mode=off must also strip dynamic ST 2094-40 metadata"
    );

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
fn the_served_surface_reproduces_ordinary_preserve_and_isolates_scoped_failure() {
    let scratch = Scratch::new("rpc");
    let source = scratch.path().join("hdr-source.mp4");
    let output = scratch.path().join("hdr-copy.mp4");
    let sentinel = scratch.path().join("existing-sentinel.mp4");
    fs::write(&sentinel, b"DO-NOT-OVERWRITE-SENTINEL").expect("sentinel written");

    write_real_encoded_hdr_movie(
        &source,
        20,
        0,
        0x01,
        &DYNAMIC_PAYLOAD,
        &[("English", *b"eng", 440.0), ("French", *b"fra", 660.0)],
        false,
    );

    let data = scratch.path().join("data");
    fs::create_dir_all(&data).expect("the data folder is created");
    enable_mcp_settings(&data);
    let (_guard, port, key) = start_serve(&data);

    // 1. Ordinary preserve on real multi-track HDR media succeeds.
    let answer = tool_call(
        port,
        &key,
        "hdr_metadata",
        json!({"action": "preserve", "source": source, "output": output, "mode": "strict"}),
    );

    assert_eq!(answer["operation"], "hdr_metadata");
    assert_eq!(answer["high_dynamic_range"], true);
    assert_eq!(answer["tracks"], 3);
    assert_eq!(answer["audio_tracks"], 2);
    assert_eq!(answer["dynamic_metadata"]["preserved"], true);
    assert_eq!(answer["dynamic_metadata"]["messages"], 20);
    let mut rpc_keys: Vec<&str> = answer["signalling"]
        .as_object()
        .expect("signalling is an object")
        .keys()
        .map(String::as_str)
        .collect();
    rpc_keys.sort_unstable();
    assert_eq!(
        rpc_keys,
        vec![
            "colour",
            "content_light",
            "hdr_configuration",
            "high_dynamic_range",
            "mastering_display",
        ],
        "RPC signalling schema must expose only neutral R15 keys: {answer}"
    );
    assert!(file_holds(&output, &COLOUR_BODY), "the colour description");
    let signalling = read_signalling(&output);
    assert_eq!(signalling.colour.expect("the colour reads").transfer, 16);
    assert!(signalling.mastering.is_some());
    assert!(signalling.content_light.is_some());
    assert!(signalling.hdr_configuration.is_some());

    // 2. Scoped failure: refusing to overwrite an existing output returns an
    // error without touching the sentinel bytes or disturbing the server.
    let rpc_err = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({
            "name": "hdr_metadata",
            "arguments": {"action": "preserve", "source": source, "output": sentinel}
        }),
    );
    let is_err = rpc_err["result"]["isError"].as_bool().unwrap_or(false)
        || rpc_err.get("error").is_some();
    assert!(is_err, "existing output must fail when overwrite=false: {rpc_err}");
    assert_eq!(
        fs::read(&sentinel).unwrap(),
        b"DO-NOT-OVERWRITE-SENTINEL",
        "sentinel bytes must remain untouched after scoped failure"
    );

    // 3. Unrelated follow-up RPC (contact_sheet) succeeds cleanly on the same server.
    let sheet_dir = scratch.path().join("sheets");
    fs::create_dir_all(&sheet_dir).unwrap();
    let sheet = tool_call(
        port,
        &key,
        "contact_sheet",
        json!({
            "action": "export",
            "source": output,
            "output_dir": sheet_dir,
            "sampling": "count",
            "frame_count": 2,
            "rows": 1,
            "columns": 2,
            "format": "png"
        }),
    );
    assert_eq!(sheet["operation"], "contact_sheet");
}

#[test]
fn the_operations_widget_declares_both_hdr_metadata_and_target_quality_encoding() {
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
    assert!(
        document["controls"]["target_quality_encoding"].is_object(),
        "target_quality_encoding control must be preserved alongside hdr_metadata"
    );

    // The declared digest still covers the document it ships in.
    let stored = document["content_digest"]
        .as_str()
        .expect("the digest is there")
        .to_owned();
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
